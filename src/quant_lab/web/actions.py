"""One writer at a time, shared by CLI jobs and manual journal edits."""
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote, quote_plus

from quant_lab.config import PROJECT_ROOT

COMMANDS = {
    "daily_brief": ("ql-daily-brief",),
    "hithink_collect": ("ql-hithink-collect",),
    "etf_settle_open": ("ql-etf-signal", "--settle-open"),
}
KEY = "HITHINK_FINANCE_API_KEY"


def redact(text):
    secret = os.environ.get(KEY)
    if secret:
        for value in (quote(secret, safe=""), quote_plus(secret), secret):
            text = text.replace(value, "***")
    return re.sub(r"(?i)(?:HITHINK_FINANCE_API_KEY|authorization|api[-_]?key)\b.*", "***", text)


class Scheduler:
    def __init__(self):
        self.writer = threading.Lock()
        self._lock = threading.Lock()
        self._status = "idle"
        self._action = None
        self._start = self._end = 0
        self._lines = deque(maxlen=50)

    def status(self):
        with self._lock:
            end = time.monotonic() if self._status == "running" else self._end
            return dict(status=self._status, action=self._action, elapsed_seconds=round(end - self._start, 2),
                        output=list(self._lines))

    def start(self, action):
        command = COMMANDS[action]
        if not self.writer.acquire(blocking=False):
            return False
        with self._lock:
            self._action, self._status = action, "running"
            self._lines.clear()
            self._start = time.monotonic()
        try:
            threading.Thread(target=self._run, args=(command,), daemon=True).start()
        except RuntimeError:
            self._finish("error")
        return True

    def _finish(self, status):
        with self._lock:
            self._end, self._status = time.monotonic(), status
            self.writer.release()

    def _run(self, command):
        status = "error"
        try:
            name = command[0] + (".exe" if os.name == "nt" else "")
            exe = Path(sys.executable).parent / name
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            with subprocess.Popen([str(exe), *command[1:]], cwd=PROJECT_ROOT, env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  encoding="utf-8", errors="replace") as child:
                for line in child.stdout:
                    with self._lock:
                        self._lines.append(redact(line.rstrip())[:2000])
                if child.wait() == 0:
                    status = "success"
        except Exception:
            with self._lock:
                self._lines.append("无法执行本地命令，请检查虚拟环境。")
        finally:
            self._finish(status)
