"""Byte-preserving edits of the manual lines immediately after an automatic brief."""
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from quant_lab.config import PROJECT_ROOT

PATH = PROJECT_ROOT / "TRADING_JOURNAL.md"
BLOCK = re.compile(
    r"<!-- ql-daily-brief (?P<day>\d{4}-\d{2}-\d{2}) -->\r?\n"
    r"(?P<body>(?:(?!<!-- /?ql-daily-brief ).)*?)\r?\n<!-- /ql-daily-brief (?P=day) -->", re.S)
FIELDS = re.compile(
    r"(?:[ \t]*\r?\n)+- \*\*执行与滑点感受\*\*[ \t　]*(?P<note>[^\r\n]*)\r?\n"
    r"- \*\*心态与纪律打分\*\*[ \t　]*(?P<score>__|[1-5]) *\/ *5[ \t　]*\r?\n"
    r"- \*\*一句话复盘\*\*[ \t　]*(?P<summary>[^\r\n]*)")


class Conflict(ValueError):
    pass


def entries():
    text = PATH.read_text(encoding="utf-8") if PATH.exists() else ""
    rows = []
    for block in BLOCK.finditer(text):
        fields = FIELDS.match(text, block.end())
        score = fields["score"] if fields else "__"
        rows.append(dict(date=block["day"], brief=block["body"], editable=bool(fields),
                         execution_note=fields["note"] if fields else "",
                         summary=fields["summary"] if fields else "",
                         discipline_score=None if score == "__" else int(score)))
    return sorted(rows, key=lambda row: row["date"], reverse=True)


def update(day, execution_note, discipline_score, summary):
    if PATH.is_symlink():
        raise Conflict("不支持通过符号链接写入")
    original = PATH.read_bytes()
    text = original.decode("utf-8")
    blocks = [b for b in BLOCK.finditer(text) if b["day"] == day]
    if not blocks:
        raise FileNotFoundError
    if (len(blocks) != 1 or text.count(f"<!-- ql-daily-brief {day} -->") != 1
            or text.count(f"<!-- /ql-daily-brief {day} -->") != 1):
        raise Conflict("日报标记不唯一")
    fields = FIELDS.match(text, blocks[0].end())
    if not fields:
        raise Conflict("复盘格式已变化，请检查日志")
    for name, value in (("summary", summary), ("score", str(discipline_score)), ("note", execution_note)):
        text = text[:fields.start(name)] + value + text[fields.end(name):]
    handle = NamedTemporaryFile(dir=PATH.parent, delete=False, suffix=".tmp")
    temp = Path(handle.name)
    try:
        with handle:
            handle.write(text.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        if PATH.read_bytes() != original:
            raise Conflict("文件刚被其他程序修改，请刷新后重试")
        temp.replace(PATH)
    finally:
        temp.unlink(missing_ok=True)
