"""Serve the local quant-lab desk."""
import argparse
import threading
import webbrowser

import uvicorn


class DesktopServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets)
        if self.started:
            url = f"http://127.0.0.1:{self.config.port}/"
            threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be 1..65535")
    config = uvicorn.Config("quant_lab.web.app:app", host="127.0.0.1", port=args.port,
                            access_log=False, proxy_headers=False)
    server = uvicorn.Server if args.no_browser else DesktopServer
    server(config).run()
