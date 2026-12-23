"""graphite-pencil: put a brain to work on a site.

    graphite-pencil new site.json --job pumps    a site file for a trained job, to fill in
    graphite-pencil new site.json                the same for a job of your own
    graphite-pencil run site.json      one JSON line in, one JSON line out
    graphite-pencil serve site.json    the same over http, for this machine only

Each line in is {"readings": {"level": 53.1, ...}, "reward": 0.2}; leave the reward out if it
is not known. Each line out names the preset to run and who chose it."""
from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Dict, Tuple

from graphite_pencil.examples import EXAMPLES
from graphite_pencil.site import Site, SiteConfig

MOST = 100_000  # bytes in one request


def answer(site: Site, text: str) -> Tuple[int, Dict[str, object]]:
    """The reply to one request, and its http status."""
    try:
        asked = json.loads(text)
        if not isinstance(asked, dict) or not isinstance(asked.get("readings"), dict):
            raise ValueError('expected {"readings": {name: number, ...}, "reward": number}')
        reward = asked.get("reward")
        if reward is not None and (isinstance(reward, bool) or not isinstance(reward, (int, float))):
            raise ValueError("the reward is not a number")
        return 200, site.decide(asked["readings"], reward)
    except ValueError as wrong:  # json's own errors are ValueErrors too
        return 400, {"error": str(wrong)}


def handler(site: Site) -> type:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: Dict[str, object]) -> None:
            sent = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(sent)))
            self.end_headers()
            self.wfile.write(sent)

        def do_GET(self) -> None:
            if self.path == "/status":
                self._reply(200, site.status())
            else:
                self._reply(404, {"error": "ask /status, or post to /decide"})

        def do_POST(self) -> None:
            size = self.headers.get("Content-Length", "")
            if self.path != "/decide":
                self._reply(404, {"error": "post to /decide"})
            elif self.headers.get_content_type() != "application/json":
                self._reply(415, {"error": "send application/json"})  # keeps web pages out
            elif not size.isdigit() or int(size) > MOST:
                self._reply(413, {"error": f"send at most {MOST} bytes, and say how many"})
            else:
                self._reply(*answer(site, self.rfile.read(int(size)).decode("utf-8", "replace")))
                site.rest()

        def log_message(self, *args: object) -> None:
            """Quiet: the site keeps its own log."""

    return Handler


def main() -> None:
    ask = argparse.ArgumentParser(prog="graphite-pencil", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ask.add_argument("what", choices=("new", "run", "serve"))
    ask.add_argument("config", type=Path)
    ask.add_argument("--port", type=int, default=8765)
    ask.add_argument("--job", choices=sorted(EXAMPLES), default="blank")
    a = ask.parse_args()
    if a.what == "new":
        with a.config.open("x", encoding="utf-8") as file:  # never over an existing one
            json.dump(EXAMPLES[a.job], file, indent=2)
        print(f"wrote {a.config}. It starts by only giving advice: set advise_only to false "
              "once you trust it.")
        return
    site = Site(SiteConfig.read(a.config))
    try:
        if a.what == "run":
            for line in sys.stdin:
                if line.strip():
                    print(json.dumps(answer(site, line)[1]), flush=True)
                    site.rest()
        else:
            print(f"listening on http://127.0.0.1:{a.port}", flush=True)
            HTTPServer(("127.0.0.1", a.port), handler(site)).serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        site.save()


if __name__ == "__main__":
    main()
