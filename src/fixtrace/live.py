"""Local server for the results page plus a live "trace this report" endpoint.

It binds to 127.0.0.1 only. `POST /api/trace` runs the agent once on the posted report and
returns the trace. The model call is the only thing that leaves the machine.
"""

from __future__ import annotations

import http.server
import json
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from .agent import Backend, run_task
from .repo import History
from .tasks import Task

MAX_BODY_BYTES = 200_000
MODELS = ("claude-haiku-5-5", "claude-opus-5-5")


def trace_report(history: History, backend: Backend, title: str, body: str, date: str) -> dict[str, Any]:
    """Run the agent on a report that has no known answer."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date or ""):
        raise ValueError("date must look like YYYY-MM-DD")
    task = Task(id="live", number=0, title=title[:300], body=body[:6000], created_at=f"{date}T00:00:00Z",
                gold_pr=-1, gold_sha="", gold_merged_at="", gold_release=None, split="live")
    trace = run_task(backend, history, task)
    pr = (trace["answer"] or {}).get("pr_number")
    i = history.resolve(pr) if pr is not None else None
    trace["subject"] = history.commits[i].subject if i is not None else None
    trace["release"] = history.first_release(history.commits[i].sha) if i is not None else None
    return trace


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, history: History, make_backend: Callable[[str], Backend],
                 cost: Callable[[str, dict], float], **kwargs):
        self.history, self.make_backend, self.cost = history, make_backend, cost
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):  # noqa: A002 - signature fixed by http.server
        pass

    def _json(self, code: int, obj: dict[str, Any]) -> None:
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802 - http.server naming
        if self.path.rstrip("/") != "/api/trace":
            return self._json(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY_BYTES:
                return self._json(413, {"error": "request body missing or too large"})
            req = json.loads(self.rfile.read(n))
            if not isinstance(req, dict):
                return self._json(400, {"error": "send a JSON object"})
            model = req.get("model") or MODELS[0]
            if model not in MODELS:
                return self._json(400, {"error": f"model must be one of {', '.join(MODELS)}"})
            title, body = str(req.get("title") or ""), str(req.get("body") or "")
            if not (title.strip() or body.strip()):
                return self._json(400, {"error": "give a title or a body"})
            trace = trace_report(self.history, self.make_backend(model), title, body, str(req.get("date")))
        except ValueError as e:  # includes malformed JSON
            return self._json(400, {"error": str(e)[:200]})
        usage: dict[str, int] = {}
        for t in trace["turns"]:
            for k, v in t["usage"].items():
                usage[k] = usage.get(k, 0) + v
            t["results"] = [r["content"][:2500] for r in t["results"]]
        trace["cost_usd"] = round(self.cost(model, usage), 5)
        self._json(200, trace)


def make_server(page_dir: Path, history: History, make_backend: Callable[[str], Backend],
                cost: Callable[[str, dict], float], port: int = 8000) -> http.server.ThreadingHTTPServer:
    handler = partial(Handler, directory=str(page_dir), history=history, make_backend=make_backend, cost=cost)
    return http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
