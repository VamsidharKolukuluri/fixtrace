"""The live endpoint, driven over real HTTP on a free local port with a scripted model."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request

import pytest

from fixtrace.agent import ToolCall, Turn
from fixtrace.live import make_server, trace_report

from .test_core import Scripted, history  # noqa: F401 - pytest fixture


def scripted(_model: str) -> Scripted:
    return Scripted(
        [
            Turn(
                calls=[ToolCall("1", "search_commits", {"query": "harmony parser crash"})],
                usage={"input_tokens": 10},
            ),
            Turn(
                calls=[
                    ToolCall("2", "submit", {"pr_number": 200, "confidence": "high", "reason": "matches"})
                ],
                usage={"input_tokens": 5},
            ),
        ]
    )


@pytest.fixture()
def server(history, tmp_path):  # noqa: F811
    (tmp_path / "index.html").write_text("<html>page</html>")
    httpd = make_server(
        tmp_path, history, scripted, lambda model, usage: usage["input_tokens"] / 1000, port=0
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def post(url: str, payload) -> tuple[int, dict]:
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    req = urllib.request.Request(url + "/api/trace", data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_live_trace_returns_the_fix_with_its_release_and_cost(server):
    code, out = post(server, {"title": "harmony parser crash", "body": "stop token", "date": "2026-10-01"})
    assert code == 200
    assert out["answer"]["pr_number"] == 200 and "(#200)" in out["subject"] and out["release"] == "v0.32.0"
    assert out["cost_usd"] == pytest.approx(0.015)
    assert "(#200)" in out["turns"][0]["results"][0], "tool results are returned as plain strings"


def test_live_rejects_bad_requests_without_running_the_agent(server):
    assert post(server, {"title": "", "body": "  ", "date": "2026-10-01"})[0] == 400
    assert post(server, {"title": "x", "date": "yesterday"})[0] == 400
    assert post(server, {"title": "x", "date": "2026-10-01", "model": "gpt-9"})[0] == 400
    assert post(server, b"not json")[0] == 400
    assert post(server, ["a list"])[0] == 400


def test_static_page_is_still_served_and_other_posts_are_404(server):
    with urllib.request.urlopen(server + "/index.html", timeout=10) as r:
        assert r.read() == b"<html>page</html>"
    req = urllib.request.Request(server + "/other", data=b"{}")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=10)
    assert e.value.code == 404


def test_a_report_dated_before_the_fix_window_finds_nothing(history):  # noqa: F811
    backend = Scripted(
        [Turn(calls=[ToolCall("1", "search_commits", {"query": "harmony", "before": "2026-09-25"})])]
    )
    out = trace_report(history, backend, "harmony", "", "2026-10-01")
    assert "No commits match" in out["turns"][0]["results"][0]["content"]
    with pytest.raises(ValueError):
        trace_report(history, backend, "x", "", "01/10/2026")
