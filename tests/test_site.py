"""The results page is built only from files on disk and embeds no external resources."""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from fixtrace.site import build
from fixtrace.tasks import Task


def test_page_is_self_contained_and_matches_the_summary(tmp_path):
    task = Task(
        id="issue:1",
        number=1,
        title="[Bug]: <b>crash</b>",
        body="body </script> text",
        gold_pr=200,
        created_at="2026-10-01T00:00:00Z",
        gold_sha="b" * 40,
        gold_merged_at="2026-10-05T10:00:00+00:00",
        gold_release="v0.32.0",
        split="test",
    )
    (tmp_path / "data" / "tasks").mkdir(parents=True)
    (tmp_path / "data" / "tasks" / "test.jsonl").write_text(json.dumps(asdict(task)) + "\n")
    run = tmp_path / "data" / "runs" / "agent-x-test"
    run.mkdir(parents=True)
    (run / "issue_1.json").write_text(
        json.dumps(
            {
                "task_id": "issue:1",
                "answer": {"pr_number": 200, "confidence": "high", "reason": "r"},
                "failed": None,
                "seconds": 3.2,
                "cost_usd": 0.03,
                "turns": [
                    {
                        "text": "",
                        "calls": [{"id": "1", "name": "search_commits", "args": {"query": "q"}}],
                        "results": [{"id": "1", "name": "search_commits", "content": "abc (#200)"}],
                        "usage": {},
                    }
                ],
            }
        )
    )
    (tmp_path / "results").mkdir()
    summary = {
        "split": "test",
        "n_tasks": 1,
        "paired": {},
        "systems": {
            "agent-x": {
                "n": 1,
                "accuracy": 1.0,
                "accuracy_ci": [1.0, 1.0],
                "mean_turns": 1.0,
                "mean_tool_calls": 1.0,
                "mean_seconds": 3.2,
                "cost_usd": 0.03,
            }
        },
    }
    (tmp_path / "results" / "summary-test.json").write_text(json.dumps(summary))
    page = build(tmp_path).read_text()
    assert not re.search(r"""(src|href)=["']https?://""", page), "no external scripts, styles or fonts"
    data = json.loads(
        re.search(r"const D=(\{.*?\});const \$", page, re.DOTALL).group(1).replace("<\\/", "</")
    )
    assert data["summary"] == summary
    assert data["runs"]["agent-x"]["issue:1"]["answer"]["pr_number"] == 200
    assert page.count("</script>") == 1, "report text cannot close the script tag early"
    assert build(tmp_path).read_text() == page, "deterministic"
