"""Offline tests: no network, no model, no vLLM clone (a tiny synthetic history instead)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fixtrace import evals
from fixtrace.agent import ToolCall, Turn, run_task
from fixtrace.baselines import bm25_ranking, parse_pr
from fixtrace.env import TOOL_NAMES, TOOLS, TaskEnv, mask_issue, task_prompt
from fixtrace.repo import Commit, History, parse_log, version_key
from fixtrace.tasks import Task

COMMITS = [
    (
        "a" * 40,
        "2026-09-20T10:00:00+00:00",
        "[Core] Refactor scheduler queue (#100)",
        ["vllm/v1/core/sched.py"],
    ),
    (
        "b" * 40,
        "2026-10-05T10:00:00+00:00",
        "[Bugfix] Fix harmony parser crash on stop token (#200)",
        ["vllm/parser/harmony.py", "tests/parser/test_harmony.py"],
    ),
    (
        "c" * 40,
        "2026-10-06T10:00:00+00:00",
        "[Doc] Mention report #777 in the tool calling guide (#201)",
        ["docs/features/tool_calling.md"],
    ),
    (
        "d" * 40,
        "2026-08-01T10:00:00+00:00",
        "[Bugfix] Old harmony parser fix outside the window (#50)",
        ["vllm/parser/harmony.py"],
    ),
]


@pytest.fixture()
def history(tmp_path: Path) -> History:
    idx = tmp_path / "index"
    idx.mkdir()
    with (idx / "commits.jsonl").open("w") as f:
        for sha, date, subject, files in sorted(COMMITS, key=lambda c: c[1]):
            f.write(
                json.dumps(
                    {
                        "sha": sha,
                        "date": date,
                        "author": "dev",
                        "subject": subject,
                        "body": "",
                        "files": files,
                    }
                )
                + "\n"
            )
    (idx / "meta.json").write_text(
        json.dumps({"head": "HEAD", "since": "2026-06-01", "commits": 4, "final_tags": {"v0.32.0": "b" * 40}})
    )
    h = History(tmp_path / "no-repo", idx)
    h.first_release = lambda sha: "v0.32.0" if sha == "b" * 40 else None  # type: ignore[method-assign]
    return h


@pytest.fixture()
def task() -> Task:
    return Task(
        id="issue:777",
        number=777,
        title="[Bug]: harmony parser crash with stop token",
        body="HarmonyError in vllm/parser/harmony.py, see #777 and issues/777",
        gold_pr=200,
        created_at="2026-10-01T00:00:00Z",
        gold_sha="b" * 40,
        gold_merged_at="2026-10-05T10:00:00+00:00",
        gold_release="v0.32.0",
        split="test",
    )


def test_parse_log_and_pr_number():
    raw = (
        "\x1eabc\x1f2026-10-01T00:00:00+00:00\x1fme\x1fFix it (#42)\x1fbody text\x1f\nfile_a.py\nfile_b.py\n"
    )
    (c,) = parse_log(raw)
    assert (c.sha, c.pr, c.files) == ("abc", 42, ("file_a.py", "file_b.py"))
    assert Commit("x", "2026-01-01T00:00:00+00:00", "a", "no pr here", "", ()).pr is None


def test_version_key_orders_releases():
    assert sorted(["v0.10.0", "v0.9.2", "v0.9.2.1"], key=version_key) == ["v0.9.2", "v0.9.2.1", "v0.10.0"]


def test_search_respects_window_and_finds_fix(history, task):
    env = TaskEnv(history, task)
    out = env.call("search_commits", {"query": "harmony parser crash"})
    assert out.splitlines()[0].startswith("bbbbbbbbb")
    assert "(#50)" not in out, "a commit older than the look-back window must not be searchable"
    assert "No commits match" in env.call("search_commits", {"query": "harmony", "before": "2026-09-25"})
    assert "(#200)" in env.call("search_commits", {"query": "parser", "path": "vllm/parser"})


def test_the_reports_own_number_is_masked_everywhere(history, task):
    env = TaskEnv(history, task)
    assert "#777" not in env.call("search_commits", {"query": "tool calling guide report"})
    assert "#777" not in env.call("show_commit", {"ref": "201"})
    assert "777" not in task_prompt(task)
    assert mask_issue("see #7771 and #777.", 777) == "see #7771 and #[this-report]."


def test_tools_fail_soft(history, task):
    env = TaskEnv(history, task)
    assert env.call("nope", {}).startswith("Error: unknown tool")
    assert env.call("show_commit", {"wrong": 1}).startswith("Error: bad arguments")
    assert env.call("show_commit", {"ref": "999999"}).startswith("Error: no commit")
    assert env.call("search_commits", {"query": "x", "after": "soon"}).startswith("Error: dates")
    assert "vllm/parser/harmony.py" in env.call("show_commit", {"ref": "bbbbbbbbb"})
    assert "(#200)" in env.call("file_history", {"path": "vllm/parser"})
    assert "v0.32.0" in env.call("first_release", {"ref": "200"})
    assert len(env.call("show_commit", {"ref": "200"})) <= env.max_result_chars + 20


def test_tool_schemas_are_well_formed():
    assert TOOL_NAMES[-1] == "submit" and len(set(TOOL_NAMES)) == len(TOOLS)
    for t in TOOLS:
        assert set(t["input_schema"]["required"]) <= set(t["input_schema"]["properties"])


class Scripted:
    """A fake backend that replays a fixed list of turns."""

    name = "scripted"

    def __init__(self, turns):
        self.turns, self.seen = list(turns), []

    def start(self, system, tools, prompt):
        self.prompt = prompt

    def step(self, results, note):
        self.seen.append((results, note))
        return self.turns.pop(0) if self.turns else Turn(text="thinking")


def test_agent_loop_runs_tools_and_stops_on_submit(history, task):
    backend = Scripted(
        [
            Turn(calls=[ToolCall("1", "search_commits", {"query": "harmony parser crash"})]),
            Turn(calls=[ToolCall("2", "submit", {"pr_number": 200, "confidence": "high", "reason": "r"})]),
        ]
    )
    trace = run_task(backend, history, task)
    assert trace["answer"]["pr_number"] == 200 and len(trace["turns"]) == 2
    assert "(#200)" in backend.seen[1][0][0]["content"], "the tool result must reach the next model turn"
    row = evals.score_trace(trace, task, history)
    assert row["correct"] and row["release_correct"] and row["tool_calls"] == 1


def test_agent_loop_stops_at_budget_and_nudges(history, task):
    backend = Scripted([])
    trace = run_task(backend, history, task, max_turns=4)
    assert trace["answer"] is None and len(trace["turns"]) == 4
    notes = [n for _, n in backend.seen]
    assert notes[1].startswith("Use a tool") and notes[3].startswith("This is your last turn")
    assert not evals.score_trace(trace, task, history)["correct"]


def test_agent_loop_stops_on_backend_error(history, task):
    trace = run_task(Scripted([Turn(error="refusal")]), history, task)
    assert trace["failed"] == "refusal" and len(trace["turns"]) == 1


def test_bm25_baseline_and_rerank_parsing(history, task):
    assert history.commits[bm25_ranking(history, task)[0]].pr == 200
    assert parse_pr("I think\nPR: #200") == 200 and parse_pr("PR: none") is None


def test_paired_diff_needs_same_items_and_is_signed():
    a = {"t1": True, "t2": True, "t3": False}
    b = {"t1": False, "t2": True, "t3": False}
    d = evals.paired_diff(a, b)
    assert d["diff"] == pytest.approx(1 / 3) and d["a_only"] == 1 and d["b_only"] == 0
    with pytest.raises(ValueError):
        evals.paired_diff(a, {"t1": True})


def test_tasks_use_the_authors_text_and_drop_reports_that_name_their_fix(history, tmp_path):
    from fixtrace.tasks import build_tasks, names_fix

    def issue(number, question, body):
        return {
            "id": f"issue:{number}",
            "title": "[Bug]: harmony crash",
            "body": body,
            "created_at": "2026-10-02T00:00:00Z",
            "metadata": {
                "number": number,
                "question": question,
                "linked_prs": [{"number": "200", "merge_commit": "b" * 40}],
            },
        }

    clean = "The harmony parser crashes on a stop token. " * 6
    footer = clean + "\n### Resolution\n- Fixed by #200: Fix harmony parser crash on stop token"
    path = tmp_path / "issues.jsonl"
    path.write_text(
        json.dumps(issue(1, clean, footer))
        + "\n"
        + json.dumps(issue(2, clean + " This is fixed by #200 I think.", footer))
        + "\n"
    )
    tasks, skipped = build_tasks(path, history)
    assert [t.number for t in tasks] == [1], "the report that names its own fix is dropped"
    assert "Resolution" not in tasks[0].body and "#200" not in tasks[0].body
    assert skipped["report_names_the_fix"] == 1
    assert names_fix("see pull/200 for details", 200, "x (#200)") and not names_fix(
        "see #2001", 200, "x (#200)"
    )
