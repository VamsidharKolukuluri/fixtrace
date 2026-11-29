"""The tools an agent gets for one task, and the guard that keeps the answer from leaking.

Every tool is read-only over the pinned history. Two rules apply to every task:
  * the search window starts `LOOKBACK_DAYS` before the report was filed (a fix can land
    shortly before someone on an older release reports the bug) and ends at the snapshot;
  * the report's own number is masked wherever it appears in tool output.
"""

from __future__ import annotations

import fnmatch
import re
from typing import Any

import numpy as np

from .repo import History, _ts
from .tasks import Task

LOOKBACK_DAYS = 30
MAX_RESULT_CHARS = 6000

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_commits",
        "description": (
            "Keyword search (BM25) over merged commits: their subject lines and the paths of the files "
            "they changed. Returns the best matches with short sha, merge date, PR number and subject. "
            "Use specific words from the report: error text, function, flag, model or file names."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search words."},
                "path": {"type": "string", "description": "Only commits touching a file whose path "
                         "contains this text, e.g. 'tool_parsers' or 'vllm/v1/engine'."},
                "after": {"type": "string", "description": "Only commits merged on or after this date "
                          "(YYYY-MM-DD)."},
                "before": {"type": "string", "description": "Only commits merged on or before this date "
                           "(YYYY-MM-DD)."},
                "limit": {"type": "integer", "description": "How many results (default 10, max 25)."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "show_commit",
        "description": (
            "Show one commit: subject, merge date, author, message body and the list of files it changed. "
            "Pass diff_path to also see the diff of one of those files."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "ref": {"type": "string", "description": "A short or full sha, or a PR number like '61234'."},
                "diff_path": {"type": "string", "description": "A changed file whose diff to show."},
            },
            "required": ["ref"],
        },
    },
    {
        "name": "file_history",
        "description": (
            "List the commits that changed a file or directory, newest first, within the search window. "
            "Useful once the report (for example a traceback) points at a file."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "A file path or a directory prefix."},
                "limit": {"type": "integer", "description": "How many commits (default 15, max 40)."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "find_files",
        "description": (
            "Find files in the repository by name. The pattern is a substring, or a glob if it contains "
            "* or ?. Use it to turn a module or class name from the report into a real path."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"pattern": {"type": "string"}},
            "required": ["pattern"],
        },
    },
    {
        "name": "first_release",
        "description": "The first final vLLM release that contains a commit, or 'unreleased'.",
        "input_schema": {
            "type": "object",
            "properties": {"ref": {"type": "string", "description": "A sha or a PR number."}},
            "required": ["ref"],
        },
    },
    {
        "name": "submit",
        "description": (
            "Give the final answer and end the task. pr_number is the pull request that fixed the reported "
            "bug. Use null only if you are convinced no merged commit in the window fixes it."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "pr_number": {"type": ["integer", "null"]},
                "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                "reason": {"type": "string", "description": "One or two sentences of evidence."},
            },
            "required": ["pr_number", "confidence", "reason"],
        },
    },
]
TOOL_NAMES = [t["name"] for t in TOOLS]

SYSTEM_PROMPT = """You find the fix for a bug report in the vLLM project (github.com/vllm-project/vllm).

You are given the title and body of a bug report. Somewhere in the project's git history there is \
usually a merged pull request that fixed it. Find that pull request using the tools, then call `submit`.

How the history looks: every merged pull request is one squash commit whose subject ends with its PR \
number, like "[Bugfix] Fix streaming tool-call deltas (#61234)". Searches only cover commits merged \
from 30 days before the report was filed up to the repository snapshot.

Work like an engineer doing triage: pull the distinctive terms out of the report (error text, the \
failing function or file, the model or feature name), search, open the promising commits to check the \
files they touch and, when needed, a diff. Prefer the commit that fixes this exact failure over one \
that merely touches the same area. You have a budget of {max_turns} turns, so submit as soon as the \
evidence is good. Always finish by calling `submit`."""


def task_prompt(task: Task, max_body_chars: int | None = None) -> str:
    body = mask_issue(task.body, task.number)
    if max_body_chars and len(body) > max_body_chars:
        body = body[:max_body_chars] + "\n... (report truncated)"
    return f"Bug report filed on {task.created_at[:10]}.\n\nTitle: {task.title}\n\nBody:\n{body}"


def mask_issue(text: str, number: int) -> str:
    """Hide references to the report's own number so no tool output can point back at it."""
    return re.sub(rf"(#|issues/|pull/){number}\b", r"\1[this-report]", text)


def clip(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + "\n... (truncated)"


class TaskEnv:
    """Tool implementations bound to one task."""

    def __init__(self, history: History, task: Task, max_result_chars: int = MAX_RESULT_CHARS) -> None:
        self.h = history
        self.task = task
        self.max_result_chars = max_result_chars
        self.lo = _ts(task.created_at) - LOOKBACK_DAYS * 86400
        self.in_window = self.h.times >= self.lo
        self.answer: dict[str, Any] | None = None

    # -- dispatch ---------------------------------------------------------------------
    def call(self, name: str, args: dict[str, Any]) -> str:
        if name not in TOOL_NAMES:
            return f"Error: unknown tool '{name}'. Available: {', '.join(TOOL_NAMES)}."
        if not isinstance(args, dict):
            return "Error: tool arguments must be a JSON object."
        try:
            out = getattr(self, name)(**args)
        except TypeError as e:
            return f"Error: bad arguments for {name}: {e}"
        out = mask_issue(out, self.task.number)
        return clip(out, self.max_result_chars)

    # -- tools ------------------------------------------------------------------------
    def _line(self, i: int) -> str:
        c = self.h.commits[i]
        return f"{c.sha[:9]}  {c.day}  {c.subject}"

    def _mask(self, path: str | None = None, after: str | None = None,
              before: str | None = None) -> np.ndarray:
        mask = self.in_window.copy()
        if after:
            mask &= self.h.times >= _ts(f"{after[:10]}T00:00:00+00:00")
        if before:
            mask &= self.h.times <= _ts(f"{before[:10]}T23:59:59+00:00")
        if path:
            p = path.strip().strip("/").lower()
            mask &= np.array([any(p in f.lower() for f in c.files) for c in self.h.commits])
        return mask

    def search_commits(self, query: str, path: str | None = None, after: str | None = None,
                       before: str | None = None, limit: int = 10) -> str:
        limit = max(1, min(int(limit or 10), 25))
        try:
            mask = self._mask(path, after, before)
        except ValueError:
            return "Error: dates must look like YYYY-MM-DD."
        scores = np.where(mask, self.h.scores(query), -1.0)
        order = [int(i) for i in np.argsort(-scores)[:limit] if scores[i] > 0]
        if not order:
            return f"No commits match (searched {int(mask.sum())} commits in the window)."
        return "\n".join(self._line(i) for i in order)

    def show_commit(self, ref: str, diff_path: str | None = None) -> str:
        i = self.h.resolve(ref)
        if i is None:
            return f"Error: no commit found for '{ref}'. Give a sha from a search result or a PR number."
        c = self.h.commits[i]
        files = "\n".join(f"  {f}" for f in c.files[:60])
        more = f"\n  ... and {len(c.files) - 60} more" if len(c.files) > 60 else ""
        out = (f"commit {c.sha[:9]}\nmerged {c.date}\nauthor {c.author}\nsubject {c.subject}\n"
               f"\n{c.body[:1500]}\n\nfiles changed ({len(c.files)}):\n{files}{more}")
        if diff_path:
            out += f"\n\ndiff of {diff_path}:\n{self.h.diff(c.sha, diff_path)}"
        return out

    def file_history(self, path: str, limit: int = 15) -> str:
        limit = max(1, min(int(limit or 15), 40))
        p = path.strip().strip("/")
        hits = [i for i in np.flatnonzero(self.in_window)
                if any(f == p or f.startswith(p + "/") for f in self.h.commits[i].files)]
        if not hits:
            return f"No commits in the window changed '{p}'. Check the path with find_files."
        lines = [self._line(int(i)) for i in hits[::-1][:limit]]
        extra = f"\n... {len(hits) - limit} older commits not shown" if len(hits) > limit else ""
        return "\n".join(lines) + extra

    def find_files(self, pattern: str) -> str:
        pat = pattern.strip()
        if any(ch in pat for ch in "*?"):
            hits = [f for f in self.h.head_files if fnmatch.fnmatch(f, pat) or fnmatch.fnmatch(f, f"*{pat}")]
        else:
            hits = [f for f in self.h.head_files if pat.lower() in f.lower()]
        if not hits:
            return f"No files match '{pat}'."
        return "\n".join(hits[:40]) + (f"\n... {len(hits) - 40} more" if len(hits) > 40 else "")

    def first_release(self, ref: str) -> str:
        i = self.h.resolve(ref)
        if i is None:
            return f"Error: no commit found for '{ref}'."
        rel = self.h.first_release(self.h.commits[i].sha)
        if rel is None:
            return "unreleased (not in any final release yet)"
        return f"{self.h.commits[i].sha[:9]} first shipped in {rel}"

    def submit(self, pr_number: int | None = None, confidence: str = "low", reason: str = "") -> str:
        self.answer = {"pr_number": pr_number, "confidence": confidence, "reason": reason}
        return "Answer recorded."
