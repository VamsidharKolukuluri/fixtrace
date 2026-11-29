"""Baselines without an agent loop.

`bm25`: rank the commits in the task's window by BM25 against the report text.
`rerank`: one LLM call that picks from the BM25 top-k (no tools, no iteration). This is the
honest bar for the agent: if one call over 20 candidates does as well, the loop is not earning
its cost.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from .env import TaskEnv, mask_issue
from .repo import History
from .tasks import Task

QUERY_BODY_CHARS = 2000


def bm25_ranking(history: History, task: Task, k: int = 50) -> list[int]:
    env = TaskEnv(history, task)
    query = f"{task.title} {task.title} {task.body[:QUERY_BODY_CHARS]}"
    scores = np.where(env.in_window, history.scores(query), -1.0)
    return [int(i) for i in np.argsort(-scores)[:k] if scores[i] > 0]


def bm25_row(history: History, task: Task, k: int = 50) -> dict[str, Any]:
    ranking = bm25_ranking(history, task, k)
    shas = [history.commits[i].sha for i in ranking]
    rank = shas.index(task.gold_sha) + 1 if task.gold_sha in shas else None
    top = history.commits[ranking[0]] if ranking else None
    return {"task_id": task.id, "gold_rank": rank, "pred_pr": top.pr if top else None,
            "correct": rank == 1, "window": int(TaskEnv(history, task).in_window.sum())}


RERANK_SYSTEM = (
    "You are given a bug report from the vLLM project and a numbered list of merged commits. "
    "Exactly one question: which commit fixed the reported bug? Reply with one line, "
    "`PR: <number>`, using the pull request number at the end of the commit subject. "
    "If none of them fixes it, reply `PR: none`."
)


def rerank_prompt(history: History, task: Task, k: int = 20) -> tuple[str, list[int]]:
    ranking = bm25_ranking(history, task, k)
    lines = []
    for n, i in enumerate(ranking, 1):
        c = history.commits[i]
        files = ", ".join(c.files[:6]) + (" ..." if len(c.files) > 6 else "")
        lines.append(f"{n}. {c.day}  {c.subject}\n   files: {files}")
    body = mask_issue(task.body, task.number)
    text = (f"Bug report filed on {task.created_at[:10]}.\n\nTitle: {task.title}\n\nBody:\n{body}\n\n"
            f"Candidate commits:\n" + mask_issue("\n".join(lines), task.number))
    return text, ranking


def parse_pr(text: str) -> int | None:
    m = re.search(r"PR:\s*#?(\d+)", text)
    return int(m.group(1)) if m else None
