"""Scoring and statistics. Everything is computed from saved traces, so it replays offline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .repo import History
from .tasks import Task

N_BOOT = 10_000


def score_trace(trace: dict[str, Any], task: Task, history: History) -> dict[str, Any]:
    ans = trace.get("answer") or {}
    pr = ans.get("pr_number")
    i = history.resolve(pr) if pr is not None else None
    pred_sha = history.commits[i].sha if i is not None else None
    turns = trace.get("turns", [])
    usage: dict[str, int] = {}
    for t in turns:
        for k, v in (t.get("usage") or {}).items():
            usage[k] = usage.get(k, 0) + int(v)
    calls = [c["name"] for t in turns for c in t.get("calls", [])]
    return {
        "task_id": task.id,
        "pred_pr": pr,
        "gold_pr": task.gold_pr,
        "correct": bool(pred_sha and pred_sha == task.gold_sha),
        "answered": pr is not None,
        "submitted": trace.get("answer") is not None,
        "failed": trace.get("failed"),
        "confidence": ans.get("confidence"),
        "release_correct": bool(pred_sha and history.first_release(pred_sha) == task.gold_release),
        "turns": len(turns),
        "tool_calls": len([c for c in calls if c != "submit"]),
        "tools_used": sorted(set(calls)),
        "seconds": trace.get("seconds"),
        "usage": usage,
    }


def boot_ci(x: np.ndarray, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_diff(a: dict[str, bool], b: dict[str, bool]) -> dict[str, Any]:
    """Mean of (a - b) over the tasks both systems ran, with a paired bootstrap 95% CI."""
    ids = sorted(set(a) & set(b))
    if set(a) != set(b):
        raise ValueError("paired comparison needs the same task ids in both runs")
    d = np.array([float(a[i]) - float(b[i]) for i in ids])
    lo, hi = boot_ci(d)
    return {"n": len(ids), "diff": float(d.mean()), "ci": [lo, hi],
            "a_only": int((d > 0).sum()), "b_only": int((d < 0).sum())}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    c = np.array([float(r["correct"]) for r in rows])
    lo, hi = boot_ci(c)
    answered = [r for r in rows if r["answered"]]
    return {
        "n": len(rows),
        "accuracy": float(c.mean()),
        "accuracy_ci": [lo, hi],
        "answered": len(answered),
        "precision_when_answered": float(np.mean([r["correct"] for r in answered])) if answered else None,
        "no_submit": sum(1 for r in rows if not r["submitted"]),
        "failed": sum(1 for r in rows if r["failed"]),
        "mean_turns": float(np.mean([r["turns"] for r in rows])),
        "mean_tool_calls": float(np.mean([r["tool_calls"] for r in rows])),
        "mean_seconds": float(np.mean([r["seconds"] or 0 for r in rows])),
    }


def read_traces(run_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(run_dir.glob("*.json")):
        t = json.loads(p.read_text())
        out[t["task_id"]] = t
    return out
