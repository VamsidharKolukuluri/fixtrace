"""Build the task set: real vLLM bug reports whose fixing pull request is known.

Ground truth comes from GitHub itself (the PR that closed the issue), as recorded in the
vllm-rag corpus. The agent sees only the report's title and body as its author wrote them:
comments are left out because they usually name the fix, and reports that name their own
fix are dropped.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .repo import PR_SUFFIX, History

TRAIN_FROM = "2026-08-01"
TEST_FROM = "2026-10-01"  # train: [TRAIN_FROM, TEST_FROM), test: [TEST_FROM, snapshot]
MIN_BODY_CHARS = 200
MAX_BODY_CHARS = 6000


@dataclass(frozen=True)
class Task:
    id: str
    number: int
    title: str
    body: str
    created_at: str
    gold_pr: int
    gold_sha: str
    gold_merged_at: str
    gold_release: str | None
    split: str


def load_tasks(path: Path) -> list[Task]:
    return [Task(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def build_tasks(issues_jsonl: Path, history: History) -> tuple[list[Task], dict]:
    """Select issues with exactly one merged fixing PR whose merge commit is in the index."""
    tasks, skipped = [], {"no_single_pr": 0, "too_early": 0, "short_body": 0, "commit_not_indexed": 0,
                          "pr_number_mismatch": 0, "report_names_the_fix": 0}
    with issues_jsonl.open() as f:
        for line in f:
            r = json.loads(line)
            m = r["metadata"]
            prs = m.get("linked_prs") or []
            if len(prs) != 1:
                skipped["no_single_pr"] += 1
                continue
            if r["created_at"] < TRAIN_FROM:
                skipped["too_early"] += 1
                continue
            # `metadata.question` is the report as its author wrote it. The corpus `body` field
            # must not be used: it has a "Resolution: Fixed by #N" footer appended.
            body = m.get("question") or ""
            if len(body) < MIN_BODY_CHARS:
                skipped["short_body"] += 1
                continue
            pr = prs[0]
            i = history.by_sha.get(pr.get("merge_commit") or "")
            if i is None:
                skipped["commit_not_indexed"] += 1
                continue
            c = history.commits[i]
            if c.pr != int(pr["number"]):
                skipped["pr_number_mismatch"] += 1
                continue
            if names_fix(f"{r['title']}\n{body}", int(pr["number"]), c.subject):
                skipped["report_names_the_fix"] += 1
                continue
            if len(body) > MAX_BODY_CHARS:
                body = body[:MAX_BODY_CHARS] + "\n... (report truncated)"
            tasks.append(Task(
                id=r["id"], number=int(m["number"]), title=r["title"], body=body,
                created_at=r["created_at"], gold_pr=int(pr["number"]), gold_sha=c.sha,
                gold_merged_at=c.date, gold_release=history.first_release(c.sha),
                split="test" if r["created_at"] >= TEST_FROM else "train",
            ))
    tasks.sort(key=lambda t: t.created_at)
    return tasks, skipped


def names_fix(text: str, pr_number: int, subject: str) -> bool:
    """True if the report already points at its own fix (the PR number or the commit title)."""
    title = PR_SUFFIX.sub("", subject).strip()
    return bool(re.search(rf"(#|pull/){pr_number}\b", text)) or (len(title) > 20 and title in text)


def write_splits(tasks: list[Task], out_dir: Path, n_test: int, n_train: int, seed: int = 0) -> dict:
    """Write a seeded random sample of each split; the full pools are kept for later top-ups."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    sizes = {}
    for split, n in (("test", n_test), ("train", n_train)):
        pool = [t for t in tasks if t.split == split]
        sample = sorted(rng.sample(pool, min(n, len(pool))), key=lambda t: t.created_at)
        (out_dir / f"{split}.jsonl").write_text("".join(json.dumps(asdict(t)) + "\n" for t in sample))
        sizes[split] = {"pool": len(pool), "sampled": len(sample)}
    return sizes
