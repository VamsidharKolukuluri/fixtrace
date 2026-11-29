"""A read-only view of the vLLM git history: commit index, BM25 search and release lookup.

Everything here is deterministic given the pinned clone (see `PINNED_HEAD`), so tool
outputs replay exactly. The clone is blobless: commit messages and file lists are local,
and only `show_commit(..., diff_path=...)` fetches file contents on demand.
"""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from datetime import datetime
from functools import cached_property, lru_cache
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

# The history is frozen here so later upstream commits cannot change any result.
PINNED_HEAD = "b76e2401f844857635f2662ce95b636d2cce52ac"
INDEX_SINCE = "2026-06-01"
FINAL_TAG = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?$")
PR_SUFFIX = re.compile(r"\(#(\d+)\)\s*$")

_RS, _US = "\x1e", "\x1f"


@dataclass(frozen=True)
class Commit:
    sha: str
    date: str  # committer date, ISO 8601 (the merge time for squash merges)
    author: str
    subject: str
    body: str
    files: tuple[str, ...]

    @property
    def pr(self) -> int | None:
        m = PR_SUFFIX.search(self.subject)
        return int(m.group(1)) if m else None

    @property
    def day(self) -> str:
        return self.date[:10]


def _git(repo: Path, *args: str, timeout: float = 120) -> str:
    out = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=timeout, check=False
    )
    if out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed: {out.stderr.strip()[:300]}")
    return out.stdout


def parse_log(raw: str) -> list[Commit]:
    """Parse `git log --format=<RS>%H<US>%cI<US>%an<US>%s<US>%b<US> --name-only` output."""
    commits = []
    for rec in raw.split(_RS):
        if not rec.strip():
            continue
        parts = rec.split(_US)
        if len(parts) < 6:
            continue
        sha, date, author, subject, body = (p.strip() for p in parts[:5])
        files = tuple(f for f in parts[5].splitlines() if f.strip())
        commits.append(Commit(sha, date, author, subject, body, files))
    return commits


def build_index(repo: Path, out: Path, head: str = PINNED_HEAD, since: str = INDEX_SINCE) -> int:
    """Write one JSON line per first-parent commit on `head` since `since`, oldest first."""
    fmt = f"{_RS}%H{_US}%cI{_US}%an{_US}%s{_US}%b{_US}"
    raw = _git(repo, "log", head, "--first-parent", f"--since={since}", f"--format={fmt}", "--name-only",
               timeout=600)
    commits = sorted(parse_log(raw), key=lambda c: c.date)
    tags = {}
    for tag in _git(repo, "tag").split():
        if FINAL_TAG.match(tag):
            tags[tag] = _git(repo, "rev-list", "-n", "1", tag).strip()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "commits.jsonl").open("w") as f:
        for c in commits:
            f.write(json.dumps({"sha": c.sha, "date": c.date, "author": c.author, "subject": c.subject,
                                "body": c.body, "files": list(c.files)}) + "\n")
    (out / "meta.json").write_text(json.dumps({"head": head, "since": since, "commits": len(commits),
                                               "final_tags": tags}, indent=1))
    return len(commits)


def version_key(tag: str) -> tuple[int, ...]:
    m = FINAL_TAG.match(tag)
    if not m:
        raise ValueError(tag)
    return tuple(int(g or 0) for g in m.groups())


_SPLIT = re.compile(r"[/_.\-\[\]():#]+")


def doc_text(c: Commit) -> str:
    """Searchable text of a commit: its subject, plus its file paths split into words."""
    paths = " ".join(_SPLIT.sub(" ", f) for f in c.files[:40])
    return f"{c.subject} {c.subject} {paths}"


class History:
    """The indexed commit history with search. Built once, shared by every task."""

    def __init__(self, repo: Path, index_dir: Path) -> None:
        self.repo = repo
        meta = json.loads((index_dir / "meta.json").read_text())
        self.head: str = meta["head"]
        self.final_tags: dict[str, str] = meta["final_tags"]
        self.commits: list[Commit] = []
        with (index_dir / "commits.jsonl").open() as f:
            for line in f:
                d = json.loads(line)
                self.commits.append(Commit(d["sha"], d["date"], d["author"], d["subject"], d["body"],
                                           tuple(d["files"])))
        self.by_sha = {c.sha: i for i, c in enumerate(self.commits)}
        self.by_pr = {c.pr: i for i, c in enumerate(self.commits) if c.pr is not None}
        self.times = np.array([_ts(c.date) for c in self.commits])
        self._stemmer = Stemmer.Stemmer("english")
        self._bm25 = bm25s.BM25()
        self._bm25.index(self._tokens([doc_text(c) for c in self.commits]), show_progress=False)

    def _tokens(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self._stemmer, show_progress=False)

    def scores(self, query: str) -> np.ndarray:
        toks = self._tokens([query])
        vocab = self._bm25.vocab_dict
        # Map the query's tokens onto the index vocabulary; unknown words score nothing.
        words = [w for w in (toks.vocab if hasattr(toks, "vocab") else {}) if w in vocab]
        if not words:
            return np.zeros(len(self.commits))
        return np.asarray(self._bm25.get_scores(words), dtype=float)

    def resolve(self, ref: str | int) -> int | None:
        """Index of a commit given a PR number, '#123', or a (possibly short) sha."""
        s = str(ref).strip().lstrip("#")
        if s.isdigit() and int(s) in self.by_pr:
            return self.by_pr[int(s)]
        if len(s) >= 7:
            hits = [i for sha, i in self.by_sha.items() if sha.startswith(s.lower())]
            if len(hits) == 1:
                return hits[0]
        return None

    @cached_property
    def _sorted_tags(self) -> list[str]:
        return sorted(self.final_tags, key=version_key)

    @lru_cache(maxsize=4096)  # noqa: B019 - one History lives for the whole process
    def first_release(self, sha: str) -> str | None:
        """Earliest final release tag whose history contains `sha`, or None if unreleased."""
        tags = [t for t in _git(self.repo, "tag", "--contains", sha).split() if FINAL_TAG.match(t)]
        return min(tags, key=version_key) if tags else None

    @cached_property
    def head_files(self) -> list[str]:
        return _git(self.repo, "ls-tree", "-r", "--name-only", self.head).splitlines()

    def diff(self, sha: str, path: str, max_chars: int = 5000) -> str:
        try:
            out = _git(self.repo, "show", "--format=", "--unified=3", sha, "--", path, timeout=60)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            return f"(diff unavailable: {str(e)[:120]})"
        if not out.strip():
            return "(no changes to that path in this commit)"
        return out[:max_chars] + ("\n... (diff truncated)" if len(out) > max_chars else "")


def _ts(iso: str) -> float:
    return datetime.fromisoformat(iso).timestamp()
