"""Command line: build the index and tasks, run baselines and agents, write the report."""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import typer

from . import baselines, evals
from .repo import History, build_index
from .tasks import build_tasks, load_tasks, write_splits

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "data" / "vllm.git"
INDEX = ROOT / "data" / "index"
TASKS = ROOT / "data" / "tasks"
RUNS = ROOT / "data" / "runs"
RESULTS = ROOT / "results"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def history() -> History:
    return History(REPO, INDEX)


@app.command()
def index() -> None:
    """Index the pinned vLLM history (needs data/vllm.git, see README)."""
    n = build_index(REPO, INDEX)
    typer.echo(f"indexed {n} commits -> {INDEX}")


@app.command()
def tasks(issues: Path = typer.Option(..., help="issues.jsonl from the vllm-rag corpus"),
          n_test: int = 120, n_train: int = 200, seed: int = 0) -> None:
    """Build the task pools and write seeded train/test samples."""
    h = history()
    all_tasks, skipped = build_tasks(issues, h)
    sizes = write_splits(all_tasks, TASKS, n_test, n_train, seed)
    (TASKS / "build.json").write_text(json.dumps({"seed": seed, "sizes": sizes, "skipped": skipped,
                                                  "head": h.head}, indent=1))
    typer.echo(json.dumps({"sizes": sizes, "skipped": skipped}))


@app.command()
def baseline(split: str = "test") -> None:
    """BM25 baseline: where does the fixing commit rank against the report text?"""
    h = history()
    rows = [baselines.bm25_row(h, t) for t in load_tasks(TASKS / f"{split}.jsonl")]
    out = RUNS / f"bm25-{split}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    ranks = [r["gold_rank"] for r in rows]
    for k in (1, 5, 10, 20, 50):
        typer.echo(f"recall@{k}: {sum(1 for r in ranks if r and r <= k) / len(rows):.3f}")
    typer.echo(f"n={len(rows)} median window={sorted(r['window'] for r in rows)[len(rows) // 2]} commits")


class Budget:
    def __init__(self, usd: float) -> None:
        self.usd, self.spent, self.lock = usd, 0.0, threading.Lock()

    def add(self, x: float) -> None:
        with self.lock:
            self.spent += x

    @property
    def left(self) -> bool:
        return self.spent < self.usd


@app.command()
def run(split: str = "test", model: str = "claude-opus-5-5", effort: str = "medium",
        name: str = typer.Option(None, help="run name (default: derived from model and split)"),
        limit: int = 0, workers: int = 6, budget_usd: float = 10.0, max_turns: int = 12) -> None:
    """Run the Claude agent on a split. Finished tasks are skipped, so it can be resumed."""
    from .agent import run_task
    from .backends.claude import ClaudeBackend, cost_usd

    load_env()
    h = history()
    todo = load_tasks(TASKS / f"{split}.jsonl")
    todo = todo[:limit] if limit else todo
    out = RUNS / (name or f"{model}-{effort}-{split}")
    out.mkdir(parents=True, exist_ok=True)
    todo = [t for t in todo if not (out / f"{t.id.replace(':', '_')}.json").exists()]
    budget = Budget(budget_usd)

    def one(task):
        if not budget.left:
            return None
        trace = run_task(ClaudeBackend(model, effort), h, task, max_turns)
        usage: dict[str, int] = {}
        for t in trace["turns"]:
            for k, v in t["usage"].items():
                usage[k] = usage.get(k, 0) + v
        trace["cost_usd"] = round(cost_usd(model, usage), 5)
        budget.add(trace["cost_usd"])
        (out / f"{task.id.replace(':', '_')}.json").write_text(json.dumps(trace, indent=1))
        return task, trace

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for fut in as_completed([pool.submit(one, t) for t in todo]):
            res = fut.result()
            if res is None:
                continue
            task, trace = res
            done += 1
            ok = (trace["answer"] or {}).get("pr_number") == task.gold_pr
            typer.echo(f"[{done}/{len(todo)}] {task.id} {'OK ' if ok else 'no '} turns={len(trace['turns'])} "
                       f"${trace['cost_usd']:.3f} total=${budget.spent:.2f}")
    typer.echo(f"done {done}, spent ${budget.spent:.2f}" + ("" if budget.left else " (budget reached)"))


@app.command()
def rerank(split: str = "test", model: str = "claude-opus-5-5", effort: str = "medium", k: int = 20,
           workers: int = 6, limit: int = 0) -> None:
    """Single-call baseline: the model picks the fix from the BM25 top-k."""
    import anthropic

    from .backends.claude import cost_usd

    load_env()
    h = history()
    client = anthropic.Anthropic(max_retries=6)
    todo = load_tasks(TASKS / f"{split}.jsonl")
    todo = todo[:limit] if limit else todo
    out = RUNS / f"rerank{k}-{model}-{effort}-{split}"
    out.mkdir(parents=True, exist_ok=True)

    def one(task):
        path = out / f"{task.id.replace(':', '_')}.json"
        if path.exists():
            return json.loads(path.read_text())
        prompt, ranking = baselines.rerank_prompt(h, task, k)
        resp = client.messages.create(model=model, max_tokens=4000, system=baselines.RERANK_SYSTEM,
                                      messages=[{"role": "user", "content": prompt}],
                                      output_config={"effort": effort})
        text = "\n".join(b.text for b in resp.content if b.type == "text")
        usage = {"input_tokens": resp.usage.input_tokens, "output_tokens": resp.usage.output_tokens}
        row = {"task_id": task.id, "answer": {"pr_number": baselines.parse_pr(text)}, "raw": text[-300:],
               "gold_in_candidates": task.gold_sha in [h.commits[i].sha for i in ranking],
               "turns": [{"usage": usage, "calls": []}], "seconds": None, "failed": None,
               "cost_usd": round(cost_usd(model, usage), 5)}
        path.write_text(json.dumps(row, indent=1))
        return row

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(one, todo))
    gold = {t.id: t.gold_pr for t in todo}
    acc = sum(r["answer"]["pr_number"] == gold[r["task_id"]] for r in rows) / len(rows)
    typer.echo(f"rerank@{k} accuracy {acc:.3f} n={len(rows)} cost ${sum(r['cost_usd'] for r in rows):.2f}")


@app.command()
def report(split: str = "test") -> None:
    """Score every run on a split from its saved traces and write results/summary.json."""
    h = history()
    by_id = {t.id: t for t in load_tasks(TASKS / f"{split}.jsonl")}
    summary: dict[str, dict] = {}
    correct: dict[str, dict[str, bool]] = {}
    bm = RUNS / f"bm25-{split}" / "rows.jsonl"
    if bm.exists():
        rows = [json.loads(line) for line in bm.read_text().splitlines()]
        rows = [r for r in rows if r["task_id"] in by_id]
        correct["bm25"] = {r["task_id"]: r["correct"] for r in rows}
        ranks = [r["gold_rank"] for r in rows]
        summary["bm25"] = {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows),
                           **{f"recall@{k}": sum(1 for x in ranks if x and x <= k) / len(rows)
                              for k in (5, 10, 20, 50)}}
    for run_dir in sorted(RUNS.iterdir()):
        if not run_dir.name.endswith(f"-{split}") or run_dir.name.startswith("bm25-"):
            continue
        traces = evals.read_traces(run_dir)
        rows = [evals.score_trace(traces[i], by_id[i], h) for i in sorted(traces) if i in by_id]
        if not rows:
            continue
        name = run_dir.name.removesuffix(f"-{split}")
        correct[name] = {r["task_id"]: r["correct"] for r in rows}
        summary[name] = evals.summarize(rows)
        summary[name]["cost_usd"] = round(sum(traces[r["task_id"]].get("cost_usd") or 0 for r in rows), 2)
        (run_dir.parent / f"{run_dir.name}.scored.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows))
    pairs = {}
    names = list(correct)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(correct[a]) == set(correct[b]):
                pairs[f"{a} - {b}"] = evals.paired_diff(correct[a], correct[b])
    RESULTS.mkdir(exist_ok=True)
    out = {"split": split, "n_tasks": len(by_id), "systems": summary, "paired": pairs}
    (RESULTS / f"summary-{split}.json").write_text(json.dumps(out, indent=1))
    typer.echo(json.dumps(out, indent=1))


@app.command()
def serve(split: str = "test", port: int = 8000, build_only: bool = False, live: bool = False) -> None:
    """Build the results page and serve it on localhost.

    --live adds a form that runs the agent on a report you paste. It needs ANTHROPIC_API_KEY
    and the vLLM history; each run costs a fraction of a cent on Haiku.
    """
    import http.server
    from functools import partial

    from .site import build

    if live:
        from .backends.claude import ClaudeBackend, cost_usd
        from .live import make_server

        load_env()
        h = history()
        page = build(ROOT, split, live_snapshot=h.commits[-1].day)
        httpd = make_server(page.parent, h, lambda m: ClaudeBackend(m, "medium"), cost_usd, port)
    else:
        page = build(ROOT, split)
        typer.echo(f"wrote {page}")
        if build_only:
            return
        handler = partial(http.server.SimpleHTTPRequestHandler, directory=str(page.parent))
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    with httpd:
        typer.echo(f"http://127.0.0.1:{httpd.server_address[1]}/  (Ctrl+C to stop)")
        httpd.serve_forever()


@app.command()
def mcp() -> None:
    """Serve the git-history tools over the Model Context Protocol on stdin/stdout."""
    from .mcp_server import serve_stdio

    serve_stdio(history())
