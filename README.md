# fixtrace

An agent that reads a bug report and finds **the pull request that fixed it**, and the first
release that ships the fix. It is evaluated on real [vLLM](https://github.com/vllm-project/vllm)
bug reports whose fix is known from GitHub, against two baselines that do not use an agent loop.

**The problem.** "Is this bug fixed, and in which release?" is a daily triage question in a
fast-moving project (vLLM merges about 60 commits a day). The report and the fix are written by
different people in different words, so keyword search finds the fix first less than half the time.

## Results

120 held-out reports filed in October and November 2026 (after the prompt and tools were frozen).
A system is right only if it names the exact fixing pull request. 95% CIs are bootstrap intervals.
Every number is regenerated from the committed traces by `fixtrace report`, with no model or API key.

| system | accuracy [95% CI] | turns | cost for 120 reports |
|---|---:|---:|---:|
| BM25 top-1 (keyword search, no model) | 45.8% | – | – |
| Opus 5.5, one call over the BM25 top 20 | 88.3% [82.5, 94.2] | 1 | $2.46 |
| **Agent, Claude Haiku 5.5** | **94.2%** [90.0, 98.3] | 3.9 | **$0.16** |
| **Agent, Claude Opus 5.5** | **95.8%** [91.7, 99.2] | 2.9 | $3.82 |

Paired differences on the same reports (paired bootstrap):

| comparison | difference | 95% CI | reports only A / only B got right |
|---|---:|---:|---:|
| Opus agent − Opus single call | +7.5 pts | [+1.7, +13.3] | 11 / 2 |
| Haiku agent − Opus single call | +5.8 pts | [0.0, +11.7] | 10 / 3 |
| Haiku agent − Opus agent | −1.7 pts | [−5.8, +2.5] | 2 / 4 |

What this shows:
- **The loop earns its cost.** The decision rule, written before the test runs
  ([docs/protocol.md](docs/protocol.md)), was that the agent must beat a single call over the top
  20 candidates with a CI that excludes 0. It does (+7.5 points). The single call is capped by
  retrieval: the fix is in the BM25 top 20 for only 90.8% of reports, while the agent can search again
  with better words.
- **The small model is enough.** Haiku 5.5 in the same loop is within noise of Opus 5.5 at about
  4% of the cost ($0.0013 per report). It compensates with more searching: 321 searches and 206
  commit views against 164 and 68.
- **Keyword search alone is not.** BM25 ranks the fix first for 45.8% of reports and in the top 10
  for 85.0%.

On the 200 train reports (used for prompt development, so not a clean number) the Opus agent
scores 93.0% and BM25 41.5%.

## How it works

```
bug report (title + body)
        │
   ┌────▼─────┐   tool calls    ┌────────────────────────────────────────────┐
   │  model   │ ───────────────►│ search_commits   BM25 over subjects + paths │
   │ (Claude  │                 │ show_commit      message, files, one diff   │
   │  or MLX) │ ◄───────────────│ file_history     commits touching a path    │
   └────┬─────┘   tool results  │ find_files       module name → real path    │
        │                       │ first_release    first tag containing a fix │
     submit(pr_number)          └────────────────────────────────────────────┘
```

- **Orchestration** is a small [LangGraph](https://github.com/langchain-ai/langgraph) state graph
  (`model → tools → model …`, at most 12 turns) in [`agent.py`](src/fixtrace/agent.py). The model
  backend is pluggable: Claude through the Anthropic SDK here, a local MLX model in the companion
  project [toolcall-distill](https://github.com/VamsidharKolukuluri/toolcall-distill).
- **Tools** are read-only over a pinned, blobless clone of the vLLM history
  ([`env.py`](src/fixtrace/env.py), [`repo.py`](src/fixtrace/repo.py)). Outputs are deterministic,
  so a trace replays exactly.
- **Ground truth** is the pull request GitHub recorded as closing the issue. The first release is
  derived from git tags.

## Use the tools from any MCP client

The five read-only tools are also an [MCP](https://modelcontextprotocol.io) server
([`mcp_server.py`](src/fixtrace/mcp_server.py)): the same code and schemas the agent uses,
served over stdin/stdout, with `submit` left out because the client does the reasoning. Any MCP
client (Claude Code, Claude Desktop, an IDE) can then answer "which PR fixed this, and in which
release?" against the vLLM history.

```bash
uv run fixtrace mcp                                         # speaks MCP on stdin/stdout
claude mcp add fixtrace -- uv run --directory "$PWD" fixtrace mcp   # register it with Claude Code
```

The tests drive it with a real MCP client: list the tools, search, look up the release, and
check that bad calls come back as tool errors.

## What makes the numbers trustworthy

- **Leak guards.** The agent sees only the report as its author wrote it: no comments (they
  usually name the fix), reports that mention their own fix are dropped (34), and the report's own
  number is masked in every tool output. An earlier build leaked the answer through a corpus
  footer; it was caught from an agent's own explanation, every run on it was deleted, and a test
  now covers it. The full note is in [docs/protocol.md](docs/protocol.md).
- **Split by time.** Prompt and tools were developed on three train reports and frozen before the
  first test run. Test reports are the newest in the data.
- **Honest baselines.** BM25 and a single strong-model call are reported next to the agent, with
  paired comparisons that are refused unless the report sets match.
- **Replayable.** Every trace (each call, each tool result, token usage, cost) is committed under
  `data/runs/`, and scoring reads only those files.

## Known limits

- **Possible memorisation.** The models may have seen some of these reports or fixes in training.
  Using the newest reports limits this but does not rule it out.
- **Every task has a fix.** Abstaining is never correct here, so the false-fix rate on reports
  with no fix is not measured. (The Opus agent abstained once, wrongly.)
- **One project, one repository style.** vLLM squash-merges with descriptive titles. Projects with
  terse commit messages will be harder.
- **First release** uses `git tag --contains`, so a fix that reached a patch release only through
  a cherry-pick is reported at the later release.
- 120 reports give CIs of about ±4 to ±6 points; the Haiku and Opus agents are not separable.

## Run it

```bash
git clone https://github.com/VamsidharKolukuluri/fixtrace.git && cd fixtrace
uv sync --extra claude --extra mcp
uv run pytest                      # 20 offline tests

# Re-score everything from the committed traces (needs the vLLM history for release lookup):
git clone --bare --filter=blob:none https://github.com/vllm-project/vllm.git data/vllm.git
uv run fixtrace index              # pinned to commit b76e2401f
uv run fixtrace report --split test

# Browse the runs step by step (a single self-contained page, no network):
uv run fixtrace serve              # prints http://127.0.0.1:8000/

# The same page with a form: paste any vLLM bug report and watch the agent find the fix.
# Needs ANTHROPIC_API_KEY in .env; one report costs about $0.001 on Haiku and takes ~7 s.
uv run fixtrace serve --live

# Run an agent yourself (needs ANTHROPIC_API_KEY in .env; --budget-usd is a hard stop):
uv run fixtrace run --split test --model claude-haiku-5-5 --budget-usd 1
```

The task files in `data/tasks/` were built from the issue snapshot of the companion project
[vllm-rag](https://github.com/VamsidharKolukuluri/vllm-rag) with `fixtrace tasks --issues <issues.jsonl>`.

## Layout

```
src/fixtrace/   repo.py (history index, search)   env.py (tools, leak guard)   agent.py (LangGraph loop)
                backends/claude.py   baselines.py   evals.py   site.py (results page)   live.py
                mcp_server.py (tools over MCP)   cli.py
data/tasks/     train and test reports with their true fix
data/runs/      one JSON trace per report per system
results/        summary-test.json, summary-train.json
docs/           protocol.md (written before the runs, with the correction note)
```

Apache-2.0. Issue text and commit metadata belong to their authors; see [NOTICE](NOTICE).
