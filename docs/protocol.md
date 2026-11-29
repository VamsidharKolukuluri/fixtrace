# Evaluation protocol (written before any agent run on the test split)

**Task.** Given the title and body of a real vLLM bug report (no comments), name the merged
pull request that fixed it. Ground truth is the pull request GitHub recorded as closing the issue.

**Splits.** Reports filed 2026-08-01 to 2026-09-30 are `train` (prompt development and, later,
distillation data). Reports filed from 2026-10-01 to the snapshot (2026-11-10) are `test`.
`test` is a seeded random sample of 120 from a pool of 167. The system prompt and tools were
developed on three train reports only and are frozen before the first test run.

**Primary metric.** Accuracy: the submitted pull request is exactly the fixing one. No partial
credit. A missing or null answer counts as wrong.

**Systems compared on the same 120 test reports.**
1. `bm25`: top-1 keyword match of the report against commit subjects and changed paths.
2. `rerank20`: one model call choosing among the BM25 top 20 (no tools).
3. `agent`: the LangGraph tool loop, at most 12 turns.

**Decision rules.**
- The agent "earns its loop" only if agent minus rerank20 accuracy has a paired-bootstrap 95% CI
  that excludes 0. Otherwise the report says the single call is enough.
- rerank20 cannot exceed BM25 recall@20 (0.908 on test); the agent can, because it can search again.
- Costs (USD per report, turns, seconds) are reported next to accuracy for every system.

**Known limits, stated up front.**
- The model may have seen some of these reports or fixes during training. Test reports are from
  October and November 2026 to limit this, but it is not ruled out.
- Every task has a fix, so abstaining is never right here. A set of reports with no fix is future work.
- Pull request titles are written by people who read the report, so keyword overlap is high. That
  is why BM25 alone is a strong baseline and is reported.

## Correction on 2026-11-29, before any result was reported

The first task build took the report text from the vllm-rag corpus field `body`. That field has
a footer appended by the corpus builder: "Resolution: Fixed by #N: <PR title>". The agent's own
submit reason ("the report's resolution section also names this PR") exposed it. Every run made
on that build was deleted (120 test and 139 train agent runs and 73 rerank calls, $10.92 of API
spend). Tasks are now built from the report as its author wrote it (`metadata.question`), 34
reports that name their own fix are dropped, and a test covers both. The protocol above is
otherwise unchanged. BM25 top-1 on the leaked build was 0.55; on the clean build it is 0.458.
