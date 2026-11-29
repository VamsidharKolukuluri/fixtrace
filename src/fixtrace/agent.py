"""The agent loop as a LangGraph state graph.

    START -> model -> tools -> model -> ... -> END

`model` asks a backend for the next turn; `tools` runs the tool calls against the task's
environment. The loop ends when the agent calls `submit` or the turn budget runs out. The
backend is pluggable, so the same graph drives Claude and a local MLX model.
"""

from __future__ import annotations

import operator
import time
from dataclasses import asdict, dataclass, field
from typing import Annotated, Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from .env import SYSTEM_PROMPT, TOOLS, TaskEnv, task_prompt
from .repo import History
from .tasks import Task

MAX_TURNS = 12
NUDGE = "Use a tool, or call `submit` with your answer."
LAST_TURN = "This is your last turn. Call `submit` now with your best answer."


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Turn:
    text: str = ""
    calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    results: list[dict[str, str]] = field(default_factory=list)


class Backend(Protocol):
    name: str

    def start(self, system: str, tools: list[dict], prompt: str) -> None: ...
    def step(self, results: list[dict[str, str]], note: str | None) -> Turn: ...


class State(TypedDict):
    turns: Annotated[list[Turn], operator.add]
    pending: list[dict[str, str]]
    note: str | None
    answer: dict[str, Any] | None
    failed: str | None


def build_graph(backend: Backend, env: TaskEnv, max_turns: int = MAX_TURNS):
    def model(state: State) -> dict:
        turn = backend.step(state["pending"], state["note"])
        return {"turns": [turn], "failed": turn.error}

    def tools(state: State) -> dict:
        turn = state["turns"][-1]
        results = [{"id": c.id, "name": c.name, "content": env.call(c.name, c.args)} for c in turn.calls]
        turn.results = results
        n = len(state["turns"])
        note = None
        if not turn.calls:
            note = NUDGE
        if n == max_turns - 1 and env.answer is None:
            note = LAST_TURN
        return {"pending": results, "note": note, "answer": env.answer}

    def after_model(state: State) -> str:
        return END if state["failed"] else "tools"

    def after_tools(state: State) -> str:
        return END if state["answer"] is not None or len(state["turns"]) >= max_turns else "model"

    g = StateGraph(State)
    g.add_node("model", model)
    g.add_node("tools", tools)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", after_model, {"tools": "tools", END: END})
    g.add_conditional_edges("tools", after_tools, {"model": "model", END: END})
    return g.compile()


def run_task(backend: Backend, history: History, task: Task, max_turns: int = MAX_TURNS,
             max_result_chars: int | None = None, max_body_chars: int | None = None) -> dict[str, Any]:
    """Run one task and return a self-contained, replayable trace.

    The two size limits exist for small local models with short context windows; the
    defaults (None) give the full-size tool results and report body.
    """
    env = TaskEnv(history, task, max_result_chars) if max_result_chars else TaskEnv(history, task)
    backend.start(SYSTEM_PROMPT.format(max_turns=max_turns), TOOLS, task_prompt(task, max_body_chars))
    t0 = time.time()
    final = build_graph(backend, env, max_turns).invoke(
        {"turns": [], "pending": [], "note": None, "answer": None, "failed": None},
        {"recursion_limit": 4 * max_turns + 10},
    )
    turns: list[Turn] = final["turns"]
    return {
        "task_id": task.id,
        "backend": backend.name,
        "answer": final["answer"],
        "failed": final["failed"],
        "seconds": round(time.time() - t0, 2),
        "turns": [asdict(t) for t in turns],
    }
