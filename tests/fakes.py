"""A scripted model. It recognises which agent is asking by the prompt, so tests read like a story."""
import json
import threading
import time

import agents.reviewer as reviewer
import agents.specialists as specialists
import agents.supervisor as supervisor
from runtime.context import LLMCall, current

HAIKU = "global.anthropic.claude-haiku-5-5"


def step(id, specialist="researcher", deps=(), description=None):
    return {"id": id, "description": description or f"Do {id}", "specialist": specialist, "dependencies": list(deps)}


def plan(*subtasks, confidence=0.9):
    return json.dumps({"reasoning": "test plan", "estimated_complexity": "low", "confidence": confidence,
                       "subtasks": list(subtasks)})


def verdict(kind="approved", score=9, feedback="ok"):
    return json.dumps({"verdict": kind, "score": score, "feedback": feedback})


class FakeLLM:
    """
    plans:   planner replies, in order; the last one repeats
    reviews: subtask id -> list of reviewer replies, in order; approved when absent or used up
    """

    def __init__(self, plans, reviews=None, delay=0.0):
        self.plans, self.reviews = list(plans), {k: list(v) for k, v in (reviews or {}).items()}
        self.delay, self.prompts, self._lock = delay, [], threading.Lock()

    def invoke(self, messages, system_prompt=None, max_tokens=2048):
        prompt = messages[0]["content"]
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            current().record(LLMCall(HAIKU, 100, 20, 1.0, cost_usd=0.00002))
            system = system_prompt or ""
            kind = ("plan" if "AI Supervisor" in system else "review" if "Quality Reviewer" in system
                    else "query" if "web search query" in prompt else "write" if "executive summary for" in prompt
                    else "work")
            self.prompts.append((kind, prompt))
            if kind == "plan":
                return self.plans.pop(0) if len(self.plans) > 1 else self.plans[0]
            if kind == "review":
                queue = self.reviews.get(prompt.split("[", 1)[1].split("]", 1)[0], [])
                return queue.pop(0) if queue else verdict()
            if kind == "query":
                return "fake query"
            return "FINAL REPORT" if kind == "write" else "research summary"

    def seen(self, kind):
        return [p for k, p in self.prompts if k == kind]


def install(monkeypatch, llm, tool=None):
    monkeypatch.setattr(supervisor, "llm", llm)
    monkeypatch.setattr(supervisor.semantic_memory, "recall_similar_memories", lambda *a, **k: [])
    monkeypatch.setattr(reviewer, "llm", llm)
    monkeypatch.setattr(specialists, "llm", llm)
    monkeypatch.setattr(specialists, "llm_sonnet", llm)
    monkeypatch.setattr(specialists.registry, "execute",
                        tool or (lambda *a, **k: {"output": "tool output", "duration": 0.0}))
    return llm
