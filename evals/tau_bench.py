"""
Run a support agent on tau-bench's banking domain (sierra-research/tau2-bench, MIT).

A simulated customer talks to the agent, the agent uses the bank's tools, and tau-bench compares the
final database with the expected one. What the agent says does not count; what it did does.

    python -m evals.tau_bench --agent stock ours --tasks practice --trials 1

`practice` tasks may be studied to improve the agent. `unseen` tasks are only for the final comparison, and nobody
reads them before that. The split is in tau_split.json. With LLM_CACHE set, an interrupted run continues where it stopped.

`stock` is tau-bench's own agent with its own keyword search. Every model call, for the agent and for the
customer, goes through our Bedrock client, so the project's spending cap covers all of it.
tau-bench needs Python 3.12 or 3.13; see docs/TAU_BENCH.md for setup.
"""
import argparse
import hashlib
import json
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from agents.bedrock_llm import MODEL_FAST, BedrockLLM, project_ledger
from rag.chunking import Document
from runtime.context import Budget, BudgetExceeded, Paused, RunContext, role_scope, run_scope
from runtime.spend import LifetimeCapReached
from support.agent import Conversation, SupportAgent, greet, readable
from support.knowledge import Knowledge
from support.specialists import Comparer

DOMAIN = "banking_knowledge"
PROVIDER = "metered"
FAMILIES = ("business checking accounts", "business credit cards", "business savings accounts", "buy now pay later",
            "checking accounts", "credit cards", "savings accounts")
AGENTS = ("stock", "ours", "ours-no-comparer", "ours-no-guards")
MAX_USD = 3.00  # per conversation; running out counts as a failed task


# ---- tau-bench's model calls, sent through our client ----

def to_converse(messages: List[dict], tools: Optional[List[dict]]) -> tuple:
    """OpenAI-style messages and tools -> Bedrock Converse."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    turns: List[Dict[str, Any]] = []

    def add(role: str, blocks: List[dict]) -> None:
        if not turns and role == "assistant":
            turns.append({"role": "user", "content": [{"text": "(The conversation starts.)"}]})
        if turns and turns[-1]["role"] == role:
            turns[-1]["content"].extend(blocks)
        else:
            turns.append({"role": role, "content": blocks})

    for m in messages:
        if m["role"] == "tool":
            add("user", [{"toolResult": {"toolUseId": m["tool_call_id"], "content": [{"text": m.get("content") or "(empty)"}]}}])
        elif m["role"] in ("user", "assistant"):
            blocks: List[dict] = [{"text": m["content"]}] if (m.get("content") or "").strip() else []
            for call in m.get("tool_calls") or []:
                arguments = json.loads(call["function"]["arguments"] or "{}")
                blocks.append({"toolUse": {"toolUseId": call["id"], "name": call["function"]["name"], "input": arguments}})
            if blocks:
                add(m["role"], blocks)
    return system, turns, to_specs(tools)


def to_specs(tools: Optional[List[dict]]) -> List[dict]:
    return [{"toolSpec": {"name": t["function"]["name"], "description": t["function"].get("description") or t["function"]["name"],
                          "inputSchema": {"json": t["function"]["parameters"]}}} for t in tools or []]


def install_provider(model: BedrockLLM, customer: Optional[BedrockLLM] = None) -> None:
    """Teach litellm, which tau-bench uses, to reach Bedrock through our client."""
    import litellm
    reasoning: Dict[str, List[dict]] = {}

    class Metered(litellm.CustomLLM):
        def completion(self, *args, **kwargs):
            system, turns, specs = to_converse(kwargs["messages"], (kwargs.get("optional_params") or {}).get("tools"))
            role = kwargs["model"].split("/")[-1]
            for turn in turns if role == "agent" else []:
                if turn["role"] == "assistant":  # tau-bench drops the reasoning; Claude wants it back with its tool calls
                    turn["content"][:0] = next((reasoning[b["toolUse"]["toolUseId"]] for b in turn["content"]
                                                if "toolUse" in b and b["toolUse"]["toolUseId"] in reasoning), [])
            with role_scope(role):
                speaker = customer if customer and role == "customer" else model
                reply = speaker.converse(turns, system_prompt=system, tools=specs, max_tokens=2000, cache_prompt=True)
            if kept := [b for b in reply.message["content"] if "reasoningContent" in b]:
                reasoning.update({c["toolUseId"]: kept for c in reply.tool_calls})
            calls = [{"id": c["toolUseId"], "type": "function",
                      "function": {"name": c["name"], "arguments": json.dumps(c.get("input") or {})}} for c in reply.tool_calls]
            # An empty message is invalid in tau-bench and would end the run as a crash.
            message = {"role": "assistant", "content": reply.text or (None if calls else "..."), "tool_calls": calls or None}
            return litellm.ModelResponse(id=str(uuid.uuid4()), model=kwargs["model"], choices=[
                {"index": 0, "finish_reason": "tool_calls" if calls else "stop", "message": message}])

    litellm.custom_provider_map = [{"provider": PROVIDER, "custom_handler": Metered()}]
    litellm.suppress_debug_info = True


# ---- our agent, behind tau-bench's interface ----

def bank_documents() -> List[Document]:
    from tau2.domains.banking_knowledge.environment import get_knowledge_base
    documents = []
    for d in get_knowledge_base().get_all_documents():
        # "doc_credit_cards_gold_rewards_card_001" -> "credit cards gold rewards card"
        topic = re.sub(r"^doc_|_\d+$", "", d.id).replace("_", " ")
        names_a_tool = re.search(r"\b[a-z]+(?:_[a-z]+)+_\d{4}\b", d.content)
        documents.append(Document(d.id, d.title, d.content, {"topic": topic, "family": next((f for f in FAMILIES if topic.startswith(f)), ""), "kind": "procedure" if names_a_tool or "Internal" in d.title else "guide"}))
    return documents


_here = threading.local()  # the conversation each thread is running, for the record


def bank_setup() -> tuple:
    """The bank's tools and policy, without a conversation."""
    from tau2.domains.banking_knowledge.environment import get_environment
    bank = get_environment(retrieval_variant="bm25")
    return to_specs([t.openai_schema for t in bank.get_tools()]), bank.get_policy()


def register_agents(model: BedrockLLM, specialist: Optional[BedrockLLM] = None) -> None:
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall, ToolMessage
    from tau2.registry import registry

    knowledge = Knowledge(bank_documents())

    class Bridge(HalfDuplexAgent[Conversation]):
        def __init__(self, tools, domain_policy, comparer: bool, guards: bool):
            super().__init__(tools=tools, domain_policy=domain_policy)
            self._agent = SupportAgent(model, to_specs([t.openai_schema for t in tools]), domain_policy,
                                       knowledge, guards,
                                       comparer=Comparer(specialist or model, knowledge) if comparer else None)

        def get_init_state(self, message_history=None) -> Conversation:
            talk = Conversation()
            for message in message_history or []:
                greet(talk, message.content)
            _here.talk = talk
            return talk

        def generate_next_message(self, message, state):
            with role_scope("agent"):
                if isinstance(message, (ToolMessage, MultiToolMessage)):
                    results = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
                    turn = self._agent.receive(state, [(r.id, r.content or "", r.error) for r in results])
                else:
                    turn = self._agent.hear(state, message.content or "")
            calls = [ToolCall(id=c["toolUseId"], name=c["name"], arguments=c.get("input") or {}) for c in turn.calls]
            return AssistantMessage(role="assistant", content=turn.text or None, tool_calls=calls or None), state

    for name, comparer, guards in (("ours", True, True), ("ours-no-comparer", False, True), ("ours-no-guards", True, False)):
        def build(tools, domain_policy, comparer=comparer, guards=guards, **kwargs):
            return Bridge(tools, domain_policy, comparer, guards)
        registry._agent_factories.pop(name, None)  # registering twice is an error there; here the last model wins
        registry.register_agent_factory(build, name)


# ---- running and recording ----

def fingerprint(agent: str, model_id: str, customer_id: str = "", thinking: bool = False) -> str:
    """Changes whenever anything that shapes the agent's behaviour changes, so old results are not reused."""
    root = Path(__file__).resolve().parent.parent
    files = [] if agent == "stock" else [root / "support/agent.py", root / "support/guards.py", root / "support/knowledge.py", root / "support/specialists.py",
                                         root / "rag/index.py", root / "rag/chunking.py", root / "rag/tokens.py"]
    digest = hashlib.sha256(f"{agent}|{model_id}|{customer_id or model_id}{'|thinking' if thinking else ''}".encode())
    for path in files:
        digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def run_one(agent: str, task, trial: int, model: BedrockLLM, max_usd: float = MAX_USD, customer_id: str = "") -> Dict[str, Any]:
    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner import run_single_task

    _here.talk = None
    version = fingerprint(agent, model.model_id, customer_id, model.thinking)
    run = RunContext(f"tau-{agent}-{task.id}-{trial}-{uuid.uuid4().hex[:6]}", Budget(max_usd=max_usd, max_calls=400),
                     resume_key=f"{version}/{task.id}/{trial}")
    row: Dict[str, Any] = {"agent": agent, "task": task.id, "trial": trial, "model": model.model_id,
                           "customer": customer_id or model.model_id, "thinking": model.thinking, "version": version, "reward": 0.0}
    started = time.time()
    with run_scope(run):
        try:
            config = TextRunConfig(domain=DOMAIN, agent="llm_agent" if agent == "stock" else agent,
                                   llm_agent=f"{PROVIDER}/agent", llm_args_agent={"num_retries": 0},
                                   llm_user=f"{PROVIDER}/customer", llm_args_user={"num_retries": 0},
                                   retrieval_config="bm25")
            result = run_single_task(config, task, seed=trial)
            row["reward"] = result.reward_info.reward if result.reward_info else 0.0
            row["ended"] = result.termination_reason.value
            row["messages"] = [_plain(m) for m in result.messages]
            if row["ended"] in ("infrastructure_error", "unexpected_error"):
                row["not_scored"] = row["ended"]
        except Exception as exc:  # noqa: BLE001 - one broken conversation must not lose the others
            chain = _chain(exc)
            if any(isinstance(e, Paused) or "Paused" in f"{type(e).__name__} {e}" for e in chain):
                row["not_scored"] = "paused"
            elif any(isinstance(e, BudgetExceeded) or "BudgetExceeded" in str(e) for e in chain):
                row["ended"] = "conversation budget used up"
            else:
                capped = any(isinstance(e, LifetimeCapReached) or "project cap" in str(e) for e in chain)
                row["not_scored"] = "project spending cap reached" if capped else f"{type(exc).__name__}: {str(exc)[:300]}"
    talk = _here.talk
    if talk:
        row["searches"], row["blocked"], row["transcript"] = talk.searches, talk.case.blocked, readable(talk)
    row["usd"] = {role: round(sum((c.cost_usd or 0) + c.replayed_usd for c in run.calls if c.role == role), 5) for role in {c.role for c in run.calls}}
    row["calls"], row["seconds"] = len(run.calls), round(time.time() - started, 1)
    return row


def _plain(message) -> Dict[str, Any]:
    out: Dict[str, Any] = {"role": message.role, "text": getattr(message, "content", None)}
    if getattr(message, "tool_calls", None):
        out["calls"] = [{"name": c.name, "arguments": c.arguments} for c in message.tool_calls]
    if message.role == "tool":
        out["requestor"] = message.requestor
    return out


def _chain(exc: Optional[BaseException]) -> List[BaseException]:
    found: List[BaseException] = []
    while exc and exc not in found:
        found.append(exc)
        exc = exc.__cause__ or exc.__context__
    return found


def load_rows(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line] if path.exists() else []


def summary(rows: List[Dict[str, Any]]) -> str:
    """Per agent: tasks solved with a 95% interval, solved every time, cost, and cost per solved task."""
    from evals.stats import wilson
    scored = {(r["agent"], r["task"], r["trial"]) for r in rows if "not_scored" not in r}
    rows = [r for r in rows if "not_scored" not in r or (r["agent"], r["task"], r["trial"]) not in scored]
    lines = ["| Agent | Solved | 95% interval | Solved in every trial | Cost per conversation | Cost per solved task |",
             "|---|---|---|---|---|---|"]
    for agent in dict.fromkeys(r["agent"] for r in rows):
        mine = [r for r in rows if r["agent"] == agent and "not_scored" not in r]
        if not mine:
            continue
        solved = sum(r["reward"] >= 1 for r in mine)
        by_task: Dict[str, List[bool]] = {}
        for r in mine:
            by_task.setdefault(r["task"], []).append(r["reward"] >= 1)
        repeated = [v for v in by_task.values() if len(v) > 1]
        every = f"{sum(map(all, repeated))}/{len(repeated)}" if repeated else "one trial"
        # Not the simulated customer: that is a cost of testing, not of serving.
        spent = sum(usd for r in mine for role, usd in r["usd"].items() if role != "customer")
        low, high = wilson(solved, len(mine))
        per_solved = f"${spent / solved:.3f}" if solved else "none solved"
        lines.append(f"| {agent} | {solved}/{len(mine)} | {low:.0%} to {high:.0%} | {every} | ${spent / len(mine):.3f} | {per_solved} |")
    skipped = sum("not_scored" in r for r in rows)
    if skipped:
        lines.append(f"\n{skipped} conversations were not scored because of infrastructure errors.")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agent", nargs="+", choices=AGENTS, default=["ours"])
    parser.add_argument("--tasks", nargs="+", required=True, help="task numbers such as 001 036, or practice, or unseen")
    parser.add_argument("--model", default=MODEL_FAST, help="model for the agent")
    parser.add_argument("--customer-model", default="", help="model for the simulated customer; the agent's model if not given")
    parser.add_argument("--thinking", action="store_true", help="let the agent think before every reply (both agents). Our comparer always does")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--stop-after", type=float, default=float("inf"), help="pause after this many seconds")
    parser.add_argument("--out", default="tau_runs.jsonl", help="results file; finished conversations in it are not repeated")
    parser.add_argument("--report", action="store_true", help="only print the table for --out")
    args = parser.parse_args(argv)
    path = Path(args.out)
    if args.report:
        print(summary(load_rows(path)))
        return 0

    from loguru import logger
    logger.remove()
    from tau2.runner import get_tasks
    split = json.loads((Path(__file__).parent / "tau_split.json").read_text(encoding="utf-8"))
    numbers = [n for t in args.tasks for n in (split[t] if t in split else [t])]
    # A fixed random order: if the spending cap stops a run early, the finished part is still a fair sample.
    tasks = sorted(get_tasks(DOMAIN, task_ids=[f"task_{n}" for n in numbers]),
                   key=lambda task: hashlib.sha256(f"order-2028/{task.id}".encode()).hexdigest())
    deadline = time.time() + args.stop_after
    customer_id = args.customer_model or args.model
    model, customer = BedrockLLM(args.model, pause_at=deadline, thinking=args.thinking), BedrockLLM(customer_id, pause_at=deadline)
    install_provider(model, customer)
    register_agents(model, BedrockLLM(args.model, pause_at=deadline, thinking=True))

    done = {(r["agent"], r["task"], r["trial"], r["version"]) for r in load_rows(path) if "not_scored" not in r}
    wanted = [(agent, task, trial) for trial in range(args.trials) for task in tasks for agent in args.agent
              if (agent, task.id, trial, fingerprint(agent, model.model_id, customer_id, args.thinking)) not in done]
    print(f"{len(wanted)} conversations to run. Project spending so far: ${project_ledger().total():.3f}")
    lock = threading.Lock()

    def work(job) -> Optional[Dict[str, Any]]:
        if time.time() > deadline:
            return None
        row = run_one(*job, model, customer_id=customer_id)
        if row.get("not_scored") == "paused":
            return None
        with lock, path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{row['agent']:<18} {row['task']} trial {row['trial']}: reward {row['reward']:.0f}  "
              f"${sum(row['usd'].values()):.3f}  {row['seconds']:.0f}s  {row.get('not_scored') or row.get('ended')}", flush=True)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = [f.result() for f in as_completed([pool.submit(work, job) for job in wanted])]
    waiting = sum(r is None for r in rows)
    print(f"Project spending: ${project_ledger().total():.3f}" + (f". {waiting} left; run the same command again." if waiting else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
