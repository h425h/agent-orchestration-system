# agents/supervisor.py
import json

from agents.bedrock_llm import llm
from agents.state import AgentState, ExecutionPlan, simplify, solo_plan
from memory.semantic_store import semantic_memory

SUPERVISOR_SYSTEM_PROMPT = """You are an expert AI Supervisor and Project Manager in an autonomous multi-agent system.
Your job is to decompose complex user tasks into a structured, dependency-aware execution plan.

You assign subtasks to these specialists:
1. 'researcher': Information retrieval, web search, factual lookup.
2. 'coder': Code generation, sandboxed execution, simulation, data transformation.
3. 'writer': Synthesis, formatting, deliverable collation, executive summaries.
4. 'analyst': Answers questions from the user's own documents, with checked citations. Available ONLY when the task says a document folder is attached. It searches and calculates by itself, so give it a question, not steps.

You must respond ONLY with a raw JSON object conforming to the following structure:
{
  "reasoning": "Explanation of approach and how retrieved memories informed this plan",
  "estimated_complexity": "low|medium|high",
  "confidence": 0.85,
  "subtasks": [
    {
      "id": "task_1",
      "description": "Actionable instructions for specialist",
      "specialist": "researcher|coder|writer|analyst",
      "dependencies": []
    }
  ]
}

Rules:
- "confidence" is your honest probability (0.0-1.0) that following this plan fully accomplishes the task. Use a value below 0.7 when the task is ambiguous, underspecified, or needs information you do not have.
- Every dependency must reference the id of another subtask in this plan. No cycles, no self-references.
- Subtasks without a dependency between them run at the same time. Only add a dependency when a subtask needs the other's output.
- Use as few subtasks as the task needs. One is fine. Never more than 12.
- Express dependencies cleanly (e.g. task_2 depends on ['task_1'] if it needs task_1's output).
- Writer specialist tasks that synthesize deliverables should depend on preceding research/coding tasks.
- If relevant past memories are provided, incorporate proven approaches, avoid known pitfalls, and respect stated constraints.
Do NOT include markdown fences (```json) or conversational commentary. Return pure JSON only.
"""


def clean_json_response(raw_text: str) -> str:
    """Defensively removes markdown fences from model responses."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


MAX_PLAN_ATTEMPTS = 3


class PlanningError(RuntimeError):
    """Raised when the supervisor cannot produce a valid plan within MAX_PLAN_ATTEMPTS."""


def extract_json_object(raw_text: str) -> str:
    """Strips fences and any prose around the outermost JSON object."""
    cleaned = clean_json_response(raw_text)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end < start:
        return cleaned
    return cleaned[start:end + 1]


def parse_plan(raw_text: str) -> ExecutionPlan:
    """Parses and validates a supervisor response. Raises ValueError on any problem."""
    parsed = json.loads(extract_json_object(raw_text))
    if not isinstance(parsed, dict):
        raise ValueError("Plan must be a JSON object.")
    # Without this check a missing field silently falls back to the model default,
    # which would make the low-confidence escalation unreachable.
    if "confidence" not in parsed:
        raise ValueError("Missing required field 'confidence' (a number between 0.0 and 1.0).")
    return ExecutionPlan(**parsed)


def supervisor_planner(state: AgentState) -> dict:
    """
    Supervisor LangGraph node: recall similar past runs, then write a validated plan. When a person
    rejected the last plan, the new one must address what they said.
    """
    user_task = state["task"]
    if state.get("mode") == "solo":
        return {"plan": solo_plan(user_task).model_dump(), "plan_feedback": None}

    # #1. Retrieve relevant memories from ChromaDB
    recalled_memories = semantic_memory.recall_similar_memories(user_task, limit=2)

    memory_context_str = "No relevant past experiences found."
    if recalled_memories:
        formatted = []
        for idx, mem in enumerate(recalled_memories, 1):
            formatted.append(
                f"[Past Experience #{idx} (similarity {mem['similarity']})]:\n{mem['content']}"
            )
        memory_context_str = "\n\n".join(formatted)

    # #2. Construct prompt injecting past experiences into planning
    # The planner is told that documents exist, never what they say. It runs before anything untrusted
    # is read, so text inside a document cannot change the plan.
    documents = ("\nA document folder is attached. Use 'analyst' for anything the documents may answer: one "
                 "subtask for each question that can be answered on its own, then a 'writer' if they must be combined."
                 if state.get("workspace") else "\nNo document folder is attached. Do not use 'analyst'.")
    prompt = f"""USER TASK TO PLAN:
{user_task}
{documents}

RELEVANT PAST MEMORIES & RETRIEVED KNOWLEDGE:
{memory_context_str}

Decompose this task into an optimal execution plan, leveraging insights from past memories where applicable."""
    if state.get("plan_feedback"):
        prompt += (f"\n\nA person rejected this plan:\n{json.dumps(state.get('plan'))}\n"
                   f"Their feedback, which the new plan must address: {state['plan_feedback']}")

    plan = None
    last_error = None
    for _attempt in range(MAX_PLAN_ATTEMPTS):
        attempt_prompt = prompt
        if last_error:
            attempt_prompt += (
                f"\n\nYour previous response was rejected: {last_error}\n"
                "Return a corrected plan as valid JSON only."
            )
        response_text = llm.invoke(
            [{"role": "user", "content": attempt_prompt}],
            system_prompt=SUPERVISOR_SYSTEM_PROMPT,
            max_tokens=1500,
        )
        try:
            plan = parse_plan(response_text)
            if not state.get("workspace") and any(t.specialist == "analyst" for t in plan.subtasks):
                raise ValueError("'analyst' needs a document folder, and none is attached")
            break
        except (ValueError, TypeError) as exc:
            plan = None
            last_error = str(exc)[:500]

    if plan is None:
        raise PlanningError(
            f"Supervisor failed to produce a valid plan after {MAX_PLAN_ATTEMPTS} attempts: {last_error}"
        )

    if state.get("mode", "auto") == "auto":
        plan = simplify(plan, user_task)
    return {"plan": plan.model_dump(), "plan_feedback": None}
