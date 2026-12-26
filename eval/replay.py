# eval/replay.py
"""Step through a run's checkpoints, change something, and run a separate branch from there."""
import copy
from typing import Any, Dict, List, Optional

from agents.graph import create_agent_graph
from agents.resumption import pending_ticket_ids
from memory.checkpointer import get_sqlite_checkpointer
from runtime.context import Budget, RunContext, run_scope

# To start a branch where step N was about to run X, its state is written as if X's predecessor had
# just finished.
PREDECESSOR = {
    "supervisor": "__start__", "plan_gate": "supervisor", "dispatch": "collect", "worker": "dispatch",
    "collect": "worker", "review_gate": "collect", "finish": "dispatch",
}


class ReplayDebugger:
    def __init__(self, db_path: str = "orchestrator_state.db"):
        self.app = create_agent_graph(checkpointer=get_sqlite_checkpointer(db_path))

    def get_execution_history(self, thread_id: str) -> List[Dict[str, Any]]:
        """Checkpoints of a run, oldest first."""
        states = [s for s in self.app.get_state_history({"configurable": {"thread_id": thread_id}}) if s.values]
        return [
            {"step_index": index, "checkpoint_id": s.config["configurable"]["checkpoint_id"], "next_node": s.next,
             "values": copy.deepcopy(s.values), "created_at": s.created_at}
            for index, s in enumerate(reversed(states))
        ]

    def replay_and_branch(self, base_thread_id: str, fork_step_index: int, mutated_state_updates: Dict[str, Any],
                          new_thread_id: str, max_usd: float = 0.10) -> Dict[str, Any]:
        """Run a new thread from an old step, with changes, to its end or its next human decision."""
        history = self.get_execution_history(base_thread_id)
        if not 0 <= fork_step_index < len(history):
            raise IndexError(f"Fork step index {fork_step_index} out of range for thread {base_thread_id}")
        step = history[fork_step_index]
        if not step["next_node"]:
            raise ValueError("That is the last step of the run, so there is nothing to replay from it.")

        config = {"configurable": {"thread_id": new_thread_id}}
        if self.app.get_state(config).values:
            raise ValueError(f"Thread {new_thread_id} already exists.")
        context = RunContext(new_thread_id, Budget(max_usd=max_usd))
        with run_scope(context):
            self.app.update_state(config, {**step["values"], **mutated_state_updates},
                                  as_node=PREDECESSOR[step["next_node"][0]])
            for _ in self.app.stream(None, config=config):
                pass
        return {
            "branch_thread_id": new_thread_id, "forked_from_step": fork_step_index,
            "mutations_applied": mutated_state_updates, "final_state": dict(self.app.get_state(config).values),
            "tickets": pending_ticket_ids(self.app, config), "model_calls": len(context.calls),
        }


_debugger: Optional[ReplayDebugger] = None


def get_replay_debugger() -> ReplayDebugger:
    global _debugger
    _debugger = _debugger or ReplayDebugger()
    return _debugger
