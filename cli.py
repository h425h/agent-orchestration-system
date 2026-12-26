# cli.py
import argparse
import subprocess
import sys
import textwrap

from agents.approval_queue import ReviewDecision, approval_queue
from eval.replay import ReplayDebugger
from main import continue_run, resume_run, run_orchestration_pipeline
from rag.workspace import open_workspace
from runtime.doctor import run_check

DB = "orchestrator_state.db"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Multi-agent orchestration on LangGraph and Amazon Bedrock")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("check", help="Test credentials, Region and spending cap with one tiny call")

    run = commands.add_parser("run", help="Run a task")
    run.add_argument("task")
    run.add_argument("--docs", metavar="FOLDER", help="Answer from the documents in this folder, with citations")
    run.add_argument("--mode", choices=["auto", "team", "solo"], default="auto",
                     help="auto uses one agent unless the work splits into parallel parts")
    run.add_argument("--thread-id")
    run.add_argument("--approve-plan", action="store_true", help="Pause for your approval before any work starts")

    find = commands.add_parser("search", help="Search a folder of documents. Free: no model is called")
    find.add_argument("folder")
    find.add_argument("query")
    find.add_argument("-k", type=int, default=5)

    carry_on = commands.add_parser("continue", help="Carry on after a budget stop, an outage or a crash")
    carry_on.add_argument("thread_id")

    commands.add_parser("tickets", help="List decisions that are waiting for a person")

    decide = commands.add_parser("decide", help="Answer a ticket and carry the run on")
    decide.add_argument("ticket_id")
    decide.add_argument("decision", choices=[d.value for d in ReviewDecision])
    decide.add_argument("--feedback", help="Why you rejected it. With feedback the agent tries again; without, it stops")
    decide.add_argument("--output", help="Your own text, for 'modified' or 'taken_over'")

    for command in (run, carry_on, decide):
        command.add_argument("--max-usd", type=float, default=0.10, help="Hard spending limit (default 0.10)")

    history = commands.add_parser("history", help="Show the checkpoints of a run")
    history.add_argument("thread_id")
    history.add_argument("--db", default=DB)

    commands.add_parser("ui", help="Open the review and trace dashboard")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    result = None
    if args.command == "check":
        return run_check()
    if args.command == "run":
        result = run_orchestration_pipeline(args.task, thread_id=args.thread_id, max_usd=args.max_usd,
                                            require_human_approval=args.approve_plan, workspace=args.docs,
                                            mode=args.mode)
    elif args.command == "search":
        for number, hit in enumerate(open_workspace(args.folder).search([args.query], k=args.k), 1):
            print(f"{number}. {hit.chunk.header}  ({hit.chunk.doc_id})\n{textwrap.indent(hit.chunk.text.strip(), '   ')}\n")
    elif args.command == "continue":
        result = continue_run(args.thread_id, max_usd=args.max_usd)
    elif args.command == "decide":
        try:
            result = resume_run(args.ticket_id, ReviewDecision(args.decision), feedback=args.feedback,
                                modified_output=args.output, max_usd=args.max_usd)
        except (KeyError, ValueError) as exc:
            print(exc.args[0], file=sys.stderr)
            return 1
    elif args.command == "tickets":
        for ticket in approval_queue.get_pending_tickets():
            print(f"{ticket.ticket_id}  {ticket.level.value:15} run {ticket.thread_id}\n    {ticket.description}")
    elif args.command == "history":
        steps = ReplayDebugger(db_path=args.db).get_execution_history(args.thread_id)
        print(f"{len(steps)} checkpoints for {args.thread_id} in {args.db}")
        for s in steps:
            print(f"  {s['step_index']:3}  next: {', '.join(s['next_node']) or 'end'}  ({s['checkpoint_id']})")
    elif args.command == "ui":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/app.py"])
    if result:
        if result["final_state"].get("final_output"):
            print(f"\n{result['final_state']['final_output']}")
        return 0 if result["status"] in ("completed", "waiting_for_human") else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
