"""
Operate the support agent's releases.

    python -m lifecycle review                     read recorded conversations and turn mistakes into tests
    python -m lifecycle cases                      list the regression tests and why each exists
    python -m lifecycle release --note "..."       snapshot the agent as it is now
    python -m lifecycle test <release>             run the regression tests on Bedrock (a few cents)
    python -m lifecycle promote <release>          make it live, if the gate allows
    python -m lifecycle rollback                   return to the previous live release
    python -m lifecycle status

release, test and promote use tau-bench's bank; see docs/TAU_BENCH.md for setup.
"""
import argparse
import json
import sys
import uuid

from lifecycle import cases, gate
from lifecycle.releases import Registry, ReleaseError, build, current


def _results(registry: Registry, release_id: str) -> list:
    path = registry.folder / f"{release_id}.results.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test(registry: Registry, release_id: str, attempts: int, max_usd: float) -> int:
    from agents.bedrock_llm import BedrockLLM
    from evals.tau_bench import bank_documents, bank_setup
    from runtime.context import Budget, RunContext, run_scope

    release = registry.load(release_id)
    tools, policy = bank_setup()
    agent = build(release, BedrockLLM(release.model_id), tools, policy, bank_documents())
    failed = 0
    with (registry.folder / f"{release_id}.results.jsonl").open("a", encoding="utf-8") as out:
        for case in cases.load():
            for _ in range(attempts):
                with run_scope(RunContext(f"case-{case.case_id}-{uuid.uuid4().hex[:6]}", Budget(max_usd=max_usd))) as run:
                    result = cases.run(case, agent)
                usd = sum(c.cost_usd or 0 for c in run.calls)
                out.write(json.dumps({"test": case.case_id, "passed": result["passed"], "usd": usd, "problems": result["problems"]}) + "\n")
                out.flush()
                failed += not result["passed"]
                print(f"{'pass' if result['passed'] else 'FAIL'}  {case.case_id}  ${usd:.3f}  {'; '.join(result['problems'])}")
    return int(failed > 0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="lifecycle", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folder", default="releases")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("cases")
    commands.add_parser("review").add_argument("--port", type=int, default=8765)
    commands.add_parser("status")
    commands.add_parser("rollback")
    commands.add_parser("release").add_argument("--note", required=True)
    run_tests = commands.add_parser("test")
    run_tests.add_argument("release")
    run_tests.add_argument("--attempts", type=int, default=gate.ATTEMPTS)
    run_tests.add_argument("--max-usd", type=float, default=0.15, help="limit per test")
    commands.add_parser("promote").add_argument("release")
    args = parser.parse_args(argv)
    registry = Registry(args.folder)

    try:
        if args.command == "cases":
            for case in cases.load():
                print(f"{case.case_id}\n    {case.why}\n    from {case.source}")
        elif args.command == "review":
            from lifecycle.review_server import server
            with server(args.port) as running:
                print(f"Open http://127.0.0.1:{args.port} (Ctrl+C to stop)")
                running.serve_forever()
        elif args.command == "status":
            print(f"live: {registry.live() or 'nothing yet'}\nhistory: {' -> '.join(registry.history()) or '-'}")
        elif args.command == "rollback":
            print(f"live: {registry.rollback()}")
        elif args.command == "release":
            from agents.bedrock_llm import MODEL_FAST
            from evals.tau_bench import bank_documents
            print(registry.save(current(MODEL_FAST, bank_documents()), args.note))
        elif args.command == "test":
            return test(registry, args.release, args.attempts, args.max_usd)
        elif args.command == "promote":
            live = registry.live()
            required = [case.case_id for case in cases.load()]
            # Nothing is live yet: there is nothing to compare with, so the tests alone decide.
            before = _results(registry, live) if live else []
            decision = gate.decide(before, _results(registry, args.release), must_pass=() if live else required)
            print(decision)
            if not decision.allowed:
                return 1
            registry.activate(args.release)
            print(f"live: {args.release}")
    except KeyboardInterrupt:
        return 0
    except (ReleaseError, FileNotFoundError) as problem:
        print(problem, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
