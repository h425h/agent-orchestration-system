"""`python cli.py check`: is this machine ready for live runs? Costs far less than a cent."""
import os
import subprocess

from agents.bedrock_llm import DEFAULT_MODEL, MODEL_FAST, BedrockLLM, ModelUnavailable, project_ledger
from runtime.context import Budget, RunContext, run_scope
from runtime.settings import ENV_FILE, source_of


def credential_status() -> str:
    """Says which credential is set. Never returns any part of a value."""
    if os.getenv("AWS_BEARER_TOKEN_BEDROCK", "").strip():
        return f"Bedrock API key, from {source_of('AWS_BEARER_TOKEN_BEDROCK')}"
    key, secret = os.getenv("AWS_ACCESS_KEY_ID", "").strip(), os.getenv("AWS_SECRET_ACCESS_KEY", "").strip()
    if key and secret:
        if key.startswith("ASIA") and not os.getenv("AWS_SESSION_TOKEN"):
            return ""  # temporary keys are useless without their session token
        return f"access key pair, from {source_of('AWS_ACCESS_KEY_ID')}"
    return ""


def env_file_is_ignored() -> bool | None:
    """True or False inside a git checkout, None when the folder is not one (a zip download)."""
    try:
        done = subprocess.run(["git", "check-ignore", "-q", ".env"], capture_output=True, cwd=ENV_FILE.parent)
    except FileNotFoundError:
        return None
    return {0: True, 1: False}.get(done.returncode)


def run_check() -> int:
    ignored = env_file_is_ignored()
    print(f".env ignored by git:  {'not a git checkout' if ignored is None else 'yes' if ignored else 'NO - fix this'}")
    credential = credential_status()
    print(f"Credential:           {credential or 'missing - fill in .env (see .env.example)'}")
    print(f"Region and model:     {os.getenv('AWS_REGION', 'us-east-1')}, {MODEL_FAST}")
    ledger = project_ledger()
    print(f"Spent so far:         ${ledger.total():.5f} of the ${ledger.cap_usd:.2f} project cap")
    if ignored is False or not credential:
        return 1
    try:
        with run_scope(RunContext("check", Budget(max_usd=0.01, max_calls=1))) as run:
            BedrockLLM(MODEL_FAST).invoke([{"role": "user", "content": "Reply with the word ready."}], max_tokens=20)
    except ModelUnavailable as exc:
        print(f"Live call:            failed. {exc}")
        if "cannot use" in str(exc):
            print(f"Try:                  MODEL_FAST={DEFAULT_MODEL}")
        return 1
    call = run.calls[0]
    print(f"Live call:            ok in {call.latency_ms:.0f} ms, ${call.cost_usd:.6f}")
    return 0
