"""
Loads .env from the repository root. This file is the one place to put keys.

A value in .env wins over an exported variable of the same name. Otherwise a key exported for another
project would be used, and billed, without a word. Blank lines in .env are ignored.
"""
import os
from pathlib import Path
from typing import Dict

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
_CREDENTIALS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK")
_from_file: set = set()


def load(path: Path = ENV_FILE) -> None:
    if os.getenv("ORCHESTRATOR_IGNORE_ENV_FILE"):  # the test suite must never see real keys
        return
    values: Dict[str, str] = {k: v.strip() for k, v in dotenv_values(path).items() if v and v.strip()}
    if any(name in values for name in _CREDENTIALS):
        # Never mix a key from .env with a token or secret that belongs to a different one.
        for name in _CREDENTIALS:
            os.environ.pop(name, None)
    os.environ.update(values)
    _from_file.update(values)


def source_of(name: str) -> str:
    return ".env" if name in _from_file else "an exported variable, not .env"
