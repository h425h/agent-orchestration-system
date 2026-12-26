"""Fail if a tracked file looks like it holds a credential. Prints the place, never the value."""
import re
import subprocess
import sys

PATTERNS = {
    "AWS access key id": re.compile(rb"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "AWS secret": re.compile(rb"(?i)aws_secret_access_key\s*[=:]\s*[\"']?[A-Za-z0-9/+]{40}\b"),
    "Bedrock API key": re.compile(rb"\b(?:ABSK|bedrock-api-key-)[A-Za-z0-9+/=]{20,}"),
    "Anthropic key": re.compile(rb"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "GitHub token": re.compile(rb"\b(?:ghp|gho|ghs|github_pat)_[A-Za-z0-9_]{20,}"),
    "private key": re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}


def scan(name: str, data: bytes) -> list[str]:
    found = []
    for label, pattern in PATTERNS.items():
        for match in pattern.finditer(data):
            line = data[: match.start()].count(b"\n") + 1
            found.append(f"{name}:{line}: looks like a {label}")
    return found


def main() -> int:
    files = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True).stdout.split(b"\0")
    problems = []
    for raw in filter(None, files):
        name = raw.decode()
        if name == ".env" or (name.endswith(".env") and name != ".env.example"):
            problems.append(f"{name}: environment files must not be committed")
        try:
            with open(name, "rb") as handle:
                problems += scan(name, handle.read())
        except (FileNotFoundError, IsADirectoryError):
            continue
    print("\n".join(problems) or "no credentials found in tracked files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
