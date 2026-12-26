"""
Rebuild evals/corpora/python_reference from the running interpreter.

    python -m evals.build_python_corpus

The text is Python's own language reference, bundled with CPython as pydoc_data.topics. Topics that
mostly repeat a longer topic are left out. The committed copy came from CPython 3.13.18.
"""
import re
import sys
from pathlib import Path

FOLDER = Path(__file__).parent / "corpora" / "python_reference"


def main() -> None:
    from pydoc_data.topics import topics

    seen, kept = set(), []
    for name, text in sorted(topics.items(), key=lambda item: (-len(item[1]), item[0])):
        paragraphs = {" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if len(p) > 60}
        if paragraphs and len(paragraphs & seen) / len(paragraphs) >= 0.5:
            continue
        seen |= paragraphs
        kept.append(name)
        (FOLDER / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"{len(kept)} topics from CPython {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
