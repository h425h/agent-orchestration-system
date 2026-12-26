import json

import numpy as np
import pytest

from evals.retrieval import load_corpus, load_questions, plain
from evals.stats import auc, bootstrap_interval, mcnemar
from rag.chunking import Document, chunk_by_structure, chunk_fixed
from rag.index import Index
from rag.tokens import tokens

HANDBOOK = Document("handbook", "Staff handbook", """# Staff handbook

Welcome.

## Leave

### Annual leave

Staff accrue 20 days a year.

### Sick leave

A certificate is needed after two days.

```
# not a heading
```

## Policy CPS-230

Critical operations are listed in section 4.
""", {"workspace": "a", "status": "current"})


# ------------------------------------------------------------------ chunking
def test_sections_follow_markdown_headings_and_skip_code_fences():
    sections = {c.section for c in chunk_by_structure(HANDBOOK)}
    assert "Staff handbook > Leave > Annual leave" in sections
    assert not any("not a heading" in s for s in sections)


def test_underlined_headings_and_reference_entries():
    text = "Strings\n*******\n\nstr.zfill(width)\n\n   Pads with zeros.\n\nstr.upper()\n\n   Upper case.\n"
    found = {c.section: c.text.strip() for c in chunk_by_structure(Document("s", "s", text))}
    assert "Pads with zeros." in found["Strings > str.zfill(width)"]
    assert "Pads" not in found["Strings > str.upper()"]


@pytest.mark.parametrize("chunker", [chunk_by_structure, chunk_fixed])
def test_no_text_is_lost(chunker):
    for document in load_corpus():
        kept = plain(" ".join(c.index_text for c in chunker(document)))
        words = set(plain(document.text).split())
        missing = {w for w in words if w not in kept and not set(w) <= set("=*-~^\"+")}
        assert not missing, (document.doc_id, sorted(missing)[:5])


def test_chunks_respect_the_size_limit():
    sizes = [len(c.text) for d in load_corpus() for c in chunk_by_structure(d, size=800)]
    assert max(sizes) <= 850, "the limit counts paragraphs, not the blank lines between them"


def test_a_single_enormous_line_is_split():
    assert max(len(c.text) for c in chunk_by_structure(Document("d", "d", "x" * 5000))) <= 800


# ------------------------------------------------------------------ search
def test_identifiers_are_kept_whole_and_in_parts():
    found = tokens("co_flags in CPS-230 and HTTPServer")
    assert {"co_flags", "flag", "cps-230", "230", "httpserver", "server"} <= set(found)


def test_a_figure_is_one_token():
    assert tokens("pays $21,000 a month, or 1,234.50") == ["pay", "21000", "month", "1234.50"]
    notes = [Document(str(i), "note", f"The company pays ${i}1,000 a month for item {i}.") for i in range(1, 9)]
    assert Index.from_documents(notes).search("$21,000", k=1, mode="keyword")[0].chunk.doc_id == "2"


def test_exact_code_is_found():
    assert "CPS-230" in Index.from_documents([HANDBOOK]).search("CPS-230", k=1)[0].chunk.section


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
def test_filters_apply_before_ranking(mode):
    """Another workspace's text must never come back, even when it is the only match."""
    secret = Document("b", "Board pack", "The secret project is called Bluefin.", {"workspace": "b", "status": "current"})
    old = Document("old", "Old policy", "Staff accrue 15 days a year.", {"workspace": "a", "status": "superseded"})
    index = Index.from_documents([HANDBOOK, secret, old])
    hits = index.search("secret project Bluefin days a year", k=50, mode=mode,
                        where={"workspace": "a", "status": "current"})
    assert {h.chunk.doc_id for h in hits} <= {"handbook"}
    assert index.search("Bluefin", mode=mode, where={"workspace": "nobody"}) == []


def test_missing_metadata_does_not_match_a_filter():
    index = Index.from_documents([Document("x", "x", "Bluefin text")])
    assert index.search("Bluefin", where={"workspace": "a"}) == []


def test_identical_passages_are_stored_once_per_workspace():
    text = "The same boilerplate paragraph appears here."
    documents = [Document(str(i), "t", text, {"workspace": w}) for i, w in enumerate(["a", "a", "b"])]
    assert len(Index.from_documents(documents).chunks) == 2


def test_empty_index_and_blank_query():
    assert Index([]).search("anything") == []
    assert Index.from_documents([HANDBOOK]).search("   ") == []


def test_unknown_mode_is_an_error():
    with pytest.raises(ValueError, match="unknown search mode"):
        Index.from_documents([HANDBOOK]).search("leave", mode="magic")


def test_each_phrasing_brings_in_its_own_passages():
    noise = [Document(f"n{i}", f"n{i}", f"The program crashes when item {i} is missing.") for i in range(6)]
    wanted = Document("pdb", "pdb", "Enter post-mortem debugging of the given traceback.")
    index = Index.from_documents([*noise, wanted])
    question = "what do I do when the program crashes"
    assert "pdb" not in {h.chunk.doc_id for h in index.search(question, k=7, mode="keyword")}
    hits = index.search_many([question, "post-mortem debugging traceback"], k=7, mode="keyword")
    assert "pdb" in {h.chunk.doc_id for h in hits}


def test_an_exact_match_is_not_buried_by_the_vectors():
    """Regression: with rank fusion the only passage holding the figure came tenth."""
    from evals.dealroom import build

    room = build(1)
    task = room.tasks[1]
    hits = room.workspace().search([task.evidence[0]], k=3)
    assert "office-lease.md" in {h.chunk.doc_id for h in hits}


def test_save_and_load_give_the_same_results(tmp_path):
    index = Index.from_documents([HANDBOOK])
    index.save(tmp_path)
    again = Index.load(tmp_path)
    before, after = index.search("sick certificate"), again.search("sick certificate")
    assert [(h.chunk.chunk_id, h.score) for h in before] == [(h.chunk.chunk_id, h.score) for h in after]


def test_loading_with_a_different_embedder_is_refused(tmp_path):
    Index.from_documents([HANDBOOK]).save(tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    (tmp_path / "manifest.json").write_text(json.dumps({**manifest, "embedder": "another"}))
    with pytest.raises(ValueError, match="rebuild"):
        Index.load(tmp_path)


def test_titan_embeddings_are_metered():
    from io import BytesIO

    from rag.embeddings import BedrockEmbedder
    from runtime.context import RunContext, run_scope

    class Client:
        def invoke_model(self, modelId, body):
            assert json.loads(body)["dimensions"] == 512
            return {"body": BytesIO(json.dumps({"embedding": [3.0, 4.0], "inputTextTokenCount": 100}).encode())}

    with run_scope(RunContext("r")) as run:
        rows = BedrockEmbedder(client=Client()).embed(["hello"])
    assert np.allclose(rows, [[0.6, 0.8]])
    assert run.calls[0].cost_usd == pytest.approx(0.000002)


# ------------------------------------------------------------------ the eval itself
def test_every_question_has_findable_evidence():
    corpus = " ".join(plain(d.text) for d in load_corpus())
    questions = load_questions("dev") + load_questions("test")
    assert len({q["id"] for q in questions}) == len(questions) == 123
    for row in questions:
        assert row["evidence"] is None or plain(row["evidence"]) in corpus, row["id"]


def test_statistics():
    assert mcnemar([True, False, False], [True, True, True]) == {"gained": 2, "lost": 0, "p": 0.5}
    assert mcnemar([True], [True])["p"] == 1.0
    assert auc([1.0, 0.8], [0.1, 0.8]) == 0.875
    low, high = bootstrap_interval([0.0, 1.0] * 50)
    assert 0.38 < low < 0.5 < high < 0.62


def test_retrieval_does_not_regress():
    """A floor on the dev questions, a little below today's score."""
    questions = [q for q in load_questions("dev") if q["evidence"]]
    index = Index.from_documents(load_corpus())
    found = sum(any(plain(q["evidence"]) in plain(h.chunk.text) for h in index.search(q["question"], k=5))
                for q in questions)
    assert found >= 23
