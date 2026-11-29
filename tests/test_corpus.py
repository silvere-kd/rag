"""Finding and loading one corpus version, with no host and no model."""
import json

import pytest

from rag_portfolio.config import CONSTITUTION_DIR, DATA_DIR, FICTIONAL_DIR
from rag_portfolio.corpus import corpus_directories, load_corpus, vectors_for
from rag_portfolio.index import save_index


def manifest(tmp_path, corpus_id, version, kinds, name="corpus"):
    directory = tmp_path / name
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for index, kind in enumerate(kinds):
        filename = f"doc{index}.{'pdf' if kind == 'pdf' else 'md'}"
        (directory / filename).write_text("## Article premier\nCorps.\n")
        files.append({"filename": filename, "kind": kind, "text_id": "antf-reglement"})
    (directory / "manifest.json").write_text(json.dumps({
        "corpus_id": corpus_id, "version": version,
        "edition_label": f"{corpus_id} {version}", "files": files,
    }))
    return directory


def test_the_real_corpora_are_found_by_their_declared_identity():
    found = corpus_directories(DATA_DIR)

    assert found[("constitution", "edition-2015-01-01")] == CONSTITUTION_DIR
    assert found[("fictional", "v1")] == FICTIONAL_DIR / "v1"
    assert found[("fictional", "v2")] == FICTIONAL_DIR / "v2"


def test_two_directories_claiming_one_identity_are_refused(tmp_path):
    # Silently keeping the last one would send a question to the wrong version.
    manifest(tmp_path, "fictional", "v1", ["markdown"], name="a")
    manifest(tmp_path, "fictional", "v1", ["markdown"], name="b")

    with pytest.raises(ValueError, match="declared twice"):
        corpus_directories(tmp_path)


def test_a_markdown_corpus_loads_through_the_markdown_reader():
    sections = load_corpus(FICTIONAL_DIR / "v1")

    assert {s.text_id for s in sections} == {"antf-reglement", "antf-bareme"}
    assert all(s.source.version == "v1" for s in sections)


def test_the_two_versions_stay_separate():
    # The capability under test: nothing from v2 can appear in a v1 load.
    v1 = load_corpus(FICTIONAL_DIR / "v1")
    v2 = load_corpus(FICTIONAL_DIR / "v2")

    assert {s.source.version for s in v1} == {"v1"}
    assert {s.source.version for s in v2} == {"v2"}
    v1_article_2 = next(s for s in v1 if s.text_id == "antf-reglement" and s.number == "2")
    v2_article_2 = next(s for s in v2 if s.text_id == "antf-reglement" and s.number == "2")
    assert "trente jours" in v1_article_2.text
    assert "quarante-cinq" in v2_article_2.text


def test_an_unhandled_mix_of_kinds_is_refused(tmp_path):
    directory = manifest(tmp_path, "mixed", "v1", ["pdf", "markdown"])

    with pytest.raises(ValueError, match="no reader handles"):
        load_corpus(directory)


def test_a_saved_index_is_reused_without_embedding(tmp_path):
    sections = load_corpus(FICTIONAL_DIR / "v1")
    # Build the index by hand so the embedder is never needed.
    from rag_portfolio.ingest import embedding_text

    inputs = [embedding_text(s) for s in sections]
    vectors = [[float(i), 1.0] for i in range(len(inputs))]
    save_index(tmp_path / "vectors.json", inputs, vectors, "bge-m3:latest", "d" * 64)

    assert vectors_for(tmp_path, sections, digest="d" * 64,
                       model="bge-m3:latest") == vectors


def test_a_stale_index_is_reported_before_rebuilding(tmp_path, monkeypatch):
    sections = load_corpus(FICTIONAL_DIR / "v1")
    from rag_portfolio.ingest import embedding_text

    inputs = [embedding_text(s) for s in sections]
    save_index(tmp_path / "vectors.json", inputs, [[1.0]] * len(inputs),
               "bge-m3:latest", "old-digest")

    fresh = [[2.0, 3.0] for _ in inputs]
    monkeypatch.setattr("rag_portfolio.corpus.embed_passages",
                        lambda texts, model=None: {"vectors": fresh})
    said = []

    # A different digest makes the saved file stale. Rebuilding in silence
    # would hide a corpus or renderer change, so it has to say so first.
    result = vectors_for(tmp_path, sections, digest="new-digest",
                         model="bge-m3:latest", report=said.append)

    assert result == fresh
    assert "stale" in said[0]
    assert "wrote" in said[1]


def test_a_missing_index_is_built_without_a_complaint(tmp_path, monkeypatch):
    # Absent is ordinary on a first run, so nothing is reported as stale.
    sections = load_corpus(FICTIONAL_DIR / "v1")
    fresh = [[4.0, 5.0] for _ in sections]
    monkeypatch.setattr("rag_portfolio.corpus.embed_passages",
                        lambda texts, model=None: {"vectors": fresh})
    said = []

    assert vectors_for(tmp_path, sections, digest="d" * 64,
                       report=said.append) == fresh
    assert not any("stale" in line for line in said)
    assert (tmp_path / "vectors.json").exists()
