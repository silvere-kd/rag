"""Corpus and version selection, offline: no host, no model, no embedding."""
import importlib.util
from pathlib import Path

import pytest

from rag_portfolio.config import CONSTITUTION_DIR, FICTIONAL_DIR

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "search.py"
spec = importlib.util.spec_from_file_location("search", SCRIPT)
search = importlib.util.module_from_spec(spec)
spec.loader.exec_module(search)

AVAILABLE = {
    ("constitution", "edition-2015-01-01"): CONSTITUTION_DIR,
    ("fictional", "v1"): FICTIONAL_DIR / "v1",
    ("fictional", "v2"): FICTIONAL_DIR / "v2",
}


def test_the_question_words_are_joined():
    args = search.parse_args(["Quel", "est", "le", "délai", "?"])

    assert args.question == ["Quel", "est", "le", "délai", "?"]
    assert search.question_from(args) == "Quel est le délai ?"


def test_no_question_falls_back_to_the_default():
    assert search.question_from(search.parse_args([])) == search.DEFAULT_QUESTION


def test_the_constitution_is_the_default_corpus():
    args = search.parse_args(["Une question ?"])

    assert args.corpus == "constitution"
    assert args.version is None


def test_a_single_version_needs_no_flag():
    # The Constitution has one edition, so omitting --version is unambiguous.
    directory, version = search.select_directory(AVAILABLE, "constitution", None)

    assert directory == CONSTITUTION_DIR
    assert version == "edition-2015-01-01"


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_an_explicit_version_selects_that_directory(version):
    directory, chosen = search.select_directory(AVAILABLE, "fictional", version)

    assert directory == FICTIONAL_DIR / version
    assert chosen == version


def test_several_versions_without_a_flag_is_refused():
    # Picking the "latest" would answer from a version nobody asked for, and
    # v1 and v2 of this corpus give different answers to the same question.
    with pytest.raises(ValueError) as caught:
        search.select_directory(AVAILABLE, "fictional", None)

    message = str(caught.value)
    assert "v1" in message and "v2" in message
    assert "--version" in message


def test_an_unknown_version_names_the_real_ones():
    with pytest.raises(ValueError, match="v1, v2"):
        search.select_directory(AVAILABLE, "fictional", "v9")


def test_an_unknown_corpus_names_the_real_ones():
    with pytest.raises(ValueError) as caught:
        search.select_directory(AVAILABLE, "code-civil", None)

    assert "constitution" in str(caught.value)
    assert "fictional" in str(caught.value)


def test_selection_happens_before_any_provider_call(monkeypatch):
    # An argument mistake must not cost an embedding run or a model load.
    def explode(*args, **kwargs):
        raise AssertionError("reached the provider")

    monkeypatch.setattr(search, "model_digest", explode)
    monkeypatch.setattr(search, "embed_passages", explode)

    with pytest.raises(SystemExit) as caught:
        search.main(["--corpus", "fictional", "Une question ?"])

    assert "v1" in str(caught.value)
