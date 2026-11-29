"""Reading the ANTF Markdown fixtures, and keeping the two versions apart.

These fixtures exist because gemma4:12b answers the Constitution closed book:
measured, 3 of 3 questions right with no passages supplied. So no Constitution
result can show that retrieval contributed. The ANTF corpus is invented, the
model says it does not know it, and v1/v2 differ in one word, which means a
wrong answer is available and guessing cannot get both right.
"""
import pytest

from rag_portfolio.config import FICTIONAL_DIR
from rag_portfolio.ingest import (
    DOCUMENT_TITLES,
    embedding_text,
    ingest_markdown,
    ingest_markdown_dir,
    load_entries,
)
from rag_portfolio.models import Source

FAKE = Source("fictional", "v1", "ANTF v1 (fictif)", "reglement-antf.md", "0" * 64)


def write(tmp_path, body, name="doc.md"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


def test_each_article_heading_opens_a_section(tmp_path):
    path = write(tmp_path, "# Titre du document\n\n## Article premier\n"
                           "Premier corps.\n\n## Article 2\nDeuxieme corps.\n")

    sections = ingest_markdown(path, FAKE, "antf-reglement")

    assert [s.number for s in sections] == ["1", "2"]
    assert [s.kind for s in sections] == ["article", "article"]


def test_premier_becomes_1_as_in_the_pdf_path(tmp_path):
    # The gold labels use digits, and normalize_article_id is shared with the
    # PDF reader so the two cannot drift.
    path = write(tmp_path, "## Article premier\nCorps.\n")

    assert ingest_markdown(path, FAKE, "antf-reglement")[0].number == "1"


def test_the_heading_stays_in_the_passage(tmp_path):
    # The PDF's passages carry their own marker ("ARTICLE  2."), so these do too,
    # which keeps citation excerpts and the display consistent across corpora.
    path = write(tmp_path, "## Article 2\nLe corps.\n")

    text = ingest_markdown(path, FAKE, "antf-reglement")[0].text

    assert text.startswith("## Article 2")
    assert "Le corps." in text


def test_the_h1_and_anything_before_the_first_article_are_skipped(tmp_path):
    path = write(tmp_path, "# Le titre\n\nUne introduction qui n'est pas un "
                           "article.\n\n## Article premier\nCorps.\n")

    sections = ingest_markdown(path, FAKE, "antf-reglement")

    assert len(sections) == 1
    assert "introduction" not in sections[0].text
    assert "Le titre" not in sections[0].text


def test_markdown_has_no_pages(tmp_path):
    path = write(tmp_path, "## Article premier\nCorps.\n")

    assert ingest_markdown(path, FAKE, "antf-reglement")[0].page_numbers == []


def test_the_source_and_text_id_are_carried(tmp_path):
    path = write(tmp_path, "## Article premier\nCorps.\n")

    section = ingest_markdown(path, FAKE, "antf-bareme")[0]

    assert section.text_id == "antf-bareme"
    assert section.source is FAKE
    assert section.source.version == "v1"


def test_a_file_with_no_articles_yields_nothing(tmp_path):
    path = write(tmp_path, "# Juste un titre\n\nDu texte libre.\n")

    assert ingest_markdown(path, FAKE, "antf-reglement") == []


def test_a_heading_with_no_body_still_becomes_a_section(tmp_path):
    # Better an empty passage than a silently dropped article.
    path = write(tmp_path, "## Article premier\n## Article 2\nCorps.\n")

    sections = ingest_markdown(path, FAKE, "antf-reglement")

    assert [s.number for s in sections] == ["1", "2"]
    assert sections[0].text == "## Article premier"


# --- the real fixtures -------------------------------------------------------


def test_the_v1_reglement_reads_as_four_articles():
    sections = ingest_markdown(
        FICTIONAL_DIR / "v1" / "reglement-antf.md", FAKE, "antf-reglement"
    )

    assert [s.number for s in sections] == ["1", "2", "3", "4"]
    assert "trente jours" in sections[1].text


@pytest.mark.parametrize(
    "version, deadline, silence",
    [("v1", "trente jours", "rejet"), ("v2", "quarante-cinq", "acceptation")],
)
def test_the_two_versions_say_different_things(version, deadline, silence):
    # The whole point of the fixture pair: one word apart, so a correct answer
    # has to come from the version that was supplied.
    sections = ingest_markdown_dir(FICTIONAL_DIR / version)
    reglement = {s.number: s for s in sections if s.text_id == "antf-reglement"}

    assert deadline in reglement["2"].text
    assert silence in reglement["3"].text


def test_a_version_directory_yields_both_documents():
    sections = ingest_markdown_dir(FICTIONAL_DIR / "v1")

    assert {s.text_id for s in sections} == {"antf-reglement", "antf-bareme"}
    assert {s.source.version for s in sections} == {"v1"}
    assert {s.source.edition_label for s in sections} == {"ANTF v1 (fictif)"}
    # Both files have an Article premier and an Article 2. Four passages, two
    # numbers, two documents, which is the case embedding_text exists for.
    assert sum(1 for s in sections if s.number == "1") == 2


def test_each_file_gets_its_own_checksum():
    entries = load_entries(FICTIONAL_DIR / "v1")
    digests = {source.sha256 for source, _ in entries}

    assert len(entries) == 2
    assert len(digests) == 2
    assert all(len(d) == 64 for d in digests)


def test_the_antf_texts_have_declared_titles():
    # embedding_text raises without one, so retrieval over these files would
    # fail at the first passage.
    for text_id in ("antf-reglement", "antf-bareme"):
        assert text_id in DOCUMENT_TITLES

    section = ingest_markdown_dir(FICTIONAL_DIR / "v1")[0]
    assert embedding_text(section).startswith(DOCUMENT_TITLES[section.text_id])
