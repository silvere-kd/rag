"""Loading one corpus version: its passages and its vectors.

Version isolation is a property of which directory you load, not of a filter
applied afterwards. The alternative, keeping every version's passages in one
list and filtering, means the parallel vector list has to be filtered by the
identical mask or every passage pairs with the wrong vector. rank_sections
would catch the count mismatch, but only by luck of the shapes differing.

One index per directory also means the fingerprint inside it covers exactly
that version's inputs, so IndexMismatchError means what it says.
"""
import json
from pathlib import Path

from rag_portfolio.config import EMBED_MODEL, INDEX_FILENAME
from rag_portfolio.embed import embed_passages
from rag_portfolio.index import IndexMismatchError, load_index, save_index
from rag_portfolio.ingest import (
    embedding_text,
    ingest_markdown_dir,
    ingest_pdf,
    load_entries,
)
from rag_portfolio.models import Section


def corpus_directories(data_dir: Path) -> dict[tuple[str, str], Path]:
    """Every corpus version on disk, keyed by the identity its manifest declares.

    The smoke cases name a corpus_id and a version; this is how those names
    find their files without a hardcoded table that can drift from the data.
    """
    found: dict[tuple[str, str], Path] = {}
    for manifest in sorted(data_dir.rglob("manifest.json")):
        data = json.loads(manifest.read_text(encoding="utf-8"))
        key = (data["corpus_id"], data["version"])
        if key in found:
            raise ValueError(
                f"{key} is declared twice: {found[key]} and {manifest.parent}"
            )
        found[key] = manifest.parent
    return found


def load_corpus(directory: Path) -> list[Section]:
    """Read a corpus directory, dispatching on the kinds its manifest declares."""
    kinds = {entry["kind"] for _, entry in load_entries(directory)}
    if kinds == {"pdf"}:
        return ingest_pdf(directory)
    if kinds == {"markdown"}:
        return ingest_markdown_dir(directory)
    raise ValueError(
        f"{directory} declares kinds {sorted(kinds)}; no reader handles that mix"
    )


def vectors_for(
    directory: Path,
    sections: list[Section],
    digest: str,
    model: str = EMBED_MODEL,
    report=None,
) -> list[list[float]]:
    """This version's vectors, from its own index file or freshly embedded.

    A missing index is ordinary on a first run. A stale one is news, so it is
    reported before the rebuild: rebuilding in silence would hide a corpus or
    renderer change.
    """
    inputs = [embedding_text(section) for section in sections]
    index_path = directory / INDEX_FILENAME
    try:
        return load_index(index_path, inputs, model, digest)
    except FileNotFoundError:
        pass
    except IndexMismatchError as exc:
        if report:
            report(f"index stale, rebuilding: {exc}")

    vectors = embed_passages(inputs, model=model)["vectors"]
    save_index(index_path, inputs, vectors, model, digest)
    if report:
        report(f"wrote {index_path.name} ({len(vectors)} vectors)")
    return vectors
