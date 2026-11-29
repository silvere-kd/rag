"""Ask one corpus version a question, end to end.

    uv run python scripts/search.py "Quelle est la langue de la République ?"
    uv run python scripts/search.py --corpus fictional --version v1 \\
        "Quel est le délai d'instruction ?"
    uv run python scripts/search.py --corpus fictional --version v2 \\
        "Quel est le délai d'instruction ?"

The last two ask the same question of two versions of the same document and get
thirty days and forty-five days, because the rule changed between them. The
model says it does not know the ANTF documents, so the answer has to come from
the version that was loaded.

Needs a running Ollama host with both models pulled. Each corpus version keeps
its own vector index, so only the question is embedded on a second run.
"""
import argparse
import sys
from pathlib import Path

from rag_portfolio.answer import AnswerError, answer_question
from rag_portfolio.config import DATA_DIR, EMBED_MODEL, TOP_K
from rag_portfolio.corpus import corpus_directories, load_corpus, vectors_for
from rag_portfolio.embed import embed_passages, model_digest
from rag_portfolio.generate import DEFAULT_MODEL, ollama_generator
from rag_portfolio.ollama import OllamaError
from rag_portfolio.retrieve import rank_sections

K = TOP_K
DEFAULT_QUESTION = "Quelle est la langue de la République ?"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line. argv is injected so the tests can supply one."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default="constitution",
                        help="corpus_id as its manifest declares it")
    parser.add_argument("--version",
                        help="required when the corpus has more than one version")
    parser.add_argument("question", nargs="*", help="the question, in French")
    return parser.parse_args(argv)


def question_from(args: argparse.Namespace) -> str:
    return " ".join(args.question).strip() or DEFAULT_QUESTION


def select_directory(
    available: dict[tuple[str, str], Path], corpus: str, version: str | None
) -> tuple[Path, str]:
    """The one directory this corpus and version name, or a ValueError saying why not.

    No "latest" fallback. v1 and v2 of the fictional corpus answer the same
    question differently, so guessing which one was meant would produce a
    confident answer from a version nobody asked for.
    """
    versions = sorted(v for (c, v) in available if c == corpus)
    if not versions:
        raise ValueError(
            f"no corpus named {corpus!r}; on disk: "
            f"{', '.join(sorted({c for c, _ in available}))}"
        )
    if version is None:
        if len(versions) > 1:
            raise ValueError(
                f"{corpus} has versions {', '.join(versions)}; "
                f"choose one with --version"
            )
        version = versions[0]
    elif version not in versions:
        raise ValueError(
            f"{corpus} has no version {version!r}; available: {', '.join(versions)}"
        )
    return available[(corpus, version)], version


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    question = question_from(args)

    # Resolved before anything touches Ollama: an argument mistake should not
    # cost an embedding run or a model load.
    try:
        directory, version = select_directory(
            corpus_directories(DATA_DIR), args.corpus, args.version
        )
    except ValueError as exc:
        raise SystemExit(str(exc))

    sections = load_corpus(directory)
    digest = model_digest(EMBED_MODEL)
    print(f"corpus: {args.corpus} {version} ({len(sections)} passages)")
    print(f"embedding: {EMBED_MODEL} ({digest[:12]})")
    print(f"generation: {DEFAULT_MODEL}")
    passage_vectors = vectors_for(
        directory, sections, digest, model=EMBED_MODEL,
        report=lambda line: print(f"index: {line}"),
    )

    query_vector = embed_passages([question], model=EMBED_MODEL)["vectors"][0]
    hits = rank_sections(query_vector, sections, passage_vectors, k=K)

    print(f"\nQuestion : {question}\n")
    print(f"Passages retrouvés (les {len(hits)} plus proches) :")
    for index, (section, score) in enumerate(hits, start=1):
        print(
            f"  [S{index}] {score:.3f}  {section.text_id}"
            f"  {section.kind} {section.number}  page(s) {section.page_numbers}"
        )

    try:
        result = answer_question(question, hits, ollama_generator())
    except (AnswerError, OllamaError) as exc:
        # Shown rather than swallowed: a fabricated citation or an unreachable
        # host must not be mistaken for the model declining to answer.
        print(f"\nÉCHEC {type(exc).__name__}: {exc}")
        raise SystemExit(1)

    print(f"\nStatut : {result['status']}  (tentatives : {result['attempts']})")
    print(f"\nRéponse : {result['answer']}")

    if not result["citations"]:
        print("\nAucune citation : rien n'est affirmé sur la base de ces passages.")
        return

    print("\nCitations vérifiées dans le texte source :")
    for citation in result["citations"]:
        section = citation.section
        print(
            f"  {citation.source_id}  {section.text_id},"
            f" {section.kind} {section.number}, page(s) {section.page_numbers}"
        )
        print(
            f"        {section.source.filename}"
            f"  —  édition {section.source.edition_label}"
            f"  —  version {section.source.version}"
        )
        print(f"        « {citation.excerpt} »")


if __name__ == "__main__":
    sys.exit(main())
