"""HTTP access to the pipeline, for the local demo page.

Every corpus version is prepared once, at startup, and reused across requests.
Measured on the CLI, ingest_pdf costs 361 ms and is 22% of a warm request for a
PDF that never changes, so doing it per request would make retrieval look slow
for reasons that have nothing to do with retrieval.

Preparation, query embedding and generation are all injected, so the tests
exercise every route without a corpus, a model or a host.
"""
import threading
from collections.abc import Callable
from functools import partial
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag_portfolio.answer import (
    AnswerError,
    GenerationFormatError,
    InvalidQuestionError,
    UngroundedCitationError,
    UnknownCitationError,
    answer_question,
    validate_question,
)
from rag_portfolio.config import DATA_DIR, EMBED_MODEL, ROOT, TOP_K
from rag_portfolio.corpus import corpus_directories, load_corpus, vectors_for
from rag_portfolio.embed import embed_passages, model_digest
from rag_portfolio.generate import (
    GenerationError,
    GenerationTransportError,
    ollama_generator,
)
from rag_portfolio.models import Section
from rag_portfolio.ollama import OllamaError
from rag_portfolio.retrieve import rank_sections


@dataclass(frozen=True)
class PreparedCorpus:
    """One corpus version, ready to answer from.

    sections and vectors are parallel: vectors[i] belongs to sections[i]. They
    stay together in one object so nothing can filter one and forget the other.

    frozen stops the fields being reassigned, not the lists being mutated.
    Treat both as read-only.
    """

    corpus_id: str
    version: str
    edition_label: str
    sections: list[Section]
    vectors: list[list[float]]

    @property
    def dimensions(self) -> int | None:
        return len(self.vectors[0]) if self.vectors else None


class AskRequest(BaseModel):
    """All three fields are required.

    version has no default on purpose. v1 and v2 of the fictional corpus answer
    the same question differently, so a guess would return a confident answer
    from a version nobody asked for.
    """

    corpus: str = Field(min_length=1)
    version: str = Field(min_length=1)
    question: str = Field(min_length=1)


def prepare_corpora(report: Callable[[str], None] | None = None) -> dict:
    """Load and embed every corpus version declared under data/.

    The embedding digest is fetched once here rather than per corpus: it names
    the model's weights, and three calls would ask the same question three
    times while leaving room for the answers to differ mid-startup.
    """
    digest = model_digest(EMBED_MODEL)
    prepared: dict[tuple[str, str], PreparedCorpus] = {}
    for (corpus_id, version), directory in sorted(corpus_directories(DATA_DIR).items()):
        sections = load_corpus(directory)
        if report:
            # Before vectors_for, not after. A cold start spends its whole wait
            # inside that call, so a message printed afterwards describes work
            # the reader already waited through in silence.
            report(f"{corpus_id} {version}: {len(sections)} passages")
        vectors = vectors_for(directory, sections, digest, model=EMBED_MODEL,
                              report=report)
        prepared[(corpus_id, version)] = PreparedCorpus(
            corpus_id=corpus_id,
            version=version,
            edition_label=sections[0].source.edition_label,
            sections=sections,
            vectors=vectors,
        )
    return prepared


def _embed_query(question: str) -> list[float]:
    return embed_passages([question], model=EMBED_MODEL)["vectors"][0]


def create_app(
    prepare: Callable[[], dict] = partial(prepare_corpora, report=print),
    embed_query: Callable[[str], list[float]] = _embed_query,
    generate: Callable[[list[dict[str, str]]], str] | None = None,
) -> FastAPI:
    """Build the app without loading anything.

    Preparation runs in the lifespan handler, not at import, so constructing
    the app is free and a test can supply its own preparer.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.corpora = prepare()
        # Built here rather than per request: constructing it is cheap, but one
        # object makes the configuration visible in one place.
        app.state.generate = generate or ollama_generator()
        yield
        app.state.corpora = {}

    app = FastAPI(title="rag-portfolio", lifespan=lifespan)

    # One generation at a time. Generation costs 1,227 ms on this host, so a
    # queue would hide the wait instead of reporting it. Rejecting is honest.
    slot = threading.Semaphore(1)

    @app.get("/", include_in_schema=False)
    def home() -> FileResponse:
        """The demo page. One file, no build step, no CDN."""
        return FileResponse(ROOT / "web" / "index.html")

    @app.get("/corpora")
    def corpora() -> dict:
        """What a caller may select, and how much text each choice holds."""
        return {
            "corpora": [
                {
                    "corpus_id": prepared.corpus_id,
                    "version": prepared.version,
                    "edition_label": prepared.edition_label,
                    "passages": len(prepared.sections),
                    "dimensions": prepared.dimensions,
                }
                for prepared in app.state.corpora.values()
            ]
        }

    @app.post("/ask")
    def ask(request: AskRequest) -> dict:
        # Before the slot and before the embedder. An embedder failure would
        # otherwise report a bad question as 503 provider_unavailable:
        # reproduced, both a blank question and a forged tag reached the
        # embedder and came back 503 instead of 422.
        try:
            question = validate_question(request.question)
        except InvalidQuestionError as exc:
            raise HTTPException(422, {"code": "invalid_question",
                                      "message": str(exc)})

        prepared = app.state.corpora.get((request.corpus, request.version))
        if prepared is None:
            raise HTTPException(
                404,
                {"code": "unknown_corpus",
                 "message": f"no corpus {request.corpus!r} version "
                            f"{request.version!r}",
                 "available": [[c, v] for c, v in sorted(app.state.corpora)]},
            )

        if not slot.acquire(blocking=False):
            raise HTTPException(
                503, {"code": "busy", "message": "a generation is already running"}
            )
        try:
            return _answer(prepared, question, app.state.generate, embed_query)
        finally:
            # In finally, so a failed request does not strand the slot.
            slot.release()

    return app


def _answer(prepared, question: str, generate, embed_query) -> dict:
    """Run the pipeline and turn each outcome into a response body."""
    try:
        query_vector = embed_query(question)
        hits = rank_sections(query_vector, prepared.sections, prepared.vectors, k=TOP_K)
        result = answer_question(question, hits, generate)
    except InvalidQuestionError as exc:
        # The visitor's question, not the corpus. A passage carrying a frame tag
        # raises plain ValueError and is not caught here.
        raise HTTPException(422, {"code": "invalid_question", "message": str(exc)})
    except GenerationTransportError as exc:
        # Before GenerationError: it is a subclass, so the order decides which
        # status a dead host gets.
        raise HTTPException(503, {"code": "provider_unavailable", "message": str(exc)})
    except (GenerationError, GenerationFormatError, UnknownCitationError) as exc:
        raise HTTPException(502, {"code": "unusable_model_output",
                                  "message": str(exc)})
    except UngroundedCitationError as exc:
        # Not an error: the system found an answer and would not vouch for the
        # quote. The answer is withheld, because a rejected quote says nothing
        # about whether the discarded answer was right.
        return {
            "status": "citation_rejected",
            "answer": None,
            "corpus": _corpus_block(prepared),
            "attempts": None,
            "citations": [],
            "failure": {
                "code": "ungrounded_citation",
                "source_id": exc.source_id,
                "excerpt": exc.excerpt,
                "passage": exc.passage,
            },
        }
    except OllamaError as exc:
        raise HTTPException(503, {"code": "provider_unavailable", "message": str(exc)})
    except AnswerError as exc:
        raise HTTPException(502, {"code": "unusable_model_output",
                                  "message": str(exc)})

    return {
        "status": result["status"],
        "answer": result["answer"],
        "corpus": _corpus_block(prepared),
        "attempts": result["attempts"],
        "retrieved": [
            {"rank": index, "score": round(float(score), 4),
             "text_id": section.text_id, "kind": section.kind,
             "number": section.number, "pages": section.page_numbers}
            for index, (section, score) in enumerate(result["retrieved"], start=1)
        ],
        "citations": [
            {"source_id": citation.source_id,
             "excerpt": citation.excerpt,
             "text_id": citation.section.text_id,
             "kind": citation.section.kind,
             "number": citation.section.number,
             "pages": citation.section.page_numbers,
             "filename": citation.section.source.filename,
             "edition_label": citation.section.source.edition_label,
             "version": citation.section.source.version,
             "passage": citation.section.text}
            for citation in result["citations"]
        ],
        "failure": None,
    }


def _corpus_block(prepared) -> dict:
    return {
        "corpus_id": prepared.corpus_id,
        "version": prepared.version,
        "edition_label": prepared.edition_label,
    }
