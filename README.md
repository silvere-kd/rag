# rag-portfolio

## Purpose

Ask questions in French about a document set and get answers whose citations code
has checked against the source text. The model is told to abstain when the passages
do not support an answer.

Two corpora. The French Constitution as published on 1 January 2015: one PDF, 40
pages, four distinct texts, 159 passages. And a pair of short invented Markdown
documents kept in two versions, one rule apart, which is how the project shows that
an answer follows the version it was given.

Tested on those corpora: 159 Constitution passages and seven per ANTF version.
Behaviour on longer documents or larger collections has not been evaluated.

## How it works

```
document -> passages -> embed (title + body) -> rank by cosine -> prompt -> verify quotes
```

Each passage is embedded with its document title attached. Both corpora need that:
three of the Constitution's four texts open with an article 1, and so do both ANTF
documents, so a passage body alone cannot say which document it came from.

The model receives the passage without that title, labelled `S1`, `S2`, fenced inside
`<Passage>` elements, and answers in JSON constrained by a schema. Code then checks
that every cited label was supplied and every quoted excerpt appears in the passage it
was attributed to. A failed check raises; a refusal does not.

Needs [Ollama](https://ollama.com) with `bge-m3` and `ministral-3:14b` pulled.

```bash
uv run pytest                                  # the whole suite, no network needed
uv run python scripts/search.py "Quelle est la langue de la République ?"
```

Ask two versions of one document the same question:

```bash
uv run python scripts/search.py --corpus fictional --version v1 \
    "Quel est le délai d'instruction ?"       # trente jours

uv run python scripts/search.py --corpus fictional --version v2 \
    "Quel est le délai d'instruction ?"       # quarante-cinq jours
```

The model says it does not know these invented documents, so the answer comes from
the version that was loaded, and the citation names it. Omitting `--version` where a
corpus has several is an error, never a guess.

The same thing in a browser:

```bash
uv run uvicorn --app-dir src --factory rag_portfolio.api:create_app \
    --port 8000 --reload
```

Startup prepares every corpus version before accepting a request, and prints each
one as it goes. With no saved vector index at all, preparing 173 passages took 5.1
seconds on a host whose embedding model was already loaded. That measures a cold
vector cache, not a cold model or a cold page cache.

Measurements and findings live in the comments beside the code that produced them.

## Layout

| File | Job |
| --- | --- |
| `config.py` | models, k, paths, and the Ollama host |
| `corpus.py` | loads one corpus version and its vectors |
| `api.py` | the three HTTP routes and the startup state |
| `ingest.py` | PDF to passages; builds the embedding input |
| `measure.py` | token counts against an embedding model's budget |
| `embed.py` | Ollama `/api/embed`, truncation refused |
| `generate.py` | Ollama `/api/chat` with the schema applied |
| `index.py` | saves vectors with a fingerprint, refuses a stale file |
| `retrieve.py` | cosine ranking |
| `answer.py` | the JSON contract and the citation check |
| `evaluate.py` | scores a run and writes the baseline |
| `models.py` | `Source`, `Section`, `Citation` |

`scripts/` holds the entry points, `web/` the one-file demo page, and `data/`
each corpus with its manifest.
