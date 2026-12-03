# Impostos Brasil

Pesquisa legislativa da **Reforma Tributária** brasileira (IBS, CBS e Imposto Seletivo), com respostas fundamentadas na [EC 132/2023](https://www.planalto.gov.br/ccivil_03/constituicao/emendas/emc/emc132.htm) e na [LC 214/2025](https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm).

> **Aviso:** ferramenta informativa de pesquisa legislativa, **não substitui orientação jurídica ou contábil**.

MIT license. Corpus oficial da Presidência da República (Planalto). Sem segredos no código: tudo via `.env`.

---

## Overview (English)

Open-source RAG web app for Brazil’s consumption tax reform. It chunks legislation **by legal provision** (Livro, Título, Capítulo, Seção, Artigo, Parágrafo, Inciso, Alínea), retrieves with hybrid **PostgreSQL FTS (Portuguese)** + **pgvector** (Reciprocal Rank Fusion), and answers in pt-BR with **mandatory citations**. If the question is out of scope or confidence is low, it refuses.

Stack: Python 3.12, FastAPI, SQLAlchemy 2 / psycopg3, Jinja2 + HTMX (no React, no Node build). LLM and embeddings talk to any **OpenAI-compatible** endpoint (Kimi / Moonshot, OpenAI, OpenRouter, Ollama), plus a deterministic `fake` provider for offline dev/CI. Chat-only APIs work with `EMBEDDING_PROVIDER=none` (FTS-only fallback).

---

## Visão geral

Aplicação web de pesquisa legislativa (RAG) da Reforma Tributária do consumo. O corpus é fatiado por **dispositivo legal**, não por janela fixa de tokens. A busca combina full-text em português com similaridade cosseno e funde os rankings com RRF. Cada resposta cita o trecho recuperado e aponta para o Planalto.

## Funcionalidades da v1

- Ingestão hierárquica (`python -m ingest.cli`) a partir de fixtures, URL do Planalto ou arquivo HTML/texto local.
- Fixtures realistas da EC 132/2023 e da LC 214/2025 para desenvolver e testar **offline**.
- Busca híbrida FTS + pgvector, ou **somente FTS** quando embeddings estão desligados.
- Recusa explícita fora do âmbito da reforma.
- UI em pt-BR (perguntas de exemplo, filtro de norma, citações clicáveis, consulta de artigo).
- Banner opcional de apoio (`SUPPORT_URL` / `SUPPORT_LABEL`).
- API: `POST /api/query`, `GET /api/provisions/{id}`, `GET /health`, OpenAPI em `/docs`.
- Avaliação com 20 perguntas pt-BR (`python -m evals.runner`).

## Stack

| Camada | Tecnologia |
| --- | --- |
| API / UI | FastAPI, Jinja2, HTMX, CSS |
| Persistência | PostgreSQL 16 + `pgvector` + `tsvector` (`portuguese`) |
| ORM | SQLAlchemy 2, psycopg3 |
| LLM / embeddings | Cliente OpenAI-compatible, provider `fake`, ou `none` |

## Início rápido (Docker)

O Postgres **não** é publicado no host. A aplicação escuta em `127.0.0.1:8091` (evita conflito com a porta 8090).

```bash
cp .env.example .env
docker compose up --build
# http://127.0.0.1:8091
```

Variáveis úteis no `.env`:

```bash
APP_PORT=8091
LLM_PROVIDER=fake
EMBEDDING_PROVIDER=fake
SUPPORT_URL=https://github.com/sponsors/Brunnobach
SUPPORT_LABEL=Apoie o projeto
```

Deixe `SUPPORT_URL` vazio para ocultar o banner.

## Desenvolvimento local

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# aponte DATABASE_URL para um Postgres 16 com pgvector
python -m ingest.cli --source fixtures
make run
```

Ingestão:

```bash
python -m ingest.cli --source fixtures
python -m ingest.cli --source url --url https://www.planalto.gov.br/ccivil_03/leis/lcp/lcp214.htm --code LC-214-2025
python -m ingest.cli --source file --path ./norma.html --code EC-132-2023
```

## Provedores de LLM e embeddings

Todos os campos são variáveis de ambiente. **Nunca** grave chaves no repositório.

| Provider | `LLM_PROVIDER` | `LLM_BASE_URL` (padrão) | Embeddings |
| --- | --- | --- | --- |
| Offline / CI | `fake` | — | `fake` (hashing determinístico) |
| Moonshot / Kimi | `kimi` | `https://api.moonshot.ai/v1` | use `EMBEDDING_PROVIDER=none` (API só de chat) |
| OpenAI | `openai` | `https://api.openai.com/v1` | `text-embedding-3-small` (`EMBEDDING_DIM=1536`) |
| OpenRouter | `openrouter` | `https://openrouter.ai/api/v1` | conforme o modelo |
| Ollama | `ollama` | `http://localhost:11434/v1` | `nomic-embed-text` (`EMBEDDING_DIM=768`) |

Fallback FTS: `EMBEDDING_PROVIDER=none` desliga pgvector na consulta. Útil com Kimi ou qualquer endpoint só de chat.

## API

- `POST /api/query` — `{ "question": "...", "source": "all"|"EC-132-2023"|"LC-214-2025" }`
- `GET /api/provisions/{id}`
- `GET /api/lookup?q=Art.%2031`
- `GET /health`
- `GET /docs` — OpenAPI

## Avaliação e testes

```bash
make lint    # ruff + mypy
make test    # pytest (parser, RRF, FTS-only, recusa, API, evals, banner)
python -m evals.runner
```

O harness mede hit-rate de recuperação, presença de citação e acurácia da recusa (perguntas fora de escopo incluídas).

## Layout do repositório

```
app/            FastAPI, RAG, UI
ingest/         parser hierárquico, CLI, fixtures
evals/          20 perguntas pt-BR + runner
tests/          pytest
docs/USO.md     guia da interface em pt-BR
```

## Licença

[MIT](LICENSE) © 2026 Brunno Bachmann.
