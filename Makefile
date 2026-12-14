# ---------------------------------------------------------------------------
# Assistant Secours IA — Sprint 1
# Run `make` (or `make help`) to list the available targets.
# ---------------------------------------------------------------------------
ifeq ($(OS),Windows_NT)
PYTHON := .venv/Scripts/python.exe
BOOTSTRAP ?= py -3
else
PYTHON := .venv/bin/python
BOOTSTRAP ?= python3
endif

COMPOSE ?= docker compose
SOVEREIGN = $(COMPOSE) -f docker-compose.yml -f docker-compose.sovereign.yml --profile local
GPU = $(SOVEREIGN) -f docker-compose.gpu.yml

Q ?= Que faire en cas de brulure ?
COLLECTION ?= protocoles

.PHONY: help env venv install test test-cov check corpus corpus-check \
        ingest ingest-dry ingest-recreate search \
        up down logs ps up-sovereign up-sovereign-gpu pull-model pull-llm \
        ingest-docker ingest-docker-sovereign search-docker shell reset clean

help:
	@echo "Assistant Secours IA — Sprint 1"
	@echo ""
	@echo "  Local development"
	@echo "    make env                 Copy .env.example to .env (if missing)"
	@echo "    make install             Create .venv and install dev dependencies"
	@echo "    make test                Run the unit/integration tests"
	@echo "    make check               Tests + corpus dry-run"
	@echo ""
	@echo "  Corpus and ingestion (host)"
	@echo "    make corpus              Download official PDFs and verify SHA256"
	@echo "    make corpus-check        Verify the existing PDFs only"
	@echo "    make ingest-dry          Extract/chunk the corpus without embeddings"
	@echo "    make ingest              Embed and index into Qdrant"
	@echo "    make ingest-recreate     Rebuild the collection from scratch"
	@echo "    make search Q=\"...\"      Hybrid search from the command line"
	@echo ""
	@echo "  Docker"
	@echo "    make up                  Start Qdrant + API (cloud embeddings)"
	@echo "    make down                Stop the stack (keeps volumes)"
	@echo "    make logs                Follow API/Qdrant logs"
	@echo "    make ingest-docker       Ingest from inside the private network"
	@echo "    make up-sovereign        Start the fully local stack (Ollama/bge-m3)"
	@echo "    make up-sovereign-gpu    Same, with NVIDIA GPU acceleration"
	@echo "    make pull-model          Pull bge-m3 into the Ollama volume"
	@echo "    make reset               DESTRUCTIVE: remove containers + volumes"

env:
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "Created .env — add GEMINI_API_KEY (or switch to Ollama) before ingesting."; \
	else \
		echo ".env already exists"; \
	fi

venv:
	@if [ ! -x "$(PYTHON)" ]; then $(BOOTSTRAP) -m venv .venv; fi

install: venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r api/requirements-dev.txt

test:
	$(PYTHON) -m pytest api/tests -q

test-cov:
	cd api && ../$(PYTHON) -m pytest tests --cov=. --cov-report=term-missing -q

check: test
	$(PYTHON) api/ingest.py --dry-run --verify-hashes

corpus:
	$(PYTHON) scripts/download_corpus.py

corpus-check:
	$(PYTHON) scripts/download_corpus.py --check

ingest: env
	$(PYTHON) api/ingest.py --verify-hashes --collection $(COLLECTION)

ingest-dry:
	$(PYTHON) api/ingest.py --dry-run --verify-hashes --collection $(COLLECTION)

ingest-recreate: env
	$(PYTHON) api/ingest.py --verify-hashes --recreate --collection $(COLLECTION)

search:
	$(PYTHON) api/search.py "$(Q)" --collection $(COLLECTION)

up: env
	$(COMPOSE) up -d --build qdrant api

down:
	$(COMPOSE) --profile local --profile tools down

logs:
	$(COMPOSE) logs -f --tail=100 api qdrant

ps:
	$(COMPOSE) ps

up-sovereign: env
	$(SOVEREIGN) up -d --build

up-sovereign-gpu: env
	$(GPU) up -d --build

pull-model:
	$(SOVEREIGN) exec ollama ollama pull bge-m3

pull-llm:
	$(SOVEREIGN) exec ollama ollama pull llama3.1:8b

ingest-docker: env
	$(COMPOSE) --profile tools run --rm ingest --verify-hashes --collection $(COLLECTION)

ingest-docker-sovereign: env
	$(SOVEREIGN) run --rm ingest --verify-hashes --collection $(COLLECTION)

search-docker:
	$(COMPOSE) --profile tools run --rm api python search.py "$(Q)" --collection $(COLLECTION)

shell:
	$(COMPOSE) run --rm api sh

# Removes containers AND named volumes (Qdrant vectors + Ollama models).
reset:
	@printf "This deletes the Qdrant collection and Ollama models. Continue? [y/N] " && read answer && [ "$$answer" = "y" ]
	$(COMPOSE) --profile local --profile tools down -v

clean:
	rm -rf .pytest_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -f data/protocoles/.chunks_preview.jsonl
