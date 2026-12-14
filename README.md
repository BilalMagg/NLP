# Assistant Secours IA — Sprint 1

Assistant de premiers secours **souverain** basé sur un RAG. Ce dépôt couvre le
**Sprint 1** du cahier des charges : infrastructure Docker privée, ingestion des
protocoles officiels, et base vectorielle Qdrant peuplée et prête pour la
recherche hybride.

> ⚠️ **Ce projet est un prototype pédagogique.** Il ne remplace ni un médecin,
> ni les services d'urgence. En cas d'urgence réelle, appelez immédiatement le
> **141** (SAMU, Maroc), le **15** (Protection civile) ou le **112** (Europe).

---

## 1. Ce qui est livré

| Élément | Statut |
| --- | --- |
| Réseau Docker privé + Qdrant + API FastAPI | ✅ |
| Ingestion PyMuPDF → chunks `(document, section, page)` | ✅ |
| Embeddings denses (Gemini en dev, bge-m3/Ollama en souverain) | ✅ |
| Vecteurs creux lexicaux (BM25-like, `Modifier.IDF`) sans 2e modèle | ✅ |
| Fusion hybride RRF côté Qdrant | ✅ |
| Manifeste du corpus avec URL, licence et SHA256 | ✅ |
| Mode `APP_ENV=sovereign` qui refuse tout provider cloud | ✅ |
| Tests unitaires et d'intégration (Qdrant en mémoire) | ✅ 73 tests |
| Endpoint RAG / LLM / LangGraph | ⏳ Sprint 2 |

### Architecture

```text
PDFs officiels
   │  PyMuPDF (NFKC, en-têtes/pieds, TOC, détection de titres)
   ▼
Chunks + métadonnées (doc_id, section, page, citation)
   │
   ├── embedding dense ── Gemini (dev) / bge-m3 via Ollama (souverain)
   └── vecteur creux ─── tokenisation FR/AR/EN + CRC32 + IDF
   ▼
Qdrant : collection "protocoles"
   vectors: dense (768 ou 1024) + sparse (IDF)
   payload: doc_id, organisation, langue, section, page, texte, citation, URL
   ▼
Recherche hybride : prefetch dense + sparse → fusion RRF (Query API)
```

Le mode souverain ne dépend d'aucun service cloud pour l'indexation ou la
recherche : `bge-m3` (multilingue FR/AR/EN) tourne dans Ollama, sur la machine.

---

## 2. Démarrage rapide (dev, embeddings Gemini)

Prérequis : Python ≥ 3.11, Docker + Compose, `make` (ou Git Bash sous Windows).

```bash
cd assistant-secours-ia
make env                 # crée .env à partir de .env.example
# éditez .env et renseignez GEMINI_API_KEY=...
make install             # .venv + dépendances de dev
make test                # 73 tests, sans réseau ni Docker
make corpus-check        # vérifie les PDFs et leurs SHA256
make ingest-dry          # extraction + découpage, sans embeddings
```

Puis, avec une clé Gemini valide :

```bash
make up                  # Qdrant + API (ports loopback uniquement)
make ingest              # embeddings + indexation dans Qdrant
make search Q="Que faire en cas d'hémorragie externe ?"
```

Alternative entièrement conteneurisée :

```bash
make up
make ingest-docker       # l'ingestion tourne dans le réseau privé
curl http://localhost:8000/health
```

> Sans `GEMINI_API_KEY`, l'API démarre mais `/health` renvoie `degraded` et
> `/ready` renvoie `503`. L'ingestion échoue avec un message explicite. Aucune
> clé n'est jamais committée : `.env` est ignoré par Git.

### Changer de provider

Tout se configure dans `.env` :

| `EMBEDDING_PROVIDER` | Usage | Modèle par défaut | Dimension |
| --- | --- | --- | --- |
| `gemini` | dev, cloud | `gemini-embedding-001` | 768 |
| `huggingface` | cloud optionnel | `BAAI/bge-m3` | 1024 |
| `ollama` | **souverain** | `bge-m3` | 1024 |
| `openai_compatible` | vLLM / LM Studio / local | à renseigner | à renseigner |

Groq ne fournit **pas** d'API d'embeddings ; il est réservé au LLM du Sprint 2.
Après un changement de provider/modèle, relancez l'ingestion avec
`make ingest-recreate` (les dimensions et les vecteurs changent).

### Quota Gemini et limitation de débit

Le tier gratuit de Gemini compte **chaque chunk** comme une requête
d'embedding (≈100 requêtes/minute et ≈1 000/jour pour `gemini-embedding-001`).
`EMBED_REQUESTS_PER_MINUTE=90` espace automatiquement les appels pour éviter
les erreurs `429`. L'ingestion complète (~2 943 chunks) prend donc ~35 minutes
et peut nécessiter plusieurs jours sur le tier gratuit ; un paiement à l'usage
ou le mode souverain (`bge-m3`) supprime cette limite.

La clé Gemini est envoyée dans l'en-tête `x-goog-api-key`, jamais dans l'URL,
et les logs HTTP détaillés (`httpx`/`httpcore`) sont désactivés au niveau INFO
pour ne pas exposer de secret. Si une clé a pu apparaître dans un terminal ou
un log, révoquez-la dans Google AI Studio et créez-en une nouvelle.

---

## 3. Mode souverain (Ollama + bge-m3)

```bash
make up-sovereign        # Qdrant + API + Ollama, APP_ENV=sovereign
make pull-model          # télécharge bge-m3 dans le volume Ollama (une fois)
make ingest-docker-sovereign
```

Avec GPU NVIDIA (RTX 4070 ou autre) :

```bash
make up-sovereign-gpu
```

Le fichier `docker-compose.sovereign.yml` force :

```dotenv
APP_ENV=sovereign
EMBEDDING_PROVIDER=ollama
OLLAMA_URL=http://ollama:11434
OLLAMA_MODEL=bge-m3
OLLAMA_DIM=1024
```

Le code lève une `EmbeddingConfigurationError` si `APP_ENV=sovereign` est
combiné avec Gemini/Hugging Face, ou avec un endpoint `openai_compatible`
non local. Les documents ne peuvent donc pas partir vers un cloud par erreur
de configuration.

Le téléchargement initial des images et de `bge-m3` nécessite un accès réseau.
Pour un déploiement réellement air-gap : pré-téléchargez les images et le modèle,
puis utilisez un registre/miroir interne et un volume Ollama prepopulé.

---

## 4. Corpus et provenance

Les PDFs ne sont **pas** committés (voir `.gitignore`). Le fichier
[`data/protocoles/manifest.json`](data/protocoles/manifest.json) contient le
titre, l'organisme, la langue, l'année, l'URL, la licence et le SHA256 de chaque
document. `make corpus` télécharge et vérifie tout ; `make corpus-check` vérifie
sans télécharger.

| Document | Organisme | Langue | Année | Pages |
| --- | --- | --- | --- | ---: |
| International First Aid, Resuscitation and Education Guidelines 2025 | IFRC Global First Aid Reference Centre | en | 2025 | 594 |
| ERC Guidelines 2021: First aid | European Resuscitation Council | en | 2021 | 21 |
| ERC Guidelines 2021: Basic Life Support | European Resuscitation Council | en | 2021 | 17 |
| Le secourisme et les gestes élémentaires de survie | Ministère de la Santé (Maroc) | fr | 2005 | 43 |
| Les premiers secours dans le contexte d'un conflit armé… | CICR | fr | 2008 | 286 |
| دليل مرجعي للإسعافات الأولية خاص بالهلال الأحمر المغربي | Croissant-Rouge marocain | ar | 2008 | 204 |

Détails, licences et limites d'extraction : [`data/protocoles/README.md`](data/protocoles/README.md).

### Qualité d'extraction

- **IFRC** : 5 pages séparatrices sans texte (images) ; les pages de sommaire
  sont détectées et ignorées.
- **CICR** : 28 pages sans texte exploitable (illustrations/tableaux) ; elles
  sont signalées, pas indexées à vide.
- **Croissant-Rouge marocain** : 113 pages utilisent une police sans table
  `ToUnicode` fiable. Le texte extrait est du charabia (`! ر د`) : ces pages sont
  **détectées et ignorées** avec un avertissement. Une OCR arabe est nécessaire
  pour les récupérer (hors périmètre Sprint 1). Les ~91 pages restantes sont
  indexées normalement.
- Aucune OCR n'est activée : les PDFs scannés sont signalés dans les
  avertissements d'ingestion, jamais indexés silencieusement.

Pour remplacer un PDF : déposez-le dans `data/protocoles/`, mettez à jour le
manifeste (`sha256` peut être calculé par `scripts/download_corpus.py
--update-hashes`), puis relancez `make ingest-recreate`.

---

## 5. Commandes utiles

```bash
# Tests et qualité
make test
make test-cov
make check                 # tests + dry-run du corpus

# Ingestion
python api/ingest.py --dry-run --save-chunks data/protocoles/.chunks_preview.jsonl
python api/ingest.py --doc erc-2021-bls --doc erc-2021-first-aid
python api/ingest.py --recreate --verify-hashes
python api/ingest.py --help

# Recherche
python api/search.py "profondeur des compressions thoraciques" --limit 5
python api/search.py "إصابات الحروق" --language ar --json
python api/search.py "CPR" --doc erc-2021-bls --json

# Docker
make up / make down / make logs / make ps
make reset                 # DESTRUCTIF : supprime volumes Qdrant + Ollama
```

L'ingestion remplace par défaut les points du document traité (idempotent).
`--append` conserve les anciens points ; `--recreate` reconstruit toute la
collection.

### API

| Endpoint | Rôle |
| --- | --- |
| `GET /` | métadonnées du service + numéros d'urgence de secours |
| `GET /health` | liveness : Qdrant joignable, provider configuré |
| `GET /ready` | readiness : collection existante et non vide, provider valide (503 sinon) |
| `GET /stats` | nombre de points, dimension dense, présence du vecteur creux |
| `GET /docs` | documentation OpenAPI |

---

## 6. Structure du dépôt

```text
assistant-secours-ia/
├── api/
│   ├── main.py              # FastAPI (health/readiness/stats)
│   ├── ingest.py            # CLI d'ingestion
│   ├── search.py            # CLI de recherche hybride
│   ├── config.py            # Settings pydantic-settings
│   ├── models.py            # manifeste, chunks, résumés
│   ├── pdf_extract.py       # PyMuPDF + NFKC + titres + pages illisibles
│   ├── chunking.py          # chunks avec chevauchement et citations
│   ├── sparse.py            # vecteurs lexicaux FR/AR/EN
│   ├── qdrant_store.py      # collection, upsert, filtres, fusion RRF
│   ├── embeddings/          # gemini, ollama, huggingface, openai_compatible
│   └── tests/               # 73 tests (dont Qdrant en mémoire)
├── data/protocoles/
│   ├── manifest.json        # provenance + SHA256 (committé)
│   └── *.pdf                # corpus (ignoré par Git)
├── scripts/download_corpus.py
├── frontend/                # espace réservé Sprint 2
├── proxy/                   # espace réservé Sprint 2
├── docker-compose.yml
├── docker-compose.sovereign.yml
├── docker-compose.gpu.yml
├── Makefile
└── .env.example
```

---

## 7. Sécurité et souveraineté

- `.env` et `.env.*` sont ignorés ; seul `.env.example` est committé.
- Les secrets ne sont jamais loggés ni renvoyés par l'API.
- La clé Gemini voyage dans l'en-tête `x-goog-api-key` (jamais dans l'URL), et
  les logs `httpx`/`httpcore` sont réduits à `WARNING` dans les CLIs.
- Qdrant, l'API et Ollama sont publiés uniquement sur `127.0.0.1`.
- Qdrant et l'API communiquent sur un réseau bridge Docker dédié (`secours`).
- `APP_ENV=sovereign` interdit les providers cloud côté code, en plus de la
  configuration Compose.
- Le conteneur d'ingestion monte `data/protocoles` en lecture-écriture
  (nécessaire pour un futur cache) ; seul l'API le monte en lecture seule.

Avant toute mise en production : vérifiez les licences des PDFs, ajoutez une
authentification sur l'API, et chiffrez les volumes si les données sont
sensibles. Les documents du corpus sont publics, mais leur réutilisation reste
soumise aux conditions de chaque organisme.

---

## 8. Dépannage

| Symptôme | Cause probable / solution |
| --- | --- |
| `GEMINI_API_KEY is required` | clé absente de `.env` ; la créer dans Google AI Studio |
| `Collection stores 768-dim …` | provider/modèle changé ; `make ingest-recreate` |
| `/ready` renvoie 503 | collection absente ou vide ; lancer `make ingest` |
| Qdrant `unhealthy` | port 6333 occupé ou volume corrompu ; `make logs`, `make reset` |
| `python` introuvable sous Windows | utiliser `py -3` ou `make` (qui pointe vers `.venv`) |
| Caractères arabes illisibles dans le terminal | `set PYTHONIOENCODING=utf-8` (les CLIs le forcent déjà) |
| `bge-m3` absent dans Ollama | `make pull-model` après `make up-sovereign` |
| Pages arabes ignorées | police PDF sans `ToUnicode` ; OCR arabe requise (Sprint 2+) |

---

## 9. Suite (Sprint 2)

- Endpoint `/ask` et flux LangGraph avec génération contrainte.
- LLM Groq en dev / `llama3.1:8b` en souverain.
- Citation obligatoire de la source et message de secours si Qdrant/LLM tombe.
- Interface web et proxy inverse.
