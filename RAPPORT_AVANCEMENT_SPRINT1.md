# Rapport d'avancement — Assistant Secours IA (Sprint 1)

**Date :** 2026-04-15  
**Périmètre :** Sprint 1 (infrastructure Docker, ingestion corpus, base vectorielle Qdrant)  
**Dépôt :** `assistant-secours-ia/` (branche `main`, 2 commits locaux)

## 1) Synthèse

Le socle Sprint 1 est **implémenté et validé techniquement** (code, tests, Docker, smoke test Qdrant).  
Le corpus officiel est **prêt et vérifié** (6 PDF, manifeste SHA256), mais **l'indexation réelle dans Qdrant n'est pas terminée** (collection créée, 0 point) à cause du quota gratuit Gemini rencontré lors du premier essai d'ingestion.

## 2) Livrables réalisés

- **Infrastructure Docker (réseau privé `secours`)**
  - `docker-compose.yml` : Qdrant + API FastAPI + service `ingest` (profil `tools`) + Ollama optionnel (profil `local`).
  - `docker-compose.sovereign.yml` : override souverain (Ollama/bge-m3, pas d'egress cloud).
  - `docker-compose.gpu.yml` : accélération NVIDIA optionnelle.
  - Ports exposés en loopback uniquement (`127.0.0.1:8000`, `127.0.0.1:6333/6334`).
- **Ingestion / RAG (prêt Sprint 2)**
  - Extraction PDF PyMuPDF (`api/pdf_extract.py`) : normalisation NFKC, détection titres/TOC, détection pages arabes illisibles (encodage police cassé) → pages ignorées avec avertissement (OCR reporté).
  - Chunking (`api/chunking.py`) : découpage avec chevauchement, métadonnées `doc_id/section/page/citation`, IDs déterministes.
  - Embeddings pluggables (`api/embeddings/`) : `gemini` (dev), `ollama` (souverain), `huggingface`, `openai_compatible`. Garde-fou : `APP_ENV=sovereign` refuse les providers cloud/endpoints non locaux.
  - Qdrant (`api/qdrant_store.py`) : collection `protocoles` avec vecteur dense `dense` + vecteur creux `sparse` (IDF), upsert, filtres (langue/doc/organisation), recherche hybride + fusion RRF (fallback client).
  - CLIs : `api/ingest.py` (dry-run, recreate, sélection doc, vérif hash, preview JSONL) et `api/search.py` (recherche hybride + filtres).
  - API FastAPI (`api/main.py`) : `GET /`, `/health`, `/ready`, `/stats`.
- **Corpus & traçabilité**
  - 6 PDF officiels présents dans `data/protocoles/` (non committés).
  - `data/protocoles/manifest.json` committé : titre, organisme, langue, année, URL, licence, SHA256.
  - `scripts/download_corpus.py` pour téléchargement/vérification.
- **Docs / qualité**
  - `README.md`, `data/protocoles/README.md`, `frontend/README.md` (placeholder Sprint 2), `proxy/README.md` (placeholder Sprint 2), `api/.dockerignore`.
  - `.env.example` fourni ; `.env` ignoré par Git.

## 3) Validation effectuée

| Contrôle | Résultat |
|---|---|
| Tests automatisés (`pytest api/tests -q`) | **73 passés** (2 warnings tiers) |
| Validation Compose (`docker compose config`) | OK (dev, souverain, souverain+GPU) |
| Démarrage stack (`qdrant` + `api`) | Conteneurs **healthy** |
| `/health` (avec clé Gemini configurée localement) | `ok` (Qdrant joignable, provider Gemini configuré) |
| `/ready` | `503` attendu tant que la collection est vide |
| `/stats` | collection `protocoles` existante, `points=0`, dense 768, sparse actif |
| Smoke test Qdrant live (collection temporaire) | OK : création collection, upsert dense+creux, recherche hybride RRF, filtres langue/document, puis suppression |
| Dry-run ingestion (`--verify-hashes --doc erc-2021-bls`) | OK (extraction/découpage, sans embeddings) |
| Vérification SHA256 manifeste | OK (6/6 documents) |

## 4) État du corpus (dry-run complet)

| Document | Org. | Langue | Pages | Chunks |
|---|---|---:|---:|---:|
| IFRC International First Aid Guidelines 2025 | IFRC | en | 594 | 1 885 |
| ERC First Aid Guidelines 2021 | ERC | en | 21 | 142 |
| ERC BLS Guidelines 2021 | ERC | en | 17 | 109 |
| Gestes élémentaires de survie 2005 | Ministère Santé (Maroc) | fr | 43 | 167 |
| Premiers secours en conflit armé 2008 | CICR | fr | 286 | 518 |
| دليل الإسعافات الأولية 2008 | Croissant-Rouge marocain | ar | 204 | 122 (113 pages illisibles ignorées) |
| **Total** |  |  | **1 165** | **2 943** |

> Note : 113 pages du PDF CRM (arabe) ont un encodage police sans table `ToUnicode` fiable ; le texte extrait est illisible, ces pages sont donc exclues de l'index. Une OCR arabe sera nécessaire (Sprint 2+).

## 5) Blocages / points d'attention

- **Indexation réelle non terminée.** La collection Qdrant `protocoles` est créée (schéma OK) mais contient **0 point**.
- **Quota Gemini (tier gratuit) atteint pendant l'ingestion.** L'embedding a démarré puis reçu des erreurs `429` (limite ~100 requêtes/min et ~1 000/jour ; 2 943 chunks au total). Le code a été corrigé pour respecter un rythme configurable (`EMBED_REQUESTS_PER_MINUTE=90`), mais le plafond journalier du tier gratuit reste bloquant pour une ingestion complète en une fois.
- **Action sécurité requise (importante).** Lors du premier essai, la clé Gemini est apparue dans des logs HTTP (URL de requête). Correctif appliqué : la clé passe désormais en en-tête `x-goog-api-key` et les logs `httpx/httpcore` sont réduits à `WARNING`. **Il faut révoquer la clé exposée dans Google AI Studio et la remplacer dans le `.env` local** (ne pas la réutiliser/partager).
- **Aucune installation effectuée** dans cette phase (conformément à la demande).

## 6) Correctifs appliqués pendant la validation

- `api/config.py` : les valeurs vides du `.env` (`EMBEDDING_DIM=`, `GEMINI_API_KEY=`, etc.) sont traitées comme non définies (évite un crash au démarrage).
- `api/embeddings/gemini.py` : clé envoyée en en-tête (plus dans l'URL).
- `api/ingest.py` + `api/config.py` : limitation de débit d'embedding (`EMBED_REQUESTS_PER_MINUTE`) + logs HTTP silencieux.
- `api/search.py`, `api/main.py` : logs HTTP réduits.
- Tests de régression ajoutés (parsing `.env` vide, throttling, non-fuite de la clé dans l'URL).

## 7) Prochaines étapes recommandées (clôture Sprint 1)

1. **Sécurité (prioritaire)** : révoquer/remplacer la clé Gemini exposée dans le `.env` local.
2. **Choisir la stratégie d'indexation** :
   - *Local souverain (recommandé ; RTX 4070 8 Go détectée, runtime NVIDIA Docker présent)* : lancer Ollama + `bge-m3`, indexer en local (pas de quota, cohérent avec la cible souveraine). Commande cible : `make up-sovereign-gpu` puis `make pull-model` puis `make ingest-docker-sovereign`.
   - *Gemini* : soit ingestion par lots sur plusieurs jours (≤ ~1 000 chunks/jour), soit activer la facturation ; relancer ensuite `make ingest` (ou `--doc ...` par lots).
3. **Vérifier la recherche hybride** après indexation : requêtes FR/AR/EN + filtres `--language` / `--doc` (ex. hémorragie, brûlure, CPR, إصابات الحروق).
4. **Clôturer Sprint 1** : confirmer `/ready` = 200 et `/stats` avec le nombre de points attendu, puis figer la recette.
5. **Sprint 2 (prévu)** : endpoint `/ask`, flux LangGraph, LLM (Groq dev / local souverain), citation obligatoire, message de secours en cas d'indisponibilité, UI + proxy.

## 8) Commandes de reprise

```bash
# État de la stack
docker compose ps
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/stats

# Tests
.venv/Scripts/python.exe -m pytest api/tests -q

# Ingestion (après choix provider + clé valide si Gemini)
# Option Gemini (rythmé, soumis au quota journalier) :
.venv/Scripts/python.exe api/ingest.py --verify-hashes --collection protocoles

# Option souveraine locale (quand l'installation sera décidée) :
# make up-sovereign-gpu
# make pull-model
# make ingest-docker-sovereign
```

## 9) Statut global

| Élément | Statut |
|---|---|
| Infrastructure Docker + Qdrant + API | ✅ Prêt |
| Pipeline d'ingestion (extraction/chunking/embeddings/hybride) | ✅ Prêt |
| Corpus officiel + manifeste SHA256 | ✅ Prêt |
| Tests automatisés | ✅ 73 passés |
| Indexation réelle du corpus dans Qdrant | ⏳ En attente (quota/choix provider + rotation clé) |
| Endpoint RAG `/ask` + UI | 🔜 Sprint 2 |

**Statut global Sprint 1 :** infrastructure et pipeline **prêts** ; **indexation du corpus en attente** (décision provider/quota + rotation de la clé Gemini exposée).