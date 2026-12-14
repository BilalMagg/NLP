# Corpus de protocoles — provenance et limites

Ce dossier contient les PDFs officiels utilisés par l'assistant. **Les PDFs ne
sont pas committés** (voir `.gitignore`) ; seul `manifest.json` l'est, avec
l'URL, la licence et l'empreinte SHA256 de chaque fichier. Cela garde le dépôt
léger et permet de vérifier l'intégrité du corpus.

## Documents

| `doc_id` | Titre | Organisme | Langue | Année | Pages |
| --- | --- | --- | --- | ---: | ---: |
| `ifrc-2025-first-aid-guidelines` | International First Aid, Resuscitation and Education Guidelines 2025 | IFRC Global First Aid Reference Centre | en | 2025 | 594 |
| `erc-2021-first-aid` | European Resuscitation Council Guidelines 2021: First aid | European Resuscitation Council | en | 2021 | 21 |
| `erc-2021-bls` | European Resuscitation Council Guidelines 2021: Basic Life Support | European Resuscitation Council | en | 2021 | 17 |
| `morocco-2005-ges` | Le secourisme et les gestes élémentaires de survie | Royaume du Maroc — Ministère de la Santé | fr | 2005 | 43 |
| `icrc-2008-first-aid-conflict-fr` | Les premiers secours dans le contexte d'un conflit armé ou d'autres situations de violence | Comité international de la Croix-Rouge (CICR) | fr | 2008 | 286 |
| `crm-2008-reference-guide-ar` | دليل مرجعي للإسعافات الأولية خاص بالهلال الأحمر المغربي | Croissant-Rouge marocain | ar | 2008 | 204 |

## Sources et licences

- **IFRC 2025** — <https://ifrc.org/sites/default/files/2026-03/IFRC%20International%20First%20Aid%2C%20Resuscitation%20and%20Education%20Guidelines%202025.pdf>
  © IFRC 2025. Guidelines publiques ; attribution requise. Vérifiez les
  conditions de réutilisation sur le site de l'IFRC avant diffusion.
- **ERC 2021 First aid / BLS** — <https://www.erc.edu> (PDFs historiques sur
  `cprguidelines-old.erc.edu`). Publiés dans *Resuscitation* 161 (2021),
  doi:10.1016/j.resuscitation.2021.02.013 et .02.009. © European Resuscitation
  Council ; voir les conditions de la source.
- **Maroc 2005** — <https://sante.gov.ma/Publications/Guides-Manuels/Documents/GES-%20site%20MS.pdf>.
  Auteur : Houcine KHALDI. Dépôt légal 2005/0387, ISBN 9981-813-47-8. Document
  public du Ministère de la Santé, usage pédagogique.
- **CICR 2008** — <https://www.icrc.org/sites/default/files/external/doc/fr/assets/files/other/icrc_001_0870.pdf>.
  © CICR, avril 2008 (réf. 0870).
- **Croissant-Rouge marocain 2008** — copie publique hébergée sur
  <https://www.fichier-pdf.fr/2012/05/20/fichier-sans-nom/fichier-sans-nom.pdf>.
  Document © Croissant-Rouge marocain, diffusé à usage pédagogique. **Les
  droits de rediffusion doivent être vérifiés auprès de l'organisation avant
  toute mise en production.**

## Vérifier ou télécharger

Depuis `assistant-secours-ia/` :

```bash
# avec le venv local
.venv/Scripts/python.exe scripts/download_corpus.py --check
.venv/Scripts/python.exe scripts/download_corpus.py

# ou via make
make corpus-check
make corpus
```

Le script :

1. lit `manifest.json` ;
2. télécharge chaque `url` vers `file` (téléchargement en `.part`) ;
3. vérifie le SHA256 avant de remplacer le fichier final ;
4. ignore un fichier déjà présent dont le hash est correct ;
5. peut mettre à jour les hashes avec `--update-hashes` (si vous ajoutez un
   document).

Options : `--force`, `--only <doc_id>`, `--check`, `--update-hashes`.

## Schéma du manifeste

```jsonc
{
  "version": 1,
  "documents": [
    {
      "file": "guide.pdf",          // nom de fichier uniquement (pas de chemin)
      "doc_id": "guide-2025",       // minuscules, chiffres, . _ -
      "title": "Titre officiel",
      "organization": "Organisme",
      "language": "fr",             // ISO 639-1 : fr, en, ar…
      "published_year": 2025,
      "url": "https://…",
      "license": "© …",
      "sha256": "…",                // 64 caractères hex
      "page_start": 1,              // optionnel, pages PDF incluses
      "page_end": 10,               // optionnel
      "notes": "…"
    }
  ]
}
```

L'ingestion vérifie les doublons de `file`/`doc_id`, la présence des PDFs et,
avec `--verify-hashes`, l'empreinte SHA256.

## Qualité d'extraction et pages ignorées

L'extraction est volontairement conservatrice :

- normalisation **NFKC** (indispensable pour les formes de présentation arabes) ;
- suppression des en-têtes/pieds répétés et des numéros de page ;
- détection des sommaires (points de suite) et des titres (taille, gras,
  numérotation, majuscules) ;
- pages sans texte signalées (`empty_pages`), jamais indexées à vide ;
- pages arabes à police cassée signalées (`garbled_pages`) et ignorées.

Chiffres du dernier `make ingest-dry` :

| Document | Pages | Pages ignorées | Chunks |
| --- | ---: | ---: | ---: |
| IFRC 2025 | 594 | 5 (images) | 1 885 |
| ERC First aid | 21 | 0 | 142 |
| ERC BLS | 17 | 0 | 109 |
| Maroc 2005 | 43 | 0 | 167 |
| CICR 2008 | 286 | 28 (images) | 518 |
| CRM 2008 | 204 | 113 (police arabe cassée) + 1 vide | 122 |

Total indicatif : **1 179 pages, 2 943 chunks**. Ces chiffres dépendent de
`CHUNK_SIZE`/`CHUNK_OVERLAP` et peuvent évoluer.

### Pourquoi 113 pages arabes sont ignorées

Une partie du PDF du Croissant-Rouge marocain utilise des polices embarquées
sans table `ToUnicode` exploitable. PyMuPDF renvoie alors des suites de glyphes
sans ordre logique (`! ر د`, `# ا%*)`) au lieu de texte arabe. Les indexer
produirait des embeddings et des citations de mauvaise qualité. Le détecteur
`_looks_garbled_arabic` (ratio de tokens d'un caractère, longueur moyenne,
proportion de Latin) les écarte et l'ingestion affiche un avertissement. Une OCR
arabe (Tesseract `ara`, Surya, etc.) est la solution prévue pour le Sprint 2+.

## Remplacer ou ajouter un document

1. Déposez le PDF dans ce dossier.
2. Ajoutez une entrée dans `manifest.json` (ou mettez à jour l'URL).
3. Calculez/met à jour le hash :
   `.venv/Scripts/python.exe scripts/download_corpus.py --update-hashes`
   (ou téléchargez-le avec `--only <doc_id> --update-hashes`).
4. Vérifiez le découpage : `python api/ingest.py --dry-run --doc <doc_id>`.
5. Réindexez : `python api/ingest.py --doc <doc_id>` (ou `--recreate` si le
   modèle d'embedding a changé).

Ne committez jamais les PDFs ni un fichier `.env` contenant des clés.
