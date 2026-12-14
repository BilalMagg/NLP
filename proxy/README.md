# Proxy inverse — Sprint 2 (non implémenté)

Ce dossier est un espace réservé pour le proxy inverse (TLS, en-têtes de
sécurité, limitation de débit) qui exposera l'API et l'interface web.

Au Sprint 1, aucun proxy n'est nécessaire : Qdrant et l'API sont publiés
uniquement sur la boucle locale (`127.0.0.1`) et communiquent sur le réseau
Docker privé `secours`. Voir `docker-compose.yml` et la section « Sécurité et
souveraineté » du `README.md` principal.

Avant toute mise en production : ajouter une authentification, terminer TLS au
niveau du proxy, et restreindre l'accès à `/docs` si nécessaire.
