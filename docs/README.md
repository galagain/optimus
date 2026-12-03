# docs

| Fichier | Contenu |
|---|---|
| [banc-perception.html](banc-perception.html) | Banc fixe de perception au sol. Ouvrir le fichier dans un navigateur et déplacer le curseur pour comparer deux relevés simulés et leur atténuation. |
| `METHODE_STAGE.md` | Lecture du rapport de stage et première adaptation au direct |
| `CACHE_DIRECT.md` | Passage à la réception complète et au cache spatial, avec les mesures de débit de l'époque |

Le rapport de stage « Détection d'objets dynamiques sur données LiDAR », point de
départ de la détection, et ses figures (`stage.pdf`, `stage-algorithme*.png`) ne sont
pas dans le dépôt : ils restent dans ce dossier sur la machine de développement.

Les deux documents `.md` sont **historiques** : ils décrivent le projet tel qu'il
était à leur rédaction et citent des fichiers retirés depuis (`before_stage/`,
`before_cache/`, `ground.py`, `benchmark_*.py`, les cartes archivées
`map-before-*.bin`, les mesures `stream-validation*.json`). Ces fichiers ne sont
pas publiés ; ils restent dans la branche locale `historique-complet` de la machine
de développement :

```bash
git show historique-complet~3 --stat         # le premier commit, avec tout ce qu'il contenait
git show historique-complet~3:ground.py      # relire un fichier retiré
```

L'état actuel est décrit par les README de chaque dossier.
