# Optimus — flotte LiDAR : carte commune, objets mobiles, exploration, surveillance

Un site web local qui montre en direct ce que voient plusieurs robots équipés
d'un LiDAR, fusionne leurs cartes, repère ce qui bouge, et peut envoyer les
robots explorer d'eux-mêmes ce qui n'a pas encore été vu, puis faire des rondes
autour d'un poste pour signaler qui s'en approche.

- **Voir** : nuage de points cumulé par robot, classé en sol / statique /
  dynamique ; carte d'élévation ; objets mobiles suivis avec leur vitesse.
- **Fusionner** : les cartes des robots dans un repère commun, contrôlées en
  continu pour qu'un changement de repère ne les dédouble pas.
- **Explorer** : une carte de traversabilité partagée, des zones à découvrir
  réparties entre les robots, des trajets et des commandes de vitesse.
- **Diriger** : un clic sur un robot, un clic sur la carte, et il y va.
- **Surveiller** : des rondes dans un rayon donné autour d'un poste ; les
  personnes vues par les robots deviennent des contacts, identifiés comme alliés
  ou ennemis, avec une alerte quand un ennemi entre dans le cercle intérieur.
- **Montrer** : deux démos locales lancées d'un bouton, sans aucun robot réel —
  un quartier simulé à explorer (Démo 1), un bivouac en forêt à surveiller
  (Démo 2).

## Démarrer

Machine prévue : Linux ARM64 (NVIDIA Jetson / Thor), Python 3.12, `g++`, NumPy.

```bash
python3 tools/install_dependencies.py    # une fois : SciPy et Zenoh dans vendor/
./run_local.sh robots.demo.json          # démo 1, le quartier, sans robot : http://localhost:8091
./run_local.sh robots.camp.json          # démo 2, le bivouac en forêt
./run_local.sh                           # les robots de robots.json : http://localhost:8090
PORT=8091 ./run_local.sh                 # idem sur un autre port
./start.sh                               # dans le conteneur ROS 2, pour les robots reçus par ROS
```

`run_local.sh` compile le module natif au besoin, puis lance `python3 -m
viewer.server`. Trois boutons de la page passent d'une scène à l'autre sans
relancer : les robots en direct (ici **Isaac Sim**, le nom donné par `"label"`
dans `robots.json`), **Démo 1** et **Démo 2**.

## Organisation

Chaque dossier a son propre README, qui explique sa partie en détail.

| Dossier | Rôle | À lire |
|---|---|---|
| [viewer/](viewer/) | Le serveur HTTP, le traitement de chaque robot, la page web | [viewer/README.md](viewer/README.md) |
| [perception/](perception/) | Du scan à la carte : sol, dynamique, élévation, objets, cohérence, caméra | [perception/README.md](perception/README.md) |
| [sources/](sources/) | D'où viennent les scans : ROS 2, Zenoh, monde simulé de la démo | [sources/README.md](sources/README.md) |
| [exploration/](exploration/) | Carte de traversabilité, répartition des zones, trajets, conduite, rondes | [exploration/README.md](exploration/README.md) |
| [surveillance/](surveillance/) | Garde d'un poste : contacts de la flotte, alliés et ennemis, alerte | [surveillance/README.md](surveillance/README.md) |
| [tools/](tools/) | Outils en ligne de commande : dépendances, enregistrement, évaluation, vidéo | [tools/README.md](tools/README.md) |
| [tests/](tests/) | Tests automatiques de chaque partie | [tests/README.md](tests/README.md) |
| [docs/](docs/) | Rapport de stage et documents historiques | [docs/README.md](docs/README.md) |

À la racine : `robots.json` (les robots en direct), `robots.demo.json` (démo 1, le
quartier), `robots.camp.json` (démo 2, le bivouac), `run_local.sh` et `start.sh` (lancement), `project.py` (chemins du projet et
dépendances de `vendor/`).

## Comment ça marche

```
  source (Zenoh, ROS 2, démo)                                   sources/
        │  scan + pose du robot à l'instant du scan
        ▼
  RobotWorker, un par robot                                     viewer/stream_worker.py
        │  1. repère commun (alignment, corrections)
        │  2. sol                         terrain_ground        perception/
        │  3. contrôle de cohérence       consistency.Monitor
        │  4. carte : dynamique, élévation, obstacles   native.cpp
        │  5. objets mobiles              objects.Tracker
        ▼
  Explorer, un pour la flotte                                   exploration/explore.py
        │  carte de traversabilité commune → zones, puis rondes → trajets → cmd_vel
        │
  Watch, si la scène a un poste à garder                        surveillance/watch.py
        │  objets suivis par tous les robots → contacts → allié / ennemi → alerte
        ▼
  serveur HTTP → page web                                       viewer/server.py, viewer/web/
```

Chaque robot a sa propre carte, construite sur sa propre odométrie ; ce n'est pas
un SLAM. Les cartes sont réunies par un recalage par robot (`alignment`), vérifié
en continu ([perception/README.md](perception/README.md), « Cohérence »).

## Configuration : `robots.json`

Réglages généraux :

| Clé | Rôle |
|---|---|
| `host` | `127.0.0.1` : site visible de cette machine seulement ; `0.0.0.0` : visible du réseau local, en lecture seule pour les autres machines |
| `port` | port du site (remplacé par la variable `PORT`) |
| `label`, `title` | nom et infobulle du bouton de cette scène dans la page (« Isaac Sim ») |
| `ground_workers` | processus de calcul du sol (3) |
| `exploration` | réglages de l'exploration, voir [exploration/README.md](exploration/README.md) |
| `surveillance` | présent : un poste est gardé ; voir [surveillance/README.md](surveillance/README.md) |
| `robots` | la liste des robots, ci-dessous |

Par robot, l'essentiel :

| Clé | Rôle |
|---|---|
| `id`, `name`, `color` | identifiant, nom affiché, couleur |
| `source` | `ros` (défaut), `zenoh` ou `demo` — voir [sources/README.md](sources/README.md) |
| `endpoint`, `key_prefix` | routeur Zenoh et espace de noms du robot |
| `topic`, `odom_topic`, `tf_topic`, `tf_static_topic` | topics du nuage, de l'odométrie, des transformations |
| `frame`, `base_frame` | repère de la carte et repère du robot |
| `aligned`, `alignment` | robot recalé dans le repère commun, et son recalage `[x m, y m, angle °]` |
| `explore`, `cmd_vel_topic` | robot ouvert à l'exploration, et topic de commande |
| `camera` | active la caméra à la demande (activée pour Scout et Husky dans Isaac Sim) |
| `voxel_m`, `map_points_max` | finesse de la carte conservée (5 cm) ; plafond des points envoyés à la page (aucun par défaut) |

Les réglages de détection (`ground_*`, `dynamic_ratio`, `track_*`, `check_*`…) sont
décrits dans [perception/README.md](perception/README.md).

## Interface

- **Optimus** (en haut à gauche) : affiche ou masque la liste des robots. Chaque
  carte montre le scan en direct du robot et sa tâche ; un clic la suit.
- **Barre du bas** : Isaac Sim / Démo 1 / Démo 2 · Explorer / Arrêter · couleurs
  (Classes, Élévation, Exploration, RGB, Visualisation sémantique, Robots) · recentrer, exporter en PLY,
  réinitialiser la carte.
- **Mini-carte** (en haut à droite) : tout le terrain vu de dessus ; un clic y
  centre la vue. **m² explorés** en bas à gauche.
- **Envoyer un robot à un point** : un clic sur un robot — sur la carte, ou sur sa
  fiche dans la liste — le choisit (anneau en pointillés, pastille au-dessus de la
  barre) ; un clic sur la carte l'y envoie, que la flotte explore ou non. Il
  contourne les obstacles, s'arrête sur le point (losange à sa couleur) et y reste.
  Un point dans un mur ou hors de la carte connue : il s'en approche au plus près.
  Un autre clic change de point ; **Annuler l'ordre**, dans la pastille, le rend à
  l'exploration ; **Explorer** y rend toute la flotte ; **Arrêter** arrête tout.
- **Poste gardé** (démo 2) : le poste et ses deux cercles sur la carte, chaque
  personne dans une boîte à sa couleur (rouge : ennemi, vert : allié, orange : en
  cours d'identification), la liste des contacts sous la mini-carte (distance et
  direction depuis le poste, robot qui le voit ; un clic y centre la vue) et une
  alerte en haut de page.
- Souris : glisser pour tourner, Maj + glisser ou clic droit pour déplacer,
  molette pour zoomer. Échap arrête les robots et lâche le robot choisi.

Détails dans [viewer/README.md](viewer/README.md).

## Commander des robots : ce qui est garanti

- Rien ne bouge sans `"explore": true` et `"cmd_vel_topic"` sur le robot, ni
  avant un clic sur **Explorer** ou un ordre donné à la main (un robot choisi,
  puis un point de la carte). Un robot que le programme ne conduit pas ne
  reçoit aucun message, pas même un zéro.
- Seule la machine qui fait tourner le site peut commander et changer de scène,
  qu'elle ouvre le site par `localhost` ou par sa propre adresse réseau ; les
  autres machines du réseau sont spectatrices.
- Le simulateur garde la dernière commande reçue : le programme envoie des zéros
  à chaque arrêt, et un processus séparé arrête les robots s'il meurt en pleine
  conduite ([exploration/README.md](exploration/README.md), « Sécurité »).

## Tests

```bash
python3 -m unittest discover -s tests -t .     # tout (environ une minute)
python3 -m unittest tests.test_explore         # une seule partie
```

## Limites connues

- Pas de fermeture de boucle : une odométrie qui dérive lentement déforme la carte
  du robot entre deux passages en terrain connu.
- Le recalage entre robots est en plan, plus un décalage vertical ; des robots sur
  plusieurs niveaux demanderaient un recalage 3D complet.
- Les cartes sont en mémoire : elles repartent de zéro quand le serveur redémarre
  (l'export PLY conserve un nuage).
- Le rendu WebGL de la page n'a été vérifié qu'en compilant ses shaders sur le GPU
  et par le rendu logiciel de secours.
- Les résultats chiffrés viennent de scènes simulées ; ils restent à confirmer sur
  des enregistrements de vrais robots.
- Un LiDAR ne distingue pas un allié d'un ennemi. Dans la démo 2, les alliés
  portent une balise simulée ; sur de vrais robots il faudrait de vraies balises,
  ou une caméra et un classifieur.
