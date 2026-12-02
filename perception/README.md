# perception — du scan à la carte

Tout ce qui transforme un nuage de points en information : où est le sol, ce qui
bouge, la forme du terrain, les objets mobiles, la cohérence des cartes, la couleur.

| Fichier | Rôle |
|---|---|
| `terrain_ground.py` | Détection du sol (méthode par défaut) |
| `native.cpp`, `native_backend.py` | Carte en mémoire, écrite en C++ : points, votes dynamiques, élévation, obstacles, plus court chemin |
| `objects.py` | Regroupement des points dynamiques en objets, et suivi |
| `consistency.py` | Contrôle des scans avant insertion, recalage sur la carte, comparaison entre robots |
| `camera.py` | Caméra couleur en option : image en direct et carte colorée |
| `stage/` | La méthode du rapport de stage (voir `docs/`), gardée comme référence et comme option |

`native.so` est compilé à partir de `native.cpp` par les scripts de lancement
(`g++ -O3 -fopenmp`) ; il n'est pas versionné.

## 1. Le sol (`terrain_ground.py`)

Le terrain est suivi depuis le robot vers l'extérieur, au lieu d'ajuster un plan :

1. grille polaire autour du capteur ; le retour le plus bas de chaque case est
   candidat ;
2. passe radiale : en s'éloignant, un candidat prolonge le sol si la pente depuis
   le dernier accepté reste sous `ground_max_slope_deg` (30°). La référence est le
   terrain déjà trouvé, donc une colline est suivie. Au-dessus du capteur, une
   colline se gravit nappe après nappe : toute nappe pointée entre le dernier sol
   et le candidat aurait rencontré la pente. Un candidat là-haut qui saute
   plusieurs nappes est suspendu en l'air — le dessous d'un houppier vu de loin —
   et n'est pas du sol. L'écart entre nappes est mesuré sur le scan lui-même ;
3. passe en anneau : un candidat loin de la médiane de ses voisins à la même
   distance est retiré (pied de mur, branche basse) ;
4. tout point proche du profil obtenu est du sol (`ground_tolerance_m`, 0,15 m) ;
5. végétation basse : jusqu'à `ground_vegetation_m` (0,35 m) au-dessus du profil,
   un point est du sol aussi, sauf si sa colonne de 20 cm contient un corps plus
   haut (jambes, roue, pied de mur). Sans cela, l'herbe passe d'une classe à
   l'autre d'un scan au suivant et finit classée « dynamique ».

`"ground_method": "stage"` choisit la méthode du rapport (normales par ACP et votes
angulaires, `stage/ground.py`) ; elle demande des voisinages denses et perd le sol
sur les pentes.

## 2. La carte native (`native.cpp`)

Une `SpatialCache` par robot, mise à jour à chaque scan par `update()`.

- **Points** : un point réel conservé par voxel de `voxel_m` (5 cm).
- **Dynamique** : les points hors sol sont regroupés en cellules de
  `prediction_voxel_m` (20 cm). Chaque cellule est comparée aux images de profondeur
  des scans des `history_seconds` dernières secondes (10 s, `history_max_scans`
  au plus) : vue à la même distance, elle est statique ; un rayon qui passe à
  travers et touche plus loin vote dynamique ; masquée ou sans retour, elle ne vote
  pas. Elle est dynamique au-delà de `dynamic_ratio` (0,25) avec au moins trois
  observations. Deux filtres (`motion_filter`) : une évidence qui alterne sans
  cesse est du feuillage ; une cellule dynamique isolée est du bruit.
  La dernière décision est gardée quand la cellule sort de la fenêtre
  (`latch_labels`).
- **Élévation** : une grille 2,5D de `elevation_cell_m` (25 cm). Par colonne : la
  hauteur du sol fusionnée sur les scans, le sommet des objets statiques, et une
  **évidence d'obstacle** de 0 à 8. Elle monte quand un scan trouve des retours entre
  0,2 m et `robot_clearance_m` (1,3 m) au-dessus du sol local ; elle baisse quand le
  scan n'y voit plus que du sol, ou quand un rayon traverse l'endroit et touche plus
  loin (jusqu'à 30 m ; au-delà de 3 m du capteur, seulement si rien n'y a été touché
  depuis 4 scans, pour ne pas faire clignoter les feuillages).
- **Correction du sol** (`ground_refine`) : un point « sol » 0,5 m au-dessus du
  terrain déjà établi est retiré, un point posé dessus est ajouté.
- **Publication** : à l'instantané, ce qui a été enregistré à hauteur de corps là où
  le sol est connu et où il ne reste aucune évidence d'obstacle est publié comme
  trace dynamique, quel qu'ait été le vote.
- `dijkstra()` : plus courts chemins sur une grille de coûts, pour l'exploration.

## 3. Les objets mobiles (`objects.py`)

Les points dynamiques du scan en direct deviennent des objets avec une identité,
une boîte, une vitesse et une trajectoire.

1. **Regroupement** : cellules de 35 cm connexes ; au moins 6 points, de 0,25 à
   `track_max_height_m` (3 m) de haut.
2. **Posé au sol** : la base de l'amas doit être à moins de
   `track_max_clearance_m` (0,7 m) du terrain de la carte d'élévation. Un houppier
   n'est pas un objet. Ce qui est à moins d'un mètre du capteur est le robot lui-même.
3. **Suivi** : filtre de Kalman à vitesse constante, association au plus proche
   dans une porte de `track_gate_m` (1,2 m).
4. **En mouvement** seulement après `track_confirm` (3) détections, `track_min_age_s`
   (0,8 s) de suivi, `track_min_travel_m` (0,6 m) parcourus, et une trajectoire
   droite sur 2 s : un feuillage oscille sur place.

## 4. La cohérence des cartes (`consistency.py`)

L'odométrie donne sa pose à chaque robot, mais rien ne garantit qu'elle reste dans
le même repère : après une remise à zéro du simulateur, son origine avait bougé de
0,5 m en plan et en hauteur, et les scans suivants s'empilaient à côté des anciens
(murs doublés, sol à deux hauteurs donc « obstacles » partout).

**Chaque scan, avant d'entrer dans la carte** (`Monitor.review`) :

- test vertical : le sol du scan contre le sol fusionné (0,2 % d'écart en temps
  normal, plus de 50 % après un saut de hauteur) ;
- saut de position : un robot ne se déplace pas de plusieurs mètres entre deux scans ;
- toutes les `check_every_scans` (20) images, contrôle complet contre un instantané
  antérieur de la carte.

Au moindre doute, le scan est **recalé** sur la carte (`register`) : corrélation 2D
des cellules d'obstacle sur ±12° et ±3 m, puis affinage cellule contre cellule
(environ 80 ms, précision de 2 à 13 cm).

- Il s'accroche au même décalage sur `check_confirm_scans` (3) scans de suite : le
  repère du robot est corrigé, la carte gardée. Un scan aberrant isolé (un à-coup de
  tangage, des arbres qui se ressemblent) ne change donc rien.
- Il ne s'accroche à rien alors que l'endroit est connu : il est retenu, jamais
  inséré ; au bout de `check_patience_scans` (20), la carte du robot est reconstruite.
- Rien n'est inséré pendant qu'un écart attend sa confirmation.

**Entre robots** (`compare`, appelé par l'exploration toutes les 20 s) : la carte de
chaque robot est recalée sur la plus ancienne ; un écart confirmé deux fois de suite
déplace toute la carte fautive. `"consistency": false` désactive le contrôle d'un robot.

## 5. La caméra (`camera.py`) — option

Éteinte par défaut : une image fait 2,7 Mo, il en arrive plusieurs par seconde et
par robot, et elles ont saturé la liaison avec le simulateur. Avec `"camera": true`
sur un robot Zenoh :

- les images ne sont reçues que pendant qu'une vue caméra ou l'onglet RGB est ouvert
  sur la machine du site, et 15 s après (`"camera_keep": true` les garde en
  permanence) ;
- chaque scan traité pendant ce temps est projeté dans l'image la plus proche
  (modèle sténopé du `camera_info`, pose de la caméra lue dans les transformations) ;
  chaque point qui tombe dans l'image prend la couleur de son pixel ;
- la carte garde un point coloré par voxel de 5 cm, vu du plus près.

## Résultats mesurés

Sur les scènes simulées étiquetées de `tools/evaluate_detection.py` (80 scans
chacune), par rapport à la version sans couche de végétation ni suivi :

| | parc en pente | forêt vallonnée |
|---|---|---|
| sol, F1 | 0,952 → 0,996 | 0,922 → 0,989 |
| points de sol pris pour dynamiques (direct) | 3 826 → 95 | 9 115 → 1 516 |
| dynamique en direct, précision | 0,898 → 0,932 | 0,739 → 0,824 |
| objets mobiles, précision / rappel | 0,99 / 1,00 | 0,87 / 0,95 |

La rue plate reste à 0,99. Ce sont des scènes simulées, à confirmer sur de vrais
enregistrements (`tools/capture_scans.py`, puis `evaluate_detection --replay`).
