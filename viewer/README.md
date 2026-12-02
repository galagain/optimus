# viewer — le site

Trois choses : le serveur HTTP, le traitement de chaque robot, la page web.

| Fichier | Rôle |
|---|---|
| `server.py` | Sert la page et l'API, choisit la scène (robots en direct ou démo) |
| `stream_worker.py` | `RobotWorker` : un par robot, du scan reçu à la carte publiée |
| `web/index.html`, `web/style.css` | La page et sa mise en forme |
| `web/app.js` | Caméra, dessin, robots, tâches, poste gardé et contacts, mini-carte, commandes |
| `web/cloud_renderer.js` | Rendu WebGL des nuages et du relief, couleurs partagées |

Lancement : `python3 -m viewer.server [fichier de configuration]`, depuis la racine
(c'est ce que font `run_local.sh` et `start.sh`).

## Le serveur (`server.py`)

**Scènes.** Le serveur montre une scène à la fois : `live` (les robots de
`robots.json`), `demo` (le quartier de `robots.demo.json`) ou `camp` (le bivouac
de `robots.camp.json`). `POST /api/scene` passe de l'une à l'autre sans relancer : les robots que le programme conduisait sont
arrêtés, les threads de l'ancienne scène terminés et ses cartes libérées, puis la
nouvelle démarre.

**API.**

| Requête | Réponse |
|---|---|
| `GET /api/state` | État de chaque robot (pose, trajet, objets, compteurs), de l'exploration (tâches, zones), de la surveillance s'il y a un poste (`watch` : poste, cercles, contacts, alerte), scène et scènes proposées, spectateur ou non |
| `GET /api/cloud/<id>/scan` | Scan en direct : N × 4 float32 (x, y, z, classe) |
| `GET /api/cloud/<id>/map` | Carte cumulée, même format |
| `GET /api/cloud/<id>/elevation` | Carte d'élévation : N × 4 float32 (indice x, indice y, sol, sommet) |
| `GET /api/cloud/<id>/rgb` | Points colorés par la caméra (option) |
| `GET /api/camera/<id>` | Dernière image de la caméra, réduite (option) |
| `GET /api/explore/map` | Carte de traversabilité : N × 4 float32 (indice x, indice y, hauteur, classe) |
| `POST /api/explore` | `{"action": "start" \| "stop" \| "reset"}` ; `{"action": "goto", "robot": id, "x": m, "y": m}` envoie un robot à un point du repère commun ; `{"action": "release", "robot": id}` annule cet ordre |
| `POST /api/scene` | `{"scene": "live" \| "demo" \| "camp"}` |

Classes des points : 0 indéterminé, 1 sol, 2 statique, 3 dynamique. Les en-têtes
`X-Version` et `X-Epoch` disent à la page si ce qu'elle a est encore à jour.

**Spectateurs.** Avec `"host": "0.0.0.0"`, toute machine du réseau voit le site.
Seule celle qui le fait tourner commande (requête venue par la boucle locale, ou
de sa propre adresse vers elle-même) : pour les autres, les `POST` sont refusés
(403), les boutons de commande absents, les images de caméra jamais envoyées, et
les données allégées pour ne pas saturer le réseau (`LIGHT_*` dans
`stream_worker.py`) : un point sur trois dans le scan, une carte de 150 000 points
au plus renouvelée toutes les 8 s, l'état demandé deux fois par seconde.

## Le traitement d'un robot (`stream_worker.py`)

Aucun scan n'est écarté ni remplacé par un plus récent : chaque scan reçu est
compté, et finit traité, en erreur ou retenu.

1. **Réception** : la source appelle `receive(scan)` ; le scan attend dans une file.
2. **Pose** : `transform()` demande à la source la pose du capteur à l'instant du
   scan, puis applique le recalage du robot (`alignment`) et les corrections de
   repère trouvées depuis. Sans pose au bout de 4 s, le scan est compté en erreur.
3. **Sol** : `calculate_ground()` tourne dans des processus séparés
   (`ground_workers`), plusieurs scans en parallèle.
4. **Dans l'ordre d'acquisition**, `finish()` :
   - fait contrôler le scan par `consistency.Monitor` avant toute insertion ;
   - met à jour la carte native (dynamique, élévation, obstacles) ;
   - colore le scan si la caméra est regardée ;
   - met à jour le suivi des objets mobiles.
5. **Publication** : le scan classé est disponible aussitôt ; la carte complète et
   la carte d'élévation sont recopiées par un second thread, une fois par seconde
   tant que la carte est petite. Cette copie tient le verrou dont chaque scan a
   besoin (385 ms pour 4 millions de points) : elle n'occupe jamais plus d'un
   sixième du temps, donc s'espace quand la carte grossit — sans quoi les scans
   prennent du retard et les robots s'arrêtent, LiDAR jugé muet. `map_points_max`
   plafonne ce qui est envoyé à la page (un point sur *n*).

`reset_map()` efface la carte du robot ; `reanchor(move)` la déplace en bloc quand
la comparaison entre robots a montré qu'elle était mal placée ; `stop()` termine
le robot lors d'un changement de scène.

## La page (`web/`)

Pas de bibliothèque, pas d'étape de compilation : recharger la page suffit après
une modification.

- **Rendu.** `cloud_renderer.js` dessine en WebGL (points, relief ombré avec
  courbes de niveau, carte de traversabilité). Si WebGL manque, `app.js` retombe sur
  un rendu logiciel à tampon de profondeur, plus lent mais équivalent.
- **Couleurs.** Le rouge vif est réservé à ce qui bouge maintenant (boîte, vitesse,
  flèche, trajectoire) ; avec un poste gardé, aux ennemis. Les traces d'objets
  passés sont en rouge sombre.
- **Modes.** *Classes* (sol, statique, dynamique), *Élévation* (relief coloré par
  l'altitude), *Exploration* (libre, obstacle, pente, frontière ; l'inconnu reste
  noir), *RGB* (carte colorée par les caméras, si l'option est active), *Robots*
  (une couleur par robot).
- **Caméra de la vue.** Elle suit la carte qui grandit tant qu'on ne l'a pas
  déplacée ; le bouton Recentrer (touche F) relance ce suivi.
- **Tâches.** Le trajet de chaque robot est en pointillés animés à sa couleur, son
  objectif étiqueté ; les zones restantes sont en petits points.
- **Ordres à la main.** Un clic sur un robot que la page peut conduire (sur la
  carte, ou sur sa fiche) le choisit ; le clic suivant sur la carte est son ordre
  (`goto`). Un clic se distingue d'un glisser à ce que le pointeur n'a pas bougé de
  plus de 4 pixels. Le point visé est celui du terrain sous le curseur : la vue
  n'ayant pas de perspective, un pixel est une droite à travers la scène, parcourue
  de haut en bas jusqu'à passer sous le sol de la carte d'exploration (`pick`).
  Le point demandé reste marqué d'un losange ; le bouton Explorer affiche
  « Arrêter » tant qu'un robot est en route, même si la flotte n'explore pas.
- **Poste gardé.** Quand l'état contient `watch`, la page dessine le poste, son
  périmètre et son cercle d'alerte posés sur le terrain, et remplace les objets
  suivis robot par robot par les *contacts* de la flotte : chaque personne une
  seule fois, dans sa couleur (rouge ennemi, vert allié, orange en cours
  d'identification), avec une marque estompée là où un contact a été perdu de
  vue. La liste sous la mini-carte et l'alerte en haut de page en découlent.
- **Réinitialiser** demande un second clic dans les trois secondes.

### Visualisation sémantique

Dans le Python qui exécute le serveur, installer les dépendances et les poids une fois depuis la racine du dépôt.

```sh
python -m pip install 'onnxruntime>=1.20,<2' 'Pillow>=10'
python tools/install_semantic_model.py
```

Ouvrir **Visualisation sémantique** sur la machine du visualiseur. Chaque caméra RGB affiche son masque indexé. Les couleurs de la légende correspondent aux mêmes classes dans le nuage et l’export PLY conserve leur identifiant dans `classification`. Les démos LiDAR intégrées ne fournissent pas d’images RGB.

Le serveur charge SegFormer-B0 à la première prédiction. Seules les requêtes `POST /api/semantic` de la vue active lancent une inférence. Changer de vue ou masquer la page arrête les nouvelles demandes. Un calcul déjà lancé peut finir. Les images restent sur la machine. [Modèle SegFormer-B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) · [Poids ONNX](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512)

La caméra peut afficher son masque avant l’arrivée du LiDAR. Pour colorer un point, il faut une calibration, une transformation vers le repère optique et une image à moins de 120 ms du scan. Les points hors champ gardent la couleur de fond du nuage. Si plusieurs retours tombent sur un pixel, le plus proche reçoit la classe. La carte conserve l’observation la plus proche par voxel de 5 cm.
