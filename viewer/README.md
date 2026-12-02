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
| `POST /api/explore` | `{"action": "start" \| "stop" \| "reset"}` |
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
- **Poste gardé.** Quand l'état contient `watch`, la page dessine le poste, son
  périmètre et son cercle d'alerte posés sur le terrain, et remplace les objets
  suivis robot par robot par les *contacts* de la flotte : chaque personne une
  seule fois, dans sa couleur (rouge ennemi, vert allié, orange en cours
  d'identification), avec une marque estompée là où un contact a été perdu de
  vue. La liste sous la mini-carte et l'alerte en haut de page en découlent.
- **Réinitialiser** demande un second clic dans les trois secondes.
