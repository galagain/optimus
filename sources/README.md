# sources — d'où viennent les scans

Une source reçoit les scans d'un robot et connaît ses repères. Le reste du
programme ne sait pas d'où ils viennent.

| Fichier | Rôle |
|---|---|
| `base.py` | Ce que toute source remet au reste : `Scan`, `TransformUnavailable` |
| `zenoh_source.py` | Robot distant, publié par un `zenoh-bridge-ros2dds` |
| `ros_source.py` | Robot reçu par ROS 2 local (CycloneDDS), dans un conteneur : `start.sh`, ou le service `optimus` du Patrol |
| `demo_source.py` | Robot simulé de la démo, et le monde qu'il partage avec les autres |
| `synthetic_lidar.py` | Le simulateur de LiDAR : scènes, lancer de rayons, étiquettes exactes |

## Le contrat d'une source

- Elle appelle `worker.receive(Scan(...))` à chaque scan. Les points restent dans
  le repère du capteur.
- Elle répond à `lookup(repère cible, repère source, instant)` par la rotation et la
  translation entre deux repères à cet instant, ou lève `TransformUnavailable` si
  la pose n'est pas encore connue.
- Si elle peut conduire son robot : `can_command`, `command(vitesse avant, lacet)`
  et `latest_pose()`. Sans cela, le robot est en lecture seule.

`"source"` dans la configuration du robot choisit laquelle : `ros` (défaut),
`zenoh` ou `demo`. Une source injoignable laisse son robot dans la liste, avec la
raison ; les autres continuent. Un robot Zenoh dont le routeur ne répondait pas à
l'ouverture de la scène est redemandé toutes les 5 secondes (`viewer/reconnect.py`) :
un simulateur ou un robot démarré après le visualiseur rejoint la scène tout seul, les
cartes des robots déjà là sont gardées. Rien n'est refait tant qu'un robot de la scène
roule sur ordre du visualiseur.

## Zenoh (`zenoh_source.py`)

Le pont transmet les messages ROS 2 tels quels (CDR) : les quelques types utiles
(PointCloud2, TFMessage, Odometry, Twist, Image, CameraInfo) sont décodés
directement, sans ROS ni Docker.

```json
{ "id": "sim-a2", "source": "zenoh", "endpoint": "tcp/192.168.1.107:7447",
  "key_prefix": "a2", "topic": "point_cloud", "odom_topic": "odom",
  "tf_topic": "tf", "tf_static_topic": "/tf_static",
  "frame": "world", "base_frame": "a2/base_link",
  "cmd_vel_topic": "cmd_vel", "explore": true }
```

- `key_prefix` est l'espace de noms du robot : `a2` → `a2/point_cloud`. Un
  topic écrit avec `/` en tête (`/tf_static`) est commun à la flotte.
- Chaque robot a son propre arbre de transformations ; la pose à l'instant du scan
  y est interpolée. `tf_static` est demandé avec son historique, sinon un abonné
  tardif ne le reçoit jamais.
- Si l'horloge du robot recule de plus d'une seconde, le simulateur a redémarré :
  la carte du robot est remise à zéro.
- `cmd_vel_topic` rend le robot commandable (`geometry_msgs/Twist`).
- `cmd_vel_alone` ne le commande que tant qu'aucun robot du même nom ne se fait
  entendre (voir « Une clé de commande, deux robots »).
- `"camera": true` cherche une caméra sous `camera_topic` (`rgb`) et
  `camera_info_topic` (`camera_info`). Option éteinte par défaut : voir
  [perception/README.md](../perception/README.md), « Caméra ».

**La simulation Isaac** (état du 3 décembre 2026) : deux robots, `scout/…` et
`a2/…` (un quadrupède Unitree A2, gabarit `unitree_a2` ; seul son LiDAR avant,
`a2/point_cloud`, est lu, pas `a2/point_cloud_rear`), un repère commun `world` dans
le `tf_static` global, des nuages à environ 5 Hz. Elle tourne à 0,2 × le temps réel
(0,16 mesuré le 3 décembre 2026 sur `clock`) et **garde la dernière commande de
vitesse reçue**. Les vitesses de `robots.json` sont celles du robot dans la
simulation : à l'écran il avance six fois moins vite (1,5 m/s demandé, 0,23 m/s
vu), d'où des vitesses au maximum de ce que chaque robot simulé tient, mesuré par
paliers ce jour-là sur son odométrie (`speed_mps` de chaque robot, `turn_rps` 2,0) :

| robot | demandé | obtenu en ligne droite | tenue |
|---|---|---|---|
| Scout | 1,5 / 2,0 / 2,5 m/s | 1,49 / 2,00 / 2,49 m/s | inclinaison max 12° / 14° / 15° |
| Scout | 3,0 m/s | — | cabré à 64°, retombé sur ses roues : trop |
| A2 | 1,5 / 2,0 m/s | 1,3 / 1,25 m/s | sa marche plafonne à 1,3 m/s |

D'où 2,5 m/s pour le Scout (2,0 laisse plus de marge sur terrain bosselé) et 1,5
pour l'A2. En exploration, virages et pivots compris, cela fait 1,25 m/s de moyenne
pour le Scout (0,21 à l'écran) et 0,85 pour l'A2 (0,15). Le Scout simulé a le gabarit `scout_2` sans ses passages
étroits (`"pass_radius_m": null` dans son entrée) : leur conduite est plafonnée à
0,25 m/s, soit 0,04 m/s à l'écran, et il y passait plus d'une minute d'affilée.
Retirer cette ligne pour répéter les passages étroits en simulation. Sa configuration change parfois
(adresse, noms de repères, topics routés) : en cas de robot muet, lister les topics
du pont avant de chercher ailleurs — jamais avec un abonnement à `**`, qui tire
aussi les images. Simulation ouverte mais à l'arrêt, ses clés restent déclarées et
seules ses transformations statiques arrivent — ni `clock`, ni odométrie, ni nuage
(constaté le 3 décembre) : les robots restent « En attente du LiDAR » jusqu'à ce
qu'elle joue. Un Patrol y a été annoncé le 3 décembre : `robots.json` le prévoit
(`sim-patrol`, en lecture seule) sous `patrol/…`, sur le modèle des deux autres
(`patrol/point_cloud`, `patrol/odom`, `patrol/tf`, `patrol/tf_static`, repère
`patrol/base_link`). Ce jour-là le routeur ne publiait aucune clé pour lui : noms à
confirmer quand il publiera (`@/*/router/publisher/**` les liste sans rien tirer).

**Une clé de commande, deux robots.** L'espace de noms du Scout simulé est celui du
Scout physique, et le routeur de la simulation et le pont du Scout physique sont
reliés (`@/*/router`, dans l'espace d'administration de l'un, liste l'autre parmi
ses sessions) : une commande publiée sur `scout/cmd_vel` pour le robot simulé arrive
aussi au robot physique dès que son pilote de base tourne, et il roulerait dans le
hall sur un trajet calculé pour la simulation. Les robots de la simulation portent
donc `"cmd_vel_alone": true` (`ZenohSource.withheld`) : un tel robot n'est pas
commandé tant que l'autre robot du même nom se fait entendre.

- Il se fait entendre par ses poses : des messages d'une autre horloge sous les
  propres clés de pose du robot (`scout/odom`, `scout/tf`). Le pilote de base du
  Scout physique (`scout_base_node`, le nœud qui écoute `/scout/cmd_vel`) publie les
  deux tant qu'il tourne. Constaté le 3 décembre 2026, pilote arrêté : plus rien de
  daté sur ces deux clés (l'odométrie du lidar passe par `tf` et
  `scout/rko_lio/odom`).
- Entendu depuis moins de 5 s : aucun mouvement ne part. Seul un arrêt (vitesses
  nulles) passe, pour finir le mouvement en cours ; le robot affiche « Commandes
  retenues — un robot du même nom est en marche », ses zones vont aux autres, et il
  repart de lui-même 5 s après le dernier message de l'autre. Chaque changement fait
  une ligne dans le journal.
- Avant le premier scan (l'horloge du robot n'est pas connue) ou sans ses propres
  poses depuis 2 s (rien ne dit que ces clés sont reçues) : rien n'est supposé,
  aucun mouvement non plus.

Limites. Un mouvement peut encore partir entre le démarrage du pilote de l'autre
robot et l'arrivée de sa première pose (quelques dizaines de millisecondes). Et la
détection repose sur ce que publie ce pilote : avant de donner `cmd_vel_topic` à un
autre robot simulé qui a un jumeau physique, vérifier que le pilote du jumeau publie
son odométrie ou ses transformations sous les mêmes clés. La scène IRL n'a pas
l'option : commandé depuis son propre routeur, le Scout physique entraîne le Scout
simulé, sans risque pour personne.

**Ne pas interroger un routeur en boucle.** Une première version demandait quatre
fois par seconde au routeur de la simulation qui écoutait la clé
(`@/<routeur>/router/subscriber/scout/cmd_vel`, dans son espace d'administration :
la réponse dit bien si le pont de l'autre robot écoute). Le 3 décembre 2026, quelques
secondes après l'ouverture de la scène avec ce code, ce routeur s'est figé : port
ouvert, plus aucune session acceptée, plus de données, jusqu'à sa relance. Une
question ponctuelle à l'espace d'administration reste sans danger apparent (des
dizaines ce jour-là) ; rien de périodique, et rien pendant qu'une scène s'ouvre.

**Deux robots du même nom, deux horloges.** Reliés, les deux Scout publient sous les
mêmes clés : `scout/tf` et `scout/odom` (le lien `scout/odom → scout/base_link` de
chacun) et `tf_static` (la hauteur du lidar : 0,446 m dans la simulation, 0 sur le
robot ; l'origine de l'odométrie dans `world`). Le simulateur date ses messages en
secondes depuis son lancement, le robot à l'heure réelle : la source Zenoh garde un
arbre de transformations par horloge, et un scan n'est placé qu'avec les
transformations de la sienne (`TransformBuffer`, `wall_clock`). Sans cela, constaté
le 3 décembre 2026 : le Scout simulé restait sur « scout/odom → scout/base_link :
pose trop ancienne » (les poses réelles, datées 1,8 milliard de secondes, masquaient
les siennes, datées 50 s), et la transformation statique arrivée en dernier déplaçait
le nuage de l'autre robot. Les images d'une caméra sont triées de la même façon, et
une pose ne reste « fraîche » que par les messages de sa propre horloge. Les robots
de la simulation lisent en plus leurs transformations statiques sous leur propre clé
(`scout/tf_static`, `a2/tf_static`), que seul le simulateur publie.

**Robots physiques** (`robots.irl.json`). Le Scout publie sous `scout/…` : le nuage
de l'Ouster (`scout/ouster/points`, repère `os_lidar`), deux odométries du même
lien `odom → base_link` — celle des roues (`scout/tf`, `scout/odom`) et celle du
LiDAR-inertiel rko_lio (`tf` global, `scout/rko_lio/odom`) — et un `tf_static`
global. La configuration ne lit que la seconde (`"tf_topic": "/tf"`,
`"odom_topic": "rko_lio/odom"`) : mélanger les deux ferait trembler la carte.
`"min_range_m": 0.7` (valable pour toute source) écarte les retours à moins de
70 cm du capteur : l'Ouster voit le châssis et le mât du robot (près de 3 000
points par scan, tous à moins de 0,6 m), qui encerclaient le robot d'obstacles
sur la carte d'exploration. Son odométrie penche et flotte, et le sol du hall brille :
`level_floor`, `below_floor_m` et `max_range_m` posent chaque scan sur le sol et
écartent les reflets et les retours fantômes (README à la racine, « Le Scout »).
`reset_topic` (`rko_lio/reset_count`) efface la carte quand l'odométrie repart de
zéro, comme en ROS. `endpoint` peut être une liste de routeurs à essayer : ceux du réseau sont reliés
entre eux, et leurs adresses changent. Les commandes partent sur `scout/cmd_vel` (le robot écoute aussi
`scout/cmd_vel_stamped`) ; sans `cmd_vel_topic`, rien n'est publié vers le robot.

## ROS 2 (`ros_source.py`)

Importé seulement si un robot l'utilise, donc seulement dans un conteneur ROS :
`start.sh`, ou le service `optimus` du Patrol (`ros2_ws/docker/robot/compose.yaml` du
dépôt du Patrol, réglages dans `robots.patrol.json`). Un nœud `optimus` pour tous les
robots ROS.

```json
{ "id": "patrol", "topic": "velodyne_points", "frame": "odom", "base_frame": "base_link",
  "cmd_vel_topic": "nav_vel", "explore": true, "steering": "ackermann" }
```

- **Entrées** : le nuage (`sensor_msgs/PointCloud2`, repère du capteur) et `tf`. La pose
  à l'instant de chaque scan vient de `frame` → `base_frame` et de `base_frame` → repère
  du nuage : sur le Patrol, `odom` → `base_link` publié par RKO-LIO, et le lidar monté à
  l'envers décrit par l'URDF. Rien d'autre n'est lu.
- **Heure de chaque point** : avec `"deskew": true`, le champ `point_time_field` du nuage
  est lu aussi (`time` par défaut, en secondes, celui du pilote Velodyne, qui date le
  nuage à la fin du tour : ses points vont de −0,1 s à 0 ; un Ouster : `t`, en
  nanosecondes, `"point_time_unit_s": 1e-9`, nuage daté au début du tour). Le worker
  place chaque point avec la pose du capteur à son instant (`deskewed` dans
  `viewer/stream_worker.py`). Un nuage sans ce champ est gardé tel quel.
- **Commande** : avec `cmd_vel_topic`, le robot est commandable
  (`geometry_msgs/Twist`). Sur le Patrol c'est `nav_vel`, l'entrée « navigation » de
  twist_mux : la manette et la page du téléphone passent devant, et l'entrée tombe après
  0,5 s de silence. Rien n'est publié tant que l'exploration ne conduit pas le robot.
- **Pose la plus récente** : lue dans `tf` dix fois par seconde, en conduite ou non ;
  son âge est le temps réel écoulé depuis que l'odométrie a parlé. Au-delà de 2 s, le
  robot s'arrête (« Position perdue »).
- **Caméra** (option, `"camera"` dans la configuration du robot), pour la vue
  sémantique. `image_topic` (`sensor_msgs/CompressedImage`, JPEG) et `info_topic`
  (`sensor_msgs/CameraInfo`) ne sont écoutés que pendant qu'une page les demande : le
  nœud crée les deux abonnements à la première demande et les détruit 15 s après la
  dernière (une image du Patrol pèse 100 à 200 ko, et il en vient jusqu'à 25 par
  seconde). Abonnements « best effort », 5 images en file : mieux vaut une image
  perdue qu'une image en retard. La position de la caméra par rapport au lidar est
  lue une fois, au démarrage, dans le fichier `lidar_calibration` du dossier
  `config/calibration/` (ou de `PATROL_CALIBRATION_DIR`) : `tf` ne contient pas les
  repères des caméras du Patrol. Un `camera_info` vide, ou d'un autre modèle que
  `plumb_bob`, est refusé : aucune valeur n'est inventée. Fichier de calibration
  introuvable : le robot reste sans caméra (« caméra indisponible » dans le journal)
  et le reste marche.
- `reset_topic` (`std_msgs/UInt32`, option) : un compteur de remises à zéro de
  l'odométrie ; la carte du robot est effacée quand il change.
- `ROBOT_NAME` (variable d'environnement) : l'espace de noms ROS du robot, comme dans
  les fichiers de lancement du Patrol ; les topics relatifs et `tf` passent sous
  `/<ROBOT_NAME>`.
- Le topic du nuage se change sans toucher au fichier, par un renommage ROS : c'est ce
  que fait `OPTIMUS_CLOUD` dans le service Docker (`bev/velodyne_points` sur le second
  Orin). De même pour les deux topics de la caméra : `OPTIMUS_CAMERAS` (`bev/cameras`
  sur le second Orin, où le service `bev_cameras` les publie).

## La démo (`demo_source.py`, `synthetic_lidar.py`)

`synthetic_lidar.py` simule un LiDAR tournant à 32 nappes dans une scène faite d'un
terrain (une fonction de hauteur), de boîtes, de cylindres, de feuillages poreux et
d'objets mobiles. Chaque point porte sa vraie étiquette, ce qui sert à mesurer la
détection (`tools/evaluate_detection.py`).

`demo_source.py` en fait des robots :

- **Le monde** (`World`) est partagé par tous les robots de la démo. Piétons et
  voitures (`Patrol`) y suivent des circuits fermés à virages réguliers, sans jamais
  sauter ; ils s'arrêtent quand un robot est sur leur chemin, puis repartent.
  Chaque robot voit les autres robots et ne peut pas les traverser.
- **Quatre mondes**, choisis par `"scene"` sur les robots :
  - `campus` (défaut, démo 1) : un quartier de 90 × 60 m avec six bâtiments, une
    avenue et son rond-point, quatre rues, un périphérique, deux voitures et
    quatre piétons ;
  - `camp` (démo 2) : une tente dans une clairière, au milieu d'une forêt ouverte
    — 520 arbres, 70 rochers, 14 troncs couchés jusqu'à 95 m, aucun mur. Deux
    personnes du bivouac (la Sentinelle, l'Éclaireur) et trois étrangers y font
    chacun leur ronde. Les arbres sont semés au hasard (graine fixe), jamais sur
    un chemin ni dans la clairière, et assez espacés pour qu'un robot passe ;
  - `front` (démo 3) : 112 × 60 m clos d'un mur. À l'ouest de x = −8, la base de
    l'équipe (deux bâtiments, un magasin, des véhicules garés, une sentinelle). À
    l'est, 26 m de terrain ouvert (rochers, épaves, murets), puis un mur du nord au
    sud que seules deux portes de 6 m laissent franchir (y = 16 et y = −17), et
    derrière lui deux rues qui se croisent en (40, 0), trois pâtés de maisons et un
    dépôt clos dont la cour s'ouvre au sud. Deux personnes à pied et un véhicule y
    circulent ;
  - `yard` : une cour de 64 × 22 m, gardée pour les tests.
- **Ce que l'équipe connaît déjà** : `World.survey(zones, cell)` donne la carte
  d'une zone comme si l'équipe y était passée — le sol et ce qui ne bouge pas (murs,
  troncs, véhicules garés), au format des colonnes d'un robot. L'exploration s'en
  sert pour les zones `known` de ses secteurs
  ([exploration/README.md](../exploration/README.md), « Secteurs »).
- **Balises** : les personnes du bivouac portent une balise ; `World.badges()` donne
  leur position, et `DemoSource.badges()` la transmet. C'est ce qui permet à la
  surveillance de les reconnaître ([surveillance/README.md](../surveillance/README.md)).
- **Cadence** : `"rate_hz"` scans par seconde (5 par défaut ; 4 dans la forêt, pour
  garder de la marge quand la carte dépasse le million de points).
- **Les robots** obéissent aux commandes de vitesse (`"drive": true`, modèle
  unicycle, arrêtés par les murs) à partir de `"start": [x, y, cap en degrés]`.
  Une commande vieille d'une demi-seconde est abandonnée.
- **Robot voiture** : avec `"steering": "ackermann"`, le robot bouge comme le Patrol
  (`car_motion`) : l'angle de braquage est borné (`full_lock_radius_m`), et sans
  vitesse il ne tourne pas. Les trois robots de `robots.demo.car.json` sont réglés ainsi.

**Vitesse.** Un scan simulé coûtait 115 ms dans le quartier ; il en coûte 15, et
23 dans la forêt, si bien que les trois LiDAR tournent à leurs 5 scans par
seconde. Deux raccourcis, activés par scène (`Scene(slope=…, cull=True)`), qui ne
changent pas la géométrie (vérifié par un test) :

- chaque objet n'est essayé que contre les rayons qui pointent vers lui (une
  fenêtre d'azimut), et seulement s'il est à portée ;
- un rayon qui est à une hauteur *h* au-dessus d'un terrain de pente bornée ne
  peut pas toucher le sol avant une distance connue : il la franchit d'un coup au
  lieu d'avancer par pas de 20 cm.

Sans ces deux réglages, une scène est lancée comme avant, au point près : les
séquences étiquetées de `tools/evaluate_detection.py` n'ont pas bougé.
