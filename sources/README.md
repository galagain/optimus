# sources — d'où viennent les scans

Une source reçoit les scans d'un robot et connaît ses repères. Le reste du
programme ne sait pas d'où ils viennent.

| Fichier | Rôle |
|---|---|
| `base.py` | Ce que toute source remet au reste : `Scan`, `TransformUnavailable` |
| `zenoh_source.py` | Robot distant, publié par un `zenoh-bridge-ros2dds` |
| `ros_source.py` | Robot reçu par ROS 2 local (CycloneDDS), dans le conteneur |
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
raison ; les autres continuent.

## Zenoh (`zenoh_source.py`)

Le pont transmet les messages ROS 2 tels quels (CDR) : les quelques types utiles
(PointCloud2, TFMessage, Odometry, Twist, Image, CameraInfo) sont décodés
directement, sans ROS ni Docker.

```json
{ "id": "sim-husky", "source": "zenoh", "endpoint": "tcp/192.168.1.104:7447",
  "key_prefix": "husky", "topic": "point_cloud", "odom_topic": "odom",
  "tf_topic": "tf", "tf_static_topic": "/tf_static",
  "frame": "world", "base_frame": "husky/base_link",
  "cmd_vel_topic": "cmd_vel", "explore": true }
```

- `key_prefix` est l'espace de noms du robot : `husky` → `husky/point_cloud`. Un
  topic écrit avec `/` en tête (`/tf_static`) est commun à la flotte.
- Chaque robot a son propre arbre de transformations ; la pose à l'instant du scan
  y est interpolée. `tf_static` est demandé avec son historique, sinon un abonné
  tardif ne le reçoit jamais.
- Si l'horloge du robot recule de plus d'une seconde, le simulateur a redémarré :
  la carte du robot est remise à zéro.
- `cmd_vel_topic` rend le robot commandable (`geometry_msgs/Twist`).
- `"camera": true` cherche une caméra sous `camera_topic` (`rgb`) et
  `camera_info_topic` (`camera_info`). Option éteinte par défaut : voir
  [perception/README.md](../perception/README.md), « Caméra ».

**La simulation Isaac** (état de décembre 2026) : deux robots, `scout/…` et
`husky/…`, un repère commun `world` dans le `tf_static` global, des nuages à
environ 5 Hz. Elle tourne à 0,2 × le temps réel et **garde la dernière commande de
vitesse reçue**. Sa configuration change parfois (adresse, noms de repères, topics
routés) : en cas de robot muet, lister les topics du pont avant de chercher
ailleurs — jamais avec un abonnement à `**`, qui tire aussi les images.

## ROS 2 (`ros_source.py`)

Importé seulement si un robot l'utilise, donc seulement dans le conteneur lancé
par `start.sh`. Lecture seule : aucune commande ne passe par ROS dans ce programme.
`reset_topic` (compteur de remises à zéro de l'odométrie) efface la carte du robot
quand il change.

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
- **Deux mondes** : `campus` (défaut), un quartier de 90 × 60 m avec six bâtiments,
  une avenue et son rond-point, quatre rues, un périphérique, deux voitures et
  quatre piétons ; `yard`, une cour de 64 × 22 m, gardée pour les tests. Le choix
  se fait par `"scene"` sur les robots.
- **Les robots** obéissent aux commandes de vitesse (`"drive": true`, modèle
  unicycle, arrêtés par les murs) à partir de `"start": [x, y, cap en degrés]`.
  Une commande vieille d'une demi-seconde est abandonnée.

La simulation est limitée par le processeur : avec trois robots, chaque LiDAR
simulé tourne à 2,5–3 scans par seconde.
