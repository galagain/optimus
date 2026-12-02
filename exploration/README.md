# exploration — envoyer les robots voir ce qui n'a pas été vu

| Fichier | Rôle |
|---|---|
| `explore.py` | Carte de traversabilité, zones, répartition, trajets, conduite |
| `deadman.py` | Homme mort : arrête les robots si le programme meurt en conduisant |

Un `Explorer` pour toute la flotte, avec deux boucles : la **planification** (une
fois par seconde) et la **conduite** (dix fois par seconde).

## 1. La carte de traversabilité (`build_map`)

Une seule carte 2D, en cellules de 25 cm, reconstruite à chaque cycle à partir des
colonnes d'élévation de tous les robots recalés.

- **Fusion** : la hauteur du sol est la moyenne pondérée par le nombre
  d'observations. Pour l'évidence d'obstacle, c'est le robot qui a **regardé la
  colonne en dernier** qui compte : ce qu'un robot a vu il y a une minute ne tient
  pas contre ce qu'un autre voit maintenant, et le robot en retard efface son
  évidence périmée.
- **Exploré** : le sol y a été observé au moins deux fois, ou un robot y est passé.
  Les trous étroits entre deux anneaux du LiDAR sont comblés ; le disque aveugle
  sous le robot (2,6 m) est supposé libre.
- **Obstacle** : évidence d'au moins 3 (voir
  [perception/README.md](../perception/README.md)). **Pente** : terrain lissé à plus
  de `max_slope_deg` (22°) sur un mètre.
- **Libre** : exploré, à plus de `robot_radius_m + safety_m` (0,75 m) de tout
  obstacle. Le coût de passage monte près des obstacles et sur les pentes.
- **Frontière** : cellule libre au bord d'une zone inconnue d'au moins 3 m².

Deux règles évitent de tourner en rond :

- une cellule connue une fois le reste, même si son évidence d'obstacle s'efface
  (un feuillage ne redevient pas « à explorer ») ;
- ce qui est encore inconnu à moins de `inspect_radius_m` (3 m) d'un endroit où un
  robot est passé était à portée de son LiDAR : c'est inobservable (sous un
  houppier, derrière un tronc), pas une frontière.

## 2. Les tâches (`zones`, `assign`, `rounds`)

Les frontières sont découpées en **zones** d'environ `zone_m` (4 m). Chaque robot
reçoit la zone la moins coûteuse :

```
coût = trajet (m) − gain_weight × surface inconnue autour de la zone
     + rival_weight × (trajet − trajet du robot le plus proche de cette zone)
     − sticky_m si c'est la zone qu'il vise déjà
```

Une zone prise repousse les autres robots à moins de `separation_m` (6 m) : ils se
partagent le terrain au lieu de se suivre. Un robot garde le même point visé tant
que sa zone existe ; sans cela l'objectif change à chaque scan et le robot pivote
sur place. Une zone atteinte qui ne s'ouvre pas, ou dont le robot ne se rapproche
plus pendant `patience_s` (25 s de son horloge), est abandonnée.

**Rondes** (`"patrol": true`). Quand il ne reste plus de zone pour un robot, il
ne s'arrête pas : il fait des rondes. Le disque de rayon `radius_m` est découpé en
carrés de `sweep_cell_m` (6 m) ; un carré est *regardé* dès qu'un robot passe à
moins de `sweep_view_m` (12 m). Chaque robot sans zone vise le carré le plus
avantageux :

```
coût = trajet (m) − sweep_weight × secondes depuis le dernier regard (plafonné à sweep_max_s)
     + éloignement des points visés par les autres robots
     − sticky_m si c'est le carré qu'il vise déjà
```

Le robot change d'objectif dès que le carré a été regardé, sans s'y arrêter : il
balaye. Une zone à explorer qui apparaît (une frontière découverte en chemin)
reprend la priorité. Un carré que le robot n'arrive pas à approcher est laissé
pour un tour suivant.

**Ordre à la main** (`goto`, un robot choisi puis un clic sur la carte). Le robot
quitte le partage des zones et des rondes — les autres continuent sans lui — et
va à la cellule atteignable la plus proche du point demandé : le point lui-même
s'il est libre, sinon au plus près (au pied d'un mur, au bord de ce qui est
cartographié, et plus loin à mesure que la carte s'ouvre devant lui). Il s'arrête
à `goto_tolerance_m` (0,4 m) du point et y reste : l'ordre tient jusqu'à un autre
point, `release` (il reprend l'exploration, ou s'arrête si la flotte n'explore
pas), `start` (toute la flotte explore) ou `stop`. S'il ne s'en rapproche plus
pendant `patience_s`, il s'arrête là où il est. Un ordre vaut que la flotte
explore ou non, et se planifie tout de suite, sans attendre le cycle suivant.

## 3. Trajet et conduite

- **Trajet** : Dijkstra sur la carte de coût depuis la cellule du robot (les autres
  robots sont des disques interdits), puis suppression des coins inutiles.
- **Conduite** (`drive`) : poursuite pure. Le robot vise le point du trajet situé à
  `lookahead_m` (1,2 m), pivote sur place si l'écart de cap dépasse 0,9 rad, sinon
  avance à `speed_mps` en corrigeant, jusqu'à `turn_rps` de lacet.

Le robot s'arrête de lui-même quand :

- sa position n'arrive plus (2 s) ou son LiDAR se tait (6 s réelles, ou 1,5 s de
  son horloge) ;
- des retours du scan en direct se trouvent juste devant lui ; si cela dure, l'endroit
  est marqué et contourné ;
- un objet mobile passe à moins de 2,5 m (les robots de la flotte ne comptent pas :
  ils sont contournés) ;
- il n'avance plus, ou ne pivote plus, malgré la commande : il recule et marque
  l'endroit.

## 4. Sécurité

- Aucun mouvement sans `"explore": true` et un robot commandable, ni avant
  `start()` (bouton Explorer) ou `goto()` (un point donné à la main, pour ce robot
  seulement). `"autostart": true` — utilisé par la démo seulement — démarre dès que
  la première carte existe.
- Un robot à l'arrêt reçoit des zéros pendant une seconde et demie, puis plus rien :
  le programme ne parle qu'aux robots qu'il conduit, pour laisser la main à un autre
  contrôleur.
- **Le simulateur garde la dernière commande reçue** (mesuré : le robot continue de
  rouler quand on cesse d'émettre). `deadman.py` tourne dans un processus séparé,
  nourri par la boucle de conduite : si elle se tait plus de 1,5 s ou si le
  programme meurt pendant qu'il conduit, il envoie des vitesses nulles.
- `radius_m` borne l'exploration et les rondes autour du point de départ, ou de
  `origin` s'il est donné. Il ne borne pas un ordre donné à la main : c'est
  l'opérateur qui choisit le point, et le robot ne roule de toute façon que sur du
  terrain connu et libre.

## Réglages (`"exploration"` dans `robots.json`)

| Clé | Défaut | Rôle |
|---|---|---|
| `speed_mps`, `turn_rps` | 0,8 ; 0,8 | vitesse d'avance et de lacet maximales |
| `radius_m` | 60 | rayon maximal autour du départ |
| `origin` | départ du premier robot | centre de ce rayon, `[x, y]` |
| `patrol` | non | rondes une fois l'exploration finie |
| `sweep_cell_m`, `sweep_view_m` | 6 ; 12 | rondes : taille des carrés, distance à laquelle un carré est regardé |
| `sweep_weight`, `sweep_max_s` | 0,4 ; 300 | rondes : mètres de trajet que vaut une seconde sans regard, et plafond |
| `robot_radius_m`, `safety_m` | 0,6 ; 0,15 | cercle du robot et marge autour des obstacles |
| `max_slope_deg` | 22 | pente maximale |
| `zone_m`, `separation_m` | 4 ; 6 | taille des zones, distance entre objectifs |
| `inspect_radius_m` | 3 | rayon tenu pour inspecté autour du trajet |
| `patience_s` | 25 | temps sans progrès avant abandon d'une zone, ou d'un point donné à la main |
| `goto_tolerance_m` | 0,4 | distance à laquelle un robot envoyé à la main s'arrête de son point |
| `recheck_s` | 20 | période de comparaison des cartes entre robots |
| `autostart` | non | part sans attendre le bouton (démo) |

Les autres (`gain_weight`, `rival_weight`, `sticky_m`, `lookahead_m`…) sont
commentés dans `DEFAULTS`, en tête de `explore.py`.

## Ce qui a été observé

- Démo (`campus`, trois robots) : environ 4 100 m² explorés en deux minutes et demie.
- Simulation Isaac (deux robots) : l'enclos exploré à environ 1 200 m², chacun de
  son côté, cartes cohérentes entre elles.
