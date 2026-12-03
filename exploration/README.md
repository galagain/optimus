# exploration — envoyer les robots voir ce qui n'a pas été vu

| Fichier | Rôle |
|---|---|
| `explore.py` | Carte de traversabilité, zones, répartition, trajets, conduite |
| `car_planner.py` | Trajets d'un robot voiture : rayon de braquage, marche arrière (Hybrid A*) |
| `car.py` | Conduite d'un robot voiture le long de ces trajets |
| `deadman.py` | Homme mort : arrête les robots si le programme meurt en conduisant |

Un `Explorer` pour toute la flotte, avec deux boucles : la **planification** (une
fois par seconde) et la **conduite** (dix fois par seconde).

## 1. Deux cartes : la carte commune (`build_map`) et la vue de chaque robot (`local_view`)

Deux questions, deux cartes.

**Où aller ?** La **carte commune**, celle de toute la flotte, qui s'accumule et
se garde : elle dit ce qui est exploré, où sont les frontières, et par où passer
loin du robot. Elle ne retient que **ce qui reste** : le sol, et ce qui s'est tenu
au même endroit deux secondes ([perception/README.md](../perception/README.md), § 2).
Ce qu'un robot voit tenir quelque part y figure aussi **tant qu'il le voit**
(`standing_s`, 3 s après le dernier retour) : un mur est sur la carte au premier
regard, une voiture qui passe y traîne trois secondes de sillage, puis plus rien.

**Où puis-je rouler maintenant ?** La **vue du robot** : dans un rayon de
`local_radius_m` (10 m) autour de lui, ce que disent ses `local_scans` (15) derniers
scans, et eux seuls.

- Ce qui s'y tient compte **tout de suite**, quoi que ce soit (mobile ou non,
  autre robot compris), dès que deux de ces scans l'ont touché.
- Là où deux de ces scans ont vu le sol et aucun n'a rien trouvé dessus, **il n'y a
  rien** pour le robot, même si la carte commune en a gardé une trace : rien ne
  s'y accumule.
- Les pentes viennent du sol vu par ces scans, là où ils en ont vu assez.
- Ailleurs (sous le robot, derrière un mur, endroit à peine entrevu), et au-delà du
  rayon, la vue est la carte commune : un muret trop bas et trop proche pour le
  lidar reste là où il a été vu de loin, et un mur dont on voit le pied à chaque
  scan mais la façade un scan sur trois reste un mur.

Le trajet de chaque robot est cherché sur sa vue ; la page affiche la carte commune
avec, autour de chaque robot, sa vue. `"local_radius_m": 0` revient à une seule
carte.

Jusqu'au 3 décembre 2026 il n'y avait qu'une carte pour les deux questions. Chaque
retour de tout ce qui était passé y était écrit, et n'en était effacé que si un
robot revoyait le sol au même endroit. Mesuré sur la démo 1 (`tools/evaluate_exploration.py`,
7 min, trois robots) : 100 à 380 faux obstacles et 130 à 300 fausses pentes en
permanence, presque tous sur le trajet des voitures et des piétons ; les routes se
bordaient d'obstacles qui n'existaient pas et les robots n'avaient plus où aller.

### La carte commune

Une carte 2D, en cellules de 25 cm, reconstruite à chaque cycle à partir des
colonnes d'élévation de tous les robots recalés.

- **Fusion** : la hauteur du sol est la moyenne pondérée par le nombre
  d'observations. Pour l'évidence d'obstacle, c'est le robot qui a **regardé la
  colonne en dernier et qui a un avis** qui compte : ce qu'un robot a vu il y a une
  minute ne tient pas contre ce qu'un autre voit maintenant, et le robot en retard
  efface son évidence périmée. Un robot a un avis quand quelque chose est là pour
  lui (resté, ou vu à l'instant) ou quand il voit qu'il n'y a rien ; le simple
  souvenir d'un objet entrevu n'efface pas ce qu'un autre a établi.
- **Exploré** : le sol y a été observé au moins deux fois, ou un robot y est passé.
  Les trous étroits entre deux anneaux du LiDAR sont comblés ; le disque aveugle
  sous le robot (2,6 m) est supposé libre.
- **Obstacle** : évidence d'au moins 3 (voir
  [perception/README.md](../perception/README.md)). **Pente** : terrain lissé à plus
  de `max_slope_deg` (22°) sur un mètre.
- **Libre** : exploré, à plus de `robot_radius_m + safety_m` (0,75 m) de tout
  obstacle. Le coût de passage monte près des obstacles et sur les pentes.
- **Un robot, sa carte** : obstacles, pentes, marge et coût dépendent du gabarit du robot
  (`robot_body` ; `bodies.json` et la section « Gabarits » du README principal). Le sol,
  l'exploré et les zones inconnues sont communs ; chaque gabarit a sa vue
  (`grid.views`), et les frontières de la carte sont celles de tous les gabarits : une zone
  que seul le quadrupède atteint (sous des tables) lui revient. Distances en cases de
  25 cm, mesurées de centre à centre : dans une allée droite, une marge de 0,55 m ou de
  0,70 m demande les mêmes trois cases libres de chaque côté du milieu ; entre des
  obstacles isolés, la plus petite ouvre des passages.
- **Passage étroit** (gabarit avec `pass_radius_m` : le Scout). Un robot plus long que
  large a besoin de `robot_radius_m + safety_m` pour pivoter (0,65 m pour le Scout : sa
  demi-diagonale et sa marge), mais de bien moins pour longer une table en ligne droite.
  Les cases entre `pass_radius_m + safety_m` (0,50 m) et cette distance sont libres mais
  **étroites** : chères (16 à 24 fois une case dégagée, le plus cher au plus serré), donc
  prises quand le détour est long ou qu'il n'y a pas d'autre chemin, et jamais choisies
  comme destination ni comme frontière. Dans la page elles ont la couleur du terrain
  libre ; la « marge » grise est ce qui reste, à moins de 0,50 m d'un obstacle. Sur
  l'enregistrement du Scout en mouvement dans le hall (3 déc. 2026, entre des tables et
  des personnes), le terrain libre passe de 57 à 81 m² et celui que le robot peut
  atteindre depuis sa dernière position de 6,6 à 17,7 m².
- **Autour du robot.** La carte est effacée à chaque plan dans un disque autour de
  chaque robot (`robot_radius_m` + 0,35 m) : ce qui s'y trouve est son propre corps, ou
  la marque de quelqu'un venu se tenir près de lui, que son LiDAR ne peut plus regarder
  (celui du Scout ne voit rien à moins de 0,7 m, et le sol qu'à partir de 1 m). Pour un
  robot à passages étroits, ce disque effacerait aussi les montants de la porte qu'il
  franchit : il y garde ce qui **restait déjà là quand il s'en est approché**
  (`seen_on_approach`), pas ce qui y apparaît ensuite. Là où il démarre, rien n'a été vu
  à l'approche : le disque est vide, comme avant. Ce que son châssis a recouvert en
  roulant est effacé dans tous les cas.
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

**Ordres pour un seul robot** (donnés par l'assistant, [assistant/](../assistant/README.md)).
`park(robot)` l'arrête où il est, quoi que fassent les autres ; `explore(robot)` le met
en exploration (si la flotte n'explorait pas, les autres restent à l'arrêt) ;
`step(robot, distance_m, turn_deg)` lui fait faire un petit déplacement depuis où il est :
la rotation d'abord, puis la ligne droite (négative : en marche arrière), 5 m et 360° au
plus, à 0,4 m/s au plus. Ce déplacement se mesure sur l'odométrie du robot et n'est pas
planifié sur la carte : seul le scan en direct l'arrête devant un obstacle, et il est
abandonné s'il n'a pas pu finir en 45 s. Avec `then`, il s'ajoute à la suite de celui en
cours. Un robot voiture ne tourne pas sur place : la rotation lui est refusée. Après un
`step` ou un `park`, le robot attend un ordre (« À l'arrêt — attend un ordre »).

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

Un robot voiture y va par un trajet de `car_planner.py`, comme vers une zone (§ 4) :
le trajet finit à 0,5 m de la cellule visée, la tolérance de ce planificateur. Une
différence : il est recalculé dès que la cellule visée change (pour une zone, quand
elle a bougé de plus de 1 m). Il est arrivé quand il est à `goto_tolerance_m` + 0,15 m
de la cellule, ou quand il a parcouru ce trajet jusqu'au bout : une voiture ne peut
pas se décaler de côté pour gagner les derniers centimètres. Si aucune manœuvre n'y
mène sur la carte du moment, il attend (« Aucune manœuvre possible ») que la carte
s'ouvre, jusqu'à `patience_s`.

### Secteurs : ce qui est connu, ce qui reste à identifier, ce qui compte le plus (`sectors.py`)

Tout le terrain d'une mission ne se vaut pas. `"sectors"`, dans le bloc
`"exploration"` d'une scène, le dit avec trois sortes de zones (`rect` ou `circle`,
dans le repère commun) :

| `kind` | Sens | Effet |
|---|---|---|
| `known` | l'équipe y est déjà passée | rien n'y est à explorer : aucune frontière n'y naît |
| `unknown` | à identifier, `priority` (1 par défaut) | son terrain a cette importance tant qu'aucun robot ne l'a vu |
| `key` | point clé : une porte, un carrefour, une enceinte | importance `priority` dedans, et autour d'elle la même qui décroît jusqu'à `pull_m` (40 m) : le terrain qui mène à une porte compte parce qu'il y mène |

De là vient un nombre par mètre carré, son **importance** : 0 dans une zone connue
et partout où un robot a déjà regardé, sinon la plus forte des valeurs ci-dessus.
Chaque zone de frontière reçoit l'importance de ce qu'elle révélerait (la plus forte
à moins de 3 m d'elle), et le coût ci-dessus devient :

```
coût = … − priority_m × importance de la zone          (priority_m : 25 m par point)
```

Un point clé est **identifié** quand `identified` (80 %) de sa surface a été vue ; il
cesse alors d'attirer. L'intérieur d'un bâtiment vu de tous les côtés compte comme vu
(`hole_m2`). La page reçoit les mêmes nombres (`GET /api/explore/importance`) : ce
qui est dessiné est ce sur quoi les robots décident.

**La carte de ce qui est connu.** Une zone `known` sans carte, c'est seulement « rien
à explorer ici » : les robots n'y verraient pas leur chemin au-delà de la portée de
leur LiDAR. L'explorateur demande donc cette carte à la première source qui sait la
donner (`survey`) et la joint aux colonnes des robots, en premier : ce qu'un robot
voit maintenant l'emporte. Un monde de démo connaît son propre sol
(`World.survey`) ; pour de vrais robots il faudrait la carte d'une session
précédente, ce qui n'est pas fait.

**Mesuré sur la Démo 3** (3 déc. 2026, un essai de chaque, trois robots à 1,2 m/s) :
les deux portes identifiées à 42 et 44 s avec l'importance, 46 et 52 s sans
(`priority_m: 0`) ; le carrefour à 84 s contre 94 ; le dépôt à 124 s contre 140. Le
gain est modeste parce que ce monde mène de toute façon aux portes : ce sont les
seuls passages.

## 3. Trajet et conduite

- **Trajet** : Dijkstra sur la carte de coût depuis la cellule du robot (les autres
  robots sont des disques interdits), puis suppression des coins inutiles.
- **Conduite** (`drive`) : poursuite pure. Le robot vise le point du trajet situé à
  `lookahead_m` (1,2 m), pivote sur place si l'écart de cap dépasse 0,9 rad, sinon
  avance à `speed_mps` en corrigeant, jusqu'à `turn_rps` de lacet. Un robot rapide
  vise plus loin : au moins `lookahead_s` (0,8 s) de trajet à sa vitesse, soit 2 m à
  2,5 m/s ; jusqu'à 1,5 m/s rien ne change. Chaque robot peut avoir sa propre
  vitesse (`speed_mps` dans son entrée de `robots.json`).
- **Passages étroits** (gabarit avec `pass_radius_m`). Le trajet franchit un passage
  étroit sur **une seule ligne droite** : celle qui reste le plus loin de ses bords
  (`narrow_line`), commencée 1 m avant et finie 1 m après, là où le robot a la place de
  tourner. Dès qu'un obstacle se trouve à moins de 0,67 m du robot ou de ses 2 prochains
  mètres de trajet (ce que balaie un coin du châssis quand il pivote), la conduite
  change (`narrow_command`) : 0,25 m/s au plus, le point visé est pris sur le trajet lui-même
  à 0,6 m (aucun coin coupé), le robot s'aligne à 0,15 rad avant d'avancer et ne pivote
  que si son rectangle (0,93 × 0,70 m) en a la place sur la carte. Sinon il avance vers
  son trajet — ou recule vers lui s'il est derrière : il ressort en marche arrière d'une
  allée où il ne peut pas se retourner — en braquant autant que son rectangle le permet.
  Chaque ordre y est vérifié en déplaçant le rectangle sur la carte du plan pendant une
  seconde (`command_clear`). Aligné et sans place devant : l'endroit est marqué, le trajet
  refait. Ni pivot ni déplacement possible : il attend, « bloqué », sans rien marquer.
  **Ailleurs, la conduite est exactement celle d'un robot sans passages étroits** (un
  test compare les ordres un à un). Vérifié en simulation et sur des enregistrements
  rejoués, pas encore conduit sur le Scout réel : à surveiller de près la première fois.

Le robot s'arrête de lui-même quand :

- sa position n'arrive plus (2 s) ou son LiDAR se tait (6 s réelles, ou 1,5 s de
  son horloge) ;
- des retours du scan en direct se trouvent juste devant lui ; si cela dure, l'endroit
  est marqué et contourné ;
- un objet mobile passe à moins de 2,5 m (les robots de la flotte ne comptent pas :
  ils sont contournés). `giveway_min_height_m` (0 ; 0,9 pour le Patrol) écarte les objets
  plus bas : en roulant, 24 seulement des 200 objets « mobiles » du Patrol avaient la
  taille d'une personne, les autres étaient des choses immobiles dont le contour bougeait.
  Ce qui est vraiment sur son chemin l'arrête toujours (retours du scan juste devant) ;
- il n'avance plus, ou ne pivote plus, malgré la commande : il recule et marque
  l'endroit.

## 4. Robots voiture (`"steering": "ackermann"`) : le Patrol

Le trajet et la conduite du § 3 supposent un robot qui pivote sur place. Le Patrol
(AgileX Hunter 2.0) ne le peut pas, et son pilote de châssis lit une vitesse de lacet
sans vitesse d'avance comme un angle de braquage à l'arrêt : les roues tourneraient et
le robot ne bougerait jamais. Pour un robot marqué `"steering": "ackermann"`, les zones
et la carte restent les mêmes ; le trajet et la conduite changent.

**Trajet** (`car_planner.py`). Une recherche Hybrid A* sur la carte de coût : l'état est
la pose de l'essieu arrière (x, y, cap), et depuis une pose le robot peut parcourir un
arc de 0,5 m, en avant ou en arrière, tout droit ou braqué à fond d'un côté
(`turn_radius_m`). Reculer coûte 2,5 fois plus cher qu'avancer et chaque changement de
sens vaut 3 m : le robot ne recule que quand c'est la sortie. Le guide de la recherche
est la distance de chaque cellule à l'objectif, obstacles compris (le Dijkstra natif,
lancé depuis l'objectif) : elle suit donc le trajet de la grille là où une voiture
passe, et ne cherche que là où il faut manœuvrer. Le corps du robot est vérifié comme
ailleurs : un cercle autour de son milieu, `axle_to_centre_m` devant l'essieu.

- Un trajet est gardé tant qu'il mène à l'objectif sur du terrain libre ; il n'est
  recalculé que si l'objectif bouge de plus d'un mètre, si un obstacle apparaît dessus
  ou si le robot s'en écarte. Sans cela le plan changerait à chaque seconde.
- Un robot arrêté trop près d'un obstacle peut repartir : les cellules à moins de
  1,5 m de lui, seulement « trop proches » d'un obstacle, lui sont ouvertes à coût fort.
- Aucune manœuvre trouvée (15 000 poses essayées au plus, environ 1 s sur un Orin) : la
  zone est abandonnée, comme une zone qu'on n'arrive pas à approcher.

**Conduite** (`car.py`). Le trajet est une suite d'arcs, chacun avec son sens de
marche. Le robot suit l'arc sur lequel il se trouve : la courbure de l'arc, corrigée
par l'écart latéral de l'essieu arrière et par l'écart de cap. La commande est toujours
(vitesse, vitesse × courbure), jamais une rotation à l'arrêt. Au bout d'une branche il
s'arrête une demi-seconde, puis repart dans l'autre sens. Viser un point devant
(poursuite pure) ne suffit pas ici : dans un demi-tour en trois temps les branches font
un mètre, et c'est le cap au bout de chacune qui compte.

Les arrêts du § 3 valent aussi, avec deux différences :

- ce qui gêne est cherché dans le sens de la marche, donc derrière le robot quand il
  recule ;
- un robot coincé ne recule pas à l'aveugle : l'endroit est marqué, son trajet
  abandonné, et le suivant part d'où il est, en arrière si c'est la sortie.

Réglages, sur le robot dans `robots.json` :

| Clé | Défaut | Rôle |
|---|---|---|
| `steering` | (aucun) | `"ackermann"` : robot voiture |
| `turn_radius_m` | 1,6 | rayon de braquage des trajets, au centre de l'essieu arrière |
| `full_lock_radius_m` | `turn_radius_m` | le plus petit rayon que fait le châssis (1,31 m pour le Hunter 2.0) : la marge entre les deux sert aux corrections |
| `axle_to_centre_m` | 0,325 | distance de l'essieu arrière au milieu du robot. La pose que reçoit l'exploration est celle du milieu : sur le Patrol, dont le `base_link` est sous l'essieu arrière, `base_to_centre_m` fait le décalage à l'entrée |
| `reverse_speed_mps` | 0,25 | vitesse en marche arrière |
| `body_circles_m` | un cercle, au milieu | centres des cercles qui couvrent le corps, en mètres devant l'essieu arrière (Patrol : −0,02, 0,21, 0,44 et 0,67). Chaque pose d'un trajet doit avoir tous ses cercles sur des cellules libres |

`body_radius_m` (gabarit du robot, 0,40 pour le Patrol) est le rayon de ces
cercles : la carte tient alors les obstacles à `body_radius_m` + `safety_m` (0,45 m pour
le Patrol : 0,40 + 0,05 depuis le 3 déc. 2026 ; 0,50 m avec les 0,10 m du gabarit
`hunter_2`, en retirant `safety_m` de son entrée dans `robots.patrol.json`) au
lieu de `robot_radius_m` + `safety_m` (0,90 m). Un seul cercle autour du milieu d'un robot
long de 0,98 m et large de 0,745 m demande 0,9 m de chaque côté : dans l'allée de 2 m où le
Patrol se trouvait le 2 décembre 2026, aucune zone à explorer n'était atteignable (4 m² de
terrain libre autour de lui) ; avec 0,70 m, 15 m² et les deux bouts de l'allée. Quatre
cercles de 0,40 m couvrent le châssis roues droites (vérifié par un test) ; à fond de
braquage le coin d'une roue avant dépasse de 5 cm (0,449 m de l'axe), pris sur `safety_m` :
avec 0,05 m il ne reste alors aucune marge à cet endroit. Les trois cercles de 0,45 m
d'avant couvraient les roues braquées et tenaient les obstacles à 0,55 m : l'allée la plus
étroite que le planificateur franchit (simulée, cases de 12,5 cm) passe de 1,25 m à 1,0 m
entre obstacles, et sur la carte réelle du hall le terrain atteignable de 65 à 81 m². `robot_radius_m` garde ses autres usages : terrain parcouru, longueur
du couloir surveillé devant le robot, distance entre robots ; la largeur de ce couloir est
`width_m` / 2 + `safety_m` quand `width_m` est donné.
Réglage de robots voiture seulement : un robot qui tourne sur place suit le plus court
chemin de la grille, pensé pour un seul cercle.

Limites connues : le corps est un cercle, pas un rectangle ; les trajets sont faits
d'arcs à braquage nul ou maximal, sans transition (à 0,4 m/s le braquage a le temps de
suivre) ; rien n'a encore roulé sur le vrai robot.

## 5. Sécurité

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
  programme meurt pendant qu'il conduit, il envoie des vitesses nulles aux robots
  commandés par Zenoh. Il se place dans son propre groupe de processus : launchd,
  systemd ou un Ctrl-C terminent tout le groupe d'un programme qui meurt, et l'homme
  mort avec lui avant qu'il ait freiné (vu le 3 déc. 2026 : visualiseur lancé par
  launchd, planté pendant une conduite, le Scout simulé a continué à 2,4 m/s sur sa
  dernière commande).
- **La carte d'un robot ne se lit que sous son verrou** (`worker.cache_lock`) : une
  carte reconstruite (« carte incohérente — reconstruite ») est d'abord fermée, et
  lire une carte fermée fait tomber tout le programme (« mutex lock failed »). La
  conduite passe par `ground_under()` pour la hauteur du sol sous le robot.
- **Le Patrol** (ROS) : si le programme meurt en conduisant, `nav_vel` se tait,
  twist_mux lâche l'entrée après 0,5 s et le châssis s'arrête.
- `radius_m` borne l'exploration et les rondes autour du point de départ, ou de
  `origin` s'il est donné. Il ne borne pas un ordre donné à la main : c'est
  l'opérateur qui choisit le point, et le robot ne roule de toute façon que sur du
  terrain connu et libre.

## Réglages (`"exploration"` dans `robots.json`)

| Clé | Défaut | Rôle |
|---|---|---|
| `speed_mps`, `turn_rps` | 0,8 ; 0,8 | vitesse d'avance et de lacet maximales (`turn_rps` : robots qui pivotent seulement) |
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
| `local_scans`, `local_radius_m` | 15 ; 10 | vue de chaque robot : nombre de ses derniers scans qui la font, et rayon autour de lui ; rayon 0 : la carte commune seule |
| `standing_s` | 3 | carte commune : ce qu'un robot a vu tenir quelque part y figure ce temps-là après son dernier retour ; ensuite seul ce qui est resté 2 s est gardé |
| `recheck_s` | 20 | période de comparaison des cartes entre robots |
| `autostart` | non | part sans attendre le bouton (démo) |
| `sectors` | aucun | zones connues, à identifier et points clés (« Secteurs ») : `{"front": ligne, "areas": [...], "pull_m": 40, "identified": 0.8}` |
| `priority_m` | 25 | mètres de trajet que vaut un point d'importance d'une zone ; 0 : l'importance ne joue pas |

Les autres (`gain_weight`, `rival_weight`, `sticky_m`, `lookahead_m`…) sont
commentés dans `DEFAULTS`, en tête de `explore.py`.

## Ce qui a été observé

Avant les robots voiture :

- Démo (`campus`, trois robots) : environ 4 100 m² explorés en deux minutes et demie.
- Simulation Isaac (deux robots) : l'enclos exploré à environ 1 200 m², chacun de
  son côté, cartes cohérentes entre elles.

Robots voiture, tout en simulation, le 2 décembre 2026 :

- `robots.demo.car.json` (`campus`, trois robots voiture à 0,5 m/s) : les 4 200 m² explorés en
  4 min 20 s, sans robot coincé ni zone abandonnée faute de manœuvre. 181 recherches de
  trajet, 6 ms en général et 350 ms au pire sur un PC, 4 trajets avec une marche arrière.
- Un robot voiture seul dans la cour (`yard`) : 1 130 m² en 2 min 40 s.
- Un faux Patrol sur ROS (nuage 16 nappes d'un lidar monté à l'envers, `tf`, commandes
  reçues sur `nav_vel`, modèle du Hunter) : 45 m parcourus en 2 min 30 s, une marche
  arrière, jamais hors trajet.
- Avec les robots d'origine (qui pivotent, 1,2 m/s), la démo 1 explorait environ
  4 100 m² en deux minutes et demie.
