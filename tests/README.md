# tests

```bash
python3 -m unittest discover -s tests -t .     # tout, environ une minute
python3 -m unittest tests.test_explore         # une suite
python3 -m unittest tests.test_cache.CacheTests.test_window_is_bounded_in_seconds
```

À lancer depuis la racine, après avoir compilé `perception/native.so`
(`./run_local.sh` le fait ; sinon la commande `g++` est dans ce script).

| Suite | Ce qu'elle vérifie |
|---|---|
| `test_cache.py` | Votes dynamiques : visibilité, occultation, absence de retour, fenêtre glissante en secondes et en scans, décision gardée hors fenêtre, filtres de scintillement et de voisinage, noyau angulaire natif contre sa référence Python |
| `test_sources.py` | Le scan remis par une source : retours manquants et retours sur le robot lui-même (`min_range_m`) écartés |
| `test_stage.py` | La méthode du rapport : normales, cas de visibilité A à D, pondération, sol et toit, disparition d'un objet |
| `test_elevation.py` | Carte d'élévation, correction du sol par le terrain établi, sol qui ne monte pas sous ce qui passe et redescend dès que le vrai sol est revu, sol isolé qui attend, sol de la vue locale, végétation basse, suivi d'objets |
| `test_consistency.py` | Recalage d'un scan sur la carte, correction d'un saut de repère, scan aberrant isolé, carte reconstruite quand rien ne s'accroche, carte d'un robot recalée sur celle d'un autre |
| `test_floor.py` | Le sol d'un hall (`floor.py`) : plan du sol trouvé sous un capteur qui penche, hauteur de montage mesurée, refus sans sol, sur un plateau de table ou sur une seule ligne ; scan posé à plat sans changer de place ni de cap ; sans sol, l'axe du robot ; reflets sous le sol écartés, marge qui grandit avec la distance ; retours hors de portée écartés ; dans le worker : sol à la hauteur 0 quelle que soit l'odométrie, scan sans sol sur le calage précédent, pose entre deux scans sur le même calage, nouvelle carte recalée, rien ne change sans le réglage |
| `test_reconnect.py` | Robot Zenoh dont le routeur ne répondait pas : routeur qui écoute ou non, un seul d'une liste suffit, adresse illisible laissée à Zenoh ; seuls les robots Zenoh sans source attendent, prêts quand leur routeur répond |
| `test_narrow.py` | Passages étroits (`pass_radius_m`) : les deux distances sur la carte, jamais de destination dans un passage étroit, le contrôle du rectangle du châssis, ce qui est gardé autour du robot (vu à l'approche) ; en simulation : porte de 1 m franchie au milieu et dans l'axe sans contact, sortie en marche arrière d'une allée de 1 m, mur longé puis quitté sans le toucher, et mêmes ordres qu'avant en terrain dégagé |
| `test_step.py` | Petits déplacements à la main : avancer, reculer, tourner, enchaîner, s'arrêter devant un obstacle, refus ; un robot explore seul, les autres restent |
| `test_assistant.py` | L'assistant face à un faux serveur OpenAI : la clé ne sort pas de la machine (réglages, `.env`), modèles triés, une phrase devient des ordres, refus rapportés au modèle, transcription et synthèse |
| `test_explore.py` | Plus court chemin, classes de la carte de traversabilité, frontières et zones, vue de chaque robot (une trace de la carte commune ne l'arrête pas, ce qui se tient là maintenant l'arrête, ce que ses scans ne voient pas vient de la carte commune), évidences d'obstacle (ce qui passe n'entre pas dans la carte commune, ce qui reste y entre, un mur touché un scan sur quatre ne s'use pas, un mur vu en enfilade n'est pas effacé par le rayon qui le frôle, ce qui est parti s'efface quand les scans voient à travers l'un après l'autre, durées justes sur une horloge qui compte depuis 1970, la vue locale oublie), avis des robots sur une même colonne (ce qu'un robot voit debout est sur la carte tant qu'il le voit, le souvenir d'un coup d'œil n'efface pas ce qu'un autre a établi, celui qui voit la place vide ensuite est cru), partage entre deux robots, ordre donné à la main (contourner un mur jusqu'au point, s'approcher au plus près d'un point inaccessible, abandonner, rendre le robot à la flotte), évidence d'obstacle qui s'efface |
| `test_car.py` | Robot voiture : arcs, trajets qui respectent le rayon de braquage et restent sur le terrain libre, sortie d'un cul-de-sac en marche arrière, conduite sans rotation à l'arrêt, arrêt hors trajet, obstacle cherché dans le sens de la marche |
| `test_car_orders.py` | Robot voiture envoyé à un point à la main : contourner un mur jusqu'au point et y rester, nouveau trajet pour un autre point, pour une autre cellule ou après un ordre annulé, abandon quand aucune manœuvre n'y mène |
| `test_camera.py` | Caméra : un point projeté dans l'image, avec la distorsion des Axis et sans repli au bord ; les vrais fichiers de calibration du Patrol (un point du sol 5 m devant le robot tombe dans l'image de la caméra avant, près de sa colonne du milieu) ; `camera_info` vide ou d'un autre modèle refusé ; images demandées seulement après une requête, retard des images, repère ou date qui ne correspondent pas, JPEG décodé seulement pour les couleurs, image d'une autre taille que la calibration ; carte de couleurs par voxel |
| `test_zenoh_clocks.py` | Deux robots du même nom sur des routeurs reliés (le Scout d'Isaac Sim et le vrai) : chaque scan placé avec les transformations de sa propre horloge, statiques comprises ; la pose de l'un ne tient pas celle de l'autre pour fraîche |
| `test_shared_command.py` | Une clé de commande écoutée par deux robots (`cmd_vel_alone`) : le robot simulé retenu dès qu'une pose du robot réel arrive sous ses clés, seul un arrêt part pendant ce temps, rien de supposé avant son premier scan ni sans ses propres poses, et il le dit puis repart une fois seul |
| `test_fast_drive.py` | Un robot rapide vise plus loin sur son trajet (`lookahead_s`) : 2 m à 2,5 m/s, inchangé jusqu'à 1,5 m/s |
| `test_viewer_dies.py` | Ce qui doit tenir quand le programme meurt ou reconstruit une carte en conduisant : le sol sous le robot lu sous le verrou de sa carte (il attend la reconstruction), l'homme mort hors du groupe de processus du visualiseur |
| `test_sectors.py` | Secteurs : rien ne compte dans ce qui est connu, l'importance d'un point clé décroît avec la distance, ce qui est vu ne compte plus, un point clé identifié cesse d'attirer ; à trajet égal le robot prend la zone qui compte le plus, et pas à n'importe quelle distance ; aucune frontière dans une zone connue ; le monde de la Démo 3 (départs libres, mur franchi par ses deux portes seulement, personne ne traverse un mur, carte de la base) |
| `test_zenoh_camera.py` | Caméra d'un robot Zenoh : décodage des messages image et calibration (avec ou sans distorsion), pose de la caméra lue une fois dans les transformations |
| `test_semantic.py` | Vue sémantique : masque et classes reportées sur les points, une inférence par requête, seconde requête qui n'attend pas, carte remise à zéro, raison donnée quand rien n'est classé ; PNG du masque ; nuage réduit et compacté pour une autre machine ; avec onnxruntime et les poids (sautés sinon) : une vraie inférence, jamais deux à la fois |
| `test_watch.py` | Surveillance : deux robots, un seul contact ; allié par sa balise, ennemi après observation ; ni les robots ni les objets bas ou immobiles ; contact perdu puis oublié ; alerte ; la forêt de la démo 2 (chemins libres, simulateur rapide identique au lent, houppiers jamais pris pour du sol) ; rondes |

`test_consistency.py` simule de vrais scans dans la petite cour de la démo et dure
environ une minute à lui seul.

`reference.py` contient des versions Python simples de code natif, pour comparer.
