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
| `test_stage.py` | La méthode du rapport : normales, cas de visibilité A à D, pondération, sol et toit, disparition d'un objet |
| `test_elevation.py` | Carte d'élévation, correction du sol par le terrain établi, végétation basse, suivi d'objets |
| `test_consistency.py` | Recalage d'un scan sur la carte, correction d'un saut de repère, scan aberrant isolé, carte reconstruite quand rien ne s'accroche, carte d'un robot recalée sur celle d'un autre |
| `test_explore.py` | Plus court chemin, classes de la carte de traversabilité, frontières et zones, partage entre deux robots, ordre donné à la main (contourner un mur jusqu'au point, s'approcher au plus près d'un point inaccessible, abandonner, rendre le robot à la flotte), évidence d'obstacle qui s'efface |
| `test_camera.py` | Décodage des messages image et calibration, projection sténopé, carte de couleurs |
| `test_watch.py` | Surveillance : deux robots, un seul contact ; allié par sa balise, ennemi après observation ; ni les robots ni les objets bas ou immobiles ; contact perdu puis oublié ; alerte ; la forêt de la démo 2 (chemins libres, simulateur rapide identique au lent, houppiers jamais pris pour du sol) ; rondes |

`reference.py` contient des versions Python simples de code natif, pour comparer.
`test_consistency.py` simule de vrais scans dans la petite cour de la démo et dure
environ une minute à lui seul.
