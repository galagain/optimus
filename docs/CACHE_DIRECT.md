# Réception complète et prédiction sur cache spatial

**Mise à jour :** la fenêtre de 30 scans décrite ci-dessous est devenue une
fenêtre glissante en secondes (`history_seconds`, 10 s par défaut, plafonnée à
`history_max_scans`), et la dernière décision d'une cellule est conservée quand
elle sort de la fenêtre. Voir « Dynamique en temps réel » dans `README.md`.
La réception n'est plus liée à ROS : voir `zenoh_source.py` et `ros_source.py`.

## Ce qui a changé

Le visualiseur reçoit **chaque message ROS LiDAR**, conserve tous ses points XYZ
finis et lui attribue une classification. Il n'y a plus de décimation à 10 000
points, de période d'échantillonnage de 0,5 s ou de remplacement du scan en attente
par le plus récent. La carte n'est plus plafonnée à 60 000 voxels.

La fréquence matérielle et les éventuels filtrages du pilote LiDAR ne sont pas
modifiés. Les compteurs décrivent les messages reçus par ce visualiseur ; une
souscription DDS best-effort ne peut pas garantir l'absence de perte avant sa
callback. Les coordonnées NaN/Inf ne représentent pas des points affichables et
sont comptabilisées séparément.

## Réception, calcul, affichage

1. La callback ROS place immédiatement le message dans une file FIFO. La QoS DDS
   garde jusqu'à 256 messages ; la file applicative ne supprime pas de scans.
2. Un coordinateur attend les transformations TF **au timestamp du scan**. Les
   TF continuent d'arriver pendant les calculs. Le visualiseur préchauffe les
   processus de calcul et reçoit des TF avant de s'abonner au LiDAR.
3. Trois processus calculent le sol en parallèle sur les scans complets : PCA
   30 voisins, secteurs/anneaux et votes angulaires du rapport. Le noyau angulaire
   est compilé en C++ ; sa sortie est comparée à la version Python de référence.
4. Les résultats sont réintégrés dans leur ordre d'acquisition, dans un cache
   distinct par robot. Les votes de cache utilisent jusqu'à quatre threads C++.
5. Le navigateur reçoit les nuages binaires XYZ + classe (quatre float32 par
   point). Le scan courant est disponible à chaque résultat, la carte détaillée
   est publiée environ une fois par seconde. Le navigateur peut afficher moins
   d'images que le backend ne traite de scans ; **tous les scans alimentent la carte**.

Le panneau affiche les débits de réception/traitement, leurs compteurs cumulés,
les scans en cours/en attente et les erreurs. Une attente de 2–3 scans correspond
normalement au calcul parallèle, pas à une perte. Un retard qui croît continuellement
signale que la machine ne tient plus le débit. Il n'est pas masqué par un abandon
automatique des anciens scans.

Les erreurs TF après 4 secondes, les exceptions de calcul et les scans invalidés
par un reset de l'odométrie ont chacun leur compteur. Une coordonnée sans TF ne
peut pas être intégrée fidèlement ; elle n'est pas replacée avec une pose inventée.

## Deux résolutions, une seule réception complète

- **Carte détaillée : voxels de 5 cm.** Chaque voxel conserve un point réel du
  scan. Il s'agit d'une carte géométrique cumulée, pas de l'enregistrement brut
  de toutes les répétitions d'un même point.
- **Prédiction dynamique : cellules de 20 cm**, regroupées en tuiles de 8 m.
  Les points hors sol d'une même cellule partagent une preuve de mouvement.
  Les points de sol restent classés individuellement dans la géométrie fine.
- Rayon local de prédiction : **30 m** autour du LiDAR. Les points plus lointains
  restent dans le scan et dans la carte ; aucune preuve dynamique n'est inventée
  en dehors du cache observé.
- Une cellule n'est active que si elle a été observée durant les **30 derniers
  scans**. Les tuiles éloignées et les cellules froides ne sont pas parcourues
  lors du vote. Leur géométrie reste disponible pour la vue générale.
- Les nouvelles cellules hors sol, ou celles qui redeviennent actives, sont
  comparées aux images de profondeur du court historique. Pas besoin de relire
  ou de reprojeter toute la carte.
- Les preuves A/B/C/D, le filtre de profondeur du voisinage, la pondération par
  distance, le seuil de ratio 0,25 et le minimum de trois observations sont conservés.
  Les preuves expirent au-delà de 30 scans. Le statut indéterminé est conservateur.

L'expiration des cellules actives est indexée par scan, avec retrait explicite de
l'ensemble actif. Cela borne le travail de prédiction par les observations
récentes, plutôt que par la taille de toute la carte. La publication de la carte
complète parcourt encore sa géométrie, mais se fait séparément du calcul de prédiction.

Le regroupement à 20 cm est une adaptation de vitesse : des surfaces très proches
peuvent partager la même preuve dynamique. Le résultat n'est pas une vitesse
physique ni un tracking d'instances. La dérive d'odométrie/absence de deskew reste
une source possible de faux positifs.

## Configuration

Dans `robots.json` :

```json
{
  "ground_workers": 3,
  "robots": [{
    "voxel_m": 0.05,
    "prediction_voxel_m": 0.2,
    "cache_radius_m": 30,
    "ground_angle_deg": 5,
    "ground_passes": 5,
    "ground_repetitions": 5,
    "dynamic_ratio": 0.25
  }]
}
```

Conserver aussi les identifiants, topics, frames et recalages déjà présents dans
le fichier réel. Pour plusieurs robots, adapter le nombre de processus au débit
total et surveiller les compteurs ; les mesures de ce dossier concernent un robot.

`start.sh` compile `native.cpp` si nécessaire (g++, C++17, OpenMP), puis démarre
le conteneur séparé existant. Les sources Python et les dépendances restent dans
ce dossier. Aucune modification du pilote, des services de navigation ou du pont
Zenoh n'est nécessaire.

## Mémoire et sauvegardes

Le cache de prédiction actif a un horizon borné. La carte géométrique cumulée,
elle, grandit avec l'exploration, sans l'ancienne limite arbitraire de 60 000 points.
Elle utilise donc progressivement plus de RAM, de bande passante d'affichage et
de temps de publication. Elle n'est pas un stockage permanent sur disque ; utiliser
l'export PLY pour conserver une carte.

Les captures `map-before-*.bin` et leurs fichiers JSON ont été conservés avant les
redémarrages de mise au point. Le format binaire est N×4 float32 little-endian :
X, Y, Z, classe. Elles ne sont jamais rechargées automatiquement au démarrage
normal, car le repère d'odométrie peut avoir changé. L'option ponctuelle
`restore_geometry` permet de recharger une capture dans le même repère ; seules
la géométrie et les étiquettes de sol sont restaurées, les preuves temporelles
repartent à zéro. Le fichier de configuration livré ne force aucune restauration.

## Vérification

```bash
docker exec calvin-lidar-viewer bash -lc 'cd /viewer; python3 test_cache.py; python3 test_stage.py'
python3 validate_stream.py 60
```

- `test_cache.py` : 11 tests (visibilité, expiration, carte froide, partage sol/objet,
  absence de plafond de 60 000 points et équivalence du noyau angulaire).
- `test_stage.py` : 12 tests sur les principes du rapport.
- `stream-validation-90s.json` : mesure prolongée incluant la croissance de carte
  au-delà de 2,5 millions de points ; 900 scans reçus, zéro erreur TF/calcul/reset,
  les résultats et les scans encore en vol rendent compte de chaque entrée.
- `stream-validation.json` : dernière mesure du service final.
- `benchmark_large_cache.py` : charge une géométrie archivée de 1,5 million de
  points et teste la prédiction locale sans parcourir cette carte entière.

Les shaders WebGL ont été compilés et liés sur NVIDIA Thor via EGL/GLES.
Firefox headless n'active pas WebGL dans cet environnement : les interactions et
l'export sont donc aussi vérifiés avec le rendu logiciel à tampon de profondeur.

### Mesure finale du service livré

Sur 60,014 s : 599 nouvelles réceptions, 600 scans traités (un scan déjà en vol
au début a été résorbé), 9 490 279 points traités, zéro erreur TF/calcul/reset,
zéro point non fini. La file passe de 3 à 2 scans en cours : toutes les entrées
sont comptabilisées. Débit traité : 9,998 scans/s. Délai médian depuis la réception
ROS jusqu'à la classification : 194,24 ms ; calcul de cache médian : 15,99 ms.
La carte atteint 5 770 597 points, pour 9 851 cellules consultées dans la prédiction
locale au dernier échantillon. Ce sont des mesures sur cette scène et cette
machine, pas une garantie pour un nombre arbitraire de robots ou de points.

La vérification navigateur finale a affiché plus de 6,3 millions de points,
exercé rotation/déplacement/masquage et vérifié l'export PLY du scan complet.
