# Adaptation de stage.pdf au site local

Source : `stage.pdf`, « Détection d’objets dynamiques sur données LiDAR »,
39 pages PDF. Les pages indiquées ci-dessous sont les numéros imprimés dans le
rapport (la page PDF correspondante est décalée de +1).

**Mise à jour :** ce document décrit l'analyse du rapport et la première
adaptation. L'architecture en service est désormais celle de `CACHE_DIRECT.md` :
scans complets, calcul parallèle, carte 5 cm, cache de prédiction 20 cm sur
30 scans. Les anciennes limites de 10 000 points, 60 000 voxels et 12 scans
mentionnées ci-dessous sont conservées ici comme historique, et ne sont plus actives.

## Méthode identifiée et implémentée

### Sol — §3.2, pages 13–18 et §4.2, pages 26–27

- PCA par point sur ses 30 voisins les plus proches, avec cKDTree.
- Candidature au sol si `abs(nz) > abs(nx) + abs(ny)` (équation 1).
- Coordonnées sphériques centrées sur la position du LiDAR. Z reste aligné
  avec la verticale du repère d'odométrie pour comparer les hauteurs.
- 360 secteurs de 1°, ordonnés par distance radiale croissante.
- 20 anneaux de populations égales, ordonnés par azimut croissant.
- Algorithme 2 : plusieurs références aléatoires, parcours dans les deux sens,
  renouvellement de la référence après 1 m si le point est accepté.
- Contrôle `asin((z-zref)/distance) < 5°`. **Angle signé**, conformément au
  pseudo-code du PDF : ce n'est pas le seuil absolu de 15° de notre version précédente.
- Vote majoritaire strict dans chaque groupe ; intersection des décisions
  radiales et circulaires. Réapplication du filtrage sur les candidats restants
  pendant 5 passes, comme dans la figure 34.

Précisions d'implémentation nécessaires : le PDF laisse `imax` paramétrique ;
5 tirages sont utilisés ici par groupe et par passe, avec graine pseudo-aléatoire
fixe pour rendre les résultats reproductibles. Chaque sens de parcours redémarre
sur la référence choisie ; celle-ci est votée une seule fois. La comparaison d'un
point avec lui-même utilise un angle nul pour éviter 0/0. Les groupes de moins de
3 points et les voisinages PCA dégénérés sont laissés hors sol. Aucune graine de
sol autour du robot ni plan global RANSAC n'est utilisé dans cette version.

### Carte — §3.3, pages 18–19

- Transformation de chaque scan dans le repère commun avec les TF au timestamp
  du scan, puis transformation de recalage propre à chaque robot.
- Voxels de 10 cm ; pour chaque nouveau voxel, un point réel du scan est choisi
  au plus près du centroïde des points de ce voxel dans le scan.
- Une carte et un historique distincts par robot évitent de mélanger leurs votes.

### Dynamique — §3.4, pages 19–24

- Image de profondeur sphérique : azimut 0,5°, colatitude 1° ; garder le retour
  le plus proche dans chaque pixel. **L'ensemble des points valides du scan reçu**
  est utilisé pour cette image, avant la décimation destinée à l'affichage/PCA.
- Reprojection des points de carte hors sol dans chaque repère capteur.
- A : écart de profondeur ≤ 0,5 m → preuve statique.
- B : point de carte derrière le retour → occultation, aucun vote.
- C : point de carte devant le retour de plus de 0,5 m → preuve dynamique.
- D : absence de retour → aucune preuve, jamais assimilée à de l'espace libre.
- Anti-aliasing 3×3 : A prioritaire ; dynamique uniquement si les comparaisons
  renseignées sont C, sans A ni B. Les voisins doivent avoir une profondeur à
  moins de 1 m de celle du pixel central ; sans pixel central, aucun vote.
  L'azimut est circulaire, la colatitude n'est pas rebouclée.
- Poids 1 jusqu'à 10 m, décroissance linéaire jusqu'à 0 à 80 m (équation 7).
- Ratio `cd / (cd + cs)` ; dynamique si strictement supérieur à **0,25**.
  Le §3.4 introduit 0,5, mais le rapport retient finalement 0,25 en page 32.

## Adaptations pour le direct et différences avec l'expérience du stage

La piste d'un horizon de frames passé est explicitement proposée au §6, page 36.
Ici, l'horizon est de **12 scans traités**, incluant le scan courant ; ce n'est
pas une durée fixe. Les nouveaux voxels sont aussi comparés aux scans précédents
conservés. Les votes antérieurs à cet horizon expirent. Une classification
statique/dynamique exige **3 scans apportant une preuve** ; avant, le point est
indéterminé. Ce minimum de confiance est ajouté pour le direct, absent du rapport.

Les limites de calcul sont 10 000 points pour la PCA et l'affichage par scan,
60 000 voxels par robot. Les voxels les moins récemment observés sont évincés de
la mémoire lorsque la limite est atteinte. Le représentant d'un voxel déjà connu
est conservé pour que les votes concernent le même point physique : il n'est pas
recalculé à partir du centroïde de toute l'acquisition comme dans le traitement
hors ligne. La classification du sol est rafraîchie par les observations récentes.

Les poses disponibles proviennent de RKO-LIO ; le site ne lance pas un SLAM
Exwayz, n'ajoute pas de fermeture de boucle et ne redresse pas les scans pendant
leur acquisition (deskew). La dérive de pose ou la distorsion pendant un mouvement
rapide peut produire de faux votes dynamiques. Un reset explicite de l'odométrie
réinitialise uniquement la carte et les votes en mémoire du visualiseur.

La classification est attachée aux représentants des voxels et projetée sur les
points affichés par appartenance au voxel. Elle n'est pas réinjectée par recherche
du plus proche voisin dans un enregistrement complet haute résolution. Il ne
s'agit donc pas d'une reproduction des scores SemanticKITTI du rapport.

Le résultat est une **segmentation temporelle de points de carte**, y compris les
traces d'objets disparus, et non une estimation instantanée de vitesse, une classe
sémantique ou un suivi d'instances avec boîtes. Le tracking figure dans les travaux
futurs du rapport. Un objet immobile puis déplacé peut changer de classification.

## Interface et réglages

« Sol / mouvement » : vert = sol ; bleu = statique ; rouge = dynamique ; gris =
indéterminé. Les modes Hauteur et Par robot restent disponibles. Les surlignages
sol/dynamique et leur masquage sont indépendants. Les classes de la carte restent
visibles quand le flux est ancien, avec une opacité réduite ; elles décrivent
alors les observations passées.

Dans `robots.json` : `ground_angle_deg: 5`, `ground_passes: 5`,
`ground_repetitions: 5`, `dynamic_ratio: 0.25`. Redémarrer seulement
`calvin-lidar-viewer` après modification.

Export PLY : coordonnées, RGB, `ground`, `classification` (0 indéterminé,
1 sol, 2 statique, 3 dynamique). Le masquage du dynamique permet d'exporter
une carte filtrée ; la carte originale en mémoire n'est pas effacée par ce bouton.

## Fichiers et validation

- `stage_ground.py` : normales et contrôle angulaire croisé.
- `stage_motion.py` : profondeur, visibilité, voisinage et pondération.
- `stage_pipeline.py` : carte et historique de votes.
- `test_stage.py` : géométrie synthétique, visibilité A–D, occultation, absence
  de retour, voisinage, poids, compensation de pose, sol/toit et disparition
  temporelle d'un objet.
- `vendor/` : SciPy 1.14.1 pour Python 3.12 Linux ARM64, roue PyPI avec SHA-256
  vérifié à l'installation ; NumPy est fourni par l'image ROS existante.
- `before_stage/` : fichiers de l'interface et du serveur avant cette adaptation.
  Les anciennes méthodes `ground.py` et `ground_plane_previous.py` sont conservées.

```bash
docker exec calvin-lidar-viewer bash -lc 'cd /viewer; python3 test_stage.py'
```

La validation sur scènes synthétiques ne remplace pas une mesure annotée sur le
robot. Aucun mouvement de robot n'est commandé par ces tests ou par le site.
