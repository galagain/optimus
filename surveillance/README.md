# surveillance — garder un poste

| Fichier | Rôle |
|---|---|
| `watch.py` | Contacts de la flotte autour d'un poste : fusion, identification, alerte |

Le cas d'usage : un superviseur est au centre (le **poste**, une tente dans la
démo 2) ; trois robots font des rondes dans un rayon de 50 m autour de lui et lui
rapportent qui s'y promène. La page web est sa console.

Ce dossier ne conduit aucun robot : les rondes sont faites par l'exploration
([exploration/README.md](../exploration/README.md), « Rondes »). Il transforme ce
que les robots voient en une seule liste de personnes.

## 1. Des objets suivis aux contacts (`Contacts.update`)

Chaque robot suit déjà les objets mobiles qu'il voit
([perception/README.md](../perception/README.md), « Objets »), avec sa propre
numérotation et seulement tant qu'il les voit. Cinq fois par seconde, `Contacts`
réunit ces objets en **contacts**, un par personne :

1. **Tri.** Sont écartés : les robots de la flotte (chacun est vu en mouvement par
   les autres), ce qui dépasse la taille d'une personne (`max_footprint_m`,
   `max_height_m`), et, pour un nouveau contact, ce qui est trop bas
   (`min_height_m`) — un anneau du LiDAR qui glisse le long d'un tronc couché
   ressemble à un mouvement, mais reste au ras du sol.
2. **Fusion.** Un objet rejoint le contact le plus proche à moins de `gate_m`
   (2 m) de sa position prévue. Deux robots qui voient la même personne
   alimentent le même contact : sa position est leur moyenne, et la liste indique
   qui le voit.
3. **Mémoire.** Un contact que plus aucun robot ne voit reste `memory_s` (20 s) sur
   la carte, là où il a été vu pour la dernière fois, marqué « perdu de vue ». S'il
   reparaît près de là, c'est le même contact, pas un nouveau.
4. **Preuve de déplacement.** Un contact n'est montré qu'après s'être éloigné de
   `min_travel_m` (1 m) de l'endroit où il est apparu : un feuillage qui s'agite ne
   va nulle part.

## 2. Allié ou ennemi

**Un LiDAR seul ne peut pas le dire** : il mesure des formes, et un allié a la même
forme qu'un ennemi. L'identification repose donc sur une information extérieure :
les personnes du poste portent une **balise** qui donne leur position.

- Un contact qui reste à moins de `badge_m` (2 m) d'une balise est un **allié**
  (`ami`), au nom du porteur.
- Un contact observé pendant `identify_s` (1,5 s) sans aucune balise à proximité
  est un **ennemi** (`ennemi`).
- Entre les deux il est **inconnu** (`inconnu`), affiché « Identification… ».

La décision se fait sur un cumul (secondes près d'une balise, moins secondes loin
de toutes) : un ennemi qui croise un allié ne change pas de camp, et une balise
muette un instant ne fait pas d'un allié un ennemi.

Dans la démo, les balises viennent du monde simulé (`DemoSource.badges()`). Toute
source qui offre une méthode `badges()` → `[(nom, x, y)]` dans le repère commun est
prise en compte ; sans balise du tout, tout contact finit « ennemi », ce qui
revient à signaler toute présence.

## 3. Alerte et affichage

Chaque contact porte sa distance et sa direction (N, NE, E…) depuis le poste. Un
ennemi en vue à moins de `alert_m` (25 m) déclenche l'**alerte**, tenue
`alert_hold_s` (5 s) après qu'il a disparu.

`Watch` fait tourner cette logique sur les robots du serveur et prépare ce que la
page dessine : le poste, le périmètre (`radius_m`) et le cercle d'alerte, posés
sur le terrain connu des robots. Ces cercles sont calculés sur un fil d'exécution
à part : ils attendent les cartes des robots, et les contacts ne doivent pas
attendre avec eux.

## Réglages (`"surveillance"` dans le fichier de configuration)

La présence de ce bloc active la surveillance pour la scène.

| Clé | Défaut | Rôle |
|---|---|---|
| `post` | `[0, 0]` | position du poste dans le repère commun |
| `radius_m` | 50 | périmètre surveillé (affichage ; le rayon des rondes est `exploration.radius_m`) |
| `alert_m`, `alert_hold_s` | 25 ; 5 | cercle d'alerte, et tenue de l'alerte une fois l'ennemi perdu de vue |
| `badge_m` | 2 | distance à une balise pour être reconnu allié |
| `identify_s` | 1,5 | observation sans balise avant d'être dit ennemi |
| `gate_m` | 2 | distance de rattachement d'un objet à un contact |
| `memory_s` | 20 | durée de garde d'un contact perdu de vue |
| `still_s` | 8 | un contact immobile depuis ce temps n'est plus suivi tant qu'il ne rebouge pas |
| `max_footprint_m`, `max_height_m`, `min_height_m` | 1,6 ; 2,2 ; 0,8 | gabarit d'une personne |
| `min_travel_m` | 1 | déplacement avant affichage |

## Mesurer

```bash
python3 -m tools.evaluate_watch 300
```

joue la démo 2 sans navigateur et compare la surveillance à la vérité du monde
simulé, personne par personne.

## Limites

- **Portée.** Un LiDAR à 32 nappes ne met assez de points sur une personne pour la
  suivre que jusqu'à 12–15 m. C'est pour cela que les robots tournent : une
  personne n'est vue que lorsqu'un robot passe près d'elle, et « perdue de vue »
  le reste du temps.
- **Personnes immobiles.** Le suivi part des points *dynamiques* : quelqu'un qui ne
  bouge pas n'est pas un contact.
- **Identification.** Elle vaut ce que valent les balises ; rien ici ne reconnaît
  une personne à son apparence.
- **Poursuite.** Les robots ne suivent pas un contact : ils continuent leur ronde.
