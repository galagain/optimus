# assistant/ — Optimus, l'assistant à qui l'on parle

Un bouton **Optimus** de la page ouvre une discussion : on parle (micro) ou on écrit,
un modèle de langage d'OpenAI comprend la demande, donne les ordres aux robots et
répond en une phrase, lue à voix haute si on le souhaite.

> « Optimus, fais avancer le scout d'un mètre » · « Lance le robot Alpha en
> exploration » · « Fais demi-tour à Bravo puis recule-le de 50 cm » · « Où sont les
> robots ? » · « Stop, arrête tout »

## Ce que l'assistant peut faire

Le modèle ne conduit rien lui-même : il appelle des outils, et chaque outil est un
ordre de l'exploration ([exploration/](../exploration/README.md)), avec les mêmes
limites et les mêmes sécurités que les boutons de la page.

| Outil | Ordre | Effet |
|---|---|---|
| `avancer(robot, distance_m)` | `Explorer.step` | Tout droit, 5 m au plus ; négatif : recule. S'arrête devant un obstacle vu par le LiDAR |
| `tourner(robot, angle_deg)` | `Explorer.step` | Sur place, positif à gauche. Refusé pour un robot voiture |
| `aller_a(robot, x, y)` | `Explorer.goto` | Comme un clic sur la carte : trajet planifié, le robot reste au point |
| `explorer(robot \| null)` | `Explorer.explore` / `start` | Un robot, ou toute la flotte |
| `arreter(robot \| null)` | `Explorer.park` / `stop` | Un robot, ou toute la flotte |
| `changer_scene(scene)` | `switch_scene` | Direct, IRL, démos |

Seuls les robots que le programme peut conduire (`"explore": true` et
`cmd_vel_topic` dans leur configuration) sont proposés au modèle ; les autres lui
sont décrits comme en lecture seule. À chaque message le modèle reçoit l'état de
la flotte (nom, position, cap, activité de chaque robot), ce qui lui permet aussi
de répondre aux questions. Deux déplacements demandés ensemble pour un même robot
s'exécutent l'un après l'autre.

**La touche Échap et le bouton Arrêter restent prioritaires** : ils arrêtent tout,
quoi que l'assistant ait lancé.

## Réglages

Le bouton ⚙ du panneau ouvre les réglages : la clé API, le modèle de conversation,
le modèle de transcription (votre voix), le modèle de synthèse et sa voix, et la
lecture à voix haute. Les listes sont celles des modèles auxquels la clé donne
accès (`GET /v1/models`).

La clé vient, dans l'ordre :

1. des réglages de la page, gardés dans `.env.assistant` à la racine (jamais
   versionné, lisible par son seul propriétaire) ;
2. sinon d'un fichier `.env` à la racine du projet ou dans le dossier au-dessus :
   une ligne `secret_key = sk-...` ou `OPENAI_API_KEY=sk-...`.

Elle n'est jamais renvoyée à la page (qui n'en voit que le début et la fin), et ne
peut être saisie que depuis la machine qui fait tourner le site.

Modèle de conversation par défaut : `gpt-6.2-sol`. La conversation passe par l'API
Responses d'OpenAI (`/v1/responses`) : les modèles récents n'acceptent les outils que
là. Le 3 décembre 2026, neuf ordres types essayés trois fois chacun ont donné le bon
appel d'outil 27 fois sur 27 avec `gpt-6.2-sol` et `gpt-4.1-mini`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `agent.py` | Réglages, état de la flotte donné au modèle, outils, boucle de conversation |
| `openai_client.py` | Les quatre appels à OpenAI (modèles, conversation par l'API Responses, transcription, synthèse), avec la bibliothèque standard ; nouvel essai quand OpenAI se dit surchargé |

Côté page : `viewer/web/assistant.js` ; routes `/api/assistant…` dans
[viewer/README.md](../viewer/README.md). Tests : `tests/test_assistant.py` (un faux
serveur OpenAI local, aucune clé nécessaire) et `tests/test_step.py`.

## Limites

- La voix passe par un bouton : un clic pour parler, un clic pour envoyer (30 s au
  plus). Pas de mot de réveil : « Optimus » n'est pas écouté en continu.
- Le micro du navigateur n'est disponible que sur `localhost` ou en HTTPS.
- Un ordre est lancé, l'assistant n'attend pas sa fin : « j'avance le scout », pas
  « le scout est arrivé ».
- Chaque message envoie à OpenAI le texte (ou l'enregistrement) et l'état de la
  flotte : noms, positions, activité des robots.
