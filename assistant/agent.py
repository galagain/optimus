"""Optimus, the assistant one talks to: a language model (OpenAI) that turns a sentence
into orders for the robots — "Optimus, fais avancer le scout d'un mètre", "lance Alpha
en exploration" — and answers in a sentence.

The model never drives anything itself: it calls the tools below, each of which is one
order of the exploration (exploration/explore.py), with the same limits and the same
safeties as the buttons of the page. A robot the page may not drive, the assistant may
not drive either.

The settings (API key, models, voice) are kept in a file of this machine that is never
versioned (`.env.assistant`, readable by its owner only); the key is never sent back to
the page. Without a key in the settings, the one of a `.env` file is used: a line
`secret_key = sk-...` (or `OPENAI_API_KEY=...`) in the project folder or the one above.
"""
import json
import math
import os
import threading

from assistant import openai_client

DEFAULTS = dict(key='', chat_model='gpt-6.2-sol', stt_model='gpt-4o-mini-transcribe', tts_model='gpt-4o-mini-tts',
                voice='alloy', speak=True, language='fr', base_url='')
VOICES = ('alloy', 'ash', 'ballad', 'coral', 'echo', 'fable', 'nova', 'onyx', 'sage', 'shimmer', 'verse')
ROUNDS_MOST = 6          # tool rounds in one answer
HISTORY_MOST = 12        # earlier messages of the conversation given back to the model

PROMPT = """Tu es Optimus, l'assistant vocal d'une flotte de robots terrestres équipés de LiDAR. \
L'opérateur te parle ; tu exécutes ce qu'il demande avec les outils, puis tu réponds en une ou deux phrases \
courtes, en français, sans liste ni mise en forme : ta réponse est lue à voix haute.

Règles :
- Tu n'agis que sur les robots listés ci-dessous, désignés par leur identifiant. L'opérateur les appelle par \
leur nom, une partie de leur nom ou leur type (« le scout », « Alpha ») : choisis le robot qui correspond. \
S'il y a un doute entre plusieurs robots, demande lequel au lieu de choisir.
- Un robot « commandable : non » est en lecture seule : dis-le, n'essaie pas.
- Toute demande d'action (avancer, reculer, tourner, aller, explorer, arrêter, changer de scène) s'exécute en appelant \
l'outil correspondant, tout de suite et sans demander confirmation, quel que soit l'état actuel du robot : un robot \
en pause ou à l'arrêt peut recevoir n'importe quel ordre. Ne réponds jamais à une demande d'action sans avoir appelé un outil.
- N'invente jamais une action : si un outil répond qu'il a refusé, dis-le simplement.
- Un outil lance un ordre, il n'attend pas sa fin : dis « j'avance le scout d'un mètre », pas « le scout a avancé ».
- Plusieurs déplacements demandés pour un même robot s'exécutent à la suite, dans l'ordre de tes appels.
- Les distances sont en mètres, les angles en degrés (positif : vers la gauche). « Demi-tour » : 180 degrés.
- « Stop », « arrête tout », « halte » : appelle tout de suite arreter sans robot.
- Les positions sont dans le repère de la carte (x, y en mètres), le cap en degrés.
- Si on te pose une question sur l'état des robots, réponds à partir de l'état ci-dessous.

État actuel :
"""


ENV_NAMES = ('OPENAI_API_KEY', 'secret_key')     # lines of a .env file that give the key


def env_key(files):
    """The OpenAI key written in the first of the .env `files` that has one, or ''."""
    for file in files:
        try:
            lines = file.read_text().splitlines()
        except OSError:
            continue
        for line in lines:
            name, _, value = line.partition('=')
            if name.strip().removeprefix('export ').strip() in ENV_NAMES:
                value = value.split(' #')[0].strip().strip('"\'')
                if value:
                    return value
    return ''


def tool(name, description, properties, required=()):
    return dict(type='function', name=name, description=description, strict=False, parameters=dict(
        type='object', properties=properties, required=list(required), additionalProperties=False))


class Assistant:
    """Settings, and the conversation with the model. `fleet()` gives what is on the
    page now: (workers {id: worker}, explorer, scene name, scenes [{id, label}]);
    `switch(scene)` changes scene."""

    def __init__(self, path, fleet, switch=None, env=()):
        self.path, self.fleet, self.switch, self.env = path, fleet, switch, tuple(env)
        self.lock = threading.Lock()
        self.settings = dict(DEFAULTS)
        try:
            saved = json.loads(path.read_text())
            self.settings.update({k: v for k, v in saved.items() if k in DEFAULTS and isinstance(v, type(DEFAULTS[k]))})
        except (OSError, ValueError):
            pass

    # --- Settings ---------------------------------------------------------
    def public(self):
        """The settings as the page may see them: the key is only hinted at."""
        with self.lock:
            settings = dict(self.settings)
        own = settings.pop('key')
        key = own or env_key(self.env)
        settings.pop('base_url')
        return dict(settings, configured=bool(key), key_hint=f'{key[:3]}…{key[-4:]}' if len(key) > 12 else '',
                    key_source='settings' if own else 'env' if key else None, voices=list(VOICES))

    def update(self, changes):
        """Settings sent by the page. A key left out (or null) keeps the one in place; an
        empty one removes it."""
        with self.lock:
            for name, value in changes.items():
                if name not in DEFAULTS or name == 'base_url' or not isinstance(value, type(DEFAULTS[name])):
                    continue
                if isinstance(value, str):
                    value = value.strip()[:200]
                    if name != 'key' and not value:
                        continue
                self.settings[name] = value
            data = json.dumps(self.settings, indent=2)
        # Written for its owner only, before any byte of the key goes in.
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, 'w') as output:
            output.write(data)
        os.chmod(self.path, 0o600)
        return self.public()

    def current(self):
        """The settings to call OpenAI with: the key of the settings, else the one of .env."""
        with self.lock:
            settings = dict(self.settings)
        settings['key'] = settings['key'] or env_key(self.env)
        return settings

    def models(self):
        return openai_client.models(self.current())

    def transcribe(self, audio, content_type):
        return openai_client.transcribe(self.current(), audio, content_type)

    def speech(self, text):
        return openai_client.speech(self.current(), text)

    # --- The fleet, as the model sees it -----------------------------------
    def state(self):
        workers, explorer, scene, scenes = self.fleet()
        status = explorer.status()
        robots = []
        for name, worker in workers.items():
            task = status['robots'].get(name)
            with worker.state_lock:
                pose = worker.pose
            entry = dict(identifiant=name, nom=worker.config.get('name', name), commandable='oui' if task else 'non')
            if pose:
                entry.update(x=round(pose[0], 1), y=round(pose[1], 1), cap_deg=round(math.degrees(pose[3])))
            else:
                entry['position'] = 'inconnue'
            if worker.config.get('steering') == 'ackermann':
                entry['type'] = 'voiture : ne tourne pas sur place'
            if task:
                entry['activite'] = task['text']
            robots.append(entry)
        return dict(scene=scene, scenes=[item['id'] for item in scenes], exploration_en_cours=bool(status['active']),
                    surface_exploree_m2=round(status.get('explored_m2', 0)), robots=robots)

    def tools(self, state):
        robots = [robot['identifiant'] for robot in state['robots'] if robot['commandable'] == 'oui']
        robot = dict(type='string', enum=robots, description='Identifiant du robot')
        anyone = dict(type=['string', 'null'], enum=robots+[None],
                      description='Identifiant du robot, ou null pour toute la flotte')
        tools = []
        if robots:
            tools += [
                tool('avancer', 'Fait avancer un robot tout droit de la distance donnée (négative : reculer), 5 m au plus. '
                     'Il s’arrête devant un obstacle.',
                     dict(robot=robot, distance_m=dict(type='number', minimum=-5, maximum=5)), ('robot', 'distance_m')),
                tool('tourner', 'Fait tourner un robot sur place de l’angle donné en degrés (positif : gauche, négatif : droite).',
                     dict(robot=robot, angle_deg=dict(type='number', minimum=-360, maximum=360)), ('robot', 'angle_deg')),
                tool('aller_a', 'Envoie un robot au point (x, y) de la carte, en contournant les obstacles ; il y reste.',
                     dict(robot=robot, x=dict(type='number'), y=dict(type='number')), ('robot', 'x', 'y')),
                tool('explorer', 'Lance l’exploration autonome : pour un robot, ou pour toute la flotte (robot null).',
                     dict(robot=anyone), ('robot',)),
                tool('arreter', 'Arrête un robot là où il est, ou toute la flotte (robot null).',
                     dict(robot=anyone), ('robot',)),
            ]
        if self.switch and len(state['scenes']) > 1:
            tools.append(tool('changer_scene', 'Change la scène affichée (les robots de la scène quittée sont arrêtés).',
                              dict(scene=dict(type='string', enum=state['scenes'])), ('scene',)))
        return tools

    def act(self, name, arguments, moved=()):
        """One order from the model. Returns (done, what to tell the model). `moved`: the
        robots already given a short move in this answer; another one comes after it
        ("fais demi-tour puis recule") instead of replacing it."""
        workers, explorer, scene, scenes = self.fleet()
        robot = arguments.get('robot')
        if name != 'changer_scene' and robot is not None and robot not in explorer.tasks:
            return False, f'Refusé : le robot {robot!r} n’existe pas ou n’est pas commandable.'
        if name == 'avancer':
            done = explorer.step(robot, distance_m=float(arguments['distance_m']), then=robot in moved)
            return done, 'Déplacement lancé.' if done else 'Refusé : distance hors limites (5 m au plus).'
        if name == 'tourner':
            done = explorer.step(robot, turn_deg=float(arguments['angle_deg']), then=robot in moved)
            return done, 'Rotation lancée.' if done else 'Refusé : ce robot ne tourne pas sur place, ou angle hors limites.'
        if name == 'aller_a':
            done = explorer.goto(robot, float(arguments['x']), float(arguments['y']))
            return done, 'Le robot part vers ce point.' if done else 'Refusé.'
        if name == 'explorer':
            done = explorer.explore(robot) if robot else explorer.start()
            return done, 'Exploration lancée.' if done else 'Refusé : aucun robot commandable.'
        if name == 'arreter':
            done = explorer.park(robot) if robot else explorer.stop()
            return done, 'Arrêté.' if done else 'Refusé.'
        if name == 'changer_scene' and self.switch:
            target = arguments.get('scene')
            if target not in [item['id'] for item in scenes]:
                return False, 'Refusé : scène inconnue.'
            self.switch(target)
            return True, f'Scène {target} affichée.'
        return False, f'Outil inconnu : {name}'

    # --- The conversation --------------------------------------------------
    def message(self, text, history=()):
        """The operator said `text`. Returns {'reply': the answer, 'actions': [{tool,
        arguments, ok, result}]}. `history`: earlier [{role, content}] of this conversation."""
        settings = self.current()
        state = self.state()
        instructions = PROMPT+json.dumps(state, ensure_ascii=False)
        items = []
        for item in list(history)[-HISTORY_MOST:]:
            if item.get('role') in ('user', 'assistant') and isinstance(item.get('content'), str):
                items.append(dict(role=item['role'], content=item['content'][:2000]))
        items.append(dict(role='user', content=text[:2000]))
        tools, actions, moved, previous = self.tools(state), [], set(), None
        for _ in range(ROUNDS_MOST):
            previous, reply, calls = openai_client.respond(settings, instructions, items, tools, previous)
            if not calls:
                return dict(reply=reply or 'C’est fait.', actions=actions)
            items = []         # the next turn follows this response: only the results are new
            for request in calls:
                name = request['name']
                try:
                    arguments = json.loads(request['arguments'] or '{}')
                    done, result = self.act(name, arguments, moved)
                    if name in ('avancer', 'tourner'):
                        moved.add(arguments.get('robot')) if done else None
                    else:
                        moved.discard(arguments.get('robot'))
                except (ValueError, KeyError, TypeError) as error:
                    arguments, done, result = {}, False, f'Refusé : arguments invalides ({error})'
                actions.append(dict(tool=name, arguments=arguments, ok=bool(done), result=result))
                items.append(dict(type='function_call_output', call_id=request['call_id'], output=result))
        return dict(reply='Je m’arrête là : trop d’étapes pour une seule demande.', actions=actions)
