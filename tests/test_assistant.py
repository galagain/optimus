"""The assistant: settings, and a conversation with a stand-in for OpenAI that asks
for tools, on a stand-in for the fleet."""
import json
import os
import stat
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from assistant import openai_client
from assistant.agent import Assistant


class Stub(BaseHTTPRequestHandler):
    """Speaks just enough of the OpenAI API. `script`: the assistant messages to give,
    one per chat request; `seen`: what was asked."""
    script, seen = [], []

    def log_message(self, *_):
        pass

    def answer(self, body, content_type='application/json', status=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Authorization') != 'Bearer sk-test-0123456789':
            return self.answer(dict(error=dict(message='Incorrect API key')), status=401)
        names = ['gpt-4o', 'gpt-4o-mini', 'gpt-4o-mini-transcribe', 'gpt-4o-mini-tts', 'whisper-1', 'tts-1',
                 'text-embedding-3-small', 'gpt-4o-realtime-preview', 'gpt-image-1', 'o3']
        self.answer(dict(data=[dict(id=name) for name in names]))

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        Stub.seen.append((self.path, self.headers.get('Content-Type'), body))
        if self.path == '/v1/responses':
            return self.answer(dict(id=f'resp_{len(Stub.seen)}', output=Stub.script.pop(0)))
        if self.path == '/v1/audio/transcriptions':
            return self.answer(dict(text=' Optimus, avance. '))
        if self.path == '/v1/audio/speech':
            return self.answer(b'ID3-mp3', 'audio/mpeg')
        self.answer(dict(error=dict(message='nope')), status=404)


class Explorer:
    def __init__(self):
        self.tasks, self.orders = {'scout': object(), 'alpha': object()}, []

    def status(self):
        return dict(active=False, explored_m2=120.4, robots={name: dict(text='En pause') for name in self.tasks})

    def __getattr__(self, name):
        def order(*args, **kwargs):
            self.orders.append((name, args, kwargs))
            return name != 'step' or abs(kwargs.get('distance_m', 0)) <= 5
        return order


class Worker:
    def __init__(self, name, title):
        self.config, self.pose, self.state_lock = dict(id=name, name=title), (1.0, 2.0, 0.0, 1.5708), threading.Lock()


def call(name, **arguments):
    return dict(type='function_call', call_id=f'call_{name}', name=name, arguments=json.dumps(arguments))


def calls(*requests):
    """What the model gives when it asks for tools: its thinking, then the calls."""
    return [dict(type='reasoning', summary=[]), *requests]


def says(text):
    return [dict(type='message', role='assistant', content=[dict(type='output_text', text=text)])]


class AssistantTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(('127.0.0.1', 0), Stub)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        os.environ['OPENAI_BASE_URL'] = f'http://127.0.0.1:{cls.server.server_port}/v1'

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        del os.environ['OPENAI_BASE_URL']

    def setUp(self):
        Stub.script, Stub.seen = [], []
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name)/'.env.assistant'
        self.explorer, self.scenes = Explorer(), []
        workers = {'scout': Worker('scout', 'Scout · Ouster'), 'alpha': Worker('alpha', 'Alpha'),
                   'beta': Worker('beta', 'Beta')}
        fleet = lambda: (workers, self.explorer, 'demo', [dict(id='live'), dict(id='demo')])
        self.assistant = Assistant(self.path, fleet, self.scenes.append)
        self.assistant.update(dict(key='sk-test-0123456789'))

    def tearDown(self):
        self.folder.cleanup()

    def test_the_key_stays_on_this_machine(self):
        public = self.assistant.public()
        self.assertTrue(public['configured'])
        self.assertNotIn('key', public)
        self.assertNotIn('0123456', json.dumps(public))
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        again = Assistant(self.path, None)                              # read back at the next start
        self.assertEqual(again.current()['key'], 'sk-test-0123456789')
        self.assertTrue(self.assistant.update(dict(chat_model='gpt-4o', speak=False))['configured'])   # the key is kept
        self.assertEqual(self.assistant.public()['chat_model'], 'gpt-4o')
        self.assertFalse(self.assistant.update(dict(key=''))['configured'])
        self.assertEqual(self.assistant.update(dict(chat_model=7, voice=''))['chat_model'], 'gpt-4o')  # nonsense is ignored

    def test_the_key_of_a_env_file_is_used_when_the_settings_have_none(self):
        env = Path(self.folder.name)/'.env'
        env.write_text('other = 1\nsecret_key = "sk-test-0123456789"   # OpenAI\n')
        assistant = Assistant(Path(self.folder.name)/'none', None, env=(Path(self.folder.name)/'absent', env))
        self.assertEqual(assistant.current()['key'], 'sk-test-0123456789')
        self.assertEqual((assistant.public()['configured'], assistant.public()['key_source']), (True, 'env'))
        self.assertEqual(assistant.models()['chat'][0], 'gpt-4o')
        assistant.update(dict(key='sk-typed-0123456789'))               # the one typed in the page comes first
        self.assertEqual(assistant.current()['key'], 'sk-typed-0123456789')
        self.assertEqual(assistant.public()['key_source'], 'settings')

    def test_models_are_sorted_by_use(self):
        models = self.assistant.models()
        self.assertEqual(models['chat'], ['gpt-4o', 'gpt-4o-mini', 'o3'])
        self.assertEqual(models['stt'], ['gpt-4o-mini-transcribe', 'whisper-1'])
        self.assertEqual(models['tts'], ['gpt-4o-mini-tts', 'tts-1'])

    def test_a_sentence_becomes_an_order(self):
        Stub.script = [calls(call('avancer', robot='scout', distance_m=1)),
                       says('Le scout avance d’un mètre.')]
        answer = self.assistant.message('Optimus, fais avancer le scout de 1 m',
                                        [dict(role='user', content='bonjour'), dict(role='assistant', content='Bonjour.')])
        self.assertEqual(self.explorer.orders, [('step', ('scout',), dict(distance_m=1.0, then=False))])
        self.assertEqual(answer['reply'], 'Le scout avance d’un mètre.')
        self.assertEqual([(a['tool'], a['ok']) for a in answer['actions']], [('avancer', True)])
        first, second = (json.loads(body) for _, _, body in Stub.seen)
        self.assertEqual(first['model'], 'gpt-6.2-sol')
        self.assertIn('Scout · Ouster', first['instructions'])            # the model knows the robots by name
        self.assertEqual([m['role'] for m in first['input']], ['user', 'assistant', 'user'])
        robots = first['tools'][0]['parameters']['properties']['robot']['enum']
        self.assertEqual(robots, ['scout', 'alpha'])                       # beta is read-only: not on offer
        self.assertEqual(second['previous_response_id'], 'resp_1')         # the second turn follows the first
        self.assertEqual(second['input'], [dict(type='function_call_output', call_id='call_avancer', output='Déplacement lancé.')])

    def test_every_order(self):
        Stub.script = [calls(
                           call('tourner', robot='alpha', angle_deg=-90), call('aller_a', robot='alpha', x=3, y=-2),
                           call('explorer', robot='alpha'), call('explorer', robot=None),
                           call('arreter', robot='scout'), call('arreter', robot=None), call('changer_scene', scene='live')),
                       says('Fait.')]
        answer = self.assistant.message('tout')
        self.assertEqual(self.explorer.orders, [
            ('step', ('alpha',), dict(turn_deg=-90.0, then=False)), ('goto', ('alpha', 3.0, -2.0), {}), ('explore', ('alpha',), {}),
            ('start', (), {}), ('park', ('scout',), {}), ('stop', (), {})])
        self.assertEqual(self.scenes, ['live'])
        self.assertTrue(all(action['ok'] for action in answer['actions']))

    def test_moves_asked_together_follow_one_another(self):
        Stub.script = [calls(
                           call('tourner', robot='scout', angle_deg=180), call('avancer', robot='scout', distance_m=-0.5),
                           call('avancer', robot='alpha', distance_m=1)),
                       says('Fait.')]
        self.assistant.message('demi-tour du scout puis recule, et avance alpha')
        self.assertEqual([order[2]['then'] for order in self.explorer.orders], [False, True, False])

    def test_what_is_refused_is_said_to_the_model(self):
        Stub.script = [calls(
                           call('avancer', robot='beta', distance_m=1), call('avancer', robot='scout', distance_m=40),
                           call('avancer', robot='scout'), call('changer_scene', scene='mars')),
                       says('Impossible.')]
        answer = self.assistant.message('fais n’importe quoi')
        self.assertEqual([action['ok'] for action in answer['actions']], [False]*4)
        self.assertEqual(self.scenes, [])
        told = [item['output'] for item in json.loads(Stub.seen[-1][2])['input']]
        self.assertTrue(all(text.startswith('Refusé') for text in told))

    def test_a_model_that_never_stops_is_stopped(self):
        Stub.script = [calls(call('arreter', robot=None))]*10
        self.assertIn('trop d’étapes', self.assistant.message('boucle')['reply'])

    def test_recording_and_voice(self):
        # Firefox records Ogg and its recorder names no type: the page then said "webm".
        self.assertEqual(self.assistant.transcribe(b'OggS-sound', 'audio/webm'), 'Optimus, avance.')
        path, content_type, body = Stub.seen[-1]
        self.assertTrue(content_type.startswith('multipart/form-data; boundary='))
        self.assertIn(b'filename="parole.ogg"', body)
        self.assertIn(b'gpt-4o-mini-transcribe', body)
        self.assertIn(b'OggS-sound', body)
        self.assertIn(b'Content-Type: audio/ogg', body)
        names = {b'RIFF\0\0\0\0WAVEfmt ': 'wav', b'\x1aE\xdf\xa3\x9fB': 'webm', b'\0\0\0\x1cftypM4A ': 'm4a',
                 b'ID3\x04': 'mp3', b'\xff\xfb\x90': 'mp3', b'fLaC': 'flac', b'OggS': 'ogg'}
        for start, extension in names.items():
            self.assertEqual(openai_client.container(start, 'audio/ogg')[0], extension)
        self.assertEqual(openai_client.container(b'????', 'audio/mp4; codecs=mp4a')[0], 'm4a')   # unknown bytes: as announced
        self.assertEqual(self.assistant.speech('Bonjour.'), b'ID3-mp3')
        self.assertEqual(json.loads(Stub.seen[-1][2])['voice'], 'alloy')

    def test_errors_can_be_shown(self):
        self.assistant.update(dict(key='sk-wrong-0123456789'))
        with self.assertRaisesRegex(openai_client.OpenAIError, 'clé API refusée'):
            self.assistant.models()
        self.assistant.update(dict(key=''))
        with self.assertRaisesRegex(openai_client.OpenAIError, 'Aucune clé'):
            self.assistant.message('bonjour')


if __name__ == '__main__':
    unittest.main()
