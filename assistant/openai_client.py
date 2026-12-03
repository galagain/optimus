"""The four calls made to OpenAI, over HTTPS with the standard library: the list of
models, a response with tools (Responses API), the transcription of a recording, and speech.

The address can be replaced (settings `base_url`, or the OPENAI_BASE_URL environment
variable) by any server that speaks the same API; the tests use one of their own.
"""
import json
import os
import time
import urllib.error
import urllib.request
import uuid

BASE_URL = 'https://api.openai.com/v1'
TIMEOUT_S = 60


class OpenAIError(Exception):
    """What OpenAI answered instead of a result, in words that can be shown."""


class Overloaded(OpenAIError):
    """OpenAI could not answer just now: worth another try."""


def base_url(settings):
    return (settings.get('base_url') or os.environ.get('OPENAI_BASE_URL') or BASE_URL).rstrip('/')


def call(settings, path, body=None, content_type='application/json', raw=False, tries=3):
    """One request, tried again when OpenAI says it is overloaded (500, 502, 503).
    body: None (GET), a dict (JSON) or bytes. Returns the decoded JSON, or the bytes of the
    answer with `raw`."""
    for attempt in range(tries):
        try:
            return call_once(settings, path, body, content_type, raw)
        except Overloaded as error:
            if attempt == tries-1:
                raise OpenAIError(str(error)) from None
            time.sleep(0.8*(attempt+1))


def call_once(settings, path, body, content_type, raw):
    """One request. body: None (GET), a dict (JSON) or bytes. Returns the decoded JSON,
    or the bytes of the answer with `raw`."""
    key = settings.get('key')
    if not key:
        raise OpenAIError('Aucune clé API : ouvrir les réglages de l’assistant')
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    request = urllib.request.Request(base_url(settings)+path, data=data, headers={'Authorization': f'Bearer {key}'})
    if data is not None:
        request.add_header('Content-Type', content_type)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            answer = response.read()
    except urllib.error.HTTPError as error:
        try:
            message = json.loads(error.read())['error']['message']
        except Exception:
            message = error.reason
        if error.code == 401:
            message = 'clé API refusée'
        if error.code in (500, 502, 503):
            raise Overloaded(f'OpenAI ({error.code}) : {message}'[:400]) from None
        raise OpenAIError(f'OpenAI ({error.code}) : {message}'[:400]) from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise OpenAIError(f'OpenAI injoignable : {getattr(error, "reason", error)}'[:400]) from None
    return answer if raw else json.loads(answer)


def models(settings):
    """The models this key may use, sorted by what they are for:
    {'chat': [...], 'stt': [...], 'tts': [...]}."""
    names = sorted(item['id'] for item in call(settings, '/models')['data'])
    speech = [n for n in names if 'tts' in n]
    # Models that only work over a live connection (realtime, live) cannot be called here.
    names = [n for n in names if 'realtime' not in n and '-live' not in n]
    hearing = [n for n in names if ('transcribe' in n or 'whisper' in n) and 'diarize' not in n]
    other = ('tts', 'transcribe', 'whisper', 'embedding', 'image', 'dall-e', 'realtime', 'audio', 'moderation',
             'search', 'sora', 'codex', 'instruct', 'babbage', 'davinci', 'computer-use')
    chat = [n for n in names if n.startswith(('gpt-', 'o1', 'o3', 'o4', 'chatgpt')) and not any(w in n for w in other)]
    return dict(chat=chat, stt=hearing, tts=speech)


def respond(settings, instructions, items, tools, previous=None):
    """One turn of the conversation, by the Responses API (the recent models take tools
    nowhere else). items: what is new for the model, messages {role, content} or
    results of its calls {type: 'function_call_output', call_id, output}; previous: the id
    of the response these follow. Returns (id, text, calls [{call_id, name, arguments}])."""
    body = dict(model=settings['chat_model'], instructions=instructions, input=items)
    if tools:
        body['tools'] = tools
    if previous:
        body['previous_response_id'] = previous
    answer = call(settings, '/responses', body)
    text, calls = [], []
    for item in answer.get('output') or ():
        if item.get('type') == 'function_call':
            calls.append(dict(call_id=item['call_id'], name=item['name'], arguments=item.get('arguments') or '{}'))
        elif item.get('type') == 'message':
            text += [part.get('text', '') for part in item.get('content') or () if part.get('type') == 'output_text']
    return answer.get('id'), ''.join(text).strip(), calls


def container(audio, content_type=''):
    """(file extension, media type) of a recording, read from its first bytes: what a
    browser says of its own recording is not to be trusted (Firefox records Ogg and its
    recorder names no type at all), and OpenAI refuses a file whose name lies about it
    ("Audio file might be corrupted or unsupported")."""
    head = bytes(audio[:12])
    if head[:4] == b'OggS':
        return 'ogg', 'audio/ogg'
    if head[:4] == b'\x1aE\xdf\xa3':
        return 'webm', 'audio/webm'
    if head[:4] == b'RIFF' and head[8:12] == b'WAVE':
        return 'wav', 'audio/wav'
    if head[4:8] == b'ftyp':
        return 'm4a', 'audio/mp4'
    if head[:4] == b'fLaC':
        return 'flac', 'audio/flac'
    if head[:3] == b'ID3' or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        return 'mp3', 'audio/mpeg'
    kind = content_type.split(';')[0].strip().lower()
    known = {'audio/webm': 'webm', 'audio/ogg': 'ogg', 'audio/mp4': 'm4a', 'audio/mpeg': 'mp3',
             'audio/wav': 'wav', 'audio/x-wav': 'wav', 'audio/x-m4a': 'm4a', 'audio/flac': 'flac'}
    return known.get(kind, 'webm'), kind if kind in known else 'audio/webm'


def transcribe(settings, audio, content_type=''):
    """The words of a recording (bytes as the browser made them: wav, webm, ogg, mp4)."""
    extension, kind = container(audio, content_type)
    boundary = uuid.uuid4().hex
    fields = dict(model=settings['stt_model'])
    if settings.get('language'):
        fields['language'] = settings['language']
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="parole.{extension}"\r\n'
                 f'Content-Type: {kind}\r\n\r\n'.encode()+audio+b'\r\n')
    parts.append(f'--{boundary}--\r\n'.encode())
    answer = call(settings, '/audio/transcriptions', b''.join(parts), f'multipart/form-data; boundary={boundary}')
    return answer.get('text', '').strip()


def speech(settings, text):
    """`text` said aloud: MP3 bytes."""
    body = dict(model=settings['tts_model'], voice=settings['voice'], input=text[:2000], response_format='mp3')
    return call(settings, '/audio/speech', body, raw=True)
