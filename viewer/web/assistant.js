'use strict';
// Optimus, the assistant one talks to: a panel to speak or write to it, and its settings
// (OpenAI key and models). The server does the work (assistant/agent.py): the words go
// to a language model, which gives orders to the robots through the exploration, and
// answers. What moves on the page afterwards comes from the usual polling (app.js).
const assistant = {
  settings: null,        // what the server keeps: models, voice, whether a key is in place
  history: [],           // [{role, content}] of this conversation, given back with each message
  busy: false,           // a message is with the model
  recorder: null,        // the recording in progress, if any
  voice: null,           // the answer being said aloud
};

async function assistantCall(path, body, type = 'application/json') {
  const options = {signal: AbortSignal.timeout(90000)};
  if (body !== undefined) {
    options.method = 'POST'; options.headers = {'Content-Type': type};
    options.body = type === 'application/json' ? JSON.stringify(body) : body;
  }
  const response = await fetch(path, options);
  if (response.headers.get('Content-Type')?.startsWith('audio/')) return response.blob();
  let answer = null;
  try { answer = await response.json(); } catch (error) { /* an error page, not JSON */ }
  if (!response.ok || answer?.error) throw new Error(answer?.error || `Le serveur a répondu ${response.status}`);
  return answer;
}

function assistantSay(kind, text) {
  const line = document.createElement('p');
  line.className = kind; line.textContent = text;
  const log = $('assistant-log');
  log.append(line); log.scrollTop = log.scrollHeight;
  return line;
}

function assistantState(text = '') {
  $('assistant-state').textContent = text
    || (assistant.settings && !assistant.settings.configured ? 'clé API à renseigner dans les réglages' : '');
  $('assistant-send').disabled = assistant.busy;
  $('assistant-mic').disabled = assistant.busy && !assistant.recorder;
}

const ACTIONS = {avancer: a => `${a.distance_m < 0 ? 'Recule' : 'Avance'} · ${a.robot} · ${Math.abs(a.distance_m)} m`,
                 tourner: a => `Tourne · ${a.robot} · ${Math.abs(a.angle_deg)}° ${a.angle_deg < 0 ? 'à droite' : 'à gauche'}`,
                 aller_a: a => `Va au point · ${a.robot} · (${a.x}, ${a.y})`,
                 explorer: a => `Explore · ${a.robot || 'toute la flotte'}`,
                 arreter: a => `Arrêt · ${a.robot || 'toute la flotte'}`,
                 changer_scene: a => `Scène · ${a.scene}`};

async function assistantSend(text) {
  text = text.trim();
  if (!text || assistant.busy) return;
  assistant.voice?.pause();
  assistantSay('user', text);
  assistant.busy = true; assistantState('réfléchit…');
  const waiting = assistantSay('pending', '…');
  try {
    const answer = await assistantCall('/api/assistant/message', {text, history: assistant.history});
    waiting.remove();
    for (const action of answer.actions || []) {
      let label = action.tool;
      try { label = ACTIONS[action.tool]?.(action.arguments) || label; } catch (error) { /* odd arguments */ }
      assistantSay(action.ok ? 'action' : 'action refused', action.ok ? label : `${label} — refusé`);
    }
    assistantSay('assistant', answer.reply);
    assistant.history.push({role: 'user', content: text}, {role: 'assistant', content: answer.reply});
    assistant.history = assistant.history.slice(-12);
    if (assistant.settings?.speak) assistantSpeak(answer.reply);
  } catch (error) {
    waiting.remove();
    assistantSay('error', error.message);
  }
  assistant.busy = false; assistantState();
}

async function assistantSpeak(text) {
  try {
    const sound = await assistantCall('/api/assistant/speech', {text});
    const url = URL.createObjectURL(sound);
    assistant.voice?.pause();
    assistant.voice = new Audio(url);
    assistant.voice.onended = () => URL.revokeObjectURL(url);
    await assistant.voice.play();
  } catch (error) { console.error(error); }      // the answer is on the screen anyway
}

// One click starts the recording, the next one ends it (30 s at most): the words are
// then written out by the server and sent as if they had been typed.
async function assistantListen() {
  if (assistant.recorder) { assistant.recorder.stop(); return; }
  if (assistant.busy) return;
  assistant.voice?.pause();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: true});
  } catch (error) {
    assistantSay('error', 'Micro indisponible : autoriser le micro pour cette page, ou écrire le message.');
    return;
  }
  const recorder = assistant.recorder = new MediaRecorder(stream), chunks = [];
  const limit = setTimeout(() => recorder.state === 'recording' && recorder.stop(), 30000);
  recorder.ondataavailable = event => chunks.push(event.data);
  recorder.onstop = async () => {
    clearTimeout(limit);
    stream.getTracks().forEach(track => track.stop());
    assistant.recorder = null;
    $('assistant-mic').classList.remove('live'); $('assistant-mic').setAttribute('aria-pressed', 'false');
    const sound = new Blob(chunks, {type: recorder.mimeType || 'audio/webm'});
    if (sound.size < 1500) { assistantState(); return; }      // a click and nothing said
    assistant.busy = true; assistantState('transcrit…');
    let text = '';
    try {
      text = (await assistantCall('/api/assistant/transcribe', sound, (sound.type || 'audio/webm').split(';')[0])).text;
    } catch (error) { assistantSay('error', error.message); }
    assistant.busy = false; assistantState();
    if (text) assistantSend(text);
  };
  recorder.start();
  $('assistant-mic').classList.add('live'); $('assistant-mic').setAttribute('aria-pressed', 'true');
  assistantState('écoute… cliquer pour envoyer');
}

async function assistantOpen(open) {
  $('assistant').hidden = !open;
  $('talk').classList.toggle('on', open); $('talk').setAttribute('aria-pressed', String(open));
  if (!open) { assistant.recorder?.stop(); assistant.voice?.pause(); return; }
  try {
    assistant.settings = await assistantCall('/api/assistant');
    assistantState();
    if (!assistant.settings.configured) openSettings(); else $('assistant-text').focus();
  } catch (error) { assistantSay('error', error.message); }
}

// --- Settings: the key and the models ---------------------------------------------
function fillSelect(select, names, current) {
  const list = names.includes(current) || !current ? names : [current, ...names];
  select.replaceChildren(...list.map(name => new Option(name, name, false, name === current)));
}

async function loadModels() {
  const settings = assistant.settings, note = $('settings-note');
  const fields = [['settings-chat', 'chat', settings.chat_model], ['settings-stt', 'stt', settings.stt_model],
                  ['settings-tts', 'tts', settings.tts_model]];
  for (const [id, , current] of fields) fillSelect($(id), [], current);
  fillSelect($('settings-voice'), settings.voices, settings.voice);
  note.classList.remove('error');
  if (!settings.configured) { note.textContent = 'Les modèles disponibles s’affichent une fois la clé enregistrée.'; return; }
  note.textContent = 'Lecture des modèles disponibles…';
  try {
    const models = await assistantCall('/api/assistant/models');
    for (const [id, kind, current] of fields) fillSelect($(id), models[kind], current);
    note.textContent = `${models.chat.length} modèles de conversation, ${models.stt.length} de transcription, ${models.tts.length} de synthèse.`;
  } catch (error) { note.textContent = error.message; note.classList.add('error'); }
}

async function openSettings() {
  try { assistant.settings = await assistantCall('/api/assistant'); } catch (error) { assistantSay('error', error.message); return; }
  const settings = assistant.settings;
  $('settings-key').value = '';
  $('settings-key').placeholder = settings.configured ? `${settings.key_hint} — laisser vide pour la garder` : 'sk-…';
  $('settings-key-note').textContent = settings.key_source === 'env'
    ? 'Clé lue dans le fichier .env de cette machine (ligne secret_key). En saisir une ici la remplace.'
    : settings.configured ? 'Une clé est enregistrée sur cette machine ; elle n’est jamais renvoyée à la page.'
    : 'Elle reste sur cette machine (fichier .env.assistant, jamais versionné).';
  $('settings-forget').hidden = settings.key_source !== 'settings';
  $('settings-speak').checked = settings.speak;
  if (!$('settings').open) $('settings').showModal();
  loadModels();
}

async function saveSettings(extra = {}) {
  const changes = {chat_model: $('settings-chat').value, stt_model: $('settings-stt').value,
                   tts_model: $('settings-tts').value, voice: $('settings-voice').value,
                   speak: $('settings-speak').checked, ...extra};
  const key = $('settings-key').value.trim();
  if (key && !('key' in extra)) changes.key = key;
  for (const name of Object.keys(changes)) if (changes[name] === '' && name !== 'key') delete changes[name];
  assistant.settings = await assistantCall('/api/assistant/settings', changes);
  assistantState();
  return 'key' in changes;
}

$('talk').onclick = () => assistantOpen($('assistant').hidden);
$('assistant-close').onclick = () => assistantOpen(false);
$('assistant-settings').onclick = openSettings;
$('assistant-mic').onclick = assistantListen;
$('assistant-form').onsubmit = event => {
  event.preventDefault();
  const field = $('assistant-text');
  assistantSend(field.value); field.value = '';
};
$('settings-cancel').onclick = () => $('settings').close();
$('settings-forget').onclick = async () => {
  try { await saveSettings({key: ''}); openSettings(); }
  catch (error) { $('settings-note').textContent = error.message; $('settings-note').classList.add('error'); }
};
$('settings-form').onsubmit = async event => {
  event.preventDefault();
  try {
    // A new key: stay, to choose among the models it gives access to.
    if (await saveSettings()) openSettings(); else $('settings').close();
  } catch (error) { $('settings-note').textContent = error.message; $('settings-note').classList.add('error'); }
};
