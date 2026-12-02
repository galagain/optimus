"""Browser smoke check through Firefox Marionette.

    firefox --headless --marionette --no-remote --profile "$PWD/browser-profile" &
    python3 tools/check_browser.py [screenshot.png] [http://127.0.0.1:8091] [seconds to wait first]

Loads the page, exercises every control and fails on a JavaScript error.
"""
import base64
import json
import socket
import sys
import time

connection = socket.create_connection(('127.0.0.1', 2828), timeout=30)
sequence = 0


def receive():
    length = b''
    while True:
        char = connection.recv(1)
        if char == b':':
            break
        if not char:
            raise RuntimeError('Firefox disconnected')
        length += char
    data = b''
    while len(data) < int(length):
        data += connection.recv(int(length)-len(data))
    return json.loads(data)


def command(name, params):
    global sequence
    sequence += 1
    packet = json.dumps([0, sequence, name, params]).encode()
    connection.sendall(str(len(packet)).encode()+b':'+packet)
    response = receive()
    if response[2]:
        raise RuntimeError(response[2])
    return response[3]


def script(source):
    return command('WebDriver:ExecuteScript', {'script': source, 'args': []})['value']


def screenshot(path):
    with open(path, 'wb') as output:
        output.write(base64.b64decode(command('WebDriver:TakeScreenshot', {'full': True})['value']))


receive()
command('WebDriver:NewSession', {})
try:
    command('WebDriver:SetWindowRect', {'width': 1440, 'height': 900})
    command('WebDriver:Navigate', {'url': sys.argv[2] if len(sys.argv) > 2 else 'http://127.0.0.1:8090'})
    script('window.__errors=[]; addEventListener("error", e=>__errors.push(String(e.message))); return 1')
    time.sleep(float(sys.argv[3]) if len(sys.argv) > 3 else 8)
    state = script('return {live: document.getElementById("status").classList.contains("live"),'
                   'count: document.getElementById("count").textContent,'
                   'robots: [...document.querySelectorAll(".robot")].map(e => e.id + ":" + e.className)}')
    print(state)
    assert state['live'] and state['count'], 'no live robot on the page'
    card = next(item.split(':')[0] for item in state['robots'] if 'offline' not in item)
    for step in ('document.getElementById("title").click()',
                 'document.querySelector("[data-mode=elevation]").click()',
                 'document.querySelector("[data-mode=robot]").click()',
                 'document.querySelector("[data-mode=classes]").click()',
                 'document.querySelectorAll("[data-class]")[0].click()',
                 'document.querySelectorAll("[data-class]")[0].click()',
                 f'document.getElementById("{card}").click()', f'document.getElementById("{card}").click()',
                 f'document.querySelector("#{card} .eye").click()', f'document.querySelector("#{card} .eye").click()',
                 'document.getElementById("fit").click()'):
        script(step + '; return 1')
        time.sleep(.4)
    command('WebDriver:PerformActions', {'actions': [{'type': 'pointer', 'id': 'mouse',
        'parameters': {'pointerType': 'mouse'}, 'actions': [
            {'type': 'pointerMove', 'x': 700, 'y': 450, 'duration': 0}, {'type': 'pointerDown', 'button': 0},
            {'type': 'pointerMove', 'x': 820, 'y': 500, 'duration': 300}, {'type': 'pointerUp', 'button': 0}]}]})
    command('WebDriver:ReleaseActions', {})
    script('document.getElementById("fit").click(); return 1')
    time.sleep(1.5)
    errors = script('return window.__errors')
    assert not errors, errors
    if len(sys.argv) > 1:
        screenshot(sys.argv[1])
    print('Interface OK')
finally:
    command('Marionette:Quit', {'flags': ['eForceQuit']})
