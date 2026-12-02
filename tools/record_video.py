"""Time-lapse video of the viewer, through a headless Firefox (Marionette) and GStreamer.

    ./run_local.sh robots.demo.json &               # the demo, port 8091 (or PORT=…)
    firefox --headless --marionette --no-remote --profile "$PWD/browser-profile" &
    python3 tools/record_video.py http://127.0.0.1:8091 exploration.mp4 [speed] [seconds] [--reset]

Opens the page, shows the robot list, starts the exploration and captures the
page until every robot has finished, or for `seconds` (180 by default). One
capture per video frame, on a regular clock: the video runs at a steady `speed`
(5 by default) times real time. A slow simulator wants a high speed: 24 turns
seven minutes into seventeen seconds. `--reset` wipes the maps first (the
viewer's Reset button), so that the video starts from an empty map.
"""
import base64
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

arguments = [value for value in sys.argv[1:] if not value.startswith('--')]
url, output = arguments[0], Path(arguments[1]).resolve()
speed = float(arguments[2]) if len(arguments) > 2 else 5.0
FPS, LIMIT = 15, float(arguments[3]) if len(arguments) > 3 else 180.0
RESET = '--reset' in sys.argv
connection = socket.create_connection(('127.0.0.1', 2828), timeout=60)
sequence = 0


def receive():
    length = b''
    while (char := connection.recv(1)) != b':':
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


def finished():
    """Every robot that is taking part has nothing left to explore."""
    state = json.load(urllib.request.urlopen(url+'/api/state', timeout=5))['exploration']
    statuses = [task['status'] for task in state['robots'].values()]
    return state['active'] and 'done' in statuses and all(s in ('done', 'waiting', 'nolidar', 'nopose') for s in statuses)


frames = Path(tempfile.mkdtemp(prefix='optimus-frames-', dir=output.parent))
receive()
command('WebDriver:NewSession', {})
try:
    command('WebDriver:SetWindowRect', {'width': 1280, 'height': 720})
    command('WebDriver:Navigate', {'url': url})
    time.sleep(6)
    script('try { localStorage.setItem("optimus-robots", "1") } catch (e) {} '
           'if (document.getElementById("title").getAttribute("aria-expanded") !== "true") document.getElementById("title").click();'
           'return 1')
    if RESET:
        script('document.getElementById("reset").click(); return 1')      # arm…
        time.sleep(0.5)
        script('document.getElementById("reset").click(); return 1')      # …and confirm
        time.sleep(1.0)
    script('document.getElementById("explore").click(); return 1')
    # Regular clock: one capture every speed/FPS seconds of real time.
    start, count, done_at, step = time.monotonic(), 0, None, speed/FPS
    while True:
        now = time.monotonic()-start
        image = base64.b64decode(command('WebDriver:TakeScreenshot', {'full': False})['value'])
        (frames/f'frame_{count:05d}.png').write_bytes(image)
        count += 1
        if done_at is None and count % 10 == 0 and finished():
            done_at = now
        if (done_at is not None and now > done_at+5*step) or now > LIMIT:
            break
        time.sleep(max(0.0, start+count*step-time.monotonic()))
    duration = time.monotonic()-start
    script('if (document.getElementById("explore").classList.contains("live")) document.getElementById("explore").click(); return 1')
finally:
    command('WebDriver:DeleteSession', {})
print(f'{count} images en {duration:.0f} s')
subprocess.run(['gst-launch-1.0', '-q', 'multifilesrc', f'location={frames}/frame_%05d.png', 'index=0',
                f'caps=image/png,framerate=(fraction){FPS}/1', '!', 'pngdec', '!', 'videoconvert', '!',
                'videoscale', '!', 'video/x-raw,format=I420,width=1280,height=720', '!',
                'x264enc', 'bitrate=7000', 'speed-preset=slow', 'key-int-max=30', '!', 'h264parse', '!',
                'mp4mux', 'faststart=true', '!', 'filesink', f'location={output}'], check=True)
shutil.rmtree(frames)
print(f'{output} : {count/FPS:.0f} s de vidéo, ×{speed:g}')
