"""Full-scan receiver (ROS 2 and Zenoh robots) with a spatial dynamic cache and binary UI.

Read-only, except for the robots that robots.json opens to exploration
(exploration/explore.py).

With `"host": "0.0.0.0"` the site is open to the local network. Only the machine
that runs it may command (start, stop, reset): the others are spectators, and
receive lighter clouds (viewer.stream_worker.LIGHT_*) and no camera picture.

Two scenes, switched while running (POST /api/scene): "live", the robots of
robots.json, and "demo", the synthetic district of robots.demo.json."""
import functools
import gzip
import json
import os
from pathlib import Path
import signal
import sys
import threading
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import project
from exploration.explore import Explorer
from viewer.stream_worker import RobotWorker, ground_pool, calculate_ground

ROOT = project.ROOT                    # configuration files
WEB = Path(__file__).parent / 'web'    # the page
SCENES = dict(live='robots.json', demo='robots.demo.json')     # scene name -> configuration file
SCENE = None       # name of the scene being shown
WORKERS = {}       # its robots,
SOURCES = []       # their transports,
EXPLORER = None    # and their exploration
POOL = None
SWITCH = threading.Lock()


def connect(configs, pool):
    """One worker per robot; each robot names its transport with `source`.
    Returns ({robot id: worker}, [sources])."""
    WORKERS, SOURCES = {}, []
    ros = None
    for config in configs:
        worker = RobotWorker(config, pool)
        WORKERS[config['id']] = worker
        try:
            if config.get('source') == 'demo':
                from sources.demo_source import DemoSource
                source = DemoSource(config, worker)
                worker.lookup = source.lookup
                worker.source = source
                SOURCES.append(source)
            elif config.get('source', 'ros') == 'zenoh':
                from sources.zenoh_source import ZenohSource
                source = ZenohSource(config, worker)
                worker.lookup = source.lookup
                worker.source = source
                SOURCES.append(source)
            else:
                if ros is None:
                    from sources import ros_source
                    ros = ros_source.start()
                    SOURCES.append(ros)
                worker.lookup = ros.lookup
                ros.attach(config, worker)
        except Exception as error:
            # A robot that cannot be reached stays listed with its reason; the
            # others keep running.
            if isinstance(error, ImportError) and error.name == 'rclpy':
                error = 'ROS 2 absent ici — lancer ./start.sh (Docker) pour ce robot'
            worker.error = f'Source indisponible : {error}'[:250]
            print(f"{config['id']} : {worker.error}", flush=True)
    return WORKERS, SOURCES


def open_scene(name):
    """Start the robots and the exploration of a scene; they become the ones served."""
    global SCENE, WORKERS, SOURCES, EXPLORER
    config = json.loads((ROOT/SCENES[name]).read_text())
    workers, sources = connect(config['robots'], POOL)
    explorer = Explorer(workers, config.get('exploration'))
    SCENE, WORKERS, SOURCES, EXPLORER = name, workers, sources, explorer
    return config


def close_scene(workers, sources, explorer):
    """Stop a scene for good: robots this program was driving are braked first."""
    explorer.close()
    for worker in workers.values():
        worker.stop()
    for source in sources:
        try:
            source.close()
        except Exception as error:
            print(f'fermeture : {error!r}', flush=True)
    if any(type(source).__name__ == 'DemoSource' for source in sources):
        from sources import demo_source
        demo_source.shutdown()


def switch_scene(name):
    """Leave the current scene for another one, without restarting the server."""
    with SWITCH:
        if name == SCENE:
            return True
        previous = (WORKERS, SOURCES, EXPLORER)
        previous[2].stop()                # nothing of ours keeps moving during the change
        open_scene(name)
        close_scene(*previous)
        print(f'scène : {name}', flush=True)
        return True


class Handler(BaseHTTPRequestHandler):
    def local(self):
        """The request comes from the machine that runs the viewer."""
        return self.client_address[0] in ('127.0.0.1', '::1', '::ffff:127.0.0.1')

    def do_GET(self):
        path = self.path.split('?')[0]
        headers = {}
        spectator = not self.local()
        WORKERS, EXPLORER, scene = globals()['WORKERS'], globals()['EXPLORER'], SCENE   # one scene per request
        if path == '/api/state':
            exploration = EXPLORER.status()
            if spectator:      # the exploration map is renewed one time in five for spectators
                exploration['map_version'] -= exploration['map_version'] % 5
            data = json.dumps(dict(robots=[worker.status(light=spectator) for worker in WORKERS.values()],
                                   exploration=exploration, viewer=dict(local=not spectator),
                                   scene=scene, scenes=sorted(SCENES)),
                              allow_nan=False).encode()
            content_type = 'application/json; charset=utf-8'
        elif path == '/api/explore/map':
            data, version = EXPLORER.binary()
            headers = {'X-Version': str(version-version % 5 if spectator else version)}
            content_type = 'application/octet-stream'
        elif path.startswith('/api/camera/') or (path.startswith('/api/cloud/') and path.endswith('/rgb')):
            # What a robot's camera sees (RGB bytes, shrunk), or its map painted with it
            # (x, y, z, packed colour). Asking keeps the images coming for a few seconds.
            parts = path.split('/')
            camera = getattr(getattr(WORKERS.get(parts[3]), 'source', None), 'camera', None)
            if camera is None or spectator:
                self.send_error(404)
                return
            if parts[2] == 'camera':
                frame = camera.preview()
                if frame is None:
                    self.send_response(204)      # no picture (yet): the viewer asks again
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    return
                data = frame[3]
                headers = {'X-Width': str(frame[0]), 'X-Height': str(frame[1]), 'X-Stamp': f'{frame[2]:.3f}'}
            else:
                data, version = camera.cloud()
                headers = {'X-Version': str(version), 'X-Epoch': str(WORKERS[parts[3]].epoch)}
                if f'since={version}' in self.path.partition('?')[2].split('&'):
                    data = b''                    # nothing new since the viewer's copy
            content_type = 'application/octet-stream'
        elif path.startswith('/api/cloud/'):
            parts = path.split('/')
            if len(parts) != 5 or parts[3] not in WORKERS or parts[4] not in ('map','scan','elevation'):
                self.send_error(404)
                return
            data, version, epoch = WORKERS[parts[3]].binary(parts[4], light=spectator)
            headers = {'X-Version':str(version),'X-Epoch':str(epoch)}
            content_type = 'application/octet-stream'
        elif path in ('/', '/app.js', '/style.css', '/cloud_renderer.js'):
            name = 'index.html' if path == '/' else path[1:]
            data = (WEB / name).read_bytes()
            content_type = {'html':'text/html','js':'text/javascript','css':'text/css'}[name.split('.')[-1]]
            content_type += '; charset=utf-8'
        else:
            self.send_error(404)
            return
        # Binary floats avoid JSON conversion and are already compact. Compress
        # only text, off the reception and inference paths.
        compressed = ('gzip' in self.headers.get('Accept-Encoding','') and content_type != 'application/octet-stream')
        if compressed:
            data = gzip.compress(data,compresslevel=1)
        self.send_response(200)
        self.send_header('Content-Type',content_type)
        self.send_header('Cache-Control','no-store')
        self.send_header('Vary','Accept-Encoding')
        self.send_header('Content-Length',str(len(data)))
        if compressed:
            self.send_header('Content-Encoding','gzip')
        for key,value in headers.items():
            self.send_header(key,value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def do_POST(self):
        """/api/explore {"action": "start" | "stop" | "reset"} and /api/scene {"scene": "live" | "demo"}.
        Only from the machine that runs the viewer."""
        path = self.path.split('?')[0]
        if path not in ('/api/explore', '/api/scene'):
            self.send_error(404)
            return
        if not self.local():
            self.send_error(403, 'Only the machine running the viewer may command')
            return
        # A page from another site cannot send JSON here without a preflight we never grant.
        if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
            self.send_error(415)
            return
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 4096)) or b'{}')
            if path == '/api/scene':
                name = body.get('scene')
                if name not in SCENES:
                    raise KeyError(name)
                action = functools.partial(switch_scene, name)
            else:
                explorer = EXPLORER
                action = {'start': explorer.start, 'stop': explorer.stop, 'reset': explorer.reset}[body.get('action')]
        except (ValueError, KeyError):
            self.send_error(400)
            return
        done = bool(action())
        data = json.dumps(dict(ok=done, scene=SCENE, exploration=EXPLORER.status()), allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self,*_):
        pass


def interrupt(*_):
    """SIGTERM ends like Ctrl-C: the robots get their zero command before the exit."""
    raise KeyboardInterrupt


if __name__ == '__main__':
    # A configuration given on the command line replaces robots.json; the demo
    # file starts directly in the demo.
    first = 'live'
    if len(sys.argv) > 1:
        first = 'demo' if sys.argv[1] == SCENES['demo'] else 'live'
        SCENES[first] = sys.argv[1]
    config = json.loads((ROOT/SCENES[first]).read_text())
    POOL = ground_pool(config.get('ground_workers',3))
    warmups = [POOL.submit(calculate_ground,np.empty((0,3)),np.zeros(3),{})
               for _ in range(config.get('ground_workers',3))]
    for future in warmups:
        future.result()
    open_scene(first)
    port = int(os.environ.get('PORT', config['port']))   # PORT=8091 python3 server.py
    server = ThreadingHTTPServer((config.get('host','127.0.0.1'),port),Handler)
    # A killed viewer must not leave a robot driving on its last command.
    signal.signal(signal.SIGTERM, interrupt)
    print(f"LiDAR complet : http://localhost:{port}",flush=True)
    if config.get('host','127.0.0.1') not in ('127.0.0.1', 'localhost'):
        print(f"Ouvert au réseau local en lecture seule (port {port})",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        close_scene(WORKERS, SOURCES, EXPLORER)
        POOL.shutdown(wait=False,cancel_futures=True)
