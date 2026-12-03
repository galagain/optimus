"""Dead man's switch for the robots driven over Zenoh.

The simulator keeps applying the last velocity command it received: a viewer
that crashes or is killed while a robot is moving would leave it driving
blind. This runs in its own process, fed by a heartbeat of the driving loop.
When the heartbeat stops, or the viewer dies, while a robot was being driven, it
sends zero velocity to every commanded robot. A viewer that was only watching
dies in silence: robots that somebody else commands receive nothing from here.
"""
import multiprocessing
import os
import struct
import time
import project  # noqa: F401 — vendor/ on the path, for the Zenoh client

ZERO = b'\x00\x01\x00\x00'+struct.pack('<6d', 0, 0, 0, 0, 0, 0)   # geometry_msgs/Twist


def brake(targets, seconds=2.0):
    """targets: {JSON list of the endpoints to try: [cmd_vel key, ...]}."""
    import zenoh
    for endpoint, keys in targets.items():
        try:
            settings = zenoh.Config()
            settings.insert_json5('mode', '"client"')
            settings.insert_json5('connect/endpoints', endpoint)
            settings.insert_json5('scouting/multicast/enabled', 'false')
            session = zenoh.open(settings)
            publishers = [session.declare_publisher(key) for key in keys]
            end = time.monotonic()+seconds
            while time.monotonic() < end:
                for publisher in publishers:
                    publisher.put(ZERO)
                time.sleep(0.05)
            session.close()
        except Exception as error:
            print(f'homme mort : {endpoint} injoignable ({error})', flush=True)


def watch(connection, targets, timeout):
    # Its own process group: launchd, systemd and a terminal's Ctrl-C end the whole group
    # of a viewer that dies, and this process with it, before it has stopped anything.
    # Seen on 3 Dec 2026: the viewer run by launchd crashed, nothing braked, and the
    # simulated Scout ran on at 2.4 m/s.
    try:
        os.setsid()
    except OSError:
        pass
    alive, driving = True, False
    while alive:
        try:
            if connection.poll(timeout):
                message = connection.recv()
                if message == 'bye':
                    return
                driving = message == 'driving'
                continue
        except (EOFError, OSError):
            alive = False     # the viewer is gone
        if not driving:
            continue          # nothing of ours is moving: nothing to stop
        print('homme mort : plus de signe du visualiseur, arrêt des robots', flush=True)
        brake(targets)
        driving = False
        # Still silent: wait for the heartbeat to come back before watching again.
        while alive:
            try:
                connection.recv()
                break
            except (EOFError, OSError):
                alive = False


class Deadman:
    def __init__(self, targets, timeout=1.5):
        self.targets = targets
        self.connection = None
        if not targets:
            return
        context = multiprocessing.get_context('spawn')
        self.connection, child = context.Pipe()
        # Not a daemon: it must outlive a viewer that is killed.
        self.process = context.Process(target=watch, args=(child, targets, timeout))
        self.process.start()
        child.close()

    def beat(self, driving=False):
        """Sign of life; `driving` tells whether a robot is moving on our commands."""
        if self.connection:
            try:
                self.connection.send('driving' if driving else 'idle')
            except (OSError, ValueError):
                pass

    def close(self):
        if self.connection:
            try:
                self.connection.send('bye')
                self.connection.close()
            except (OSError, ValueError):
                pass
            self.process.join(timeout=2)
