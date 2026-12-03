"""Robots whose Zenoh router did not answer when their scene opened.

A simulator or a robot started after the viewer stayed « Source indisponible » until
somebody left the scene and came back. The server now asks again every few seconds
(viewer/server.py, reconnect): these functions say which robots wait, and whether their
router answers now. Opening a Zenoh session towards a router that is not there takes
seconds and logs an error each time; a TCP connection says the same in a millisecond.
"""
import socket


def answers(endpoint, timeout_s=1.0):
    """True when something accepts a connection at one of the Zenoh endpoints of a robot
    ("tcp/host:port", or a list of them). An endpoint this cannot read (another protocol)
    counts as answering: Zenoh itself will tell."""
    for locator in endpoint if isinstance(endpoint, list) else [endpoint]:
        protocol, _, address = str(locator).partition('/')
        host, _, port = address.split('#')[0].rpartition(':')
        if protocol != 'tcp' or not host or not port.isdigit():
            return True
        try:
            with socket.create_connection((host.strip('[]'), int(port)), timeout=timeout_s):
                return True
        except OSError:
            continue
    return False


def waiting(workers):
    """The workers of the Zenoh robots that have no source yet."""
    return [worker for worker in workers.values()
            if worker.source is None and worker.config.get('source') == 'zenoh']


def ready(workers, timeout_s=1.0):
    """Those of `waiting` whose router answers now."""
    return [worker for worker in waiting(workers) if answers(worker.config['endpoint'], timeout_s)]
