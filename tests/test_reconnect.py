"""Robots whose Zenoh router did not answer when their scene opened (viewer/reconnect.py)."""
import socket
import unittest
from types import SimpleNamespace

from viewer.reconnect import answers, ready, waiting


def listening():
    """A local TCP port that accepts connections, and its socket (to close)."""
    server = socket.socket()
    server.bind(('127.0.0.1', 0))
    server.listen(1)
    return server, server.getsockname()[1]


def closed_port():
    """A local port nothing listens on: taken, then released."""
    server, port = listening()
    server.close()
    return port


def robot(endpoint, source=None, transport='zenoh'):
    return SimpleNamespace(source=source, config=dict(source=transport, endpoint=endpoint))


class AnswersTest(unittest.TestCase):
    def setUp(self):
        self.server, self.port = listening()
        self.addCleanup(self.server.close)

    def test_router_that_listens_answers(self):
        self.assertTrue(answers(f'tcp/127.0.0.1:{self.port}'))

    def test_nothing_behind_the_port(self):
        self.assertFalse(answers(f'tcp/127.0.0.1:{closed_port()}', timeout_s=0.3))

    def test_one_router_of_a_list_is_enough(self):
        self.assertTrue(answers([f'tcp/127.0.0.1:{closed_port()}', f'tcp/127.0.0.1:{self.port}'], timeout_s=0.3))

    def test_interface_given_after_the_port(self):
        self.assertTrue(answers(f'tcp/127.0.0.1:{self.port}#iface=lo0'))

    def test_endpoint_it_cannot_read_is_left_to_zenoh(self):
        self.assertTrue(answers('udp/127.0.0.1:7447'))
        self.assertTrue(answers('tcp/sans-port'))


class WaitingTest(unittest.TestCase):
    def setUp(self):
        self.server, self.port = listening()
        self.addCleanup(self.server.close)
        self.up = f'tcp/127.0.0.1:{self.port}'
        self.down = f'tcp/127.0.0.1:{closed_port()}'

    def test_only_zenoh_robots_without_a_source_wait(self):
        workers = dict(connected=robot(self.up, source=object()), late=robot(self.up),
                       ros=robot(self.up, transport='ros'), demo=robot(self.up, transport='demo'))
        self.assertEqual(waiting(workers), [workers['late']])

    def test_ready_once_the_router_is_there(self):
        workers = dict(simulator=robot(self.up), elsewhere=robot(self.down))
        self.assertEqual(ready(workers, timeout_s=0.3), [workers['simulator']])

    def test_nobody_ready_while_the_router_is_down(self):
        self.assertEqual(ready(dict(simulator=robot(self.down)), timeout_s=0.3), [])


if __name__ == '__main__':
    unittest.main()
