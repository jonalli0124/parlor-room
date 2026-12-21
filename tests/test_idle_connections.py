"""A client at its connection limit gives up its oldest unread connection, so idle connections cannot lock the page."""

import contextlib
import http.client
import io
import json
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from parlor_room import sessions
from parlor_room.server import PER_CLIENT_CONNECTIONS, Server
from parlor_room.sessions import Settings

ORIGIN = "http://parlor-room.test"
GENERATION = "a" * 32
DRAFT = {"session": "demo", "text": "Hello", "generation": GENERATION}


class FakeAdapter:
    multiline = True
    supports_approvals = True

    def __init__(self):
        self.calls = []

    def snapshot(self):
        return {"events": [], "pending": [], "status": "Connected", "send": True,
                "generation": GENERATION, "delivery": None, "phase": "idle"}

    def send(self, *args):
        self.calls.append(("send", *args))


class IdleConnectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.adapter = FakeAdapter()
        with patch.dict(sessions.ADAPTERS, {"fake": lambda config: self.adapter}):
            self.settings = Settings({"bind": "127.0.0.1", "port": 0, "hosts": ["parlor-room.test"],
                                      "clients": ["127.0.0.1/32"],
                                      "access_file": str(Path(self.temp.name) / "access.json"),
                                      "sessions": [{"id": "demo", "provider": "fake", "label": "Demo",
                                                    "send": True, "approvals": True}]})
        self.access = self.settings.access
        self.cookie = f"parlor_room_operator={self.access.redeem(self.access.issue())}"
        # The audit records and the notes about closed connections go to standard error.
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.server = Server(self.settings)
        self.addCleanup(self.server.server_close)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.shutdown)

    def idle(self):
        """Open a connection that sends nothing."""
        client = socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2)
        self.addCleanup(client.close)
        return client

    def open(self, method, path, body=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        self.addCleanup(connection.close)
        headers = {"Host": "parlor-room.test", "Cookie": self.cookie}
        if body is not None:
            headers.update({"Origin": ORIGIN, "Content-Type": "application/json"})
        connection.request(method, path, body, headers)
        return connection, connection.getresponse()

    def page(self):
        connection, response = self.open("GET", "/")
        try:
            response.read()
            return response.status
        finally:
            connection.close()

    def wait_for_count(self, count):
        deadline = time.monotonic() + 2
        while self.server.client_slots.counts.get("127.0.0.1", 0) != count and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.server.client_slots.counts, {"127.0.0.1": count} if count else {})

    def at_end_of_file(self, client):
        client.settimeout(2)
        return client.recv(4096) == b""

    def still_open(self, client):
        client.settimeout(0.2)
        try:
            client.recv(4096)
        except TimeoutError:
            return True
        return False

    def test_idle_connections_at_the_limit_do_not_keep_the_page_out(self):
        self.assertEqual(PER_CLIENT_CONNECTIONS, 12)
        for _ in range(12):
            self.idle()
        self.wait_for_count(12)
        self.assertEqual(self.page(), 200)

    def test_open_streams_are_not_closed_for_a_new_connection(self):
        with (patch("parlor_room.server.PER_CLIENT_CONNECTIONS", 2),
              patch("parlor_room.server.STREAM_POLL_SECONDS", 0.05)):
            streams = [self.open("GET", "/api/events?session=demo") for _ in range(2)]
            for _, response in streams:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.readline(), b"retry: 500\n")
            with self.assertRaises(ConnectionError):
                self.page()
            # An idle connection is refused the same way: it reads end of file and takes no slot.
            self.assertTrue(self.at_end_of_file(self.idle()))
            self.wait_for_count(2)
            # Both streams go on after the refusals; a closed one would read b"" here.
            for _, response in streams:
                lines = [response.readline() for _ in range(30)]
                self.assertNotIn(b"", lines)
                self.assertIn(b"event: heartbeat\n", lines)
            for connection, _ in streams:
                connection.close()
            self.wait_for_count(0)
            self.assertEqual(self.page(), 200)

    def test_the_oldest_idle_connection_is_closed_and_the_counts_return(self):
        with patch("parlor_room.server.PER_CLIENT_CONNECTIONS", 3):
            idle = [self.idle() for _ in range(3)]
            self.wait_for_count(3)
            self.assertEqual(self.page(), 200)
            self.assertTrue(self.at_end_of_file(idle[0]))
            self.assertTrue(self.still_open(idle[1]))
            self.assertTrue(self.still_open(idle[2]))
            # The closed connection gave its slot back once; the two that remain still hold theirs.
            self.wait_for_count(2)
            newer = self.idle()
            self.wait_for_count(3)
            self.assertEqual(self.page(), 200)
            self.assertTrue(self.at_end_of_file(idle[1]))
            self.assertTrue(self.still_open(idle[2]))
            self.assertTrue(self.still_open(newer))
            for client in (*idle, newer):
                client.close()
            self.wait_for_count(0)
            self.assertEqual(self.server.client_slots.unread, {})
        # Every worker slot of the shared limit is free again.
        held = 0
        while self.server.connections.acquire(blocking=False):
            held += 1
        for _ in range(held):
            self.server.connections.release()
        self.assertEqual(held, 16)

    def test_a_post_with_half_its_body_can_be_closed_and_no_handler_runs(self):
        body = json.dumps(DRAFT).encode()
        # The same request sent whole does reach the adapter.
        connection, response = self.open("POST", "/api/send", body)
        self.assertEqual((response.status, json.loads(response.read())), (200, {"ok": True}))
        connection.close()
        self.assertEqual(len(self.adapter.calls), 1)
        self.wait_for_count(0)
        with patch("parlor_room.server.PER_CLIENT_CONNECTIONS", 2):
            half = self.idle()
            half.sendall(b"POST /api/send HTTP/1.1\r\nHost: parlor-room.test\r\nOrigin: %b\r\nCookie: %b\r\n"
                         b"Content-Type: application/json\r\nContent-Length: %d\r\n\r\n"
                         % (ORIGIN.encode(), self.cookie.encode(), len(body)) + body[:len(body) // 2])
            newer = self.idle()
            self.wait_for_count(2)
            # Give the worker time to read the headers and wait for the rest of the body.
            time.sleep(0.2)
            self.assertEqual(self.page(), 200)
            self.assertTrue(self.at_end_of_file(half))
            self.assertTrue(self.still_open(newer))
            # The rest of the body arrives too late to count.
            with contextlib.suppress(OSError):
                half.sendall(body[len(body) // 2:])
            newer.close()
            self.wait_for_count(0)
        self.assertEqual(len(self.adapter.calls), 1)

    def test_the_page_loads_while_idle_connections_keep_arriving(self):
        idle = []

        def flood():
            for _ in range(40):
                idle.append(self.idle())
                time.sleep(0.005)

        started = time.monotonic()
        worker = threading.Thread(target=flood, daemon=True)
        worker.start()
        statuses = []
        for turn in range(1, 6):
            # One request after every eighth idle connection, so the requests fall inside the loop.
            while len(idle) < turn * 8 and worker.is_alive():
                time.sleep(0.001)
            statuses.append(self.page())
        worker.join(5)
        elapsed = time.monotonic() - started
        self.assertEqual(len(idle), 40)
        self.assertEqual(statuses, [200] * 5)
        self.assertLess(elapsed, 5)
        for client in idle:
            client.close()
        self.wait_for_count(0)


if __name__ == "__main__":
    unittest.main()
