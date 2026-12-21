import contextlib
import http.client
import io
import ipaddress
import json
import os
import socket
import ssl
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import socketserver

from parlor_room.claude_terminal import ClaudeHandler
from parlor_room.codex_adapter import CodexAdapter
from parlor_room.codex_read_bridge import CodexBridgeAdapter, SnapshotRequest
from parlor_room.gemini_terminal import GeminiHandler
from parlor_room.terminal_gate import Handler

from parlor_room.access import Access
from parlor_room.server import Handler as WebHandler
from parlor_room.server import Server, main
from parlor_room.sessions import Session, Settings
from parlor_room.transcript import MAX_HISTORY_SCAN, Receipt, TranscriptAdapter, matches_receipt


def event(role, content):
    return json.dumps({"type": role, "message": {"role": role, "content": content}}) + "\n"


@unittest.skipUnless(hasattr(socket, "SO_PEERCRED") and os.geteuid() != 0,
                     "requires Linux peer credentials and an unprivileged console user")
class ConsoleUserReachTests(unittest.TestCase):
    """Exercise owner endpoints with real peer credentials, without live resources."""

    def exchange(self, handler, server, payload):
        console, owner = socket.socketpair()
        with console, owner:
            console.settimeout(1)
            console.sendall(payload)
            console.shutdown(socket.SHUT_WR)
            with contextlib.redirect_stderr(io.StringIO()):
                handler(owner, "fixture", server)
            owner.close()
            try:
                with console.makefile("rb") as stream:
                    return stream.readline(4096)
            except ConnectionResetError:
                return b""

    def test_terminal_endpoints_allow_only_the_configured_console_user(self):
        uid = os.geteuid()
        for handler in (Handler, ClaudeHandler, GeminiHandler):
            for caller_uid in (uid, uid + 1):
                for action in ("status", "send"):
                    with self.subTest(handler=handler.__name__, caller_uid=caller_uid, action=action):
                        gate = Mock(caller_uid=caller_uid)
                        gate.status.return_value = {"ready": True, "generation": "fixture"}
                        gate.send.return_value = True
                        request = {"type": action, "id": "a" * 32, "text": "Fixture"}
                        reply = self.exchange(handler, SimpleNamespace(gate=gate),
                                              (json.dumps(request) + "\n").encode())
                        if caller_uid != uid:
                            self.assertEqual(reply, b"")
                            self.assertEqual(gate.mock_calls, [])
                        elif action == "status":
                            self.assertEqual(json.loads(reply), {"id": request["id"], **gate.status.return_value})
                            gate.status.assert_called_once_with()
                            gate.send.assert_not_called()
                        else:
                            self.assertEqual(json.loads(reply), {"id": request["id"], "accepted": True})
                            gate.send.assert_called_once_with(request, uid)
                            gate.status.assert_not_called()

    def test_codex_snapshot_allows_only_the_configured_console_user(self):
        uid = os.geteuid()
        state = {"events": [{"text": "Fixture"}], "status": "Connected",
                 "generation": "a" * 32, "send": False}
        for caller_uid in (uid, uid + 1):
            with self.subTest(caller_uid=caller_uid):
                adapter = Mock()
                adapter.snapshot.return_value = state
                server = SimpleNamespace(caller_uid=caller_uid, adapter=adapter, enable_file=None)
                reply = self.exchange(SnapshotRequest, server, b"snapshot\n")
                if caller_uid == uid:
                    self.assertEqual(json.loads(reply), state)
                    adapter.snapshot.assert_called_once_with()
                    adapter.send.assert_not_called()
                else:
                    self.assertEqual(reply, b"")
                    self.assertEqual(adapter.mock_calls, [])


class CodexEarlierTests(unittest.TestCase):
    def test_read_only_bridge_pages_registered_history_and_rejects_stale_generation(self):
        import time
        now = int(time.time())
        adapter = CodexAdapter("/example/socket", "one-thread")
        adapter._generation = "a" * 32
        turns = [{"id": str(i), "startedAt": now - i * 3600} for i in range(200)]
        items = [{"turnId": str(i), "item": {"type": "agentMessage", "id": str(i), "text": str(i)}}
                 for i in range(200)]

        def pages(method, **options):
            rows = turns if method == "thread/turns/list" else items
            return (rows[start:start + 40] for start in range(0, len(rows), 40))

        with tempfile.TemporaryDirectory() as folder, patch.object(adapter, "_pages", pages), \
                patch.object(adapter, "_status", return_value="idle"), \
                patch("parlor_room.codex_adapter.time.time", return_value=now), \
                patch("parlor_room.codex_read_bridge.peer_uid", return_value=1234):
            path = str(Path(folder) / "bridge.sock")
            with socketserver.UnixStreamServer(path, SnapshotRequest) as server:
                server.caller_uid = 1234
                server.enable_file = None
                server.adapter = adapter
                thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
                thread.start()
                try:
                    client = CodexBridgeAdapter(path, 1234)
                    snapshot = client.snapshot()
                    self.assertFalse(snapshot["send"])
                    first = client.earlier_page(snapshot["generation"], snapshot["earlier"])
                    last = client.earlier_page(snapshot["generation"], first["earlier"])
                    self.assertIsNone(last["earlier"])
                    all_rows = last["events"] + first["events"] + snapshot["events"]
                    self.assertEqual([int(row["id"]) for row in all_rows], list(reversed(range(169))))
                    with self.assertRaises((RuntimeError, ValueError)):
                        client.earlier_page("b" * 32, snapshot["earlier"])
                finally:
                    server.shutdown()
                    thread.join()


class TranscriptTests(unittest.TestCase):
    def test_history_caps_one_row_and_resumes_without_loss(self):
        now = datetime.now(timezone.utc)
        for age in (timedelta(minutes=5), timedelta(hours=3)):
            with self.subTest(age=age), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "conversation.jsonl"
                row = json.loads(event("assistant", [
                    {"type": "text", "text": str(index)} for index in range(200)]))
                row["timestamp"] = (now - age).isoformat()
                path.write_text(json.dumps(row) + "\n")
                adapter = TranscriptAdapter(path)
                live = adapter.snapshot()
                # A byte cursor also exercises a first history page within a recent row.
                cursor = path.stat().st_size
                pages = []
                while cursor is not None:
                    page = adapter.earlier_page(live["generation"], str(cursor))
                    self.assertLessEqual(len(page["events"]), 80)
                    self.assertNotEqual(page["earlier"], cursor)
                    pages.insert(0, page["events"])
                    cursor = page["earlier"]
                self.assertEqual([len(page) for page in pages], [40, 80, 80])
                events = [item for page in pages for item in page]
                self.assertEqual([item["text"] for item in events], list(map(str, range(200))))
                self.assertEqual(len({item["id"] for item in events}), 200)
                if age > timedelta(hours=2):
                    self.assertEqual(len(live["events"]), 80)
                    self.assertIsNotNone(live["earlier"])

    def test_history_block_cursor_crosses_rows_and_checks_positions(self):
        now = datetime.now(timezone.utc) - timedelta(hours=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            records = []
            for start, stop in ((0, 175), (175, 205)):
                blocks = [{"type": "text", "text": str(i)} for i in range(start, stop)]
                blocks.insert(1, {"type": "thinking", "thinking": "hidden"})
                blocks.insert(3, {"type": "text", "text": ""})
                row = json.loads(event("assistant", blocks))
                row["timestamp"] = now.isoformat()
                records.append(json.dumps(row) + "\n")
            path.write_text("".join(records))
            adapter = TranscriptAdapter(path)
            live = adapter.snapshot()
            events = live["events"]
            self.assertEqual(len(events), 80)
            cursor = live["earlier"]
            while cursor is not None:
                page = adapter.earlier_page(live["generation"], cursor)
                self.assertLessEqual(len(page["events"]), 80)
                events = page["events"] + events
                cursor = page["earlier"]
            self.assertEqual([item["text"] for item in events], list(map(str, range(205))))
            self.assertEqual(len({item["id"] for item in events}), 205)
            for cursor in ("row:1:2", "row:0:2", "row:999999:2", "row:1:0", "row:1:-1", "row:bad:2"):
                with self.subTest(cursor=cursor), self.assertRaises(ValueError):
                    adapter.earlier_page(live["generation"], cursor)
            with self.assertRaises(ValueError):
                adapter.earlier_page("stale", live["earlier"])

    def test_history_request_budget_counts_all_skipped_rows(self):
        now = datetime.now(timezone.utc).isoformat()
        skipped = (b"not json\n", b"null\n", event("user", "undated").encode(),
                   (json.dumps({"type": "progress", "timestamp": now}) + "\n").encode())
        payload = b"".join(skipped) * (MAX_HISTORY_SCAN // sum(map(len, skipped)) * 3)

        class CountedSource(io.BytesIO):
            read_bytes = 0

            def read(self, size=-1):
                data = super().read(size)
                self.read_bytes += len(data)
                return data

        adapter = TranscriptAdapter("unused")
        source = CountedSource(payload)
        info = os.stat_result((0, 123, 0, 0, 0, 0, len(payload), 0, 0, 0))
        end = len(payload)
        pages = 0
        while end:
            source.read_bytes = 0
            rows, cursor = adapter.history(source, info, end, paging=True)
            self.assertEqual(rows, [])
            self.assertLessEqual(source.read_bytes + 1, MAX_HISTORY_SCAN)
            next_end = int(str(cursor).removeprefix("scan:")) if cursor else 0
            self.assertLess(next_end, end)
            end = next_end
            pages += 1
        self.assertGreater(pages, 1)

    def test_budget_cursor_preserves_rows_across_partial_record(self):
        self.check_budget_cursor((event("progress", "hidden") * 30000).encode())

    def test_budget_cursor_progresses_through_oversized_and_unfinished_records(self):
        self.check_budget_cursor(b"x" * (MAX_HISTORY_SCAN * 3) + b"\n")
        self.check_budget_cursor(b"x" * (MAX_HISTORY_SCAN * 3))

    def check_budget_cursor(self, skipped):
        now = datetime.now(timezone.utc).isoformat()
        def dated(body):
            return (json.dumps({"type": "assistant", "timestamp": now,
                                "message": {"role": "assistant", "content": body}}) + "\n").encode()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            path.write_bytes(dated("oldest") + skipped)
            if skipped.endswith(b"\n"):
                with path.open("ab") as target:
                    target.write(dated("newest"))
            adapter = TranscriptAdapter(path)
            snapshot = adapter.snapshot()
            texts = [row["text"] for row in snapshot["events"]]
            cursor = snapshot["earlier"]
            self.assertIsNotNone(cursor)
            for _ in range(10):
                page = adapter.earlier_page(snapshot["generation"], cursor)
                texts = [row["text"] for row in page["events"]] + texts
                if page["earlier"] is None:
                    break
                self.assertNotEqual(page["earlier"], cursor)
                cursor = page["earlier"]
            else:
                self.fail("History cursor did not reach the start")
            self.assertEqual(texts, ["oldest", "newest"] if skipped.endswith(b"\n") else ["oldest"])

    def test_recent_claude_history_survives_the_row_and_byte_floors(self):
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for minute in range(121, -1, -1):
                    row = json.loads(event("user", f"{minute} " + "x" * 3000))
                    row["timestamp"] = (now - timedelta(minutes=minute)).isoformat()
                    stream.write(json.dumps(row) + "\n")
            with patch("parlor_room.transcript.time.time", return_value=now.timestamp()):
                events = TranscriptAdapter(path).snapshot()["events"]
            self.assertEqual([int(item["text"].split()[0]) for item in events], list(range(120, -1, -1)))

    def test_earlier_pages_stop_at_one_week_and_reject_a_replaced_file(self):
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            with path.open("w") as stream:
                for hour in reversed(range(200)):
                    row = json.loads(event("assistant", str(hour)))
                    row["timestamp"] = (now - timedelta(hours=hour)).isoformat()
                    stream.write(json.dumps(row) + "\n")
            adapter = TranscriptAdapter(path)
            with patch("parlor_room.transcript.time.time", return_value=now.timestamp()):
                live = adapter.snapshot()
                first = adapter.earlier_page(live["generation"], live["earlier"])
                last = adapter.earlier_page(live["generation"], first["earlier"])
                self.assertIsNone(last["earlier"])
                rows = last["events"] + first["events"] + live["events"]
                self.assertEqual([int(row["text"]) for row in rows], list(reversed(range(169))))
                path.rename(path.with_suffix(".old"))
                path.write_text(event("assistant", "replacement"))
                with self.assertRaises(ValueError):
                    adapter.earlier_page(live["generation"], live["earlier"])

    def test_gemini_preserves_older_row_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            with path.open("w", encoding="utf-8") as stream:
                for step in range(85):
                    row = {"step_index": step, "source": "MODEL", "type": "PLANNER_RESPONSE",
                           "content": str(step), "created_at": "2000-01-01T00:00:00Z"}
                    stream.write(json.dumps(row) + "\n")
            events = TranscriptAdapter(path, provider="gemini").snapshot()["events"]
            self.assertEqual([int(item["text"]) for item in events], list(range(5, 85)))

    def test_duplicate_gemini_steps_keep_latest_and_do_not_use_the_row_floor(self):
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            records = []
            for step, body in ((0, "older"), (1, "old text"), (1, "new text")):
                records.append({"step_index": step, "source": "MODEL", "type": "PLANNER_RESPONSE",
                                "content": body, "created_at": (now - timedelta(hours=3)).isoformat()})
            path.write_text("".join(json.dumps(row) + "\n" for row in records))
            with patch("parlor_room.transcript.MAX_EVENTS", 2):
                snapshot = TranscriptAdapter(path, provider="gemini").snapshot()
            self.assertEqual([row["text"] for row in snapshot["events"]], ["older", "new text"])
            self.assertIsNone(snapshot["earlier"])

    def test_claude_retries_keep_one_row_but_distinct_turns_can_repeat_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            row = json.loads(event("assistant", "same words"))
            first = {**row, "uuid": "00000000-0000-4000-8000-000000000001"}
            other = {**row, "uuid": "00000000-0000-4000-8000-000000000002"}
            path.write_text("".join(json.dumps(record) + "\n" for record in (first, first, other)))
            rows = TranscriptAdapter(path).snapshot()["events"]
            self.assertEqual([row["text"] for row in rows], ["same words", "same words"])
            self.assertEqual(len({row["id"] for row in rows}), 2)

    def test_max_size_partial_record_is_displayed_and_confirmed_once_after_append(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            line = event("user", "boundary").encode()
            split_at = len(line) // 2
            path.write_bytes(line[:split_at])
            adapter = TranscriptAdapter(path)
            receipt = Receipt("boundary", "fixture", 0, 0)
            with patch("parlor_room.transcript.MAX_TAIL", len(line) - 1):
                for chunk in (line[split_at:-1], line[-1:]):
                    self.assertEqual(adapter.snapshot()["events"], [])
                    with path.open("rb") as source:
                        self.assertFalse(receipt.find(source, "claude"))
                        self.assertEqual(receipt.offset, 0)
                    with path.open("ab") as target:
                        target.write(chunk)
                rows = adapter.snapshot()["events"]
                self.assertEqual([row["text"] for row in rows], ["boundary"])
                self.assertEqual(adapter.snapshot()["events"], rows)
                with path.open("rb") as source:
                    self.assertTrue(receipt.find(source, "claude"))
                    self.assertFalse(receipt.find(source, "claude"))

    def test_complete_records_and_rotation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            attachment = json.dumps({"type": "api-request-blob", "message": {"role": "user", "content": "private"}}) + "\n"
            path.write_text(attachment + event("user", "Hello") + event("assistant", [
                {"type": "thinking", "text": "Hidden"}, {"type": "text", "text": "Hi"},
            ]) + '{"partial":', encoding="utf-8")
            adapter = TranscriptAdapter(path)
            self.assertEqual([row["text"] for row in adapter.snapshot()["events"]], ["Hello", "Hi"])
            old = adapter.generation
            path.rename(path.with_suffix(".old"))
            path.write_text(event("assistant", "Recovered"), encoding="utf-8")
            self.assertEqual(adapter.snapshot()["events"][0]["text"], "Recovered")
            self.assertNotEqual(old, adapter.generation)

    def test_claude_hides_injected_rows_in_view_and_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            row = {"type": "user", "message": {"role": "user", "content": "real prompt"}}
            hidden = [
                {**row, "isMeta": True},
                {**row, "isCompactSummary": True},
                {**row, "isSidechain": True},
                {**row, "message": {"role": "user", "content": "<system-reminder>synthetic</system-reminder>"}},
                {**row, "message": {"role": "user", "content": [
                    {"type": "text", "text": "<local-command-stdout>synthetic</local-command-stdout>"},
                ]}},
            ]
            for item in hidden:
                payload = item["message"]["content"]
                injected = payload if isinstance(payload, str) else payload[0]["text"]
                self.assertFalse(matches_receipt(item, "claude", injected, 0))
            path.write_text("".join(json.dumps(item) + "\n" for item in [*hidden, row]), encoding="utf-8")
            events = TranscriptAdapter(path).snapshot()["events"]
            self.assertEqual([(event["role"], event["text"]) for event in events], [("user", "real prompt")])

    def test_claude_shell_and_interruption_rows_are_plain_notices(self):
        notices = [
            "<bash-input>printf example</bash-input>",
            "<bash-stdout>example</bash-stdout><bash-stderr></bash-stderr>",
            "  <bash-stderr>example failure</bash-stderr>",
            "[Request interrupted by user]",
            "[Request interrupted by user for tool use]",
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            for as_blocks in (False, True):
                with self.subTest(as_blocks=as_blocks):
                    def content(body):
                        return [{"type": "text", "text": body}] if as_blocks else body
                    path.write_text(event("user", "real prompt") + "".join(
                        event("user", content(body)) for body in notices
                    ) + event("assistant", "reply"), encoding="utf-8")
                    rows = TranscriptAdapter(path).snapshot()["events"]
                    expected = [("message", "user", "real prompt")]
                    expected += [("notice", "system", body) for body in notices]
                    expected += [("message", "assistant", "reply")]
                    self.assertEqual([(row["kind"], row["role"], row["text"]) for row in rows], expected)
                    for body in notices:
                        with path.open("rb") as source:
                            self.assertFalse(Receipt(body, "fixture", 0, 0).find(source, "claude"))

    def test_claude_notice_detection_preserves_turns_and_mixed_blocks(self):
        prompt = "Explain [Request interrupted by user] and <bash-stdout>"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            path.write_text(event("user", [
                {"type": "text", "text": "[Request interrupted by user]"},
                {"type": "text", "text": prompt},
                {"type": "tool_result", "content": "recorded tool output"},
            ]) + event("assistant", "[Request interrupted by user]") + event("user", prompt),
                            encoding="utf-8")
            rows = TranscriptAdapter(path).snapshot()["events"]
            self.assertEqual([(row["kind"], row["role"]) for row in rows], [
                ("notice", "system"), ("message", "user"), ("tool", "system"),
                ("message", "assistant"), ("message", "user"),
            ])
            self.assertEqual(rows[2]["text"], "recorded tool output")
            with path.open("rb") as source:
                self.assertTrue(Receipt(prompt, "fixture", 0, 0).find(source, "claude"))

    def test_valid_json_without_newline_waits_for_complete_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            path.write_text(event("user", "pending").rstrip("\n"), encoding="utf-8")
            adapter = TranscriptAdapter(path)
            receipt = Receipt("pending", "fixture", 0, 0)
            self.assertEqual(adapter.snapshot()["events"], [])
            with path.open("rb") as source:
                self.assertFalse(receipt.find(source, "claude"))
            self.assertEqual(receipt.offset, 0)
            with path.open("a", encoding="utf-8") as target:
                target.write("\n")
            self.assertEqual(adapter.snapshot()["events"][0]["text"], "pending")
            with path.open("rb") as source:
                self.assertTrue(receipt.find(source, "claude"))

    def test_slow_status_preserves_generation_and_receipt_until_owner_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            path.write_text(event("assistant", "start"), encoding="utf-8")
            adapter = TranscriptAdapter(path, "test.sock", input_uid=1234)
            ready = {"generation": "first", "ready": True}
            replies = [ready, {"reason": "unconfirmed"}, TimeoutError(), ready,
                       {**ready, "generation": "second"}]
            with patch.object(adapter, "exchange", side_effect=replies):
                generation = adapter.snapshot()["generation"]
                adapter.send("first message", generation)
                receipt = adapter.receipt
                slow = adapter.snapshot()
                self.assertEqual(slow["generation"], generation)
                self.assertEqual(slow["delivery"], "pending")
                self.assertIs(adapter.receipt, receipt)
                self.assertFalse(slow["send"])
                self.assertIn("slow", slow["status"])
                resumed = adapter.snapshot()
                self.assertEqual(resumed["generation"], generation)
                self.assertEqual(resumed["delivery"], "pending")
                changed = adapter.snapshot()
                self.assertNotEqual(changed["generation"], generation)
                self.assertEqual(changed["delivery"], "unconfirmed")
                with self.assertRaisesRegex(ValueError, "transcript changed"):
                    adapter.send("next draft", generation)

    def test_pending_receipt_cannot_move_to_a_replacement_transcript(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            path.write_text(event("assistant", "start"), encoding="utf-8")
            adapter = TranscriptAdapter(path)
            adapter.snapshot()
            adapter.receipt = Receipt("pending", adapter.generation, path.stat().st_size, 0)
            adapter.delivery = "pending"
            path.rename(path.with_suffix(".old"))
            path.write_text(event("assistant", "start") + event("user", "pending"), encoding="utf-8")
            self.assertEqual(adapter.snapshot()["delivery"], "unconfirmed")

    def test_claude_mid_turn_input_is_a_receipt_only_in_its_own_form(self):
        now = datetime.now(timezone.utc).isoformat()

        def queued(prompt, **extra):
            return {"type": "attachment", "timestamp": now,
                    "attachment": {"type": "queued_command", "prompt": prompt, **extra}}

        for row in (queued("mid-turn"), queued("mid-turn", commandMode="prompt"),
                    queued([{"type": "text", "text": "mid-turn"}])):
            self.assertTrue(matches_receipt(row, "claude", "mid-turn", 0))
        for row in (queued("mid-turn", commandMode="bash"), {**queued("mid-turn"), "isSidechain": True},
                    {**queued("mid-turn"), "isMeta": True}, queued(["mid-turn"]),
                    queued([{"type": "text", "text": "mid-turn"}, {"type": "text", "text": "more"}]),
                    {"type": "attachment", "attachment": {"type": "silent_turn_reminder", "text": "mid-turn"}},
                    {"type": "attachment", "attachment": "mid-turn"},
                    {"type": "user", "attachment": {"type": "queued_command", "prompt": "mid-turn"}}):
            self.assertFalse(matches_receipt(row, "claude", "mid-turn", 0))
        injected = "<system-reminder>synthetic</system-reminder>"
        self.assertFalse(matches_receipt(queued(injected), "claude", injected, 0))
        old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
        self.assertFalse(matches_receipt({**queued("mid-turn"), "timestamp": old}, "claude", "mid-turn",
                                         datetime.now(timezone.utc).timestamp()))
        # Gemini receipts are unchanged.
        self.assertFalse(matches_receipt(queued("mid-turn"), "gemini", "mid-turn", 0))

    def receipt_session(self, directory, replies):
        path = Path(directory) / "conversation.jsonl"
        path.write_text(event("assistant", "start"), encoding="utf-8")
        adapter = TranscriptAdapter(path, "test.sock", input_uid=1234)
        return path, adapter, patch.object(adapter, "exchange", side_effect=replies)

    @staticmethod
    def append(path, row):
        row = {**row, "timestamp": datetime.now(timezone.utc).isoformat()}
        with path.open("a", encoding="utf-8") as target:
            target.write(json.dumps(row) + "\n")

    def test_idle_send_confirms_at_once(self):
        idle = {"generation": "owner", "ready": True, "phase": "idle"}
        with tempfile.TemporaryDirectory() as directory:
            path, adapter, gate = self.receipt_session(directory, [idle, {"accepted": True}, idle])
            with gate:
                adapter.send("hello", adapter.snapshot()["generation"])
                self.assertEqual(adapter.snapshot()["delivery"], "confirmed")

    def test_registered_session_accepts_new_input_while_receipt_is_pending(self):
        busy = {"generation": "owner", "ready": True, "phase": "busy", "owner_process": {"pid": 1, "start_ticks": 2}}
        with tempfile.TemporaryDirectory() as directory:
            replies = [busy, {"reason": "unconfirmed"}, busy, {"accepted": True}, busy]
            _, adapter, gate = self.receipt_session(directory, replies)
            with gate as exchange:
                generation = adapter.snapshot()["generation"]
                adapter.send("first", generation)
                self.assertTrue(adapter.snapshot()["send"])
                adapter.send("second", generation)
                self.assertEqual(adapter.snapshot()["delivery"], "confirmed")
                requests = [call.args[0] for call in exchange.call_args_list]
                self.assertEqual([r["text"] for r in requests if r["type"] == "send"], ["first", "second"])

    def test_mid_turn_send_confirms_from_queued_command(self):
        busy = {"generation": "owner", "ready": True, "phase": "busy"}
        with tempfile.TemporaryDirectory() as directory:
            path, adapter, gate = self.receipt_session(directory, [busy, {"reason": "unconfirmed"}, busy, busy])
            with gate:
                adapter.send("mid-turn note", adapter.snapshot()["generation"])
                self.assertEqual(adapter.snapshot()["delivery"], "pending")
                self.append(path, {"type": "attachment", "attachment": {
                    "type": "queued_command", "prompt": "mid-turn note", "commandMode": "prompt"}})
                self.assertEqual(adapter.snapshot()["delivery"], "confirmed")

    def timed_out(self, directory, clock):
        """A send whose receipt ran out while the session sat idle; returns the transcript and adapter."""
        idle = {"generation": "owner", "ready": True, "phase": "idle"}
        path, adapter, gate = self.receipt_session(directory, [idle, {"reason": "unconfirmed"}] + [idle] * 20)
        self.enterContext(gate)
        adapter.send("slow note", adapter.snapshot()["generation"])
        for _ in range(4):
            clock[0] += 2
            snapshot = adapter.snapshot()
        self.assertEqual(snapshot["delivery"], "unconfirmed")
        self.assertIsNone(adapter.receipt)
        self.assertTrue(snapshot["send"])
        return path, adapter

    def test_late_match_turns_the_warning_into_delivered(self):
        clock = [1000.0]
        with tempfile.TemporaryDirectory() as directory, \
                patch("parlor_room.transcript.time.monotonic", lambda: clock[0]):
            path, adapter = self.timed_out(directory, clock)
            clock[0] += 30
            self.assertEqual(adapter.snapshot()["delivery"], "unconfirmed", "truly absent so far: warn")
            self.append(path, {"type": "user", "message": {"role": "user", "content": "slow note"}})
            self.assertEqual(adapter.snapshot()["delivery"], "confirmed")

    def test_warning_expires_without_a_later_match(self):
        from parlor_room.transcript import LATE_RECEIPT_SECONDS
        clock = [1000.0]
        with tempfile.TemporaryDirectory() as directory, \
                patch("parlor_room.transcript.time.monotonic", lambda: clock[0]):
            path, adapter = self.timed_out(directory, clock)
            clock[0] += LATE_RECEIPT_SECONDS - 1
            self.assertEqual(adapter.snapshot()["delivery"], "unconfirmed")
            clock[0] += 2
            self.assertIsNone(adapter.snapshot()["delivery"])
            self.assertIsNone(adapter.late)
            # A match after the watch ended does not bring back a status.
            self.append(path, {"type": "user", "message": {"role": "user", "content": "slow note"}})
            self.assertIsNone(adapter.snapshot()["delivery"])

    def test_late_watch_does_not_follow_a_replacement_transcript(self):
        clock = [1000.0]
        with tempfile.TemporaryDirectory() as directory, \
                patch("parlor_room.transcript.time.monotonic", lambda: clock[0]):
            path, adapter = self.timed_out(directory, clock)
            path.rename(path.with_suffix(".old"))
            path.write_text(event("assistant", "start") + event("user", "slow note"), encoding="utf-8")
            self.assertEqual(adapter.snapshot()["delivery"], "unconfirmed")
            self.assertIsNone(adapter.late)

    def test_console_rejects_wrong_gate_peer_before_sending(self):
        with tempfile.TemporaryDirectory() as directory, socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            endpoint = str(Path(directory) / "gate.sock")
            listener.bind(endpoint)
            listener.listen()
            adapter = TranscriptAdapter(Path(directory) / "conversation.jsonl", endpoint, input_uid=os.getuid() + 1)
            try:
                adapter.exchange({"type": "status"}, timeout=0.1)
            except (RuntimeError, OSError) as exc:
                self.assertIsInstance(exc, RuntimeError)
                self.assertIn("different user", str(exc))
            else:
                self.fail("The adapter accepted a socket owned by a different user")
            peer, _ = listener.accept()
            with peer:
                self.assertEqual(peer.recv(1), b"")

    def test_bound_transcript_hides_history_after_owner_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conversation.jsonl"
            path.write_text(event("assistant", "Current history"), encoding="utf-8")
            adapter = TranscriptAdapter(path, owner_process={"pid": 123, "start_ticks": 456})
            with patch("parlor_room.transcript.process_start", return_value=456):
                self.assertEqual(adapter.snapshot()["events"][0]["text"], "Current history")
            for other in (None, 457):
                with patch("parlor_room.transcript.process_start", return_value=other):
                    moved = adapter.snapshot()
                self.assertEqual(moved["events"], [])
                self.assertIsNone(moved["generation"])
                self.assertFalse(moved["send"])
                self.assertIn("Session moved", moved["status"])

    def test_gemini_display_allowlist(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "transcript.jsonl"
            records = [
                {"step_index": 1, "source": "SYSTEM", "type": "SYSTEM_MESSAGE", "content": "internal"},
                {"step_index": 2, "source": "USER_EXPLICIT", "type": "USER_INPUT", "content": "Hello"},
                {"step_index": 3, "source": "MODEL", "type": "PLANNER_RESPONSE", "content": "Hi", "thinking": "private"},
                {"step_index": 4, "source": "MODEL", "type": "GENERIC", "status": "ERROR", "content": "internal error"},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            result = TranscriptAdapter(path, provider="gemini").snapshot()["events"]
            self.assertEqual([row["text"] for row in result], ["Hello", "Hi", "Tool step failed"])
            self.assertEqual([row["role"] for row in result], ["user", "assistant", "system"])

    @unittest.skipUnless(hasattr(socket, "SO_PEERCRED") and os.geteuid() != 0,
                         "requires Linux peer credentials and an unprivileged owner user")
    def test_operator_gate_uses_current_generation_and_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "conversation"
            path.write_text(event("user", "Hello"), encoding="utf-8")
            endpoint = str(root / "gate")
            received = []
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                listener.bind(endpoint)
                listener.listen(1)

                def gate():
                    for _ in range(3):
                        with listener.accept()[0] as client, client.makefile("rb") as stream:
                            request = json.loads(stream.readline())
                            if request["type"] == "status":
                                reply = {"ready": True}
                            else:
                                received.append(request)
                                reply = {"accepted": True}
                            client.sendall(json.dumps({"id": request["id"], **reply}).encode() + b"\n")

                adapter = TranscriptAdapter(path, endpoint, input_uid=os.getuid())
                worker = threading.Thread(target=gate, daemon=True)
                worker.start()
                first = adapter.snapshot()["generation"]
                adapter.send("To the owner", first)
                self.assertEqual(received[0]["transcript"], adapter.generation)
                self.assertEqual(received[0]["text"], "To the owner")
                path.rename(path.with_suffix(".old"))
                path.touch()
                self.assertNotEqual(adapter.snapshot()["generation"], first)
                worker.join(2)
                with self.assertRaises(ValueError):
                    adapter.send("Stale", first)


class SessionsModuleTests(unittest.TestCase):
    """Session, Settings and their helpers live in sessions.py; server.py only uses them."""

    def test_the_classes_and_helpers_are_defined_in_sessions(self):
        from parlor_room import sessions
        for name in ("Session", "Settings", "codex_session", "transcript_session"):
            self.assertEqual(getattr(sessions, name).__module__, "parlor_room.sessions", name)
        self.assertEqual(set(sessions.ADAPTERS), {"codex", "claude", "gemini"})
        self.assertIs(sessions.ADAPTERS["codex"], sessions.codex_session)

    def test_server_defines_none_of_them(self):
        from parlor_room import server
        for name in ("Session", "Settings", "codex_session", "transcript_session", "ADAPTERS", "PRIVATE_NETS"):
            self.assertFalse(hasattr(server, name), name)

    def test_a_session_reads_its_provider_from_the_sessions_table(self):
        from parlor_room import sessions
        adapter = Mock(supports_approvals=False, multiline=False)
        with patch.dict(sessions.ADAPTERS, {"sample": lambda config: adapter}):
            session = sessions.Session({"id": "one", "label": "One", "provider": "sample"})
        self.assertEqual(session.description()["provider"], "sample")
        with self.assertRaises(ValueError):
            sessions.Session({"id": "two", "label": "Two", "provider": "missing"})


class TranscriptTimestampTests(unittest.TestCase):
    def test_provider_timestamps_are_normalized_without_inventing_missing_times(self):
        fixtures = {
            "claude": {"type": "user", "timestamp": "2023-11-14T16:13:20-06:00",
                       "message": {"role": "user", "content": "Draft"}},
            "gemini": {"type": "USER_INPUT", "source": "USER_EXPLICIT", "step_index": 1,
                       "created_at": "2023-11-14T22:13:20.200Z", "content": "Draft"},
        }
        for provider, row in fixtures.items():
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "fixture.jsonl"
                key = "timestamp" if provider == "claude" else "created_at"
                older = {**row, key: "not a timestamp"}
                older["step_index"] = 0
                path.write_text(json.dumps(older) + "\n" + json.dumps(row) + "\n")
                first, latest = TranscriptAdapter(path, provider=provider).snapshot()["events"]
                self.assertNotIn("timestamp", first)
                self.assertEqual(latest["timestamp"], 1700000000)
                self.assertNotIn("time_source", latest)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        transcript = root / "synthetic.jsonl"
        transcript.write_text(event("assistant", "Fixture message"), encoding="utf-8")
        self.access = Access(root / "access.json")
        self.settings = Settings({"bind": "127.0.0.1", "port": 0, "hosts": ["parlor-room.test"],
                                  "clients": ["127.0.0.1/32"], "access_file": str(root / "access.json"),
                                  "sessions": [{"id": "demo", "provider": "claude", "label": "Demo",
                                                "transcript": str(transcript)}]})
        self.server = Server(self.settings)
        self.addCleanup(self.server.server_close)
        worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(self.server.shutdown)

    def request(self, method, path, data=None, cookie=None, origin="http://parlor-room.test", host="parlor-room.test",
                content_type="application/json", timeout=2):
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=timeout)
        headers = {"Host": host}
        if origin is not None:
            headers["Origin"] = origin
        if cookie:
            headers["Cookie"] = cookie
        if data is not None:
            headers["Content-Type"] = content_type
        connection.request(method, path, json.dumps(data) if data is not None else None, headers)
        return connection, connection.getresponse()

    def check(self, expected, method, path, **kwargs):
        connection, response = self.request(method, path, **kwargs)
        try:
            response.read()
            self.assertEqual(response.status, expected)
            return response.getheader("Set-Cookie")
        finally:
            connection.close()

    def test_one_use_enrollment_boundaries_and_reset(self):
        self.check(401, "GET", "/api/sessions")
        self.check(403, "GET", "/", host="unrelated.test")
        key = self.access.rotate()
        self.check(403, "POST", "/api/enroll", data={"key": key}, origin="http://unrelated.test")
        cookie = self.check(200, "POST", "/api/enroll", data={"key": key}).split(";", 1)[0]
        self.check(401, "POST", "/api/enroll", data={"key": key})
        self.check(200, "GET", "/api/sessions", cookie=cookie)
        second = self.check(200, "POST", "/api/enroll", data={"key": self.access.issue()}).split(";", 1)[0]
        self.check(200, "GET", "/api/sessions", cookie=cookie)
        self.check(200, "GET", "/api/sessions", cookie=second)
        self.check(409, "POST", "/api/send", data={"session": "demo", "text": "Hello"}, cookie=cookie)
        self.check(409, "POST", "/api/decision", data={"session": "demo", "id": "1", "decision": "accept"}, cookie=cookie)
        self.access.rotate()
        self.check(401, "GET", "/api/sessions", cookie=cookie)
        self.check(401, "GET", "/api/sessions", cookie=second)

    def test_unauthenticated_actions_do_not_wait_for_locks(self):
        session = self.settings.sessions["demo"]
        for path, lock in (("/api/send", session.lock), ("/api/control", self.access.locked())):
            with self.subTest(path=path):
                held = threading.Event()
                release = threading.Event()

                def hold_lock():
                    with lock:
                        held.set()
                        release.wait()

                worker = threading.Thread(target=hold_lock)
                worker.start()
                try:
                    self.assertTrue(held.wait(2))
                    self.check(401, "POST", path, data={"session": "demo"}, timeout=1)
                finally:
                    release.set()
                    worker.join()

    def test_unauthenticated_actions_do_not_read_body(self):
        with patch.object(WebHandler, "body") as body:
            for path in ("/api/send", "/api/decision", "/api/control"):
                self.check(401, "POST", path, data={"session": "demo"})
            body.assert_not_called()

    def test_send_rechecks_access_after_revocation(self):
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.issue()}).split(";", 1)[0]
        session = self.settings.sessions["demo"]
        authorized = WebHandler.authorized

        body = Mock(wraps=WebHandler.body)

        def revoke_after_authorizing(handler):
            allowed = authorized(handler)
            if allowed and not body.called:
                self.access.rotate()
            return allowed

        with (patch.object(WebHandler, "body", lambda handler: body(handler)),
              patch.object(WebHandler, "authorized", revoke_after_authorizing),
              patch.object(session, "send") as send):
            self.check(401, "POST", "/api/send", cookie=cookie,
                       data={"session": "demo", "text": "Fixture", "generation": "a" * 32})
            send.assert_not_called()

    def history_fixture(self):
        """Enroll a device, count the scans of the demo session, and stop the clock."""
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.issue()}).split(";", 1)[0]
        scan = self.enterContext(patch.object(self.settings.sessions["demo"].adapter, "earlier_page",
                                              return_value={"events": [], "earlier": None}))
        clock = self.enterContext(patch("parlor_room.server.time.monotonic", return_value=time.monotonic()))
        return cookie, scan, clock

    def test_history_scans_are_limited_until_the_window_passes(self):
        cookie, scan, clock = self.history_fixture()
        path = "/api/history?session=demo"
        for _ in range(4):
            self.check(200, "GET", path, cookie=cookie)
        connection, response = self.request("GET", path, cookie=cookie)
        try:
            self.assertEqual(response.status, 429)
            self.assertEqual(response.getheader("Retry-After"), "2")
            self.assertEqual(json.load(response), {"error": "Too many history requests", "retry_after": 2})
        finally:
            connection.close()
        self.assertEqual(scan.call_count, 4)
        clock.return_value += 1.9
        connection, response = self.request("GET", path, cookie=cookie)
        try:
            self.assertEqual((response.status, response.getheader("Retry-After")), (429, "1"))
            response.read()
        finally:
            connection.close()
        self.assertEqual(scan.call_count, 4)
        clock.return_value += 0.2
        self.check(200, "GET", path, cookie=cookie)
        self.assertEqual(scan.call_count, 5)

    def test_history_limits_are_separate_for_each_session(self):
        cookie, scan, _ = self.history_fixture()
        other = Session({"id": "other", "provider": "claude", "label": "Other",
                         "transcript": str(Path(self.temp.name) / "synthetic.jsonl")})
        self.settings.static_sessions["other"] = other
        for _ in range(4):
            self.check(200, "GET", "/api/history?session=demo", cookie=cookie)
        self.check(429, "GET", "/api/history?session=demo", cookie=cookie)
        with patch.object(other.adapter, "earlier_page", return_value={"events": [], "earlier": None}) as second:
            self.check(200, "GET", "/api/history?session=other", cookie=cookie)
            second.assert_called_once()
        self.assertEqual(scan.call_count, 4)

    def test_unauthenticated_history_does_not_charge_the_limit(self):
        cookie, scan, _ = self.history_fixture()
        for _ in range(5):
            self.check(401, "GET", "/api/history?session=demo")
        scan.assert_not_called()
        for _ in range(4):
            self.check(200, "GET", "/api/history?session=demo", cookie=cookie)
        self.assertEqual(scan.call_count, 4)

    def test_a_full_history_window_is_refused_without_the_session_lock(self):
        cookie, scan, _ = self.history_fixture()
        for _ in range(4):
            self.check(200, "GET", "/api/history?session=demo", cookie=cookie)
        # The server answers on its own thread, so this lock would block it.
        with self.settings.sessions["demo"].lock:
            self.check(429, "GET", "/api/history?session=demo", cookie=cookie)
        self.assertEqual(scan.call_count, 4)

    def test_access_cache_tracks_writes_and_expiry(self):
        token = self.access.redeem(self.access.issue())
        access = self.settings.access
        with patch.object(access, "read", wraps=access.read) as read:
            self.assertTrue(access.allows(token))
            self.assertTrue(access.allows(token))
            self.assertEqual(read.call_count, 1)
            with patch("parlor_room.access.time.time", return_value=float("inf")):
                self.assertFalse(access.allows(token))
            self.assertEqual(read.call_count, 1)
            self.access.issue()
            self.assertTrue(access.allows(token))
            self.assertEqual(read.call_count, 2)
            self.access.rotate()
            self.assertFalse(access.allows(token))
            self.assertEqual(read.call_count, 3)

    def test_access_cache_refuses_symlink_after_valid_read(self):
        token = self.access.redeem(self.access.issue())
        access = self.settings.access
        self.assertTrue(access.allows(token))
        target = access.path.with_name("other.json")
        access.path.rename(target)
        access.path.symlink_to(target)
        for _ in range(2):
            with self.assertRaises(OSError):
                access.allows(token)

    def test_sessions_carry_the_site_defaults(self):
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        for path in ("/api/sessions", "/api/sessions?summary=1"):
            with self.subTest(path=path):
                connection, response = self.request("GET", path, cookie=cookie)
                try:
                    body = json.loads(response.read())
                finally:
                    connection.close()
                self.assertEqual(body["site"], {"name": "Parlor Room", "timeZone": "UTC",
                                                "display": {"textSize": "standard", "density": "comfortable",
                                                            "theme": "system"}})
                self.assertEqual([row["id"] for row in body["sessions"]], ["demo"])

    def test_device_preferences_script_is_served(self):
        self.check(200, "GET", "/device-prefs.js")

    def test_theme_script_is_served(self):
        self.check(200, "GET", "/theme.js")

    def test_session_details_script_is_served(self):
        self.check(200, "GET", "/session-details.js")

    def test_enrollment_requires_same_origin_and_json(self):
        key = self.access.rotate()
        for origin in (None, "http://parlor-room.test:81"):
            with self.subTest(origin=origin):
                self.check(403, "POST", "/api/enroll", data={"key": key}, origin=origin)
        self.check(409, "POST", "/api/enroll", data={"key": key}, content_type="text/plain")
        self.check(200, "POST", "/api/enroll", data={"key": key})

    def test_send_requires_authentication_and_safe_request_headers(self):
        self.check(401, "POST", "/api/send", data={"session": "demo", "text": "fixture", "generation": "0" * 32})
        self.check(403, "GET", "/api/sessions", host="unrelated.test", origin=None)
        self.check(403, "GET", "/", origin="http://parlor-room.test:81")
        connection, response = self.request("GET", "/", origin=None)
        try:
            self.assertEqual(response.status, 200)
            self.assertIn("frame-ancestors 'none'", response.getheader("Content-Security-Policy", ""))
            response.read()
        finally:
            connection.close()

    def test_turn_control_checks_origin_and_authentication(self):
        payload = {"session": "demo", "action": "stop", "token": "a" * 32, "generation": "b" * 32}
        self.check(401, "POST", "/api/control", data=payload)
        self.check(403, "POST", "/api/control", data=payload, origin=None)
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        session = self.settings.sessions["demo"]
        session.send_enabled = True
        with patch.object(session.adapter, "control") as control:
            self.check(200, "POST", "/api/control", data=payload, cookie=cookie)
            control.assert_called_once_with("stop", "a" * 32, "b" * 32)
            control.reset_mock()
            for action in ("steer", "run", "edit", "delete"):
                payload.update(action=action, text="Draft")
                self.check(409, "POST", "/api/control", data=payload, cookie=cookie)
            control.assert_not_called()

    def test_standalone_assets_are_served_from_the_same_origin(self):
        def read_asset(url, kind):
            connection, response = self.request("GET", url, origin=None)
            try:
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Content-Type").split(";")[0], kind)
                self.assertIn("manifest-src 'self'", response.getheader("Content-Security-Policy"))
                return response.read()
            finally:
                connection.close()

        page = read_asset("/", "text/html")
        self.assertIn(b'<link rel="manifest" href="/app.webmanifest">', page)
        self.assertIn(b'name="apple-mobile-web-app-capable" content="yes"', page)
        # Every script and stylesheet in the web folder is served: a new module cannot ship unreachable.
        web = Path(__file__).resolve().parents[1] / "parlor_room" / "web"
        for asset, kind in [(path.name, "text/javascript") for path in sorted(web.glob("*.js"))] + [
                (path.name, "text/css") for path in sorted(web.glob("*.css"))]:
            with self.subTest(asset=asset):
                self.assertTrue(read_asset("/" + asset, kind))
        manifest = json.loads(read_asset("/app.webmanifest", "application/manifest+json"))
        self.assertEqual((manifest["display"], manifest["start_url"], manifest["scope"]),
                         ("standalone", "/", "/"))
        self.assertEqual({(row["purpose"], row["sizes"]) for row in manifest["icons"]},
                         {("any", "192x192"), ("any", "512x512"), ("maskable", "512x512")})
        for icon in manifest["icons"]:
            with self.subTest(icon=icon["src"]):
                image = read_asset(icon["src"], "image/png")
                self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
                dimensions = [int.from_bytes(image[offset:offset + 4], "big") for offset in (16, 20)]
                self.assertEqual("x".join(map(str, dimensions)), icon["sizes"])
        self.check(403, "GET", "/app.webmanifest", host="unrelated.test", origin=None)

    def test_enrollment_cli_refuses_non_tty_output(self):
        config = Path(self.temp.name) / "cli.json"
        config.write_text(json.dumps({"binds": ["127.0.0.1"], "port": 0, "hosts": ["parlor-room.test"],
                                     "clients": ["127.0.0.1/32"], "access_file": str(Path(self.temp.name) / "cli-access"),
                                     "sessions": []}))
        stdout = io.StringIO()
        with (contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()),
              patch("parlor_room.server.Access.issue") as issue):
            with self.assertRaises(SystemExit):
                main(["key", str(config), "http://parlor-room.test"])
        issue.assert_not_called()
        self.assertEqual(stdout.getvalue(), "")

    def test_enrollment_cli_checks_configured_uid_and_origin_without_tty(self):
        config = Path(self.temp.name) / "cli.json"
        config.write_text(json.dumps({"binds": ["127.0.0.1"], "port": 0, "hosts": ["parlor-room.test"],
                                     "clients": ["127.0.0.1/32"], "access_file": str(Path(self.temp.name) / "cli-access"),
                                     "enrollment_uid": 999, "sessions": []}))
        args = ["key", str(config)]
        origin = "http://parlor-room.test"
        stdout = io.StringIO()
        with (contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()),
              patch("parlor_room.server.Access.issue", return_value="synthetic-link") as issue):
            with patch("parlor_room.server.os.geteuid", return_value=1000):
                with self.assertRaises(SystemExit):
                    main([*args, origin])
            with patch("parlor_room.server.os.geteuid", return_value=999):
                with self.assertRaises(SystemExit):
                    main([*args, "http://unrelated.test"])
                main([*args, origin])
        issue.assert_called_once_with(reset=True)
        self.assertEqual(stdout.getvalue(), origin + "/#key=synthetic-link\n")

    def test_unchanged_stream_snapshot_still_reports_liveness(self):
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        with (patch("parlor_room.server.STREAM_SECONDS", 0.09),
              patch("parlor_room.server.STREAM_POLL_SECONDS", 0.02)):
            connection, response = self.request("GET", "/api/events?session=demo", cookie=cookie)
            try:
                body = response.read()
            finally:
                connection.close()
        self.assertEqual(body.count(b"event: snapshot"), 1)
        self.assertIn(b"event: heartbeat\ndata: {}\n\n", body)

    def test_stream_sends_rotation_before_planned_close(self):
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        with patch("parlor_room.server.STREAM_SECONDS", 0.05):
            connection, response = self.request("GET", "/api/events?session=demo", cookie=cookie)
            try:
                body = response.read()
            finally:
                connection.close()
        self.assertTrue(body.startswith(b"retry: 500\n\nevent: snapshot\n"))
        self.assertTrue(body.endswith(b"event: rotate\ndata: {}\n\n"))

    def test_audit_records_outcome_without_enrollment_data(self):
        key = self.access.rotate()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.check(200, "POST", "/api/enroll", data={"key": key})
        self.assertNotIn(key, stderr.getvalue())
        record = json.loads(stderr.getvalue())
        self.assertEqual(set(record), {"action", "result", "time"})
        self.assertEqual(record["action"], "enroll")
        self.assertEqual(record["result"], "accepted")

    def test_terminal_provider_rejects_multiline_with_clear_error(self):
        self.settings.sessions["demo"].send_enabled = True
        key = self.access.rotate()
        cookie = self.check(200, "POST", "/api/enroll", data={"key": key}).split(";", 1)[0]
        connection, response = self.request("POST", "/api/send", cookie=cookie,
                                            data={"session": "demo", "generation": "0" * 32,
                                                  "text": "Line one\nLine two"})
        try:
            self.assertEqual(response.status, 422)
            self.assertIn("accepts one line", json.load(response)["error"])
        finally:
            connection.close()

    def test_event_stream_delivers_snapshot_and_ends_on_reset(self):
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        connection, response = self.request("GET", "/api/events?session=demo", cookie=cookie)
        try:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.readline(), b"retry: 500\n")
            self.assertEqual(response.readline(), b"\n")
            self.assertEqual(response.readline(), b"event: snapshot\n")
            self.assertIn(b"Fixture message", response.readline())
            self.assertEqual(response.readline(), b"\n")
            self.access.rotate()
            self.assertEqual(response.read(), b"")
        finally:
            connection.close()

    def connect(self):
        client = socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2)
        self.addCleanup(client.close)
        return client

    def closed_while_trickling(self, client, piece, seconds=3):
        """Send one piece every 0.2 s; return how long the server kept the connection, or None if it still does."""
        client.settimeout(0.2)
        started = time.monotonic()
        while time.monotonic() - started < seconds:
            try:
                client.sendall(piece)
                if not client.recv(4096):
                    return time.monotonic() - started
            except TimeoutError:
                continue
            except ConnectionError:
                return time.monotonic() - started
        return None

    def wait_for_free_slots(self):
        deadline = time.monotonic() + 2
        while self.server.client_slots.counts and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(self.server.client_slots.counts, {})

    def test_deadline_closes_slow_headers(self):
        with patch("parlor_room.server.REQUEST_READ_SECONDS", 1):
            client = self.connect()
            client.sendall(b"GET /api/sessions HTTP/1.1\r\n")
            elapsed = self.closed_while_trickling(client, b"X")
        self.assertIsNotNone(elapsed)
        self.assertGreater(elapsed, 0.5)
        self.assertLess(elapsed, 2)
        self.wait_for_free_slots()

    def test_deadline_covers_the_tls_handshake(self):
        self.settings.certificate = "unused: the handshake never gets that far"
        self.server.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        with patch("parlor_room.server.REQUEST_READ_SECONDS", 1):
            client = self.connect()
            # The header of a 512-byte handshake record that never completes.
            client.sendall(b"\x16\x03\x01\x02\x00")
            elapsed = self.closed_while_trickling(client, b"\x01")
        self.assertIsNotNone(elapsed)
        self.assertGreater(elapsed, 0.5)
        self.assertLess(elapsed, 2)
        self.wait_for_free_slots()

    def test_deadline_closes_a_stalled_body_without_acting_on_it(self):
        key = self.access.issue()
        # The part that arrives is valid JSON by itself, so only the length shows that it is cut.
        part = json.dumps({"key": key}).encode()
        with (patch("parlor_room.server.REQUEST_READ_SECONDS", 1),
              patch.object(self.settings.access, "redeem") as redeem):
            client = self.connect()
            client.settimeout(3)
            started = time.monotonic()
            client.sendall(b"POST /api/enroll HTTP/1.1\r\nHost: parlor-room.test\r\n"
                           b"Origin: http://parlor-room.test\r\nContent-Type: application/json\r\n"
                           b"Content-Length: %d\r\n\r\n" % (len(part) + 50) + part)
            self.assertEqual(client.recv(4096), b"")
            self.assertLess(time.monotonic() - started, 2)
            self.wait_for_free_slots()
            redeem.assert_not_called()

    def test_deadline_does_not_cut_an_open_stream(self):
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        with (patch("parlor_room.server.REQUEST_READ_SECONDS", 0.5),
              patch("parlor_room.server.STREAM_SECONDS", 1.2),
              patch("parlor_room.server.STREAM_POLL_SECONDS", 0.1)):
            connection, response = self.request("GET", "/api/events?session=demo", cookie=cookie)
            try:
                body = response.read()
            finally:
                connection.close()
        self.assertIn(b"event: heartbeat\ndata: {}\n\n", body)
        self.assertTrue(body.endswith(b"event: rotate\ndata: {}\n\n"))

    def test_one_address_cannot_take_every_connection(self):
        self.settings.clients = (ipaddress.ip_network("127.0.0.0/8"),)
        second = Server(self.settings, connections=self.server.connections, streams=self.server.streams,
                        client_slots=self.server.client_slots)
        self.addCleanup(second.server_close)
        threading.Thread(target=second.serve_forever, daemon=True).start()
        self.addCleanup(second.shutdown)

        def status(port, source):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2, source_address=(source, 0))
            try:
                connection.request("GET", "/", headers={"Host": "parlor-room.test"})
                response = connection.getresponse()
                response.read()
                return response.status
            finally:
                connection.close()

        ports = (self.server.server_port, second.server_port)
        cookie = self.check(200, "POST", "/api/enroll", data={"key": self.access.rotate()}).split(";", 1)[0]
        self.wait_for_free_slots()
        with (patch("parlor_room.server.PER_CLIENT_CONNECTIONS", 2),
              patch("parlor_room.server.STREAM_POLL_SECONDS", 0.05)):
            # Two open streams hold the slots. Connections that sent nothing would not: the room closes the
            # oldest of those for a new connection (tests/test_idle_connections.py).
            streams = [self.request("GET", "/api/events?session=demo", cookie=cookie) for _ in range(2)]
            for connection, response in streams:
                self.addCleanup(connection.close)
                self.assertEqual(response.status, 200)
            self.assertEqual(self.server.client_slots.counts, {"127.0.0.1": 2})
            for port in ports:
                with self.subTest(listener=ports.index(port)):
                    with self.assertRaises(ConnectionError):
                        status(port, "127.0.0.1")
                    self.assertEqual(status(port, "127.0.0.2"), 200)
            for connection, _ in streams:
                connection.close()
            self.wait_for_free_slots()
            self.assertEqual(status(ports[0], "127.0.0.1"), 200)

    def test_a_full_room_gives_the_client_slot_back(self):
        held = 0
        while self.server.connections.acquire(blocking=False):
            held += 1
        try:
            with self.assertRaises(ConnectionError):
                self.request("GET", "/")
            self.wait_for_free_slots()
        finally:
            self.server.connections.release(held)
        self.check(200, "GET", "/")

    def test_public_binding_and_public_clients_are_rejected(self):
        with self.assertRaises(ValueError):
            Settings({"bind": "0.0.0.0"})
        with self.assertRaises(ValueError):
            Settings({"bind": "127.0.0.1", "port": 0, "clients": ["0.0.0.0/0"]})
