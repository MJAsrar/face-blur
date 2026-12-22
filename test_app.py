import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import app
from blur_faces import PADDING
from people import Piece


def oval(box):
    """What cover() in blur_faces.py draws for a box."""
    x, y, w, h = box
    grow = 1 + PADDING
    return (x + w / 2, y + h / 2, w / 2 * grow + 2, h / 2 * grow + 2)


def drawn(start, end, *keys):
    return {"id": "a", "start": start, "end": end,
            "keys": [dict(zip(("i", "x", "y", "rx", "ry"), key)) for key in keys]}


class DrawnBlurs(unittest.TestCase):
    still = [(0, 0)] * 100

    def near(self, box, expected):
        for got, wanted in zip(oval(box), expected):
            self.assertAlmostEqual(got, wanted)

    def test_covers_exactly_what_was_drawn(self):
        boxes = app.drawn_boxes(drawn(10, 20, (10, 300, 200, 50, 60)), self.still)
        self.assertEqual(sorted(boxes), list(range(10, 21)))
        self.near(boxes[10], (300, 200, 50, 60))
        self.near(boxes[20], (300, 200, 50, 60))

    def test_moves_with_the_camera(self):
        camera = [(i * 3, -i) for i in range(100)]
        boxes = app.drawn_boxes(drawn(10, 20, (10, 300, 200, 50, 60)), camera)
        self.near(boxes[20], (330, 190, 50, 60))

    def test_moves_smoothly_between_the_places_it_was_put(self):
        blur = drawn(0, 40, (10, 300, 200, 50, 60), (30, 400, 200, 70, 60))
        boxes = app.drawn_boxes(blur, self.still)
        self.near(boxes[0], (300, 200, 50, 60))
        self.near(boxes[20], (350, 200, 60, 60))
        self.near(boxes[40], (400, 200, 70, 60))

    def test_stays_inside_the_video(self):
        boxes = app.drawn_boxes(drawn(-5, 500, (10, 300, 200, 50, 60)), self.still)
        self.assertEqual((min(boxes), max(boxes)), (0, 99))


class Choices(unittest.TestCase):
    pieces = {key: Piece(0, {n: (n, n, 50, 50)}, []) for n, key in enumerate("abc")}

    def test_only_chosen_people_are_left_alone(self):
        hidden = app.covered(self.pieces, {"visible": ["b"], "drawn": []}, [(0, 0)] * 9)
        self.assertEqual([min(boxes) for boxes in hidden], [0, 2])

    def test_nobody_is_visible_to_begin_with(self):
        hidden = app.covered(self.pieces, app.clean({}, self.pieces), [(0, 0)] * 9)
        self.assertEqual(len(hidden), 3)

    def test_unknown_people_are_dropped(self):
        self.assertEqual(app.clean({"visible": ["z", "a"]}, self.pieces)["visible"], ["a"])

    def test_never_replaces_a_video(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "trip.mov")
            self.assertEqual(app.free_name(source).name, "trip_blurred.mp4")
            Path(folder, "trip_blurred.mp4").touch()
            self.assertEqual(app.free_name(source).name, "trip_blurred_2.mp4")


class Leftovers(unittest.TestCase):
    def test_only_previews_of_stopped_apps_are_deleted(self):
        done = subprocess.Popen([sys.executable, "-c", ""])
        done.wait()
        with tempfile.TemporaryDirectory() as folder:
            names = {who: Path(folder, name) for who, name in {
                "stopped": f"{app.TEMPORARY}{done.pid}-abc",
                "running": f"{app.TEMPORARY}{os.getpid()}-abc",
                "someone else's": "face-blur-notes-abc",
            }.items()}
            for path in names.values():
                path.mkdir()
                Path(path, "preview.mp4").touch()
            with unittest.mock.patch.object(tempfile, "gettempdir", lambda: folder):
                app.clear_leftovers()
            left = [who for who, path in names.items() if path.exists()]
        self.assertEqual(left, ["running", "someone else's"])


class Server(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.app = app.App(folder.name)
        preview = Path(folder.name, "preview.mp4")
        preview.write_bytes(bytes(range(100)))
        self.chosen = []
        self.app.project = SimpleNamespace(
            id="this", stage="ready", doing="", preview=preview, pictures=[b"picture"], progress=1,
            error=None, saving={"stage": "idle"}, source=Path("trip.mov"),
            choose=self.chosen.append, close=lambda: None,
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.handler(self.app))
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def ask(self, path, method="GET", body=None, headers={}):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        self.addCleanup(connection.close)
        connection.request(method, path, body, headers)
        answer = connection.getresponse()
        return answer.status, answer.read(), answer

    def inside(self, route, *args, **kwargs):
        return self.ask(f"/{self.app.key}/{route}", *args, **kwargs)

    def test_page_opens_with_the_key(self):
        self.assertEqual(self.inside("")[0], 200)
        self.assertEqual(self.inside("person/0")[1], b"picture")

    def test_nothing_without_the_key(self):
        for path in ("/", "/state", "/preview", "/person/0", "/wrong/state", f"/{self.app.key}"):
            self.assertEqual(self.ask(path)[0], 404, path)
        self.assertEqual(self.ask("/choices", "POST", "{}")[0], 404)

    def test_nothing_under_another_name(self):
        for host in ("evil.example", f"localhost:{self.port}", f"evil.example:{self.port}"):
            self.assertEqual(self.inside("state", headers={"Host": host})[0], 404, host)
        body = json.dumps({"id": "this", "visible": []})
        self.assertEqual(self.inside("choices", "POST", body, {"Host": "evil.example"})[0], 404)
        self.assertEqual(self.chosen, [])

    def test_no_other_files(self):
        for route in ("app.py", "../app.py", "person/1", "person/-1", "saved/"):
            self.assertEqual(self.inside(route)[0], 404, route)

    def test_video_comes_in_parts(self):
        status, body, answer = self.inside("preview", headers={"Range": "bytes=10-19"})
        self.assertEqual((status, body), (206, bytes(range(10, 20))))
        self.assertEqual(answer.getheader("Content-Range"), "bytes 10-19/100")
        self.assertEqual(self.inside("preview", headers={"Range": "bytes=90-"})[1], bytes(range(90, 100)))
        self.assertEqual(self.inside("preview", headers={"Range": "bytes=100-"})[0], 416)
        self.assertEqual(self.inside("preview")[1], bytes(range(100)))

    def test_page_is_not_kept_waiting_while_a_video_is_picked(self):
        answer, opened = threading.Event(), []
        self.app.open = opened.append
        with unittest.mock.patch.object(app, "ask_for_video", lambda: answer.wait(5) and Path("b.mov")):
            self.assertTrue(json.loads(self.inside("open", "POST")[1])["asking"])
            self.assertTrue(json.loads(self.inside("open", "POST")[1])["asking"])
            answer.set()
            with self.app.asking:
                self.assertEqual(opened, [Path("b.mov")])
        self.assertFalse(json.loads(self.inside("state")[1])["asking"])

    def test_choices_for_another_video_are_refused(self):
        self.assertEqual(self.inside("choices", "POST", json.dumps({"id": "old"}))[0], 400)
        self.assertEqual(self.inside("choices", "POST", "nonsense")[0], 400)
        self.assertEqual(self.chosen, [])
        self.assertEqual(self.inside("choices", "POST", json.dumps({"id": "this"}))[0], 200)
        self.assertEqual(self.chosen, [{"id": "this"}])


if __name__ == "__main__":
    unittest.main()
