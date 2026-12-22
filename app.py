"""Choose who stays visible in a video, and blur everyone else.

    uv run app.py
    uv run app.py holiday.mov

Opens a page in your browser. Everything runs on this computer.
"""

import argparse
import gzip
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import accumulate
from pathlib import Path

from blur_faces import PADDING, VideoError, draw, probe, scan
from people import group, look_at, split
from tracking import follow

HERE = Path(__file__).parent
SAVED = HERE / "saved"
SAVED_VERSION = 1

THRESHOLD = 0.4

# The preview is a smaller copy, so it plays smoothly in any browser.
PREVIEW_SIZE = 1280

TEMPORARY = "face-blur-"
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)

# People on screen for less than this many seconds in all are listed separately.
BRIEF = 1.0


class Cancelled(Exception):
    pass


class Project:
    """One open video: who was found in it, and who should stay visible."""

    def __init__(self, source, folder):
        self.id = secrets.token_hex(4)
        self.source = source
        self.folder = folder
        self.stage, self.progress, self.error = "search", 0.0, None
        self.doing = "Opening"
        self.saving = {"stage": "idle"}
        self.preview = None
        self.cancelled = False
        self.lock = threading.Lock()
        self.threads = []

        stat = source.stat()
        mark = hashlib.sha256(f"{source.resolve()}|{stat.st_size}|{stat.st_mtime_ns}".encode())
        name = f"{source.stem}-{mark.hexdigest()[:10]}"
        self.scan_file = SAVED / f"{name}.faces.json.gz"
        self.choices_file = SAVED / f"{name}.choices.json"
        self.choices = {"visible": [], "drawn": []}

    def run(self, work, *args):
        thread = threading.Thread(target=work, args=args, daemon=True)
        self.threads.append(thread)
        thread.start()

    def close(self):
        """Stop, and give an unfinished save the time to clear up after itself."""
        self.cancelled = True
        for thread in self.threads:
            thread.join(10)
        if self.preview:
            self.preview.unlink(missing_ok=True)

    # Preparing

    def prepare(self):
        try:
            self.video = probe(self.source)
            expected = max(1, round(self.video["duration"] * self.video["rate"]))
            searched = self.scan_file.exists()
            if not searched:
                self.search(expected)
            sightings, motion, cuts = self.load_scan()
            self.find_people(sightings, motion, cuts, 0 if searched else 0.75)
            self.load_choices()
            self.stage = "ready"
        except Cancelled:
            pass
        except VideoError as error:
            self.stage, self.error = "error", str(error)
        except Exception as error:
            self.stage, self.error = "error", f"Something went wrong: {error}"
            raise

    def reporter(self, start, end, expected):
        def report(count):
            if self.cancelled:
                raise Cancelled
            self.progress = start + (end - start) * min(1, count / expected)
        return report

    def search(self, expected):
        self.doing = "Finding faces"
        sightings, motion, cuts = scan(
            self.source, self.video, THRESHOLD, self.reporter(0, 0.75, expected)
        )
        content = {
            "version": SAVED_VERSION,
            "sightings": [[[round(n, 3) for n in face] for face in faces] for faces in sightings],
            "motion": [[round(n, 4) for n in step] for step in motion],
            "cuts": sorted(cuts),
        }
        SAVED.mkdir(exist_ok=True)
        write(self.scan_file, gzip.compress(json.dumps(content).encode()))

    def load_scan(self):
        content = json.loads(gzip.decompress(self.scan_file.read_bytes()))
        if content.get("version") != SAVED_VERSION:
            raise VideoError(f"Delete {self.scan_file.name} and open the video again")
        return content["sightings"], content["motion"], set(content["cuts"])

    def find_people(self, sightings, motion, cuts, start):
        self.doing = "Telling people apart"
        video, rate = self.video, float(self.video["rate"])
        self.count, self.cuts = len(sightings), sorted(cuts)
        self.camera = list(zip(accumulate(m[0] for m in motion), accumulate(m[1] for m in motion)))
        tracks = follow(
            sightings, motion, cuts, rate, THRESHOLD, (video["width"], video["height"])
        )
        preview = self.make_preview()
        try:
            looks, plain = look_at(
                self.source, video, sightings, tracks, self.reporter(start, 0.99, self.count)
            )
            if preview.wait() != 0:
                raise VideoError(f"Couldn't make a preview of {self.source.name}")
        finally:
            if preview.poll() is None:
                preview.kill()
                preview.wait()

        pieces = [
            piece for t, boxes in enumerate(tracks) for piece in split(t, boxes, looks[t])
        ]
        self.pieces = {name(piece): piece for piece in pieces}
        names = list(map(name, pieces))

        self.people, self.pictures = [], []
        for members in group(pieces, self.camera, rate):
            best = max(
                (look for m in members for look in pieces[m].looks),
                key=lambda look: look.quality, default=None,
            )
            first = pieces[members[0]]
            shown = len(set().union(*(pieces[m].boxes for m in members)))
            self.people.append({
                "pieces": [names[m] for m in members],
                "best": best.frame if best else (first.first + first.last) // 2,
                "shown": shown,
                "brief": shown < BRIEF * rate,
                "picture": best.picture if best else plain[first.track],
            })
        self.people.sort(key=lambda person: -person["shown"])
        self.pictures = [person.pop("picture") for person in self.people]

    def make_preview(self):
        video = self.video
        self.preview = self.folder / f"{secrets.token_hex(4)}.mp4"
        scale = min(1, PREVIEW_SIZE / max(video["width"], video["height"]))
        size = [max(2, round(side * scale / 2) * 2) for side in (video["width"], video["height"])]
        # The same steady frame rate as the search, so frame numbers mean the same thing.
        return subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(self.source),
             "-map", f"0:{video['index']}", "-map", "0:a:0?",
             "-vf", f"fps={video['rate']}:start_time=0,scale={size[0]}:{size[1]}",
             "-c:v", "libx264", "-preset", "superfast", "-crf", "20", "-pix_fmt", "yuv420p",
             "-g", str(max(1, round(video["rate"] / 2))), "-c:a", "aac", "-map_metadata", "-1",
             "-movflags", "+faststart", str(self.preview)],
        )

    # Choosing

    def load_choices(self):
        if self.choices_file.exists():
            self.choices = clean(json.loads(self.choices_file.read_text()), self.pieces)

    def choose(self, choices):
        with self.lock:
            self.choices = clean(choices, self.pieces)
            write(self.choices_file, json.dumps(self.choices).encode())

    def describe(self):
        return {
            "id": self.id,
            "name": self.source.name,
            "width": self.video["width"],
            "height": self.video["height"],
            "rate": float(self.video["rate"]),
            "count": self.count,
            "cuts": self.cuts,
            "padding": PADDING,
            "camera": [[round(x, 2), round(y, 2)] for x, y in self.camera],
            "people": self.people,
            "pieces": {
                key: {
                    "first": piece.first,
                    "boxes": [
                        [round(n, 1) for n in piece.boxes[i]]
                        for i in range(piece.first, piece.last + 1)
                    ],
                }
                for key, piece in self.pieces.items()
            },
            "choices": self.choices,
        }

    # Saving

    def save(self):
        if self.saving["stage"] == "saving":
            return
        output = free_name(self.source)
        self.saving = {"stage": "saving", "progress": 0}
        with self.lock:
            hidden = covered(self.pieces, self.choices, self.camera)
        self.run(self.write_video, output, hidden)

    def write_video(self, output, hidden):
        def report(count):
            if self.cancelled:
                raise Cancelled
            self.saving = {"stage": "saving", "progress": min(1, count / self.count)}
        try:
            draw(self.source, self.video, output, hidden, "blur", report)
            self.saving = {"stage": "saved", "path": str(output), "name": output.name}
        except Cancelled:
            pass
        except (VideoError, OSError) as error:
            self.saving = {"stage": "error", "error": str(error)}


def write(path, data):
    """Write to one side first, so a crash can't leave half a file."""
    path.parent.mkdir(exist_ok=True)
    unfinished = path.with_name(path.name + ".part")
    unfinished.write_bytes(data)
    unfinished.replace(path)


def name(piece):
    """The same for the same stretch every time, so saved choices still fit."""
    x, y, *_ = piece.boxes[piece.first]
    return f"{piece.first}-{piece.last}-{round(x)}-{round(y)}"


def clean(choices, pieces):
    """Keep only what makes sense. Anything unknown is dropped, which leaves it blurred."""
    drawn = []
    for blur in choices.get("drawn", []):
        keys = sorted(
            ({k: float(key[k]) for k in ("x", "y", "rx", "ry")} | {"i": int(key["i"])}
             for key in blur["keys"]),
            key=lambda key: key["i"],
        )
        if keys and int(blur["start"]) <= int(blur["end"]):
            drawn.append({
                "id": str(blur["id"]), "start": int(blur["start"]), "end": int(blur["end"]),
                "keys": keys,
            })
    return {"visible": [p for p in choices.get("visible", []) if p in pieces], "drawn": drawn}


def covered(pieces, choices, camera):
    """Everything to blur: every piece not chosen to stay visible, plus the drawn blurs."""
    visible = set(choices["visible"])
    hidden = [piece.boxes for key, piece in pieces.items() if key not in visible]
    return hidden + [drawn_boxes(blur, camera) for blur in choices["drawn"]]


def drawn_boxes(blur, camera):
    """A drawn blur moves with the camera, and smoothly between the places it was put.

    The page does the same sums to show the preview.
    """
    keys = blur["keys"]
    boxes = {}
    for i in range(max(0, blur["start"]), min(len(camera), blur["end"] + 1)):
        before = max((k for k in keys if k["i"] <= i), key=lambda k: k["i"], default=keys[0])
        after = min((k for k in keys if k["i"] >= i), key=lambda k: k["i"], default=keys[-1])
        gap = after["i"] - before["i"]
        t = (i - before["i"]) / gap if gap else 0
        (ax, ay), (bx, by) = (camera[min(len(camera) - 1, k["i"])] for k in (before, after))
        x = (before["x"] - ax) * (1 - t) + (after["x"] - bx) * t + camera[i][0]
        y = (before["y"] - ay) * (1 - t) + (after["y"] - by) * t + camera[i][1]
        # Turned into the box that comes out as this oval once cover() has added padding.
        w, h = (
            2 * max(1, before[r] * (1 - t) + after[r] * t - 2) / (1 + PADDING) for r in ("rx", "ry")
        )
        boxes[i] = (x - w / 2, y - h / 2, w, h)
    return boxes


def free_name(source):
    """Never replace a video that's already there."""
    output, n = source.with_name(f"{source.stem}_blurred.mp4"), 2
    while output.exists():
        output, n = source.with_name(f"{source.stem}_blurred_{n}.mp4"), n + 1
    return output


def ask_for_video():
    """Show the Mac's own file picker. The browser wouldn't tell us where the file is."""
    if sys.platform != "darwin":
        raise VideoError("Start with the video instead: uv run app.py holiday.mov")
    result = subprocess.run(
        ["osascript", "-e", "tell me to activate",
         "-e", 'POSIX path of (choose file with prompt "Choose a video" of type {"public.movie"})'],
        capture_output=True, text=True,
    )
    return Path(result.stdout.strip()) if result.returncode == 0 else None


class App:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.key = secrets.token_urlsafe(18)
        self.project = None
        self.asking = threading.Lock()
        self.problem = None

    def open(self, source):
        previous, self.project = self.project, Project(source, self.folder)
        self.project.run(self.project.prepare)
        if previous:
            previous.close()

    def pick(self):
        """Ask for a video, without keeping the page waiting for the answer."""
        if self.asking.acquire(blocking=False):
            self.problem = None
            threading.Thread(target=self.wait_for_video, daemon=True).start()

    def wait_for_video(self):
        try:
            source = ask_for_video()
            if source:
                self.open(source)
        except VideoError as error:
            self.problem = str(error)
        finally:
            self.asking.release()

    def state(self):
        project, asking = self.project, self.asking.locked()
        if project is None:
            return {"stage": "start", "asking": asking, "error": self.problem}
        return {
            "id": project.id, "name": project.source.name, "stage": project.stage,
            "doing": project.doing, "progress": project.progress, "error": project.error,
            "saving": project.saving, "asking": asking,
        }


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def route(self):
            """The part of the address after the secret key, or None for strangers.

            Other websites can reach a server on this computer. Without the key they get
            nothing, and checking the host stops them disguising their address as this one.
            """
            host = self.headers.get("Host", "")
            if host != f"127.0.0.1:{self.server.server_address[1]}":
                return None
            prefix = f"/{app.key}/"
            path = self.path.split("?")[0]
            return path[len(prefix):] if path.startswith(prefix) else None

        def do_GET(self):
            route, project = self.route(), app.project
            if route == "":
                self.reply((HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
            elif route == "state":
                self.reply_json(app.state())
            elif project and project.stage == "ready":
                if route == "project":
                    self.reply_json(project.describe())
                elif route and route.startswith("preview"):
                    self.reply_file(project.preview, "video/mp4")
                elif route and (match := re.fullmatch(r"person/(\d+)", route)) \
                        and int(match[1]) < len(project.pictures):
                    self.reply(project.pictures[int(match[1])], "image/jpeg")
                else:
                    self.refuse()
            else:
                self.refuse()

        def do_POST(self):
            body = self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 20_000_000))
            route, project = self.route(), app.project
            try:
                if route == "open":
                    app.pick()
                elif route in ("choices", "save") and project and project.stage == "ready":
                    choices = json.loads(body)
                    if choices.get("id") != project.id:
                        raise VideoError("Another video is open now. Reload this page.")
                    project.choose(choices)
                    if route == "save":
                        project.save()
                elif route == "reveal" and project and project.saving["stage"] == "saved":
                    subprocess.run(["open", "-R", project.saving["path"]])
                else:
                    return self.refuse()
            except VideoError as error:
                return self.reply_json({"error": str(error)}, HTTPStatus.BAD_REQUEST)
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.reply_json({"error": "That didn't make sense"}, HTTPStatus.BAD_REQUEST)
            self.reply_json(app.state())

        def refuse(self):
            self.reply(b"Not found", "text/plain", HTTPStatus.NOT_FOUND)

        def reply_json(self, content, status=HTTPStatus.OK):
            self.reply(json.dumps(content).encode(), "application/json", status)

        def reply(self, data, kind, status=HTTPStatus.OK, extra=()):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            for header in extra:
                self.send_header(*header)
            self.end_headers()
            self.send(data)

        def reply_file(self, path, kind):
            """Browsers ask for a video in parts, which is what makes jumping around work."""
            size = path.stat().st_size
            wanted = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            start = int(wanted[1]) if wanted else 0
            end = min(size - 1, int(wanted[2]) if wanted and wanted[2] else size - 1)
            if start > end:
                return self.reply(b"", kind, HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                                  [("Content-Range", f"bytes */{size}")])
            self.send_response(HTTPStatus.PARTIAL_CONTENT if wanted else HTTPStatus.OK)
            self.send_header("Content-Type", kind)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(end - start + 1))
            if wanted:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with path.open("rb") as file:
                file.seek(start)
                left = end - start + 1
                while left > 0 and (part := file.read(min(1 << 18, left))):
                    if not self.send(part):
                        break
                    left -= len(part)

        def send(self, data):
            try:
                self.wfile.write(data)
                return True
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
                return False

        def log_message(self, *args):
            pass

    return Handler


def stop_once(*_):
    """Signals often come in pairs. A second one would interrupt the clearing up."""
    for reason in STOP_SIGNALS:
        signal.signal(reason, signal.SIG_IGN)
    raise KeyboardInterrupt


def clear_leftovers():
    """Delete previews from an earlier run that was cut off, by a power cut for example."""
    for folder in Path(tempfile.gettempdir()).glob(f"{TEMPORARY}*-*"):
        try:
            os.kill(int(folder.name.removeprefix(TEMPORARY).split("-")[0]), 0)
        except ProcessLookupError:
            shutil.rmtree(folder, ignore_errors=True)
        except (ValueError, PermissionError):
            pass


def main():
    parser = argparse.ArgumentParser(description="Choose who stays visible in a video.")
    parser.add_argument("video", type=Path, nargs="?")
    parser.add_argument("--port", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--no-browser", action="store_true", help="only print the address")
    args = parser.parse_args()

    source = args.video.expanduser() if args.video else None
    if source and not source.is_file():
        sys.exit(f"No such file: {source}")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} isn't installed. Try: brew install ffmpeg")

    # The preview is a copy of the video with every face showing, so it must not stay behind.
    # Closing the Terminal window also counts as stopping.
    for reason in STOP_SIGNALS:
        signal.signal(reason, stop_once)
    clear_leftovers()

    with tempfile.TemporaryDirectory(
        prefix=f"{TEMPORARY}{os.getpid()}-", ignore_cleanup_errors=True
    ) as folder:
        app = App(folder)
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(app))
        server.daemon_threads = True
        if source:
            app.open(source)
        address = f"http://127.0.0.1:{server.server_address[1]}/{app.key}/"
        print(f"{address}\nPress Control-C to stop", flush=True)
        if not args.no_browser:
            webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
        finally:
            if app.project:
                app.project.close()


if __name__ == "__main__":
    main()
