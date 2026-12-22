"""Blur every face in a video, keeping the original sound.

    uv run blur_faces.py holiday.mov
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from tracking import follow

MODEL = Path(__file__).parent / "models" / "face_detection_yunet_2026may.onnx"

# YuNet was trained on faces of roughly 10 to 300 px, so each frame is searched
# at several sizes: small copies catch close-ups, full size catches distant faces.
SEARCH_SIZES = (320, 640, 1280)

# A face half out of the picture is easy to miss. Mirroring this much of each edge
# makes it look whole to the detector.
MIRROR = 0.15

# Sightings down to this fraction of the threshold count, but only towards a face
# that was clearly seen in some other frame.
FAINT = 0.6

# Each find gets a second look, cropped and scaled to these sizes. A real face is
# recognized in all of them. A sleeve or a chair back only looks like one by chance.
CLOSE_LOOKS = (96, 160, 256)

# The close-up look needs a whole face. With less than this much of a face inside the
# picture, the first score counts instead, minus a penalty.
MOSTLY_IN_VIEW = 0.7
CUT_OFF_PENALTY = 0.15

# How far the oval extends past the detected box, as a fraction of its size.
PADDING = 0.3

# Frames searched at the same time. Leaves a couple of cores for everything else.
WORKERS = max(1, (os.cpu_count() or 4) - 2)

# Audio formats an .mp4 can hold as they are. Anything else is converted to AAC.
COPYABLE_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}


cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)


class VideoError(Exception):
    pass


def probe(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise VideoError(f"Can't read {path.name}. It may be damaged, or not a video.")
    info = json.loads(result.stdout)
    streams = info["streams"]

    video = next(
        (s for s in streams
         if s["codec_type"] == "video" and not s["disposition"].get("attached_pic")),
        None,
    )
    if video is None:
        raise VideoError(f"{path.name} has no video in it")
    audio = next((s for s in streams if s["codec_type"] == "audio"), None)

    # Phones store portrait video sideways with a rotation flag, which ffmpeg applies.
    width, height = video["width"], video["height"]
    rotation = next(
        (d["rotation"] for d in video.get("side_data_list", []) if "rotation" in d), 0
    )
    if round(abs(rotation)) % 180 == 90:
        width, height = height, width

    rate = video.get("avg_frame_rate", "0/0")
    if rate.startswith("0/") or rate.endswith("/0"):
        rate = video["r_frame_rate"]

    return {
        "index": video["index"],
        "width": width,
        "height": height,
        "rate": Fraction(rate),
        "duration": float(info["format"].get("duration", 0)),
        "audio": audio["codec_name"] if audio else None,
        "matrix": video.get("color_space"),
        "primaries": video.get("color_primaries"),
        "transfer": video.get("color_transfer"),
    }


class FaceFinder:
    def __init__(self, width, height, threshold):
        self.threshold = threshold
        longest = max(width, height)
        sizes = [s for s in SEARCH_SIZES if s < longest] + [longest]

        self.searches = []
        for size in sizes:
            scale = size / longest
            shape = (max(1, round(width * scale)), max(1, round(height * scale)))
            # The full-size search is the slow one and is there for tiny faces, so skip it.
            margin = 0 if size == longest else min(round(size * MIRROR), min(shape) - 1)
            detector = cv2.FaceDetectorYN.create(
                str(MODEL), "", (shape[0] + 2 * margin, shape[1] + 2 * margin),
                threshold * FAINT, 0.3, 5000
            )
            self.searches.append((shape, margin, detector))
        self.close_looks = [
            (size, cv2.FaceDetectorYN.create(str(MODEL), "", (size, size), 0.1, 0.3, 50))
            for size in CLOSE_LOOKS
        ]
        self.width, self.height = width, height

    def find(self, frame):
        """Return one [x, y, w, h, score, close-up score] row per face."""
        found = []
        for shape, margin, detector in self.searches:
            image = frame
            if shape != (self.width, self.height):
                image = cv2.resize(frame, shape, interpolation=cv2.INTER_AREA)
            if margin:
                image = cv2.copyMakeBorder(
                    image, margin, margin, margin, margin, cv2.BORDER_REFLECT
                )
            _, faces = detector.detect(image)
            if faces is None:
                continue
            scale_x, scale_y = self.width / shape[0], self.height / shape[1]
            for x, y, w, h, score in faces[:, [0, 1, 2, 3, 14]].tolist():
                x, y, w, h = (x - margin) * scale_x, (y - margin) * scale_y, w * scale_x, h * scale_y
                # A face cut in half by the edge is centered on it. Anything further out
                # is only the mirror image of a face that's fully in view.
                inside_x = min(x + w, self.width) - max(x, 0)
                inside_y = min(y + h, self.height) - max(y, 0)
                if inside_x > 0.3 * w and inside_y > 0.3 * h:
                    found.append([x, y, w, h, score])
        return [
            [*face, self.look_closer(frame, face) if face[4] >= self.threshold else 0]
            for face in merge(found, self.width, self.height)
        ]

    def look_closer(self, frame, face):
        """The lowest score the face gets across a few close-up sizes."""
        x, y, w, h = face[:4]
        side = max(8, int(2 * max(w, h)))
        left, top = int(x + w / 2 - side / 2), int(y + h / 2 - side / 2)
        crop = frame[max(0, top):top + side, max(0, left):left + side]
        borders = (
            max(0, -top), max(0, top + side - self.height),
            max(0, -left), max(0, left + side - self.width),
        )
        mirror = cv2.BORDER_REFLECT if min(crop.shape[:2]) > max(borders) else cv2.BORDER_REPLICATE
        crop = cv2.copyMakeBorder(crop, *borders, mirror)

        lowest = 1.0
        for size, detector in self.close_looks:
            shrink = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
            _, faces = detector.detect(cv2.resize(crop, (size, size), interpolation=shrink))
            scale = side / size
            lowest = min(lowest, max((
                float(f[14]) for f in (faces if faces is not None else ())
                if overlap((f[0] * scale + left, f[1] * scale + top, f[2] * scale, f[3] * scale), face) > 0.3
            ), default=0.0))

        across = min(self.width, x + w) - max(0, x)
        down = min(self.height, y + h) - max(0, y)
        if across * down < MOSTLY_IN_VIEW * w * h:
            return max(lowest, face[4] - CUT_OFF_PENALTY)
        return lowest


def overlap(a, b):
    """Shared area of two boxes as a fraction of their combined area."""
    across = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    down = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if across <= 0 or down <= 0:
        return 0
    return across * down / (a[2] * a[3] + b[2] * b[3] - across * down)


def merge(found, width, height):
    """The same face is often found at several sizes. Keep the best box for each."""
    def visible(box):
        x, y = max(0, box[0]), max(0, box[1])
        return x, y, min(width, box[0] + box[2]) - x, min(height, box[1] + box[3]) - y

    def mirrored(box):
        _, _, w, h = visible(box)
        return w * h < 0.7 * box[2] * box[3]

    faces = []
    # A box from the mirrored edge is wider than what's in view, so it has to be clearly better.
    for box in sorted(found, key=lambda b: 0.1 * mirrored(b) - b[4]):
        if not any(overlap(visible(box), visible(face)) > 0.3 for face in faces):
            faces.append(box)
    return faces


class CameraMotion:
    """Follows how far the whole picture slides between frames, and where new shots start."""

    def __init__(self, rate):
        self.rate = rate
        self.previous = None
        self.count = 0
        self.motion = []
        self.cuts = set()
        self.last_cut = None  # (frame, the picture just before it)

    def add(self, frame):
        scale = 480 / max(frame.shape[:2])
        gray = cv2.cvtColor(
            cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        dx = dy = 0.0
        if self.previous is not None:
            shift, agreement = self.slide(self.previous, gray)
            if agreement >= 0.3:
                dx, dy = shift[0] / scale, shift[1] / scale
            elif alike(self.previous, gray) < 0.6:
                self.mark_cut(gray)
        self.motion.append((float(dx), float(dy)))
        self.previous = gray
        self.count += 1

    @staticmethod
    def slide(before, after):
        """The typical movement, and what share of the picture moved that way."""
        points = cv2.goodFeaturesToTrack(before, 300, 0.01, 8)
        if points is None or len(points) < 10:
            return (0, 0), 0
        moved, found, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None)
        steps = (moved - points).reshape(-1, 2)[found.ravel() == 1]
        if len(steps) < 10:
            return (0, 0), 0
        shift = np.median(steps, axis=0)
        return shift, (np.abs(steps - shift).max(axis=1) < 4).sum() / len(points)

    def mark_cut(self, gray):
        # A camera flash looks like two cuts, but comes back to the same picture.
        if self.last_cut and self.count - self.last_cut[0] <= 0.25 * self.rate:
            start, before = self.last_cut
            if alike(before, gray) > 0.9:
                self.cuts.discard(start)
                self.last_cut = None
                return
        self.cuts.add(self.count)
        self.last_cut = (self.count, self.previous)


def alike(a, b):
    """How similar the brightness of two pictures is. 1 is the same."""
    first, second = (cv2.calcHist([image], [0], None, [32], [0, 256]) for image in (a, b))
    return cv2.compareHist(first, second, cv2.HISTCMP_CORREL)


def cover(frame, boxes, style):
    """Hide each box under an oval. Detail is thrown away, not just softened."""
    height, width = frame.shape[:2]
    for x, y, w, h in boxes:
        center = (x + w / 2, y + h / 2)
        rx, ry = w / 2 * (1 + PADDING) + 2, h / 2 * (1 + PADDING) + 2
        left, right = max(0, int(center[0] - rx)), min(width, int(center[0] + rx) + 2)
        top, bottom = max(0, int(center[1] - ry)), min(height, int(center[1] + ry) + 2)
        if right <= left or bottom <= top:
            continue

        area = frame[top:bottom, left:right]
        size = (right - left, bottom - top)
        if style == "block":
            hidden = np.full_like(area, 24)
        else:
            tiny = cv2.resize(area, (4, 4), interpolation=cv2.INTER_AREA)
            hidden = cv2.resize(tiny, size, interpolation=cv2.INTER_CUBIC)

        mask = np.zeros(area.shape[:2], np.uint8)
        cv2.ellipse(
            mask, (round(center[0]) - left, round(center[1]) - top),
            (int(np.ceil(rx)), int(np.ceil(ry))), 0, 0, 360, 255, -1,
        )
        cv2.copyTo(hidden, mask, area)


def decoder(path, video):
    # A steady frame rate from time zero keeps the sound lined up, even for phone
    # video, where the gap between frames varies.
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
         "-map", f"0:{video['index']}", "-vf", f"fps={video['rate']}:start_time=0",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE,
    )


def encoder(path, video, output):
    filters = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    if video["matrix"] and video["matrix"] not in ("unknown", "gbr"):
        # Carry the color labels over, or HDR phone video comes out washed out.
        matrix = {"bt2020nc": "bt2020", "bt2020c": "bt2020"}.get(video["matrix"], video["matrix"])
        labels = f"setparams=colorspace={video['matrix']}:range=tv"
        if video["primaries"] not in (None, "unknown"):
            labels += f":color_primaries={video['primaries']}"
        if video["transfer"] not in (None, "unknown"):
            labels += f":color_trc={video['transfer']}"
        filters += [f"scale=out_color_matrix={matrix}:out_range=tv", "format=yuv420p", labels]

    sound = ["-c:a", "copy"] if video["audio"] in COPYABLE_AUDIO else ["-c:a", "aac", "-b:a", "192k"]
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-nostdin", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{video['width']}x{video['height']}",
         "-r", str(video["rate"]), "-i", "-",
         "-i", str(path), "-map", "0:v", "-map", "1:a:0?",
         # Phone videos carry the GPS position and device name. Leave them behind.
         "-map_metadata", "-1", "-map_chapters", "-1",
         "-vf", ",".join(filters), "-c:v", "libx264", "-crf", "18", "-preset", "medium",
         "-pix_fmt", "yuv420p", *sound, "-movflags", "+faststart", str(output)],
        stdin=subprocess.PIPE,
    )


def frames(path, video):
    """Yield every frame. Raises VideoError if the video can't be read to the end."""
    shape = (video["height"], video["width"], 3)
    size = shape[0] * shape[1] * 3
    reader = decoder(path, video)
    try:
        while len(data := reader.stdout.read(size)) == size:
            yield np.frombuffer(data, np.uint8).reshape(shape)
        if reader.wait() != 0:
            raise VideoError(f"Couldn't read all of {path.name}")
    finally:
        if reader.poll() is None:
            reader.kill()
            reader.wait()


def in_parallel(work, items):
    """Yield work(item) for each item, in order, with several running at once."""
    threads = cv2.getNumThreads()
    cv2.setNumThreads(1)  # One frame per core beats every core on one frame.
    pool = ThreadPoolExecutor(WORKERS)
    try:
        waiting = deque()
        for item in items:
            waiting.append(pool.submit(work, item))
            if len(waiting) > 2 * WORKERS:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    finally:
        pool.shutdown(cancel_futures=True)
        cv2.setNumThreads(threads)


def scan(source, video, threshold, report=lambda count: None):
    """First pass: every sighting of a face, the camera's movement, and where shots change."""
    camera = CameraMotion(float(video["rate"]))
    local = threading.local()

    def find(frame):
        if not hasattr(local, "finder"):
            local.finder = FaceFinder(video["width"], video["height"], threshold)
        return local.finder.find(frame)

    def watched():
        for frame in frames(source, video):
            camera.add(frame)
            yield frame

    sightings = []
    for faces in in_parallel(find, watched()):
        sightings.append(faces)
        report(len(sightings))
    if not sightings:
        raise VideoError(f"{source.name} has no frames in it")
    return sightings, camera.motion, camera.cuts


def draw(source, video, output, people, style, report=lambda count: None):
    """Second pass: save a copy with every person's face covered."""
    # Work on a temporary file so a failed run never leaves a half-blurred video.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".blur-") as folder:
        unfinished = Path(folder) / "video.mp4"
        writer = encoder(source, video, unfinished)
        try:
            for i, frame in enumerate(frames(source, video)):
                frame = frame.copy()
                cover(frame, [person[i] for person in people if i in person], style)
                writer.stdin.write(frame.tobytes())
                report(i + 1)
            writer.stdin.close()
            if writer.wait() != 0:
                raise VideoError(f"Couldn't save {output.name}")
        except BrokenPipeError:
            raise VideoError(f"Couldn't save {output.name}") from None
        finally:
            if writer.poll() is None:
                writer.kill()
                writer.wait()
        shutil.move(unfinished, output)


def progress(video, start, share):
    expected = max(1, round(video["duration"] * video["rate"]))

    def report(count):
        if count % 10 == 0:
            done = start + share * min(1, count / expected)
            print(f"\r{min(99, int(done))}%", end="", file=sys.stderr)
    return report


def blur_video(source, output, style="blur", threshold=0.4):
    video = probe(source)
    rate = float(video["rate"])
    sightings, motion, cuts = scan(source, video, threshold, progress(video, 0, 70))
    people = follow(
        sightings, motion, cuts, rate, threshold, (video["width"], video["height"])
    )
    draw(source, video, output, people, style, progress(video, 70, 30))
    print("\r    \r", end="", file=sys.stderr)

    blurred = sum(any(i in person for person in people) for i in range(len(sightings)))
    print(f"Saved {output}")
    print(f"Faces blurred in {blurred} of {len(sightings)} frames")


def main():
    parser = argparse.ArgumentParser(description="Blur every face in a video.")
    parser.add_argument("video", type=Path)
    parser.add_argument("-o", "--output", type=Path, help="default: <name>_blurred.mp4")
    parser.add_argument("--style", choices=("blur", "block"), default="blur",
                        help="block paints a solid oval, which hides the most")
    parser.add_argument("--threshold", type=float, default=0.4,
                        help="0 to 1; lower catches more faces and more false alarms (default 0.4)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source = args.video.expanduser()
    output = (args.output or source.with_name(f"{source.stem}_blurred.mp4")).expanduser()
    if not source.is_file():
        sys.exit(f"No such file: {source}")
    if output.suffix.lower() != ".mp4":
        sys.exit("The output name has to end in .mp4")
    if output.exists() and output.samefile(source):
        sys.exit("The output can't replace the original video")
    if output.exists() and not args.overwrite:
        sys.exit(f"{output} already exists. Add --overwrite to replace it.")
    if not output.parent.is_dir():
        sys.exit(f"No such folder: {output.parent}")
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} isn't installed. Try: brew install ffmpeg")

    try:
        blur_video(source, output, args.style, args.threshold)
    except VideoError as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
