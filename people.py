"""Work out which tracks are the same person.

Leaving someone visible by mistake is worse than showing them twice in the list, so
tracks are split wherever the face changes, and only joined on good evidence.
"""

import threading
from pathlib import Path

import cv2
import numpy as np

from blur_faces import MODEL as DETECTOR, in_parallel, frames, overlap

RECOGNIZER = Path(__file__).parent / "models" / "face_recognition_sface_2021dec.onnx"

# How often to look at each face, and how sure the detector has to be that it is one.
LOOKS_PER_SECOND = 10
CLEAR = 0.6

# Matches run from -1 to 1. Within one track, faces a moment apart normally score well
# above SWITCH. Below it, the track has slid onto somebody else.
SWITCH = 0.5
WINDOW = 6

# Two pieces are the same person at SAME_FACE. If one also carries on where the other
# stopped, or sits right on top of it, the face only has to be ALIKE.
SAME_FACE = 0.5
ALIKE = 0.45

# One odd look, like a hand across a face, can match somebody else's. Joining pieces
# from different moments takes at least this many looks at each.
ENOUGH_LOOKS = 3


class Look:
    """One clear view of a face: when, how good, and the numbers that describe it."""

    def __init__(self, frame, quality, face, picture):
        self.frame = frame
        self.quality = quality
        self.face = face
        self.picture = picture


class Piece:
    """Part of a track that shows one face throughout."""

    def __init__(self, track, boxes, looks):
        self.track = track
        self.boxes = boxes
        self.looks = looks
        self.faces = np.array([look.face for look in looks])
        self.first, self.last = min(boxes), max(boxes)


class FaceReader:
    """Describes a face as numbers that come out similar for the same person."""

    SIZE = 224

    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(DETECTOR), "", (self.SIZE, self.SIZE), 0.3, 0.3, 20
        )
        self.recognizer = cv2.FaceRecognizerSF.create(str(RECOGNIZER), "")

    def read(self, frame, box):
        """Return the face's numbers, or None without a clear face."""
        picture = crop(frame, box, self.SIZE)
        _, found = self.detector.detect(picture)
        if found is None:
            return None
        middle = self.SIZE / 2
        face = min(found, key=lambda f: abs(f[0] + f[2] / 2 - middle) + abs(f[1] + f[3] / 2 - middle))
        numbers = self.recognizer.feature(self.recognizer.alignCrop(picture, face)).ravel()
        return numbers / np.linalg.norm(numbers)


def crop(frame, box, size):
    """A square picture of a box with room around it. Outside the frame is black."""
    height, width = frame.shape[:2]
    x, y, w, h = box[:4]
    side = max(16, int(2 * max(w, h)))
    left, top = int(x + w / 2 - side / 2), int(y + h / 2 - side / 2)
    inside = frame[max(0, top):max(0, top + side), max(0, left):max(0, left + side)]
    if inside.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    square = cv2.copyMakeBorder(
        inside, max(0, -top), max(0, top + side - height),
        max(0, -left), max(0, left + side - width), cv2.BORDER_CONSTANT,
    )
    shrink = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    return cv2.resize(square, (size, size), interpolation=shrink)


def portrait(frame, box, size=FaceReader.SIZE):
    """A picture for the page. Slides along at the edge, so there is no black in it."""
    height, width = frame.shape[:2]
    x, y, w, h = box[:4]
    side = min(width, height, max(16, int(2 * max(w, h))))
    left = int(min(width - side, max(0, x + w / 2 - side / 2)))
    top = int(min(height - side, max(0, y + h / 2 - side / 2)))
    shrink = cv2.INTER_AREA if side > size else cv2.INTER_CUBIC
    square = cv2.resize(
        frame[top:top + side, left:left + side], (size, size), interpolation=shrink
    )
    return cv2.imencode(".jpg", square, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()


def look_at(source, video, sightings, tracks, report=lambda count: None):
    """Go through the video once more and collect clear looks at every track.

    Also returns one plain picture per track, for those without a clear look.
    """
    step = max(1, round(float(video["rate"]) / LOOKS_PER_SECOND))
    wanted = {}
    for t, boxes in enumerate(tracks):
        for i in range(min(boxes), max(boxes) + 1, step):
            seen = [
                s for s in (sightings[i] if i in boxes else ())
                if s[5] >= CLEAR and overlap(s, boxes[i]) > 0.35
            ]
            if seen:
                wanted.setdefault(i, []).append((t, max(seen, key=lambda s: s[5])))

    middles = {}
    for t, boxes in enumerate(tracks):
        middles.setdefault((min(boxes) + max(boxes)) // 2, []).append(t)
    plain = [None] * len(tracks)

    width, height = video["width"], video["height"]
    local = threading.local()

    def read(item):
        i, frame = item
        if frame is None:
            return []
        if not hasattr(local, "reader"):
            local.reader = FaceReader()
        looks = []
        for t, sighting in wanted[i]:
            face = local.reader.read(frame, sighting)
            if face is not None:
                x, y, w, h = sighting[:4]
                across = min(width, x + w) - max(0, x)
                down = min(height, y + h) - max(0, y)
                quality = sighting[5] * min(1, w / 60) * (across * down / (w * h))
                looks.append((t, Look(i, quality, face, portrait(frame, sighting))))
        return looks

    def watched():
        for i, frame in enumerate(frames(source, video)):
            for t in middles.get(i, ()):
                plain[t] = portrait(frame, tracks[t][i])
            report(i + 1)
            yield i, frame if i in wanted else None

    looks = [[] for _ in tracks]
    for found in in_parallel(read, watched()):
        for t, look in found:
            looks[t].append(look)
    return looks, plain


def split(track, boxes, looks):
    """Cut a track wherever the face before and after don't match."""
    cuts = []
    for j in range(1, len(looks)):
        start = max(cuts[-1] if cuts else 0, j - WINDOW)
        before = np.array([look.face for look in looks[start:j]])
        after = np.array([look.face for look in looks[j:j + WINDOW]])
        if (before @ after.T).max() < SWITCH:
            cuts.append(j)

    pieces = []
    for start, end in zip([0, *cuts], [*cuts, len(looks)]):
        # Nobody knows whose face it is between two looks that don't match, so that
        # stretch belongs to both pieces. It only shows if both are left visible.
        first = looks[start - 1].frame + 1 if start else min(boxes)
        last = looks[end].frame - 1 if end < len(looks) else max(boxes)
        part = {i: box for i, box in boxes.items() if first <= i <= last}
        pieces.append(Piece(track, part, looks[start:end]))
    return pieces


def similarity(a, b):
    """How well each face in the smaller set is matched by its best angle in the other."""
    if not len(a) or not len(b):
        return None
    matches = a @ b.T
    return float(min(matches.max(axis=0).mean(), matches.max(axis=1).mean()))


def apart(a, b):
    """Distances between two pieces while both are on screen, in face sizes."""
    distances = []
    for i in a.boxes.keys() & b.boxes.keys():
        (x, y, w, h), (u, v, s, t) = a.boxes[i], b.boxes[i]
        distances.append(np.hypot(x + w / 2 - u - s / 2, y + h / 2 - v - t / 2) / ((w + h + s + t) / 4))
    return np.array(distances)


def follows_on(a, b, camera, rate):
    """Whether one piece starts where the other stopped, within a second."""
    if a.first > b.first:
        a, b = b, a
    if not 0 <= b.first - a.last <= rate:
        return False
    (x, y, w, h), (u, v, s, t) = a.boxes[a.last], b.boxes[b.first]
    (ax, ay), (bx, by) = camera[a.last], camera[b.first]
    size = (w + h + s + t) / 4
    moved = np.hypot(x + w / 2 - ax - u - s / 2 + bx, y + h / 2 - ay - v - t / 2 + by)
    return moved < size and 0.5 < (w * h) / (s * t) < 2


def group(pieces, camera, rate):
    """Return lists of piece numbers, one list per person."""
    count = len(pieces)
    different = np.zeros((count, count), bool)
    links = []
    for a in range(count):
        for b in range(a + 1, count):
            distances = apart(pieces[a], pieces[b])
            on_top = len(distances) > 0 and np.percentile(distances, 90) < 0.7
            if (distances > 1).sum() >= 3:
                different[a, b] = different[b, a] = True
                continue
            alike = similarity(pieces[a].faces, pieces[b].faces)
            if alike is None:
                continue
            # Pieces of one track were cut apart because they didn't match, so sitting
            # next to each other says nothing about them.
            nearby = pieces[a].track != pieces[b].track and (
                on_top or follows_on(pieces[a], pieces[b], camera, rate)
            )
            if not nearby and min(len(pieces[a].looks), len(pieces[b].looks)) < ENOUGH_LOOKS:
                continue
            if alike >= (ALIKE if nearby else SAME_FACE):
                links.append((alike + nearby, a, b))

    people = {i: [i] for i in range(count)}
    home = list(range(count))
    for _, a, b in sorted(links, reverse=True):
        a, b = home[a], home[b]
        if a == b or different[np.ix_(people[a], people[b])].any():
            continue
        for member in people[b]:
            home[member] = a
        people[a] += people.pop(b)
    return [sorted(members) for members in people.values()]
