"""Turn separate sightings of faces into people followed through the video.

A sighting is [x, y, width, height, score, close-up score]. Positions are compared after taking
out the camera's own movement, so a pan doesn't look like everyone moving.
"""

import math
from itertools import accumulate

# How long someone can go unseen and still be picked up as the same person.
LONGEST_GAP = 1.0

# How long to keep blurring before a face is first seen and after it's last seen.
# People cut off by the edge of the picture are entering or leaving, and need the most.
HOLD = 0.15
HOLD_AT_EDGE = 0.5

# How far a face can move in a second without losing it, as a fraction of the
# picture's longest side. This matters for small faces, which cross their own width fast.
FASTEST = 0.5

# A sighting is confirmed when its close-up score is this far above the threshold. To
# count as a face, this share of someone's sightings has to be confirmed.
CONFIRMED = 0.2
SHARE = 0.4


class Track:
    def __init__(self, frame, box):
        self.seen = {frame: box}
        self.last = frame

    def add(self, frame, box):
        self.seen[frame] = box
        self.last = frame

    def expected(self, frame, longest_reach):
        """Where the person should be by now, going by their latest movement."""
        x, y, w, h = self.seen[self.last][:4]
        recent = list(self.seen)[-5:]
        span = recent[-1] - recent[0]
        if span:
            start = self.seen[recent[0]]
            ahead = min(frame - self.last, longest_reach) / span
            x, y = x + (x - start[0]) * ahead, y + (y - start[1]) * ahead
        return x, y, w, h


def follow(sightings, motion, cuts, rate, threshold, picture):
    """Return one {frame: box} per person, with every frame from entry to exit filled in.

    motion is the (dx, dy) slide of the picture at each frame; cuts holds the
    frames where a new shot starts. picture is its (width, height).
    """
    camera = list(zip(accumulate(m[0] for m in motion), accumulate(m[1] for m in motion)))
    steady = [
        [(x + w / 2 - cx, y + h / 2 - cy, w, h, *scores) for x, y, w, h, *scores in faces]
        for faces, (cx, cy) in zip(sightings, camera)
    ]
    tracks = link(steady, cuts, rate, threshold, FASTEST * max(picture) / rate)

    people = []
    for whole in tracks:
        for track in faces_in(whole, rate, threshold):
            trim(track, rate, threshold)
            boxes = widen(fill(track), max(1, round(0.1 * rate)))
            hold(boxes, track, cuts, camera, rate, picture)
            people.append({
                i: (x + camera[i][0] - w / 2, y + camera[i][1] - h / 2, w, h)
                for i, (x, y, w, h) in boxes.items()
            })
    return people


def distance(a, b, reach):
    """How different two boxes are: 0 is identical, above 1 is someone else."""
    size = (a[2] + a[3] + b[2] + b[3]) / 4
    apart = math.hypot(a[0] - b[0], a[1] - b[1]) / max(0.7 * size, reach)
    growth = abs(math.log((a[2] * a[3]) / (b[2] * b[3]))) / 2
    return max(apart, growth / 0.9)


def link(steady, cuts, rate, threshold, reach):
    """Join each sighting to the person it's closest to, or start a new one.

    Faint sightings can carry on someone already found, but never start a new person.
    """
    longest_gap = max(1, round(LONGEST_GAP * rate))
    active, finished = [], []
    for i, faces in enumerate(steady):
        ended = [t for t in active if i in cuts or i - t.last > longest_gap]
        finished += ended
        active = [t for t in active if t not in ended]

        pairs = []
        for t, track in enumerate(active):
            # The longer someone is out of sight, the further they may have moved.
            slack = 1 + min(1, (i - track.last - 1) / longest_gap)
            expected = track.expected(i, rate / 4)
            for f, face in enumerate(faces):
                apart = distance(expected, face, reach) / slack
                if apart < 1:
                    pairs.append((apart, t, f))

        used_tracks, used_faces = set(), set()
        for _, t, f in sorted(pairs):
            if t not in used_tracks and f not in used_faces:
                active[t].add(i, faces[f])
                used_tracks.add(t)
                used_faces.add(f)
        active += [
            Track(i, face) for f, face in enumerate(faces)
            if f not in used_faces and face[4] >= threshold
        ]
    return finished + active


def confirmed(box, threshold):
    return box[5] >= threshold + CONFIRMED


def faces_in(track, rate, threshold):
    """The whole track if it holds up as a face, otherwise just the stretches that do."""
    if is_face(track, threshold):
        return [track]
    stretches = []
    for i in sorted(i for i, box in track.seen.items() if box[4] >= threshold):
        if stretches and i - stretches[-1].last <= rate / 10:
            stretches[-1].add(i, track.seen[i])
        else:
            stretches.append(Track(i, track.seen[i]))
    return [stretch for stretch in stretches if is_face(stretch, threshold)]


def is_face(track, threshold):
    clear = [box for box in track.seen.values() if box[4] >= threshold]
    return sum(confirmed(box, threshold) for box in clear) >= SHARE * len(clear)


def trim(track, rate, threshold):
    """Drop unconfirmed sightings that trail on long before or after the confirmed ones."""
    sure = [i for i, box in track.seen.items() if confirmed(box, threshold)]
    first, last = min(sure) - rate / 2, max(sure) + rate / 2
    track.seen = {i: box for i, box in track.seen.items() if first <= i <= last}


def fill(track):
    """Fill the frames between sightings by moving smoothly from one to the next."""
    boxes = {}
    known = sorted(track.seen)
    for start, end in zip(known, known[1:]):
        a, b = track.seen[start], track.seen[end]
        for i in range(start, end):
            t = (i - start) / (end - start)
            boxes[i] = tuple(a[k] + (b[k] - a[k]) * t for k in range(4))
    boxes[known[-1]] = tuple(track.seen[known[-1]][:4])
    return boxes


def widen(boxes, reach):
    """Use the largest size seen within a few frames, so the blur doesn't pulse."""
    result = {}
    for i, (x, y, _, _) in boxes.items():
        near = [boxes[j] for j in range(i - reach, i + reach + 1) if j in boxes]
        result[i] = (x, y, max(b[2] for b in near), max(b[3] for b in near))
    return result


def hold(boxes, track, cuts, camera, rate, picture):
    """Carry the blur past the first and last sighting, following the person's movement."""
    known = sorted(track.seen)
    window = max(2, round(0.2 * rate))
    for step, edge in ((-1, known[0]), (1, known[-1])):
        near = [i for i in known if abs(i - edge) <= window]
        vx = vy = 0
        if len(near) >= 3:
            a, b, span = track.seen[near[0]], track.seen[near[-1]], near[-1] - near[0]
            vx, vy = (b[0] - a[0]) / span, (b[1] - a[1]) / span

        x, y, w, h = boxes[edge]
        left, top = x + camera[edge][0], y + camera[edge][1]
        at_edge = not (w / 2 < left < picture[0] - w / 2 and h / 2 < top < picture[1] - h / 2)
        frames = max(1, round((HOLD_AT_EDGE if at_edge else HOLD) * rate))
        # Something glimpsed for a moment shouldn't leave a long trail.
        frames = min(frames, known[-1] - known[0] + 1)
        for n in range(1, frames + 1):
            i = edge + step * n
            # A cut at frame c separates c - 1 from c.
            if not 0 <= i < len(camera) or (i + 1 if step < 0 else i) in cuts:
                break
            grow = 1 + 0.15 * n / frames
            boxes[i] = (x + vx * step * n, y + vy * step * n, w * grow, h * grow)
