"""uv run python -m unittest"""

import unittest

from tracking import follow

RATE = 30
PICTURE = (1000, 600)


def run(sightings, motion=None, cuts=()):
    motion = motion or [(0, 0)] * len(sightings)
    return follow(sightings, motion, set(cuts), RATE, 0.4, PICTURE)


def covered(people, frame, x, y):
    return any(
        p[frame][0] <= x <= p[frame][0] + p[frame][2]
        and p[frame][1] <= y <= p[frame][1] + p[frame][3]
        for p in people if frame in p
    )


def face(x, y, score=0.9, size=100, close=None):
    """A sighting centered on x, y. close is its score in the close-up look."""
    return [x - size / 2, y - size / 2, size, size, score, score if close is None else close]


class Tracking(unittest.TestCase):
    def test_missed_frames_are_filled(self):
        frames = [[face(300 + 4 * i, 300)] for i in range(60)]
        for i in range(20, 35):
            frames[i] = []
        people = run(frames)
        self.assertEqual(len(people), 1)
        for i in range(60):
            self.assertTrue(covered(people, i, 300 + 4 * i, 300), i)

    def test_gap_is_filled_while_the_camera_pans(self):
        # The person stands still while the picture slides, speeding up as it goes.
        slide = [0] + [i % 25 for i in range(1, 60)]
        place = [100 + sum(slide[: i + 1]) for i in range(60)]
        frames = [[face(x, 300)] for x in place]
        for i in range(15, 40):
            frames[i] = []
        people = run(frames, [(dx, 0) for dx in slide])
        for i in range(60):
            self.assertTrue(covered(people, i, place[i], 300), i)

    def test_blur_starts_before_a_face_entering_at_the_edge_is_seen(self):
        frames = [[] for _ in range(20)] + [[face(40 + 6 * i, 300)] for i in range(40)]
        people = run(frames)
        for i in range(14, 20):
            self.assertTrue(covered(people, i, 40 + 6 * (i - 20) + 40, 300), i)

    def test_brief_false_alarm_is_dropped(self):
        frames = [[] for _ in range(60)]
        frames[30] = [face(500, 300, 0.6, close=0.2)]
        self.assertEqual(run(frames), [])

    def test_flickering_false_alarm_is_dropped(self):
        frames = [[face(500, 300, 0.45 if i % 4 == 0 else 0.3)] for i in range(90)]
        self.assertEqual(run(frames), [])

    def test_faint_face_that_passes_the_close_up_look_is_kept(self):
        self.assertEqual(len(run([[face(500, 300, 0.45, close=0.8)] for _ in range(60)])), 1)

    def test_steady_sleeve_is_dropped(self):
        # Sleeves can score well for a long time, but fall apart close up.
        frames = [[face(500, 300, 0.7, close=0.75 if i % 5 == 0 else 0.2)] for i in range(90)]
        self.assertEqual(run(frames), [])

    def test_real_face_inside_a_false_track_is_kept(self):
        frames = [[face(500, 300, 0.5, close=0.1)] for _ in range(200)]
        for i in range(90, 100):
            frames[i] = []
        for i in range(100, 110):
            frames[i] = [face(500, 300, 0.9)]
        for i in range(110, 120):
            frames[i] = []
        people = run(frames)
        for i in range(100, 110):
            self.assertTrue(covered(people, i, 500, 300), i)
        self.assertFalse(covered(people, 30, 500, 300))

    def test_blur_ends_soon_after_the_last_confirmed_sighting(self):
        frames = [[face(500, 300)] for _ in range(60)]
        frames += [[face(500, 300, 0.5, close=0.1)] for _ in range(60)]
        people = run(frames)
        self.assertTrue(covered(people, 65, 500, 300))
        self.assertFalse(covered(people, 100, 500, 300))

    def test_blur_does_not_leak_into_the_next_shot(self):
        frames = [[face(500, 300)] for _ in range(30)] + [[] for _ in range(30)]
        self.assertTrue(covered(run(frames), 31, 500, 300))
        self.assertFalse(covered(run(frames, cuts=[30]), 30, 500, 300))

    def test_people_crossing_both_stay_covered(self):
        frames = [[face(200 + 10 * i, 300), face(800 - 10 * i, 320)] for i in range(60)]
        for i in range(27, 34):
            frames[i] = frames[i][:1]
        people = run(frames)
        for i in range(60):
            self.assertTrue(covered(people, i, 200 + 10 * i, 300), i)
            self.assertTrue(covered(people, i, 800 - 10 * i, 320), i)

    def test_brief_but_certain_sighting_is_blurred(self):
        frames = [[] for _ in range(60)]
        frames[30] = [face(500, 300, 0.95)]
        self.assertTrue(covered(run(frames), 30, 500, 300))

    def test_small_fast_face_is_one_person(self):
        frames = [[face(900 - 13 * i, 300, 0.75, size=16)] for i in range(60)]
        people = run(frames)
        self.assertEqual(len(people), 1)
        for i in range(60):
            self.assertTrue(covered(people, i, 900 - 13 * i, 300), i)


if __name__ == "__main__":
    unittest.main()
