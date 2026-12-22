import unittest

import numpy as np

from people import Look, Piece, group, split

RATE = 30


def person(number, wobble=0.0):
    """Made-up face numbers. Different people don't match at all."""
    face = np.zeros(16)
    face[number] = 1
    face[15] = wobble
    return face / np.linalg.norm(face)


def track(first, last, x=100, y=100, size=50):
    return {i: (x, y, size, size) for i in range(first, last + 1)}


def looks(first, last, face):
    return [Look(i, 1, face, None) for i in range(first, last + 1, 3)]


def piece(number, first, last, who, x=100, face=None):
    return Piece(number, track(first, last, x), looks(first, last, person(who) if face is None else face))


def grouped(pieces, frames=1000):
    return sorted(group(pieces, [(0, 0)] * frames, RATE))


class Split(unittest.TestCase):
    def test_one_person_stays_whole(self):
        self.assertEqual(len(split(0, track(0, 60), looks(0, 60, person(1)))), 1)

    def test_track_that_slides_onto_someone_else_is_cut(self):
        first, second = split(0, track(0, 60), looks(0, 30, person(1)) + looks(33, 60, person(2)))
        self.assertLess(first.last, 33)
        self.assertGreater(second.first, 30)

    def test_every_frame_belongs_to_a_piece(self):
        pieces = split(0, track(0, 60), looks(6, 24, person(1)) + looks(40, 55, person(2)))
        self.assertEqual(set().union(*(p.boxes for p in pieces)), set(range(61)))
        # Between the last look at one face and the first at the other, it could be either.
        self.assertTrue(all(i in p.boxes for p in pieces for i in range(25, 40)))

    def test_even_one_look_at_someone_else_is_cut_off(self):
        pieces = split(0, track(0, 60), looks(0, 54, person(1)) + looks(57, 57, person(2)))
        self.assertEqual(len(pieces), 2)

    def test_track_without_looks_is_kept(self):
        self.assertEqual(len(split(0, track(0, 60), [])), 1)


class Group(unittest.TestCase):
    def test_same_face_later_is_the_same_person(self):
        self.assertEqual(grouped([piece(0, 0, 50, 1), piece(1, 300, 350, 1, x=700)]), [[0, 1]])

    def test_different_faces_stay_apart(self):
        self.assertEqual(grouped([piece(0, 0, 50, 1), piece(1, 300, 350, 2)]), [[0], [1]])

    def test_people_on_screen_together_are_never_joined(self):
        # Even if the faces look identical.
        self.assertEqual(grouped([piece(0, 0, 50, 1), piece(1, 20, 80, 1, x=400)]), [[0], [1]])

    def test_a_lookalike_can_not_connect_two_people_on_screen_together(self):
        pieces = [piece(0, 0, 50, 1), piece(1, 0, 50, 1, x=400), piece(2, 300, 350, 1)]
        self.assertEqual(sorted(map(len, grouped(pieces))), [1, 2])

    def test_unsure_match_counts_only_right_where_the_other_stopped(self):
        close = person(1) * 0.47 + person(2) * np.sqrt(1 - 0.47 ** 2)
        self.assertEqual(grouped([piece(0, 0, 50, 1), piece(1, 60, 90, 0, face=close)]), [[0, 1]])
        self.assertEqual(grouped([piece(0, 0, 50, 1), piece(1, 600, 650, 0, face=close)]), [[0], [1]])

    def test_pieces_cut_apart_are_not_rejoined_for_being_close(self):
        close = person(1) * 0.47 + person(2) * np.sqrt(1 - 0.47 ** 2)
        self.assertEqual(grouped([piece(0, 0, 50, 1), piece(0, 51, 90, 0, face=close)]), [[0], [1]])

    def test_one_look_is_not_enough_to_join_separate_moments(self):
        glimpse = Piece(1, track(300, 303), looks(300, 300, person(1)))
        self.assertEqual(grouped([piece(0, 0, 50, 1), glimpse]), [[0], [1]])

    def test_piece_without_a_clear_face_stays_alone(self):
        self.assertEqual(grouped([piece(0, 0, 50, 1), Piece(1, track(0, 50), [])]), [[0], [1]])


if __name__ == "__main__":
    unittest.main()
