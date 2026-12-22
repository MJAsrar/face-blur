import unittest

import numpy as np

from blur_faces import FaceFinder


class CloseUpLook(unittest.TestCase):
    def setUp(self):
        self.finder = FaceFinder(640, 360, 0.4)
        self.blank = np.full((360, 640, 3), 128, np.uint8)

    def test_whole_box_has_to_look_like_a_face_close_up(self):
        self.assertEqual(self.finder.look_closer(self.blank, [300, 100, 50, 60, 0.9]), 0)

    def test_clear_face_cut_off_by_the_edge_is_trusted(self):
        for box in ([615, 100, 50, 60], [-25, 100, 50, 60], [300, -30, 50, 60], [300, 330, 50, 60]):
            self.assertAlmostEqual(self.finder.look_closer(self.blank, [*box, 0.9]), 0.75)


if __name__ == "__main__":
    unittest.main()
