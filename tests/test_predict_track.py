import unittest

from predict import track_and_fill


def box(i, x, score=.9, label="metal", y=100, w=20, h=20):
    return dict(frame_index=i, bbox=[x, y, w, h], score=score, **{"class": label})


def run(dets, speed=128, frames=8, high=.25, low=.10):
    return track_and_fill(
        dets, 1280, 702, frames, speed, high_conf=high, low_conf=low
    )


def at(preds, frame):
    return [d for d in preds if d["frame_index"] == frame]


class RecoverTests(unittest.TestCase):
    def test_keep_high_score_single_frame_box(self):
        out = run([box(3, 800, score=.80)])
        kept = at(out, 3)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["bbox"][0], 800)
        self.assertGreaterEqual(kept[0]["score"], .80)

    def test_drop_low_score_single_frame_box(self):
        out = run([box(3, 800, score=.12)])
        self.assertEqual(at(out, 3), [])

    def test_fill_current_frame_from_previous_neighbor(self):
        # Only the previous frame saw the object; the current frame is empty.
        out = run([box(2, 944, score=.80)], frames=6)
        filled = at(out, 3)
        self.assertTrue(filled)
        self.assertAlmostEqual(filled[0]["bbox"][0], 816, delta=2)

    def test_fill_current_frame_from_next_neighbor(self):
        # Only the next frame saw the object; the current frame is empty.
        out = run([box(3, 816, score=.80)], frames=6)
        filled = at(out, 2)
        self.assertTrue(filled)
        self.assertAlmostEqual(filled[0]["bbox"][0], 944, delta=2)

    def test_neighbor_fill_does_not_duplicate_existing_box(self):
        out = run([box(1, 1072), box(2, 944), box(3, 816)], frames=5)
        self.assertEqual(len(at(out, 2)), 1)


if __name__ == "__main__":
    unittest.main()
