import unittest

from nelloz.fist import POSES
from nelloz.fist_beat import BLOCKS, PERIOD, REPS, cues, fit_blocks


class FistBeatTest(unittest.TestCase):
    def test_schedule_has_slow_balanced_blocks(self):
        steps = cues()
        self.assertEqual(PERIOD, 1.5)
        self.assertEqual(len(steps), BLOCKS * REPS * len(POSES))
        for block in range(BLOCKS):
            self.assertEqual([pose for owner, _, pose in steps if owner == block], list(POSES) * REPS)

    def test_last_block_is_evaluated_without_being_used_for_fit(self):
        templates = {pose: (float(i * 2),) * 8 for i, pose in enumerate(POSES)}
        blocks = [{pose: [[templates[pose]] * 10 for _ in range(REPS)] for pose in POSES}
                  for _ in range(BLOCKS)]
        profile, good = fit_blocks(blocks)
        self.assertTrue(all(hit == count == 30 for hit, count in good.values()))
        blocks[-1]["open"] = [[templates["rest"]] * 10 for _ in range(REPS)]
        same, changed = fit_blocks(blocks)
        self.assertEqual(same.centers, profile.centers)
        self.assertEqual(changed["open"], (0, 30))
