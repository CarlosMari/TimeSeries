"""Fixture tests for the noise-reference study; no datasets or checkpoints needed."""
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
    import scipy  # noqa: F401
    import torch  # noqa: F401
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parent.parent


@unittest.skipIf(np is None, "numerical dependencies are optional")
class NoiseReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for p in (str(ROOT), str(ROOT / "analysis/noise_reference")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import common
        import metrics
        from data_generation.controlled_glv import GLVConfig, GLVRecord, generate_one
        cls.common, cls.metrics = common, metrics
        found = (generate_one(GLVConfig(), parameter_seed=s, noise_seed=s) for s in range(200))
        cls.clean = np.stack([g.clean for g in found if isinstance(g, GLVRecord)][:8])

    def test_noise_is_reproducible_mean_one_and_absent_at_zero(self):
        ones = np.ones((400, 7, 65))
        np.testing.assert_array_equal(self.common.observed(ones, 0, 1), ones)
        a = self.common.observed(ones, .05, 1)
        np.testing.assert_array_equal(a, self.common.observed(ones, .05, 1))
        self.assertAlmostEqual(a.mean(), 1, places=3)
        self.assertAlmostEqual(np.log(a).std(), .05, places=3)

    def test_normalization_round_trips_without_sorting_species(self):
        curves, peaks = self.common.normalize(self.clean)
        np.testing.assert_allclose(curves.max(axis=2), 1)
        np.testing.assert_allclose(peaks.max(axis=1), 1)
        np.testing.assert_allclose(curves * peaks[:, :, None], self.common.family_units(self.clean))

    def test_glv_refit_accepts_glv_and_rejects_mixed_communities(self):
        x = self.common.family_units(self.clean)
        mixed = np.stack([np.roll(x[:, i], i, axis=0) for i in range(7)], axis=1)
        real = np.median([self.metrics.glv_refit(v)[0] for v in x])
        fake = np.median([self.metrics.glv_refit(v)[0] for v in mixed])
        self.assertLess(real, 2e-3)
        self.assertGreater(fake, 5 * real)

    def test_small_noise_collapses_recurrence_determinism(self):
        det = lambda x: np.mean([self.metrics.cd.rqa_measures(v.mean(0))["DET"] for v in x])
        self.assertGreater(det(self.clean), .95)
        self.assertLess(det(self.common.observed(self.clean, .01, 2)), .85)


if __name__ == "__main__":
    unittest.main()
