"""PCA/LDA are fitted on training rows only and scaled with training statistics."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from feature_reduction import load_or_fit_reducer


class ReducerTest(unittest.TestCase):
    def make_data(self, directory, evaluation_shift):
        rng = np.random.default_rng(3)
        train = np.concatenate([rng.normal(i * 0.4, 0.8, (16, 6))
                                for i in range(4)])
        val = rng.normal(0, 1, (8, 6)) + evaluation_shift
        test = rng.normal(0, 1, (8, 6)) - evaluation_shift
        values = np.vstack((train, val, test)).astype(np.float32)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        directory.mkdir()
        np.save(directory / "embeddings.npy", values)
        meta = {"dim": 6, "n_instances": len(values), "splits": {
            "train": {f"r{i}": list(range(i * 16, (i + 1) * 16))
                      for i in range(4)},
            "val": {"v": list(range(64, 72))},
            "test": {"t": list(range(72, 80))}}}
        (directory / "meta.json").write_text(json.dumps(meta))
        return values, meta

    def test_pca_and_lda_ignore_evaluation_rows_while_fitting(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            x1, m1 = self.make_data(base / "first", 0)
            x2, m2 = self.make_data(base / "second", 50)
            for method in ("pca", "lda"):
                with self.subTest(method=method):
                    a, info = load_or_fit_reducer(x1, m1, base / "first", method, 2)
                    b, _ = load_or_fit_reducer(x2, m2, base / "second", method, 2)
                    cached, _ = load_or_fit_reducer(x1, m1, base / "first", method, 2)
                    self.assertEqual(a.shape, (80, 2))
                    self.assertEqual(info["n_fit_rows"], 64)
                    self.assertEqual(info["train_relation_to_label"],
                                     {f"r{i}": i for i in range(4)})
                    self.assertTrue(np.allclose(a[:64], b[:64], atol=1e-9))
                    self.assertTrue(np.array_equal(a, cached))
                    self.assertTrue(np.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
