"""Unit tests for archive extraction safety, manifest verification and survival statistics."""
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

import evaluate_borch_survival as borch  # noqa: E402
import fetch_release_data as fetcher  # noqa: E402
import verify_data as verifier  # noqa: E402


class ReproductionUtilitiesTests(unittest.TestCase):
    def test_extract_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_zip = tmp_path / "bad.zip"
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("supplementary_data/../../escape.txt", "bad")
            with self.assertRaises(ValueError):
                fetcher.extract(bad_zip, tmp_path / "out")

    def test_verify_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "supplementary_data/sample.txt"
            target.parent.mkdir(parents=True)
            payload = b"prismmhc-check\n"
            target.write_bytes(payload)
            manifest = {
                "supplementary_data/sample.txt": {
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            }
            mpath = root / "RELEASE_MANIFEST_TEST.json"
            mpath.write_text(json.dumps(manifest), encoding="utf-8")
            report = verifier.verify_manifest(root, mpath)
            self.assertEqual(report["files"], 1)
            self.assertEqual(report["failures"], [])

    def test_survival_primitives(self):
        # High group clearly survives longer than low group
        durations = np.array([1, 2, 3, 4, 5, 10, 12, 14, 16, 18], dtype=np.float64)
        events = np.ones(10, dtype=np.int64)
        group = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
        _, pval = borch.logrank_test_two_sided(durations, events, group)
        cox = borch.cox_ph_univariate(durations, events, group.astype(np.float64))
        self.assertLess(pval, 0.05)
        self.assertLess(cox["hr"], 1.0)
        self.assertAlmostEqual(borch.km_median(durations[:5], events[:5]), 3.0)


if __name__ == "__main__":
    unittest.main()
