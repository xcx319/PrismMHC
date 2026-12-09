"""Unit and fixture regression checks for the prismmhc package."""
import json
import unittest

import numpy as np

from prismmhc.resources import project_root, resource


def _has_asset(rel_path: str) -> bool:
    try:
        resource(rel_path)
        return True
    except FileNotFoundError:
        return False


class PrismMHCPackageTests(unittest.TestCase):
    def test_binding_weights(self):
        members = json.loads((project_root() / "config/models.json").read_text(encoding="utf-8"))["binding"]
        self.assertEqual(len(members), 10)
        self.assertEqual(sum(m["el_weight"] > 0 for m in members), 5)
        self.assertEqual(sum(m["ba_weight"] > 0 for m in members), 6)
        for field in ["el_weight", "ba_weight"]:
            self.assertAlmostEqual(sum(m[field] for m in members), 1.0, places=12)

    def test_web_parsers(self):
        from prismmhc.web import ic50_nm, parse_binding_csv, parse_pdb_summary

        rows = parse_binding_csv("peptide,allele,el_probability,ba_score\nELAGIGILTV,HLA-A*02:01,0.85,0.61556\n")
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["ic50_nm"], ic50_nm(0.61556), places=4)
        pdb = parse_pdb_summary(
            "REMARK 900 PEPTIDE PREDICTION CONDITIONED ON HLA-A*02:01\n"
            "ATOM      2   CA HIS A   1     -13.077  -9.902  -4.805  1.00  0.00           C\n"
            "ATOM   1469   CA GLU C   1       1.000   2.000   3.000  1.00  0.00           C\n"
        )
        self.assertEqual(pdb["peptide"], "E")
        self.assertEqual(pdb["peptide_chain"], "C")
        self.assertEqual(pdb["allele"], "HLA-A*02:01")

    def test_input_validation_and_web_root(self):
        try:
            from fastapi.testclient import TestClient
            from pydantic import ValidationError
            from prismmhc.api import BindingRequest, PairRequest, app
        except ImportError:
            self.skipTest("Optional [web] dependencies not installed")

        with self.assertRaises(ValidationError):
            PairRequest(peptide="AAAAAAA*", allele="HLA-A*02:01")
        with self.assertRaises(ValidationError):
            BindingRequest(pairs=[])
        request = PairRequest(peptide=" elagigiltv ", allele="HLA-A*02:01")
        self.assertEqual(request.peptide, "ELAGIGILTV")

        client = TestClient(app)
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("PrismMHC", resp.text)

    @unittest.skipUnless(_has_asset("contacts/replay_fixture.npz"), "Packaged contact weights/fixtures not installed")
    def test_contact_fixture(self):
        from prismmhc.contacts import ContactPredictor

        predictor = ContactPredictor()
        with np.load(resource("contacts/replay_fixture.npz")) as z:
            shared = z["v11"][:, 450:].copy()
            raw = {}
            for name, (mean, sd) in predictor.norm.items():
                raw[name] = z[name][:, : len(mean)].astype(np.float64) * sd + mean
            result = predictor.predict(raw, shared)
            np.testing.assert_allclose(result, z["expected"], atol=2e-6, rtol=0)

    @unittest.skipUnless(_has_asset("immunogenicity/ensemble.json"), "Packaged IMM weights/fixtures not installed")
    def test_immunogenicity_fixture(self):
        import torch
        from prismmhc.immunogenicity import load_members, score_features

        torch.set_num_threads(2)
        spec, models = load_members(resource("immunogenicity/ensemble.json"))
        with np.load(resource("reference/feature_example.npz")) as z:
            batch = {k: torch.from_numpy(z[k].copy()) for k in ["tokens", "edge", "pa", "ma", "pm"]}
            batch["views"] = {k[5:]: torch.from_numpy(z[k].copy()) for k in z.files if k.startswith("view_")}
        score, logits = score_features(batch, spec, models)
        np.testing.assert_allclose(logits, np.load(resource("reference/feature_example_logits.npy")), atol=1e-5, rtol=0)
        self.assertTrue(np.isfinite(score).all())
        self.assertTrue(((score >= 0) & (score <= 1)).all())


if __name__ == "__main__":
    unittest.main()
