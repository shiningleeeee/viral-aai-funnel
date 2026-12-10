"""Tests for biophysical features, optional torch forward pass, templates, and SVG-only repository integrity."""
import json, sys, unittest, xml.etree.ElementTree as ET
from pathlib import Path
import gemmi, numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from viral_aai.features import annotate_cdr_approx, compute_antibody_bio, compute_antigen_chain_bio
from viral_aai.predict_v3 import find_nglycan_sequons_1based


class TestFeaturesAndRepo(unittest.TestCase):
    def test_feature_shapes_and_finiteness(self):
        vh = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRFTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDRGYYYGMDVWGQGTTVTVSS"
        vl = "DIQMTQSPSSLSASVGDRVTITCRASQSISSYLNWYQQKPGKAPKLLIYAASSLQSGVPSRFSGSGSGTDFTLTISSLQPEDFATYYCQQSYSTPLTFGGGTKVEIK"
        cm_h = annotate_cdr_approx(vh, True)
        self.assertEqual(cm_h.shape, (len(vh), 3))
        self.assertTrue(cm_h[:, 2].sum() >= 5)  # CDR-H3 detected
        ab_b = compute_antibody_bio(vh, vl)
        ag_b = compute_antigen_chain_bio("ACDEFGHIKLMNPQRSTVWY" * 5)
        self.assertTrue(np.isfinite(ab_b).all() and np.isfinite(ag_b).all())

    def test_optional_torch_model_forward(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in lightweight CI")
        from viral_aai.models_v3 import CDRDualEncoderV3
        m = CDRDualEncoderV3(d_ab_feat=11572, d_ag_feat=2580).eval()
        with torch.no_grad():
            out = m(torch.zeros(2, 11572), torch.zeros(2, 2580))[0]
        self.assertEqual(tuple(out.shape), (2,))
        self.assertTrue(torch.isfinite(out).all().item())

    def test_reference_targets_and_exact_sequons(self):
        refs = json.loads((ROOT / "data/processed/reference_viral_antigens.json").read_text(encoding="utf-8"))
        self.assertEqual(len(refs), 15)
        expected_seq = {
            "EBV_gp350": 15, "EBV_gB": 9, "EBV_gH_gL": 8,
            "EBV_gp42": 4, "CHIKV_E2_E1": 3, "EBV_EBNA1_DBD": 0,
        }
        for k, n_exp in expected_seq.items():
            got = sum(len(find_nglycan_sequons_1based(c)) for c in refs[k].split("|"))
            self.assertEqual(got, n_exp, f"Sequon mismatch on {k}")

    def test_apo_templates_valid_mmcif(self):
        tdir = ROOT / "templates"
        cifs = sorted(tdir.glob("*.cif"))
        self.assertEqual(len(cifs), 4)
        for cp in cifs:
            st = gemmi.read_structure(str(cp))
            self.assertGreaterEqual(len(list(st[0])), 1, f"Empty model in {cp.name}")

    def test_all_12_svgs_valid_and_zero_pngs(self):
        svgs = sorted((ROOT / "results/figures").glob("fig*.svg"))
        self.assertEqual(len(svgs), 12)
        for s in svgs:
            ET.fromstring(s.read_text(encoding="utf-8"))
        pngs = [p for p in ROOT.rglob("*.png") if ".git" not in p.parts]
        self.assertEqual(len(pngs), 0, f"Found unexpected PNGs: {pngs}")


if __name__ == "__main__":
    unittest.main()
