"""Regression tests for Boltz-2 parser (NAG exclusion, salt bridges, glycan hits, sticky flags),
Chai-1 MSA conversion, lazy torch import, and exact dual-model 50/50 rank fusion."""
import json, subprocess, sys, tempfile, unittest
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from viral_aai.predict_v3 import fuse_dual_model_scores, parse_boltz_outputs
from viral_aai.run_chai1 import convert_boltz_csv_to_aligned_pqt


def _make_synthetic_cif(path: Path, salt_dist: float = 3.0, gly_dist: float = 4.5, add_nag: bool = True):
    st = gemmi.Structure()
    m = gemmi.Model("1")

    def _add_res(ch, seqid, name, atoms):
        r = gemmi.Residue()
        r.name = name
        r.seqid = gemmi.SeqId(str(seqid))
        r.entity_type = gemmi.EntityType.Polymer
        for aname, elem, xyz in atoms:
            a = gemmi.Atom()
            a.name = aname
            a.element = gemmi.Element(elem)
            a.pos = gemmi.Position(*xyz)
            r.add_atom(a)
        ch.add_residue(r)

    cA = gemmi.Chain("A")
    _add_res(cA, 1, "ASP", [("CA", "C", (0.0, 0.0, 0.0)), ("OD1", "O", (0.0, 0.0, 0.0))])
    cB = gemmi.Chain("B")
    _add_res(cB, 1, "ALA", [("CA", "C", (20.0, 0.0, 0.0))])
    cC = gemmi.Chain("C")
    # 4-residue antigen: K N A S -> sequon at residue 2 (ASN)
    _add_res(cC, 1, "LYS", [("CA", "C", (salt_dist, 0.0, 0.0)), ("NZ", "N", (salt_dist, 0.0, 0.0))])
    _add_res(cC, 2, "ASN", [("CA", "C", (0.0, gly_dist, 0.0)), ("ND2", "N", (0.0, gly_dist, 0.0))])
    _add_res(cC, 3, "ALA", [("CA", "C", (0.0, gly_dist + 3.8, 0.0))])
    _add_res(cC, 4, "SER", [("CA", "C", (0.0, gly_dist + 7.6, 0.0))])
    m.add_chain(cA); m.add_chain(cB); m.add_chain(cC)
    if add_nag:
        cD = gemmi.Chain("D")
        r = gemmi.Residue(); r.name = "NAG"; r.seqid = gemmi.SeqId("1")
        r.entity_type = gemmi.EntityType.NonPolymer
        a = gemmi.Atom(); a.name = "C1"; a.element = gemmi.Element("C"); a.pos = gemmi.Position(0.0, gly_dist + 1.4, 0.0)
        r.add_atom(a); cD.add_residue(r); m.add_chain(cD)
    st.add_model(m)
    st.setup_entities()
    st.assign_subchains()
    st.make_mmcif_document().write_file(str(path))


class TestParsersAndFusion(unittest.TestCase):
    def test_boltz_parser_excludes_nag_and_detects_physics_and_sticky(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pr = root / "boltz_results_test" / "predictions"
            # Job 1: glycosylated surface target with fake 0.99 NAG pair_iptm that MUST be ignored!
            j1 = pr / "EBV_gp350__ab1"
            j1.mkdir(parents=True)
            _make_synthetic_cif(j1 / "EBV_gp350__ab1_model_0.cif", salt_dist=3.2, gly_dist=4.5, add_nag=True)
            # PAE: 2 Ab + 4 Ag protein + 1 NAG ligand = 7x7; put 0.10 in NAG col (must be ignored!)
            pae = np.full((7, 7), 12.0, np.float32)
            pae[0, 2] = pae[2, 0] = 3.5
            pae[0, 6] = pae[6, 0] = 0.1
            np.savez(j1 / "pae_EBV_gp350__ab1_model_0.npz", pae=pae)
            conf = {
                "iptm": 0.99,
                "pair_chains_iptm": {
                    "0": {"0": 0.9, "1": 0.92, "2": 0.62, "3": 0.99},
                    "1": {"0": 0.92, "1": 0.9, "2": 0.50, "3": 0.99},
                    "2": {"0": 0.66, "1": 0.50, "2": 0.85, "3": 0.95},
                    "3": {"0": 0.99, "1": 0.99, "2": 0.95, "3": 0.99},
                },
            }
            (j1 / "confidence_EBV_gp350__ab1_model_0.json").write_text(json.dumps(conf))

            # Job 2: nuclear EBNA1 target (same geometry, but gly_hit MUST be 0 because nuclear!)
            j2 = pr / "EBV_EBNA1_DBD__ab1"
            j2.mkdir(parents=True)
            _make_synthetic_cif(j2 / "EBV_EBNA1_DBD__ab1_model_0.cif", salt_dist=3.2, gly_dist=4.5, add_nag=False)
            np.savez(j2 / "pae_EBV_EBNA1_DBD__ab1_model_0.npz", pae=pae[:6, :6])
            (j2 / "confidence_EBV_EBNA1_DBD__ab1_model_0.json").write_text(json.dumps(conf))

            # Job 3: GFP decoy with 1/4 outlier (0.80, 0.25, 0.25, 0.25) -> OUTLIER_1SAMPLE (NOT HIGH_STICKY!)
            jd = pr / "DECOY_GFP__decoy_ab1"
            jd.mkdir(parents=True)
            for mi, val in enumerate([0.80, 0.25, 0.25, 0.25]):
                _make_synthetic_cif(jd / f"DECOY_GFP__decoy_ab1_model_{mi}.cif", salt_dist=10.0, gly_dist=15.0, add_nag=False)
                c = {"pair_chains_iptm": {"0": {"1": 0.9, "2": val}, "1": {"0": 0.9, "2": 0.2}, "2": {"0": val, "1": 0.2}}}
                (jd / f"confidence_DECOY_GFP__decoy_ab1_model_{mi}.json").write_text(json.dumps(c))

            out_csv = root / "parsed.csv"
            df = parse_boltz_outputs(root, out_csv).set_index("panel")
            self.assertAlmostEqual(df.loc["EBV_gp350", "ab_ag_iptm_best"], 0.64, places=4)  # NOT 0.99!
            self.assertAlmostEqual(df.loc["EBV_gp350", "min_sym_pae_best"], 3.5, places=2)  # NOT 0.10!
            self.assertEqual(int(df.loc["EBV_gp350", "salt_bridges_best"]), 1)
            self.assertEqual(int(df.loc["EBV_gp350", "gly_hit_55A_best"]), 1)
            self.assertEqual(int(df.loc["EBV_EBNA1_DBD", "gly_hit_85A_best"]), 0)
            self.assertEqual(df.loc["EBV_gp350", "sticky_ab_flag"], "OUTLIER_1SAMPLE")

    def test_chai1_msa_conversion_pairing_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            p_csv = Path(td) / "vh.csv"
            p_csv.write_text("key,sequence\n0,EVQLVESGGGLV\n1,EVQLVESGGGLA\n2,EVQLVESGGGLG\n-1,EVQLVESGGGLT\n-1,EVQLVESGGGLS\n")
            out_p = convert_boltz_csv_to_aligned_pqt(p_csv, Path(td) / "msas", pair_prefix="ab0001", max_unpaired=1)
            tab = pd.read_parquet(out_p)
            self.assertEqual(len(tab), 4)  # query + 2 paired + 1 capped unpaired
            self.assertEqual(tab.iloc[0]["source_database"], "query")
            self.assertEqual(tab.iloc[1]["pairing_key"], "ab0001_1")
            self.assertEqual(tab.iloc[3]["pairing_key"], "")

    def test_dual_model_fusion_reproduces_grand52(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "fused.csv"
            m = fuse_dual_model_scores(
                ROOT / "results/tables/boltz2_grand52.csv",
                ROOT / "results/tables/chai1_grand52_results.csv",
                out,
            )
            self.assertEqual(len(m), 52)
            a_all = roc_auc_score(m["label"], m["dual_panel_rank_50_50"])
            post = m[~m["cutoff_status"].str.startswith("pre_")]
            a_post = roc_auc_score(post["label"], post["dual_panel_rank_50_50"])
            self.assertAlmostEqual(a_all, 0.6820, places=3)
            self.assertAlmostEqual(a_post, 0.7206, places=3)
            self.assertTrue(set(m["agreement_flag"]).issubset({"BOTH_HIGH", "B2_ONLY_CHECK", "C1_ONLY_CHECK", "BOTH_LOW"}))

    def test_lazy_import_no_torch_for_list_targets(self):
        code = (
            "import sys; sys.path.insert(0, 'src'); "
            "import viral_aai.predict_v3 as p; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules"
        )
        subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), check=True)

    def test_embed_helpers_contain_lazy_transformers_import(self):
        import inspect
        import viral_aai.predict_v3 as p
        for fn in (p.embed_esm2, p.embed_paired_igbert):
            src = inspect.getsource(fn)
            self.assertIn("import torch", src)
            self.assertIn("from transformers import AutoTokenizer, AutoModel", src)

if __name__ == "__main__":
    unittest.main()
