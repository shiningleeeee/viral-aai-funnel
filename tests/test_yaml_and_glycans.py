"""Unit tests for sequence cleaning, N-X-S/T sequons, Boltz-2 YAMLs, and Chai-1 FASTAs."""
import sys, tempfile, unittest
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from viral_aai.predict_v3 import (
    _glycan_chain_id, clean_seq, find_nglycan_sequons_1based,
    write_boltz_yaml, write_chai1_fasta,
)


class TestYamlAndGlycans(unittest.TestCase):
    def test_clean_seq_and_sequons(self):
        self.assertEqual(clean_seq(" evq-123*z "), "EVQX")
        # Canonical N-X-S/T (X != P), including overlapping NNST
        self.assertEqual(find_nglycan_sequons_1based("ANAS"), [2])
        self.assertEqual(find_nglycan_sequons_1based("ANPSANPT"), [])
        self.assertEqual(find_nglycan_sequons_1based("NNST"), [1, 2])

    def test_homooligomer_shared_entity_yaml(self):
        with tempfile.TemporaryDirectory() as td:
            yp = Path(td) / "tri.yaml"
            write_boltz_yaml(yp, "EVQLV", "DIQMT", "ACDEF|ACDEF|ACDEF")
            data = yaml.safe_load(yp.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 1)
            self.assertEqual(len(data["sequences"]), 3)
            self.assertEqual(data["sequences"][2]["protein"]["id"], ["C", "D", "E"])

    def test_heteromer_dual_template_and_nglycans(self):
        with tempfile.TemporaryDirectory() as td:
            yp = Path(td) / "gly.yaml"
            # Chain C has 2 sequons (pos 2, pos 7); chain D has 1 sequon (pos 1); pos 10 NPS skipped
            write_boltz_yaml(
                yp, "EVQLV", "DIQMT", "ANASGANATGNPS|NKTAA",
                tpl_cif="/tmp/apo.cif", tpl_chain_ids=["A", "B"], tpl_force=True, tpl_threshold=2.5,
                add_nglycans=True,
            )
            data = yaml.safe_load(yp.read_text(encoding="utf-8"))
            ligs = [s["ligand"] for s in data["sequences"] if "ligand" in s]
            self.assertEqual(len(ligs), 1)
            self.assertEqual(ligs[0]["ccd"], "NAG")
            self.assertEqual(ligs[0]["id"], ["E", "F", "G"])
            bonds = [c["bond"] for c in data["constraints"]]
            self.assertEqual(len(bonds), 3)
            self.assertEqual(bonds[0]["atom1"], ["C", 2, "ND2"])
            self.assertEqual(bonds[0]["atom2"], ["E", 1, "C1"])
            self.assertEqual(bonds[2]["atom1"], ["D", 1, "ND2"])
            self.assertEqual(data["templates"][0]["force"], True)

    def test_glycan_chain_id_overflow(self):
        ids = [_glycan_chain_id(i, ord("D")) for i in range(30)]
        self.assertEqual(len(set(ids)), 30)
        self.assertEqual(ids[0], "D")
        self.assertTrue(ids[-1].startswith("G"))

    def test_write_chai1_fasta(self):
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "ab.fasta"
            write_chai1_fasta(fp, "EVQLV", "DIQMT", "AAAA|BBBB")
            lines = fp.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines, [
                ">protein|name=VH", "EVQLV",
                ">protein|name=VL", "DIQMT",
                ">protein|name=Ag0", "AAAA",
                ">protein|name=Ag1", "BBBB",
            ])


if __name__ == "__main__":
    unittest.main()
