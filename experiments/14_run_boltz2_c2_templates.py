"""
Plan C2: Upgraded Stage-2 Boltz-2.2.1 Benchmark with:
  1) CLEAN APO / ANTIGEN-ONLY PDB TEMPLATES (force: true, threshold: 2.5 A — ZERO antibody chains in any template!):
       - EBV gB:            3FVC (2009 unbound postfusion EBV gB crystal structure, chain A)
       - EBV gH|gL|gp42:    5T1D stripped to ONLY chains A(gH), B(gL), C(gp42) (H/L antibodies deleted!)
       - CHIKV E3|E2|E1:    3N42 (2010 unbound mature CHIKV E3-E2-E1 crystal structure, chains A, B, F)
       - Universal Decoy:   1EMA (GFP, 226 aa unrelated fluorescent protein for sticky-Ab ΔipTM calibration!)
  2) COMPLETE MULTI-SUBUNIT COMPLEXES: adds missing gp42 (for 8KHR/9IVJ!) and missing E3 (for 9BBN/9BHH/9IW2!).
  3) HIGHER DIFFUSION DIVERSITY: diffusion_samples=4 (2x C1!) with recycling_steps=3, sampling_steps=75.
  4) FULL MSA REUSE from C1 (boltz_bench/out/boltz_results_yamls/msa/*.csv) so ColabFold only computes gp42, E3, & GFP!
  5) DIRECT C1 vs C2 COMPARISON + RAW ipTM vs DECOY-CALIBRATED ΔipTM (both GFP single-decoy & cross-viral multi-decoy!).
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA_DIR = Path("data/processed")
RES_DIR = Path("results")
C1_MSA_DIR = Path("boltz_bench/out/boltz_results_yamls/msa")
C2_DIR = Path("boltz_c2")
TPL_DIR = C2_DIR / "templates"
MSA_CACHE = C2_DIR / "reused_msa"
YAML_DIR = C2_DIR / "yamls"
OUT_DIR = C2_DIR / "out"
for d in (TPL_DIR, MSA_CACHE, YAML_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}


def export_clean_apo_cif(raw_gz: Path, keep_chains_map: dict[str, str], out_cif: Path):
    """
    Strip ALL antibody/water/ligand chains from a PDB mmCIF, keeping ONLY the specified antigen chains
    renamed cleanly with valid Polymer entities (full_sequence + subchains) compatible with Boltz-2 parse_mmcif.
    """
    st = gemmi.read_structure(str(raw_gz))
    new_st = gemmi.Structure()
    new_st.name = out_cif.stem
    new_st.cell = st.cell
    new_st.spacegroup_hm = st.spacegroup_hm
    mod0 = st[0]
    new_mod = gemmi.Model("1")
    for idx, (old_cid, new_cid) in enumerate(keep_chains_map.items(), start=1):
        ch = mod0.find_chain(old_cid)
        if ch is None:
            raise ValueError(f"Chain {old_cid} missing in {raw_gz}")
        nc = gemmi.Chain(new_cid)
        seq3 = []
        for res in ch.get_polymer():
            rn = res.name.upper()
            if rn in AA3:
                r_copy = res.clone()
                r_copy.subchain = new_cid
                nc.add_residue(r_copy)
                seq3.append(rn)
        new_mod.add_chain(nc)
        ent = gemmi.Entity(str(idx))
        ent.entity_type = gemmi.EntityType.Polymer
        ent.polymer_type = gemmi.PolymerType.PeptideL
        ent.subchains = [new_cid]
        ent.full_sequence = seq3
        new_st.entities.append(ent)
    new_st.add_model(new_mod)
    doc = new_st.make_mmcif_document()
    doc.write_file(str(out_cif))
    # Verify antibody-free & print chain lengths
    chk = gemmi.read_structure(str(out_cif))
    info = [(c.name, len(c.get_polymer())) for c in chk[0]]
    print(f"  Exported clean APO template {out_cif.name}: {info}")
    return str(out_cif.resolve())


def extract_seq_from_cif(cif_path: str, chain_id: str) -> str:
    st = gemmi.read_structure(cif_path)
    ch = st[0].find_chain(chain_id)
    return "".join(AA3[r.name.upper()] for r in ch.get_polymer() if r.name.upper() in AA3)


def _read_query_seq(csv_path: Path) -> str:
    with open(csv_path, "r") as f:
        _ = f.readline()
        row0 = f.readline().strip()
    parts = row0.split(",")
    return parts[1].strip().upper() if len(parts) >= 2 else ""


def _copy_msa_with_key_offset(src: Path, dst: Path, key_offset: int = 0):
    """Copy a Boltz MSA CSV, offsetting positive pairing keys (k > 0) to prevent cross-run key collisions."""
    if key_offset == 0:
        shutil.copy2(src, dst)
        return
    out_lines = []
    with open(src, "r") as f:
        hdr = f.readline().rstrip("\r\n")
        out_lines.append(hdr)
        for idx, ln in enumerate(f):
            ln = ln.rstrip("\r\n")
            if not ln or "," not in ln:
                continue
            k_str, seq = ln.split(",", 1)
            k = int(k_str)
            if idx == 0:
                out_lines.append(f"0,{seq}")
            elif k > 0:
                out_lines.append(f"{k + key_offset},{seq}")
            else:
                out_lines.append(f"-1,{seq}")
    dst.write_text("\n".join(out_lines) + "\n")


def index_c1_msas() -> tuple[dict[tuple[str, str], tuple[str, str]], dict[str, str]]:
    """
    Reuse C1 Boltz-2 MSA .csv files WITHOUT cross-run pairing-key collisions:
      - Antibody (vh, vl) pairs are copied TOGETHER from the SAME C1 job (preserving authentic VH-VL pairing keys!).
      - Antigen chains from the SAME panel job have positive pairing keys offset by +1_000_000 (preserving authentic
        intra-antigen gH-gL / E2-E1 pairing while guaranteeing zero false antibody-antigen key collisions!).
    """
    ab_pair_msa: dict[tuple[str, str], tuple[str, str]] = {}
    ag_seq_msa: dict[str, str] = {}
    if not C1_MSA_DIR.exists():
        return ab_pair_msa, ag_seq_msa
    # Group by job prefix (before _0.csv / _1.csv / _2.csv / _3.csv)
    jobs_csv: dict[str, dict[int, Path]] = {}
    for p in sorted(C1_MSA_DIR.glob("*.csv")):
        stem = p.stem
        if "_" not in stem:
            continue
        pref, idx_s = stem.rsplit("_", 1)
        if not idx_s.isdigit():
            continue
        jobs_csv.setdefault(pref, {})[int(idx_s)] = p

    for pref, cmap in sorted(jobs_csv.items()):
        # 1) Authentic paired VH+VL from same job
        if 0 in cmap and 1 in cmap:
            vh_s, vl_s = _read_query_seq(cmap[0]), _read_query_seq(cmap[1])
            if len(vh_s) >= 50 and len(vl_s) >= 50 and (vh_s, vl_s) not in ab_pair_msa:
                k = len(ab_pair_msa)
                dh = MSA_CACHE / f"ab_{k:02d}_vh_L{len(vh_s)}.csv"
                dl = MSA_CACHE / f"ab_{k:02d}_vl_L{len(vl_s)}.csv"
                _copy_msa_with_key_offset(cmap[0], dh, key_offset=0)
                _copy_msa_with_key_offset(cmap[1], dl, key_offset=0)
                ab_pair_msa[(vh_s, vl_s)] = (str(dh.resolve()), str(dl.resolve()))
        # 2) Authentic intra-antigen chains from same job, offset +1_000_000
        ag_idxs = sorted(i for i in cmap if i >= 2)
        if ag_idxs:
            ag_seqs = [_read_query_seq(cmap[i]) for i in ag_idxs]
            if all(len(s) >= 30 for s in ag_seqs) and any(s not in ag_seq_msa for s in ag_seqs):
                offset = 1_000_000 + 100_000 * len(ag_seq_msa)
                for i, s in zip(ag_idxs, ag_seqs):
                    if s not in ag_seq_msa:
                        da = MSA_CACHE / f"ag_{len(ag_seq_msa):02d}_L{len(s)}.csv"
                        _copy_msa_with_key_offset(cmap[i], da, key_offset=offset)
                        ag_seq_msa[s] = str(da.resolve())
    print(f"  Indexed {len(ab_pair_msa)} authentic paired VH-VL MSA pairs + {len(ag_seq_msa)} offset antigen MSAs from C1.")
    return ab_pair_msa, ag_seq_msa


def prefetch_single_chain_msas(named_seqs: dict[str, str], ag_seq_msa: dict[str, str]):
    """Fetch unpaired MSA CSVs ONCE per brand-new antigen chain (gp42, E3, GFP) to avoid 24x redundant ColabFold calls."""
    missing = {name: seq for name, seq in named_seqs.items() if seq not in ag_seq_msa}
    # Check if already cached on disk from an earlier run
    still_missing = {}
    for name, seq in missing.items():
        dst = MSA_CACHE / f"new_{name}_L{len(seq)}.csv"
        if dst.exists() and dst.stat().st_size > 20 and _read_query_seq(dst) == seq:
            ag_seq_msa[seq] = str(dst.resolve())
            print(f"  Reusing pre-fetched MSA {dst.name}")
        else:
            still_missing[name] = seq
    if not still_missing:
        return
    print(f"  Pre-fetching {len(still_missing)} unique new chain MSAs once via ColabFold: {list(still_missing.keys())}")
    boltz_py = str(Path(BOLTZ_BIN).parent / "python")
    payload = json.dumps(still_missing)
    helper = f"""
import json
from pathlib import Path
from boltz.main import compute_msa
seqs = json.loads({payload!r})
out_dir = Path({str(MSA_CACHE.resolve())!r})
for name, seq in seqs.items():
    tag = f"new_{{name}}_L{{len(seq)}}"
    print(f"    Fetching MSA for {{tag}}...", flush=True)
    compute_msa(
        data={{tag: seq}},
        target_id=tag,
        msa_dir=out_dir,
        msa_server_url="https://api.colabfold.com",
        msa_pairing_strategy="greedy",
    )
    # Ensure query row=0 has key=0 and all unpaired hits have key=-1
    p = out_dir / f"{{tag}}.csv"
    lines = p.read_text().splitlines()
    clean = [lines[0]]
    for i, ln in enumerate(lines[1:]):
        if "," not in ln: continue
        _, sq = ln.split(",", 1)
        clean.append(f"{{0 if i == 0 else -1}},{{sq}}")
    p.write_text("\\n".join(clean) + "\\n")
    print(f"    Saved {{p.name}} ({{len(clean)-1}} seqs)", flush=True)
"""
    r = subprocess.run([boltz_py, "-c", helper])
    if r.returncode == 0:
        for name, seq in still_missing.items():
            dst = MSA_CACHE / f"new_{name}_L{len(seq)}.csv"
            if dst.exists():
                ag_seq_msa[seq] = str(dst.resolve())
    else:
        print("  [WARN] MSA prefetch returned non-zero; Boltz-2 --use_msa_server will fetch any missing chains.")


def write_boltz_yaml(path: Path, vh: str, vl: str, ag_chains: list[str],
                     ab_pair_msa: dict[tuple[str, str], tuple[str, str]],
                     ag_seq_msa: dict[str, str],
                     tpl_cif: str, tpl_chain_ids: list[str], threshold: float = 2.5):
    lines = ["version: 1", "sequences:"]
    def add_prot(cid, seq, msa_path=None):
        lines.append("  - protein:")
        lines.append(f"      id: {cid}")
        lines.append(f"      sequence: {seq}")
        if msa_path:
            lines.append(f"      msa: {msa_path}")
    vh_msa, vl_msa = ab_pair_msa.get((vh, vl), (None, None))
    add_prot("A", vh, vh_msa)
    add_prot("B", vl, vl_msa)
    ag_ids = []
    for ci, aseq in enumerate(ag_chains):
        cid = chr(ord("C") + ci)
        ag_ids.append(cid)
        add_prot(cid, aseq, ag_seq_msa.get(aseq))
    if tpl_cif:
        lines.append("templates:")
        lines.append(f"  - cif: {tpl_cif}")
        lines.append(f"    chain_id: [{', '.join(ag_ids)}]")
        lines.append(f"    template_id: [{', '.join(tpl_chain_ids)}]")
        lines.append("    force: true")
        lines.append(f"    threshold: {threshold}")
    path.write_text("\n".join(lines) + "\n")


def extract_ab_ag_iptm(conf: dict, n_ag_chains: int):
    pci = conf.get("pair_chains_iptm", {})
    cross, hv, lv = [], [], []
    for abi in (0, 1):
        row = pci.get(str(abi), {})
        for agi in range(2, 2 + n_ag_chains):
            v1 = row.get(str(agi))
            v2 = (pci.get(str(agi)) or {}).get(str(abi))
            vs = [float(x) for x in (v1, v2) if x is not None]
            if vs:
                vm = float(np.mean(vs))
                cross.append(vm)
                (hv if abi == 0 else lv).append(vm)
    return {
        "ab_ag_iptm_max": max(cross) if cross else float(conf.get("iptm", 0.0)),
        "ab_ag_iptm_mean": float(np.mean(cross)) if cross else float(conf.get("iptm", 0.0)),
        "h_ag_iptm": max(hv) if hv else 0.0,
        "l_ag_iptm": max(lv) if lv else 0.0,
        "global_iptm": float(conf.get("iptm", 0.0)),
        "hl_iptm": float((pci.get("0") or {}).get("1", 0.0)),
        "complex_iplddt": float(conf.get("complex_iplddt", 0.0)),
        "complex_ipde": float(conf.get("complex_ipde", conf.get("complex_pde", 0.0))),
    }


def compute_3d_epitope_overlap(cif_path: Path, native_ag_seqs: str, native_ag_masks: str, cutoff=5.0):
    if not cif_path.exists() or not native_ag_seqs or not native_ag_masks:
        return None
    try:
        st = gemmi.read_structure(str(cif_path)); mod = st[0]
    except Exception:
        return None
    ab_pts = [[a.pos.x, a.pos.y, a.pos.z] for cid in ("A","B") if mod.find_chain(cid) for r in mod.find_chain(cid).get_polymer() for a in r if a.element.name != "H"]
    if not ab_pts: return None
    ab_arr = np.array(ab_pts, dtype=np.float32); c2 = cutoff*cutoff
    pred_chains = []
    for ch in mod:
        if ch.name in ("A","B"): continue
        seq, cidx = [], set()
        for r in ch.get_polymer():
            aa = AA3.get(r.name.upper())
            if not aa: continue
            idx = len(seq); seq.append(aa)
            for a in r:
                if a.element.name == "H": continue
                p = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float32)
                if np.sum((ab_arr - p)**2, axis=1).min() <= c2:
                    cidx.add(idx); break
        pred_chains.append(("".join(seq), cidx))
    tp, tot_t, tot_p = 0, 0, sum(len(ci) for _, ci in pred_chains)
    for ns, nm in zip(native_ag_seqs.split("|"), native_ag_masks.split("|")):
        if len(ns) != len(nm): continue
        for i, ch in enumerate(nm):
            if ch != "1": continue
            lo, hi = max(0, i-4), min(len(ns), i+5)
            motif = ns[lo:hi]
            if len(motif) < 6: continue
            mpos = None
            for pseq, pci in pred_chains:
                f = pseq.find(motif)
                if f >= 0: mpos = (pci, f + (i - lo)); break
            if mpos is not None:
                tot_t += 1
                if mpos[1] in mpos[0]: tp += 1
    if tot_t == 0: return None
    pr, rc = tp / max(1, tot_p), tp / tot_t
    f1 = 2 * pr * rc / max(1e-8, pr + rc)
    return {"tp": tp, "true_n": tot_t, "pred_n": tot_p, "ep_recall": round(rc, 3), "ep_prec": round(pr, 3), "ep_f1": round(f1, 3)}


def main():
    t0 = time.time()
    print("=== 1. Building CLEAN ANTIBODY-FREE APO Templates ===")
    tpl_gb   = export_clean_apo_cif(TPL_DIR / "3fvc_raw.cif.gz", {"A": "A"}, TPL_DIR / "ebv_gb_3fvc_apo.cif")
    tpl_gh3  = export_clean_apo_cif(TPL_DIR / "5t1d_raw.cif.gz", {"A": "A", "B": "B", "C": "C"}, TPL_DIR / "ebv_ghglgp42_5t1d_apo.cif")
    tpl_chik = export_clean_apo_cif(TPL_DIR / "3n42_raw.cif.gz", {"A": "A", "B": "B", "F": "C"}, TPL_DIR / "chikv_e3e2e1_3n42_apo.cif")
    tpl_gfp  = export_clean_apo_cif(TPL_DIR / "1ema_raw.cif.gz", {"A": "A"}, TPL_DIR / "decoy_gfp_1ema_apo.cif")
    gfp_seq  = extract_seq_from_cif(tpl_gfp, "A")

    ab_pair_msa, ag_seq_msa = index_c1_msas()
    ec = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet")
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())

    def get_ab(pref):
        r = ec[ec["record_id"].str.startswith(pref)].iloc[0]
        return {"record_id": r["record_id"], "vh": r["vh"], "vl": r["vl"], "ag_seqs_native": r["ag_seqs"], "ag_masks_native": r["ag_masks"]}

    ab_pool = {
        "8yy6_Fab5":  get_ab("8yy6_D_F"),
        "9yka_nAb":   get_ab("9yka_D_E"),
        "7fbi_3A3":   get_ab("7fbi_H_L"),
        "7fbi_3A5":   get_ab("7fbi_N_M"),
        "9ivj_2026":  get_ab("9ivj_H_L"),
        "8khr_2024":  get_ab("8khr_H_L"),
        "8tnt_2024":  get_ab("8tnt_E_D"),
        "9bbn_2025":  get_ab("9bbn_M_N"),
        "9bhh_2025":  get_ab("9bhh_N_M"),
        "9iw2_C37":   get_ab("9iw2_H_L"),
    }
    ebna_rows = ec[ec["target_group"] == "target_EBV_EBNA1"].reset_index(drop=True)
    ab_pool["ebna1_lit1"] = {"record_id": ebna_rows.iloc[0]["record_id"], "vh": ebna_rows.iloc[0]["vh"], "vl": ebna_rows.iloc[0]["vl"], "ag_seqs_native": "", "ag_masks_native": ""}
    ab_pool["ebna1_lit2"] = {"record_id": ebna_rows.iloc[1]["record_id"], "vh": ebna_rows.iloc[1]["vh"], "vl": ebna_rows.iloc[1]["vl"], "ag_seqs_native": "", "ag_masks_native": ""}

    # Verify 9yka overlap with 3FVC/EBV_gB using 7-aa motifs (diagnose yesterday's False on mid-15)
    s9 = ab_pool["9yka_nAb"]["ag_seqs_native"]; gbr = refs["EBV_gB"]
    hits9 = sum(1 for k in range(0, len(s9)-7, 5) if s9[k:k+7] in gbr)
    print(f"  9yka 7-mer overlap with EBV_gB ecto (711aa): {hits9}/{len(range(0,len(s9)-7,5))} windows")

    # Trim clean sequences so C1 MSAs reuse 100% on gB, gH, gL, E2, E1!
    gb_chains = [refs["EBV_gB"]]                           # 711 aa (EXACT match to C1 MSA!)
    gh3_chains = refs["EBV_gH_gL_gp42"].split("|")         # [664, 115, 190] = 969 aa (gH & gL reuse C1 MSA; ONLY gp42 new!)
    ch3_chains = refs["CHIKV_E3_E2_E1"].split("|")         # [64, 367, 415] = 846 aa (E2 & E1 reuse C1 MSA; ONLY E3 new!)

    # Pre-fetch gp42, E3, and GFP MSAs ONCE so ColabFold is called 3x instead of 24x!
    prefetch_single_chain_msas({
        "gp42": gh3_chains[2],
        "chikv_e3": ch3_chains[0],
        "gfp_1ema": gfp_seq,
    }, ag_seq_msa)

    # Clear old YAMLs if re-running
    for old_y in YAML_DIR.glob("*.yaml"): old_y.unlink()

    jobs = []
    def add_job(panel, ab_key, label, cutoff, ag_chains, tpl_cif, tpl_ids, thr=2.5):
        ab = ab_pool[ab_key]
        tag = ("pos_" if label == 1 else ("decoy_" if panel == "DECOY_GFP" else "neg_")) + ab_key
        jid = f"{panel}__{tag}"
        write_boltz_yaml(YAML_DIR / f"{jid}.yaml", ab["vh"], ab["vl"], ag_chains, ab_pair_msa, ag_seq_msa, tpl_cif, tpl_ids, threshold=thr)
        jobs.append({
            "job_id": jid, "panel": panel, "ab_key": ab_key, "ab_name": tag,
            "record_id": ab["record_id"], "cutoff_status": cutoff, "label": label,
            "n_ag_chains": len(ag_chains), "tot_res": len(ab["vh"])+len(ab["vl"])+sum(len(c) for c in ag_chains),
            "ag_seqs_native": ab["ag_seqs_native"], "ag_masks_native": ab["ag_masks_native"],
        })

    # Panel 1: EBV_gB + 3FVC apo template (8 complexes)
    for k, cs in [("8yy6_Fab5","post_cutoff_2025"), ("9yka_nAb","post_cutoff_2025"), ("7fbi_3A3","pre_cutoff_2022"), ("7fbi_3A5","pre_cutoff_2022")]:
        add_job("EBV_gB_tpl", k, 1, cs, gb_chains, tpl_gb, ["A"], thr=2.5)
    for k in ["8khr_2024", "9ivj_2026", "9bbn_2025", "9iw2_C37"]:
        add_job("EBV_gB_tpl", k, 0, "hard_neg", gb_chains, tpl_gb, ["A"], thr=2.5)

    # Panel 2: COMPLETE 3-chain EBV_gH|gL|gp42 + stripped 5T1D apo template (6 complexes, 100% POST-CUTOFF!)
    for k, cs in [("9ivj_2026","post_cutoff_2026"), ("8khr_2024","post_cutoff_2024"), ("8tnt_2024","post_cutoff_2024")]:
        add_job("EBV_gHgLgp42_tpl", k, 1, cs, gh3_chains, tpl_gh3, ["A","B","C"], thr=2.5)
    for k in ["8yy6_Fab5", "9bbn_2025", "9iw2_C37"]:
        add_job("EBV_gHgLgp42_tpl", k, 0, "hard_neg", gh3_chains, tpl_gh3, ["A","B","C"], thr=2.5)

    # Panel 3: COMPLETE 3-chain CHIKV_E3|E2|E1 + 3N42 apo template (6 complexes, 100% POST-CUTOFF!)
    for k in ["9bbn_2025", "9bhh_2025", "9iw2_C37"]:
        add_job("CHIKV_E3E2E1_tpl", k, 1, "post_cutoff_2025", ch3_chains, tpl_chik, ["A","B","C"], thr=2.5)
    for k in ["8yy6_Fab5", "8khr_2024", "9ivj_2026"]:
        add_job("CHIKV_E3E2E1_tpl", k, 0, "hard_neg", ch3_chains, tpl_chik, ["A","B","C"], thr=2.5)

    # Panel 4: Universal GFP decoy (1EMA, 226aa, ~18s each!) for ALL 12 unique antibodies -> ΔipTM calibration!
    for k in ab_pool:
        add_job("DECOY_GFP", k, 0, "decoy", [gfp_seq], tpl_gfp, ["A"], thr=2.0)

    jdf = pd.DataFrame(jobs)
    jdf.to_csv(C2_DIR / "manifest_c2.csv", index=False)
    print(f"Prepared {len(jdf)} Boltz-2 C2 templated jobs (20 viral + 12 fast GFP decoys, max tot_res={jdf['tot_res'].max()}).")

    # Run 12 tiny GFP decoys + 20 viral complexes with diffusion_samples=4, sampling_steps=75, recycling=3, --no_kernels!
    cmd = [
        BOLTZ_BIN, "predict", str(YAML_DIR),
        "--out_dir", str(OUT_DIR),
        "--use_msa_server",
        "--model", "boltz2",
        "--no_kernels",
        "--recycling_steps", "3",
        "--sampling_steps", "75",
        "--diffusion_samples", "4",
        "--max_parallel_samples", "1",
        "--seed", "42",
        "--preprocessing-threads", "4",
        "--num_workers", "2",
        "--accelerator", "gpu",
        "--devices", "1",
    ]
    print("\n=== Running Boltz-2.2.1 Plan C2 (APO Templates + Complete Complexes + GFP Decoys, 4 diffusion samples) ===")
    print("CMD:", " ".join(cmd))
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"[WARN] Boltz-2 exited with code {res.returncode}; parsing completed outputs...")

    roots = list(OUT_DIR.glob("boltz_results_*/predictions"))
    pred_root = roots[0] if roots else (OUT_DIR / "predictions")
    rows = []
    for r in jdf.itertuples():
        jdir = pred_root / r.job_id
        confs = sorted(jdir.glob(f"confidence_{r.job_id}_model_*.json"))
        if not confs:
            print(f"  MISSING: {r.job_id}")
            continue
        ss = [extract_ab_ag_iptm(json.loads(cp.read_text()), r.n_ag_chains) for cp in confs]
        bi = int(np.argmax([s["ab_ag_iptm_max"] for s in ss]))
        bs = ss[bi]
        cif_p = jdir / f"{r.job_id}_model_{bi}.cif"
        ov = compute_3d_epitope_overlap(cif_p, r.ag_seqs_native, r.ag_masks_native, 5.0) if r.label == 1 else None
        rows.append({
            "panel": r.panel, "ab_key": r.ab_key, "ab_name": r.ab_name, "record_id": r.record_id,
            "cutoff_status": r.cutoff_status, "label": r.label, "tot_res": r.tot_res, "n_samples": len(ss),
            "ab_ag_iptm_best": round(bs["ab_ag_iptm_max"], 4),
            "ab_ag_iptm_median": round(float(np.median([s["ab_ag_iptm_max"] for s in ss])), 4),
            "ab_ag_iptm_mean": round(float(np.mean([s["ab_ag_iptm_max"] for s in ss])), 4),
            "global_iptm": round(bs["global_iptm"], 4),
            "complex_iplddt": round(bs["complex_iplddt"], 4),
            "complex_ipde": round(bs["complex_ipde"], 4),
            "ep_f1_5A": ov["ep_f1"] if ov else None,
            "ep_recall_5A": ov["ep_recall"] if ov else None,
            "ep_tp": f"{ov['tp']}/{ov['true_n']}" if ov else "",
        })
    odf = pd.DataFrame(rows)
    if len(odf) == 0:
        print("[ERROR] Zero Boltz-2 C2 predictions produced!")
        sys.exit(1)

    # Compute GFP single-decoy ΔipTM = ipTM(target) - ipTM(GFP_decoy) AND cross-viral multi-decoy ΔipTM!
    gfp_map_best = odf[odf["panel"]=="DECOY_GFP"].set_index("ab_key")["ab_ag_iptm_best"].to_dict()
    gfp_map_mean = odf[odf["panel"]=="DECOY_GFP"].set_index("ab_key")["ab_ag_iptm_mean"].to_dict()
    odf["gfp_decoy_iptm"] = odf["ab_key"].map(gfp_map_best)
    odf["delta_iptm_gfp"] = (odf["ab_ag_iptm_best"] - odf["gfp_decoy_iptm"]).round(4)
    odf["delta_iptm_gfp_mean"] = (odf["ab_ag_iptm_mean"] - odf["ab_key"].map(gfp_map_mean)).round(4)

    # Cross-viral baseline per antibody across the OTHER panels where label == 0 (excluding target itself)
    viral_df = odf[odf["panel"] != "DECOY_GFP"].copy()
    x_deltas = []
    for r in odf.itertuples():
        others = viral_df[(viral_df["ab_key"]==r.ab_key) & (viral_df["panel"]!=r.panel)]["ab_ag_iptm_best"].values
        x_deltas.append(round(float(r.ab_ag_iptm_best - np.mean(others)), 4) if len(others) else np.nan)
    odf["delta_iptm_xpanel"] = x_deltas
    odf.to_csv(RES_DIR / "boltz2_c2_results.csv", index=False)

    print("\n=== BOLTZ-2 PLAN C2 FULL RESULTS (with GFP Decoy ΔipTM!) ===")
    cols_show = ["panel","ab_key","cutoff_status","label","ab_ag_iptm_best","ab_ag_iptm_mean","gfp_decoy_iptm","delta_iptm_gfp","complex_ipde","ep_f1_5A","ep_tp"]
    print(odf[odf["panel"]!="DECOY_GFP"][cols_show].to_string(index=False))
    print("\n--- GFP Universal Decoy Sticky-Antibody Check (lower = less sticky!) ---")
    print(odf[odf["panel"]=="DECOY_GFP"][["ab_key","ab_ag_iptm_best","ab_ag_iptm_mean","complex_ipde"]].sort_values("ab_ag_iptm_best", ascending=False).to_string(index=False))

    # Also apply GFP decoy ΔipTM to C1's EBV_EBNA1 panel to see if it cures 8yy6_Fab5 (0.9153) hallucination!
    c1 = pd.read_csv(RES_DIR / "boltz2_stage2_results.csv")
    c1_map = {"pos_8yy6_Fab5":"8yy6_Fab5","neg_8yy6_gB":"8yy6_Fab5","pos_9yka_nAb":"9yka_nAb","pos_7fbi_3A3":"7fbi_3A3","pos_7fbi_3A5":"7fbi_3A5",
              "pos_9ivj_2026":"9ivj_2026","neg_9ivj_gHgL":"9ivj_2026","pos_8khr_2024":"8khr_2024","neg_8khr_gHgL":"8khr_2024","pos_8tnt_2024":"8tnt_2024",
              "pos_9bbn_2025":"9bbn_2025","neg_9bbn_CHIKV":"9bbn_2025","pos_9bhh_2025":"9bhh_2025","pos_9iw2_C37":"9iw2_C37","neg_9iw2_CHIKV":"9iw2_C37",
              "pos_ebna1_lit1":"ebna1_lit1","pos_ebna1_lit2":"ebna1_lit2"}
    c1["ab_key"] = c1["ab_name"].map(c1_map)
    c1["gfp_decoy_iptm"] = c1["ab_key"].map(gfp_map_best)
    c1["delta_iptm_gfp"] = (c1["ab_ag_iptm_best"] - c1["gfp_decoy_iptm"]).round(4)
    c1.to_csv(RES_DIR / "boltz2_c1_with_gfp_decoy.csv", index=False)

    print("\n=== PER-PANEL COMPARISON: C1 (Un-templated) vs C2 (Apo Template + Complete Complex) vs ΔipTM ===")
    summ = {}
    for pnl_c2, pnl_c1 in [("EBV_gB_tpl","EBV_gB"), ("EBV_gHgLgp42_tpl","EBV_gHgL"), ("CHIKV_E3E2E1_tpl","CHIKV_E2E1")]:
        g2 = odf[odf["panel"]==pnl_c2]
        g1 = c1[c1["panel"]==pnl_c1]
        if len(g2)==0 or g2["label"].nunique()<2: continue
        g2p = g2[(g2["label"]==0) | (~g2["cutoff_status"].str.startswith("pre_"))]
        a1 = roc_auc_score(g1["label"], g1["ab_ag_iptm_best"])
        a1_d = roc_auc_score(g1["label"], g1["delta_iptm_gfp"].fillna(0))
        a2_best = roc_auc_score(g2["label"], g2["ab_ag_iptm_best"])
        a2_mean = roc_auc_score(g2["label"], g2["ab_ag_iptm_mean"])
        a2_post = roc_auc_score(g2p["label"], g2p["ab_ag_iptm_best"])
        a2_dgfp = roc_auc_score(g2["label"], g2["delta_iptm_gfp"].fillna(0))
        a2_dgfp_m = roc_auc_score(g2["label"], g2["delta_iptm_gfp_mean"].fillna(0))
        a2_ipde = roc_auc_score(g2["label"], -g2["complex_ipde"])
        summ[pnl_c2] = {
            "c1_raw": round(float(a1),4), "c1_dgfp": round(float(a1_d),4),
            "c2_best": round(float(a2_best),4), "c2_mean": round(float(a2_mean),4),
            "c2_post_only": round(float(a2_post),4),
            "c2_dgfp_best": round(float(a2_dgfp),4), "c2_dgfp_mean": round(float(a2_dgfp_m),4),
            "c2_neg_ipde": round(float(a2_ipde),4),
            "c1_mean_ipde": round(float(g1["complex_ipde"].mean()),2),
            "c2_mean_ipde": round(float(g2["complex_ipde"].mean()),2),
        }
        print(f"  {pnl_c2:17s} | C1={a1:.3f} (ΔGFP={a1_d:.3f}) -> C2_best={a2_best:.3f} C2_mean={a2_mean:.3f} post={a2_post:.3f} ΔGFP={a2_dgfp:.3f} ΔGFP_m={a2_dgfp_m:.3f} | ipDE: {g1['complex_ipde'].mean():.2f}->{g2['complex_ipde'].mean():.2f}")

    # EBNA1 C1 raw vs ΔGFP
    ge = c1[c1["panel"]=="EBV_EBNA1"]
    if len(ge) and ge["label"].nunique()==2:
        ae1, aed = roc_auc_score(ge["label"], ge["ab_ag_iptm_best"]), roc_auc_score(ge["label"], ge["delta_iptm_gfp"].fillna(0))
        summ["EBV_EBNA1_c1"] = {"c1_raw": round(float(ae1),4), "c1_dgfp": round(float(aed),4)}
        print(f"  {'EBV_EBNA1 (C1)':17s} | raw={ae1:.3f} -> ΔGFP={aed:.3f}")

    # Overall across all 20 C2 viral complexes
    vv = odf[odf["panel"]!="DECOY_GFP"]
    vvp = vv[(vv["label"]==0) | (~vv["cutoff_status"].str.startswith("pre_"))]
    summ["C2_OVERALL_20"] = {
        "raw_best": round(float(roc_auc_score(vv["label"], vv["ab_ag_iptm_best"])),4),
        "raw_mean": round(float(roc_auc_score(vv["label"], vv["ab_ag_iptm_mean"])),4),
        "post_only": round(float(roc_auc_score(vvp["label"], vvp["ab_ag_iptm_best"])),4),
        "delta_gfp_best": round(float(roc_auc_score(vv["label"], vv["delta_iptm_gfp"].fillna(0))),4),
        "delta_gfp_mean": round(float(roc_auc_score(vv["label"], vv["delta_iptm_gfp_mean"].fillna(0))),4),
        "delta_xpanel": round(float(roc_auc_score(vv["label"], vv["delta_iptm_xpanel"].fillna(0))),4),
    }
    print("\n  C2 OVERALL (20 viral complexes):", json.dumps(summ["C2_OVERALL_20"], indent=2))
    (RES_DIR / "boltz2_c2_summary.json").write_text(json.dumps(summ, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s -> results/boltz2_c2_results.csv")


if __name__ == "__main__":
    main()
