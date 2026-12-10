"""
Production Two-Stage Antibody Screening CLI (MultiSAAI-MC v3 + CDR-DualEncoder v3 -> Boltz-2.2.1).

Evidence-backed defaults (validated on n=52 6-target benchmark + live blind tests):
  - Stage 1 (Sequence): TRUE paired IgBert ([CLS] VH [SEP] VL [SEP]) + ESM-2 650M hybrid ensemble.
    * Outputs BOTH absolute probability AND cross-target relative margin (`rel_margin_<target>`)
      when >=2 targets are scored, exposing globally inflated long/aromatic CDR-H3 baselines.
    * Default zero-shot weights (`v3_dual_cdr_exp_seed*.pt`); pass `--use_prod` for replay-adapted
      weights (`v3_prod_dual_seed*.pt`, TestC3=0.5890). For tiny-N targets (EBNA1 n=2, gB n=4),
      prefer zero-shot until internal wet-lab data are added via `src/finetune_fewshot.py`.
    * Note on disordered antigens (e.g., `EBV_EBNA1_1_120`): use exact truncated segment in Stage 1
      + check `n_polar_35_mean` salt-bridge/polar counts; do NOT rely on Boltz-2 ipTM on IDRs.
  - Stage 2 YAML emitter (`--emit_boltz_dir`):
    * Automatically folds identical homooligomer chains (e.g., `CHIKV_E2_AB_trimer`,
      `EBV_gB_D34_trimer`, `EBV_gB_D1_trimer`) using Boltz-2 `id: [C, D, E]` shared-entity syntax.
    * Supports `--dual_template_mode` (emits BOTH un-templated AND apo-templated YAMLs for targets
      with apo templates, capturing both rigid [8tnt] and flexible-loop quaternary [9ivj] epitopes!).
    * Supports `--emit_decoy_gfp` (universal GFP 1EMA, 221 aa) for multi-sample stickiness flagging.
  - Stage 2 Parser (`--parse_boltz_dir`):
    * Default ranking: `ab_ag_iptm_best` (validated on independent degree-balanced NEW_28 = 0.745;
      naive 1.0x GFP subtraction is NOT default because it hurts normal non-sticky Abs, p=0.042).
    * Also outputs `ab_ag_iptm_top2`, `ab_ag_iptm_mean`, `n_ge_060` (e.g., 5/8 vs 1/8!),
      `min_sym_pae_best`, `top10_pae_best`, `cdr_frac_best`, `n_polar_35_mean`, `pose_jaccard`.
    * Robust multi-sample `HIGH_STICKY` flag: triggers when `gfp_mean >= 0.55` OR
      `gfp_frac_ge_060 >= 0.50` (avoids false alarms from a single 1/8 outlier sample!).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
try:
    from .features import compute_antibody_bio, compute_antigen_chain_bio, annotate_cdr_approx
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from features import compute_antibody_bio, compute_antigen_chain_bio, annotate_cdr_approx

CHAIN_GAP = 3
AA_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYX")
AA3 = {
    "ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H",
    "ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q",
    "ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y",
}
DEFAULT_APO_TEMPLATES = {
    "EBV_gB":          ("ebv_gb_3fvc_apo.cif",       ["A"]),
    "EBV_gH_gL_gp42":  ("ebv_ghglgp42_5t1d_apo.cif", ["A", "B", "C"]),
    "EBV_gH_gL":       ("ebv_ghglgp42_5t1d_apo.cif", ["A", "B"]),
    "CHIKV_E3_E2_E1":  ("chikv_e3e2e1_3n42_apo.cif", ["A", "B", "C"]),
    "CHIKV_E2_E1":     ("chikv_e3e2e1_3n42_apo.cif", ["B", "C"]),
}


def clean_seq(s: str) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(s)).upper()
    return "".join(c if c in AA_ALLOWED else "X" for c in s)


def _extract_ab_key(job_id: str) -> tuple[str, str]:
    if "__" not in job_id:
        return "default", job_id
    panel, tag = job_id.split("__", 1)
    ab_key = re.sub(r"^(pos_|neg_|decoy_)", "", tag)
    return panel, ab_key


def _extract_gfp_seq(gfp_cif: Path) -> str:
    import gemmi
    st = gemmi.read_structure(str(gfp_cif))
    return "".join(AA3[r.name.upper()] for r in st[0]["A"].get_polymer() if r.name.upper() in AA3)


POS_SALT_ATOMS = {"LYS": {"NZ"}, "ARG": {"NH1", "NH2", "NE"}}
NEG_SALT_ATOMS = {"ASP": {"OD1", "OD2"}, "GLU": {"OE1", "OE2"}}


def _inspect_cif_pae(cif_p: Path, pae_p: Path, check_glycans: bool = True):
    """Extract protein-only CDR fraction, <3.5A N/O polar contacts, <=4.0A salt bridges,
    N-X-S/T glycan-sequon collisions (<=5.5A / <=8.5A of Asn ND2), <5A epitope set,
    protein antigen chain count, and cross-interface protein-only symmetric PAE."""
    import gemmi
    cdr_frac, n_polar, ep_set = np.nan, np.nan, set()
    salt_bridges, gly55, gly85 = np.nan, np.nan, np.nan
    n_ag_prot = 0
    min_pae, top10_pae = np.nan, np.nan
    if not cif_p.exists():
        return cdr_frac, n_polar, salt_bridges, gly55, gly85, ep_set, n_ag_prot, min_pae, top10_pae
    try:
        m = gemmi.read_structure(str(cif_p))[0]
        ab_pts, ab_pol, ab_cdr = [], [], []
        ab_pos, ab_neg = [], []
        for cid, ish in (("A", True), ("B", False)):
            ch = m.find_chain(cid)
            if not ch:
                continue
            rs = list(ch.get_polymer())
            seq = "".join(AA3.get(r.name.upper(), "X") for r in rs)
            cm = annotate_cdr_approx(seq, ish)
            for i, r in enumerate(rs):
                rn = r.name.upper()
                pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name != "H"], np.float32)
                pol = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name in ("N", "O")], np.float32)
                if len(pts):
                    ab_pts.append(pts)
                    ab_pol.append(pol)
                    ab_cdr.append(bool(cm[i].sum() > 0))
                if rn in POS_SALT_ATOMS:
                    for a in r:
                        if a.name in POS_SALT_ATOMS[rn]:
                            ab_pos.append((a.pos.x, a.pos.y, a.pos.z))
                elif rn in NEG_SALT_ATOMS:
                    for a in r:
                        if a.name in NEG_SALT_ATOMS[rn]:
                            ab_neg.append((a.pos.x, a.pos.y, a.pos.z))
        nab = len(ab_pts)
        nag_res = 0
        if nab > 0:
            ab_all = np.vstack(ab_pts)
            ab_pol_all = np.vstack([p for p in ab_pol if len(p)])
            ag_near, ag_pol, ag_pos, ag_neg = [], [], [], []
            g55, g85 = 0, 0
            for ch in m:
                if ch.name in ("A", "B"):
                    continue
                poly = list(ch.get_polymer())
                if not poly:
                    continue  # Skip NAG / small-molecule ligand chains
                n_ag_prot += 1
                nag_res += len(poly)
                aseq = "".join(AA3.get(r.name.upper(), "X") for r in poly)
                seq_idx = {mt.start() for mt in re.finditer(r"N(?=[^P][ST])", aseq)} if check_glycans else set()
                for i, r in enumerate(poly):
                    rn = r.name.upper()
                    pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name != "H"], np.float32)
                    if not len(pts):
                        continue
                    if i in seq_idx:
                        nd = [a for a in r if a.name in ("ND2", "CG", "CA")]
                        if nd:
                            p0 = np.array([nd[0].pos.x, nd[0].pos.y, nd[0].pos.z], np.float32)
                            dmin2 = float(((ab_all - p0) ** 2).sum(-1).min())
                            if dmin2 <= 30.25:  # 5.5^2
                                g55 += 1
                            if dmin2 <= 72.25:  # 8.5^2
                                g85 += 1
                    if ((ab_all - pts.mean(0)) ** 2).sum(-1).min() <= 121.0:
                        if ((ab_all[:, None, :] - pts[None, :, :]) ** 2).sum(-1).min() <= 25.0:
                            ep_set.add((ch.name, i))
                            ag_near.append(pts)
                            pol = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name in ("N", "O")], np.float32)
                            if len(pol):
                                ag_pol.append(pol)
                        if rn in POS_SALT_ATOMS:
                            for a in r:
                                if a.name in POS_SALT_ATOMS[rn]:
                                    ag_pos.append((a.pos.x, a.pos.y, a.pos.z))
                        elif rn in NEG_SALT_ATOMS:
                            for a in r:
                                if a.name in NEG_SALT_ATOMS[rn]:
                                    ag_neg.append((a.pos.x, a.pos.y, a.pos.z))
            gly55, gly85 = g55, g85
            sb = 0
            for p1, p2 in ((ab_pos, ag_neg), (ab_neg, ag_pos)):
                if p1 and p2:
                    a1 = np.asarray(p1, np.float32)
                    a2 = np.asarray(p2, np.float32)
                    sb += int((((a1[:, None, :] - a2[None, :, :]) ** 2).sum(-1) <= 16.0).sum())
            salt_bridges = sb
            if ag_near:
                agn = np.vstack(ag_near)
                cc, fc = 0, 0
                for pts, ic in zip(ab_pts, ab_cdr):
                    if ((pts[:, None, :] - agn[None, :, :]) ** 2).sum(-1).min() <= 25.0:
                        if ic: cc += 1
                        else: fc += 1
                cdr_frac = cc / max(1, cc + fc)
                n_polar = int((((ab_pol_all[:, None, :] - np.vstack(ag_pol)[None, :, :]) ** 2).sum(-1) <= 12.25).sum()) if ag_pol else 0
            else:
                cdr_frac, n_polar = 0.0, 0
            if pae_p.exists() and nag_res > 0:
                pae = np.load(pae_p)["pae"]
                end_ag = min(pae.shape[0], nab + nag_res)
                if end_ag > nab:
                    sub = 0.5 * (pae[:nab, nab:end_ag] + pae[nab:end_ag, :nab].T)
                    fl = np.sort(sub.ravel())
                    min_pae = float(fl[0])
                    top10_pae = float(fl[:min(10, len(fl))].mean())
    except Exception:
        pass
    return cdr_frac, n_polar, salt_bridges, gly55, gly85, ep_set, n_ag_prot, min_pae, top10_pae

def parse_boltz_outputs(out_dir: Path, out_csv: Path, sort_by: str = "auto",
                        sticky_mean_thr: float = 0.55, sticky_frac_thr: float = 0.50,
                        nuclear_keywords: tuple[str, ...] = ("EBNA1", "DECOY_GFP")):
    from scipy.stats import rankdata
    roots = list(out_dir.glob("boltz_results_*/predictions"))
    pred_root = roots[0] if roots else (out_dir / "predictions")
    if not pred_root.exists():
        raise FileNotFoundError(f"Could not find predictions dir under {out_dir}")
    rows = []
    for jdir in sorted(pred_root.iterdir()):
        if not jdir.is_dir():
            continue
        jid = jdir.name
        confs = sorted(jdir.glob(f"confidence_{jid}_model_*.json"))
        if not confs:
            continue
        panel, ab_key = _extract_ab_key(jid)
        is_nuclear = any(kw.upper() in panel.upper() for kw in nuclear_keywords)
        best_max, best_s = -1.0, None
        s_max, s_pmean, s_pae, s_t10, s_cdr, s_pol, s_sb, s_g55, s_g85, s_ep = [], [], [], [], [], [], [], [], [], []
        for cp in confs:
            c = json.loads(cp.read_text())
            mid_i = cp.stem.split("_model_")[-1]
            cf, npol, sb, g55, g85, eps, nag_p, mpae, t10 = _inspect_cif_pae(
                jdir / f"{jid}_model_{mid_i}.cif",
                jdir / f"pae_{jid}_model_{mid_i}.npz",
                check_glycans=(not is_nuclear),
            )
            pci = c.get("pair_chains_iptm", {})
            n_tot = len(pci) if pci else 3
            n_ag_end = (2 + nag_p) if nag_p > 0 else n_tot
            n_ag_end = min(n_tot, n_ag_end)
            cross = []
            for abi in (0, 1):
                row = pci.get(str(abi), {})
                for agi in range(2, n_ag_end):
                    vs = [float(x) for x in (row.get(str(agi)), (pci.get(str(agi)) or {}).get(str(abi))) if x is not None]
                    if vs:
                        cross.append(float(np.mean(vs)))
            cm = max(cross) if cross else float(c.get("iptm", 0.0))
            ca = float(np.mean(cross)) if cross else float(c.get("iptm", 0.0))
            s_max.append(cm); s_pmean.append(ca)
            s_cdr.append(cf); s_pol.append(npol); s_sb.append(sb)
            s_g55.append(g55); s_g85.append(g85); s_ep.append(eps)
            if not np.isnan(mpae): s_pae.append(mpae)
            if not np.isnan(t10): s_t10.append(t10)
            if cm > best_max:
                best_max = cm
                best_s = (c, mid_i, float((pci.get("0") or {}).get("1", 0.0)), cf, sb, g55, g85)
        c, midx, hl, cf_best, sb_best, g55_best, g85_best = best_s
        s_sorted = sorted(s_max, reverse=True)
        jacs = []
        for i in range(len(s_ep)):
            for j in range(i + 1, len(s_ep)):
                u = len(s_ep[i] | s_ep[j])
                jacs.append(len(s_ep[i] & s_ep[j]) / u if u else 0.0)
        n_ge60 = int(sum(v >= 0.60 for v in s_max))
        rows.append({
            "job_id": jid,
            "panel": panel,
            "ab_key": ab_key,
            "best_model": midx,
            "n_samples": len(confs),
            "ab_ag_iptm_best": round(best_max, 4),
            "ab_ag_iptm_top2": round(float(np.mean(s_sorted[:min(2, len(s_sorted))])), 4),
            "ab_ag_iptm_mean": round(float(np.mean(s_max)), 4),
            "ab_ag_pair_mean": round(float(np.mean(s_pmean)), 4),
            "n_ge_060": f"{n_ge60}/{len(confs)}",
            "frac_ge_060": round(n_ge60 / max(1, len(confs)), 3),
            "min_sym_pae_best": round(float(min(s_pae)), 2) if s_pae else np.nan,
            "top10_pae_best": round(float(min(s_t10)), 2) if s_t10 else np.nan,
            "complex_ipde": round(float(c.get("complex_ipde", c.get("complex_pde", 0.0))), 3),
            "complex_iplddt": round(float(c.get("complex_iplddt", 0.0)), 4),
            "vh_vl_iptm": round(hl, 4),
            "cdr_frac_best": round(float(cf_best), 3) if not np.isnan(cf_best) else np.nan,
            "n_polar_35_mean": round(float(np.nanmean(s_pol)), 1) if any(not np.isnan(v) for v in s_pol) else np.nan,
            "salt_bridges_best": int(sb_best) if not np.isnan(sb_best) else np.nan,
            "salt_bridges_mean": round(float(np.nanmean(s_sb)), 2) if any(not np.isnan(v) for v in s_sb) else np.nan,
            "gly_hit_55A_best": int(g55_best) if not np.isnan(g55_best) else np.nan,
            "gly_hit_85A_best": int(g85_best) if not np.isnan(g85_best) else np.nan,
            "gly_hit_85A_mean": round(float(np.nanmean(s_g85)), 2) if any(not np.isnan(v) for v in s_g85) else np.nan,
            "pose_jaccard": round(float(np.mean(jacs)), 3) if jacs else np.nan,
        })
    df = pd.DataFrame(rows)
    if len(df) == 0:
        raise RuntimeError(f"No confidence_*.json files found under {pred_root}")

    decoy_mask = df["panel"].str.upper() == "DECOY_GFP"
    has_decoy = bool(decoy_mask.any())
    if has_decoy:
        dec = df[decoy_mask].drop_duplicates("ab_key").set_index("ab_key")
        gb_best = dec["ab_ag_iptm_best"].to_dict()
        gb_mean = dec["ab_ag_iptm_mean"].to_dict()
        gb_f60 = dec["frac_ge_060"].to_dict()
        df = df[~decoy_mask].copy()
        df["gfp_decoy_iptm_best"] = df["ab_key"].map(gb_best)
        df["gfp_decoy_iptm_mean"] = df["ab_key"].map(gb_mean)
        df["gfp_frac_ge_060"] = df["ab_key"].map(gb_f60)
        df["delta_iptm_gfp"] = (df["ab_ag_iptm_best"] - df["gfp_decoy_iptm_best"]).round(4)
        df["delta_iptm_gfp_mean"] = (df["ab_ag_iptm_mean"] - df["gfp_decoy_iptm_mean"]).round(4)

        def _flag(r):
            gm, gf, gb = r["gfp_decoy_iptm_mean"], r["gfp_frac_ge_060"], r["gfp_decoy_iptm_best"]
            if pd.isna(gm):
                return "NO_DECOY"
            if gm >= sticky_mean_thr or gf >= sticky_frac_thr:
                return "HIGH_STICKY"
            if gb >= 0.75:
                return "OUTLIER_1SAMPLE"
            return "OK"

        df["sticky_ab_flag"] = df.apply(_flag, axis=1)
        decoy_csv = out_csv.with_name(out_csv.stem + "_gfp_decoys.csv")
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        dec.reset_index().sort_values("ab_ag_iptm_mean", ascending=False).to_csv(decoy_csv, index=False)
        print(f"Detected {len(dec)} GFP decoy baselines -> saved to {decoy_csv}")

    # Auxiliary within-panel zero-tuning physics rank blend (NOT default sort: improves un-templated
    # GRAND_52 macro AUROC 0.649->0.752 & EBV_gB_tpl 0.688->0.781, but can hurt CHIKV trimer / gB_D34_tri!)
    df["phys_rank_eq3"] = np.nan
    for pnl, idx in df.groupby("panel").groups.items():
        idx = list(idx)
        if len(idx) >= 2 and df.loc[idx, "salt_bridges_best"].notna().all():
            r_ip = np.round((rankdata(df.loc[idx, "ab_ag_iptm_best"]) - 0.5) / len(idx), 10)
            r_sb = np.round((rankdata(df.loc[idx, "salt_bridges_best"]) - 0.5) / len(idx), 10)
            r_gl = np.round((rankdata(-df.loc[idx, "gly_hit_85A_best"].fillna(0)) - 0.5) / len(idx), 10)
            df.loc[idx, "phys_rank_eq3"] = np.round((r_ip + r_sb + r_gl) / 3.0, 6)

    scol = "ab_ag_iptm_best" if sort_by == "auto" else sort_by
    if scol not in df.columns:
        scol = "ab_ag_iptm_best"
    df = df.sort_values(scol, ascending=False, na_position="last").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Parsed {len(df)} Boltz-2 target complexes -> {out_csv} (sorted by {scol})")
    show = ["job_id", "ab_ag_iptm_best", "ab_ag_iptm_top2", "ab_ag_iptm_mean", "n_ge_060",
            "min_sym_pae_best", "cdr_frac_best", "salt_bridges_best", "gly_hit_85A_best", "phys_rank_eq3"]
    if has_decoy:
        show += ["gfp_decoy_iptm_mean", "sticky_ab_flag"]
    print(df[show].head(25).to_string(index=False))
    return df

def embed_esm2(seqs, device="cuda"):
    import torch
    torch.set_grad_enabled(False)
    from transformers import AutoTokenizer, AutoModel
    uniq = sorted(set(seqs))
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t33_650M_UR50D")
    mod = AutoModel.from_pretrained("facebook/esm2_t33_650M_UR50D", dtype=torch.bfloat16).eval().to(device)
    out = {}
    for i in range(0, len(uniq), 16):
        bs = uniq[i:i+16]
        enc = tok(bs, return_tensors="pt", padding=True, add_special_tokens=True)
        h = mod(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state.to(torch.float16).cpu().numpy()
        for k, s in enumerate(bs):
            out[s] = h[k, 1:1+len(s)]
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def embed_paired_igbert(pairs, device="cuda"):
    import torch
    torch.set_grad_enabled(False)
    from transformers import AutoTokenizer, AutoModel
    uniq = sorted(set(pairs))
    tok = AutoTokenizer.from_pretrained("Exscientia/IgBert", do_lower_case=False)
    mod = AutoModel.from_pretrained("Exscientia/IgBert", dtype=torch.bfloat16, add_pooling_layer=False).eval().to(device)
    out = {}
    for i in range(0, len(uniq), 24):
        bp = uniq[i:i+24]
        ht = [" ".join(list(h)) for h, _ in bp]
        lt = [" ".join(list(l)) for _, l in bp]
        enc = tok(ht, lt, return_tensors="pt", padding=True, add_special_tokens=True)
        kw = {"input_ids": enc["input_ids"].to(device), "attention_mask": enc["attention_mask"].to(device)}
        if "token_type_ids" in enc:
            kw["token_type_ids"] = enc["token_type_ids"].to(device)
        h = mod(**kw).last_hidden_state.to(torch.float16).cpu().numpy()
        for k, (vh, vl) in enumerate(bp):
            lh, ll = len(vh), len(vl)
            out[(vh, vl)] = (h[k, 1:1+lh], h[k, 2+lh:2+lh+ll])
    del mod
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _glycan_chain_id(idx: int, start_ord: int) -> str:
    pool = [chr(c) for c in range(start_ord, ord("Z") + 1)] + [f"G{k}" for k in range(1, 200)]
    return pool[idx]


def write_boltz_yaml(path: Path, vh: str, vl: str, ag_str: str,
                     tpl_cif: str | None = None, tpl_chain_ids: list[str] | None = None,
                     tpl_force: bool = False, tpl_threshold: float = 2.5,
                     add_nglycans: bool = False):
    """Write Boltz-2 YAML, collapsing identical homooligomer antigen chains into `id: [C, D, E]`."""
    lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {vh}",
        "  - protein:",
        "      id: B",
        f"      sequence: {vl}",
    ]
    ag_list = ag_str.split("|")
    ag_ids = [chr(ord("C") + ci) for ci in range(len(ag_list))]
    if len(ag_list) > 1 and len(set(ag_list)) == 1:
        lines.extend(["  - protein:", f"      id: [{', '.join(ag_ids)}]", f"      sequence: {ag_list[0]}"])
    else:
        for cid, cs in zip(ag_ids, ag_list):
            lines.extend(["  - protein:", f"      id: {cid}", f"      sequence: {cs}"])
    bonds = []
    if add_nglycans:
        gly_ids = []
        start_ord = ord("C") + len(ag_list)
        for cid, cs in zip(ag_ids, ag_list):
            for mt in re.finditer(r"N(?=[^P][ST])", cs):
                gid = _glycan_chain_id(len(gly_ids), start_ord)
                gly_ids.append(gid)
                bonds.append((cid, mt.start() + 1, gid))
        if gly_ids:
            lines.extend(["  - ligand:", f"      id: [{', '.join(gly_ids)}]", "      ccd: NAG"])
    if tpl_cif and tpl_chain_ids and len(tpl_chain_ids) == len(ag_ids):
        lines.extend([
            "templates:",
            f"  - cif: {tpl_cif}",
            f"    chain_id: [{', '.join(ag_ids)}]",
            f"    template_id: [{', '.join(tpl_chain_ids)}]",
        ])
        if tpl_force:
            lines.extend(["    force: true", f"    threshold: {tpl_threshold}"])
    if bonds:
        lines.append("constraints:")
        for cid, pos1, gid in bonds:
            lines.extend(["  - bond:", f"      atom1: [{cid}, {pos1}, ND2]", f"      atom2: [{gid}, 1, C1]"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def find_nglycan_sequons_1based(seq: str) -> list[int]:
    """Return 1-based positions of canonical N-X-S/T (X != P) N-glycosylation sequons."""
    return [m.start() + 1 for m in re.finditer(r"N(?=[^P][ST])", seq.upper())]


def _norm_rank_exact(x) -> np.ndarray:
    from scipy.stats import rankdata
    arr = np.asarray(x, dtype=np.float64)
    return np.round((rankdata(arr, method="average") - 0.5) / max(1, len(arr)), 10)


def _panel_rank_exact(df: pd.DataFrame, col: str, sign: float = 1.0) -> np.ndarray:
    out = np.full(len(df), np.nan, dtype=np.float64)
    for _, idx in df.groupby("panel", sort=False).groups.items():
        pos = df.index.get_indexer(idx)
        vals = df.iloc[pos][col].to_numpy(dtype=np.float64)
        if not np.isnan(vals).any():
            out[pos] = _norm_rank_exact(sign * vals)
    return out


def _resolve_template_dir(template_dir: str) -> Path:
    if template_dir != "auto":
        return Path(template_dir)
    for cand in (Path("templates"), Path("boltz_c2/templates")):
        if cand.exists():
            return cand
    return Path("templates")


def list_reference_targets(ref_json: Path) -> None:
    ref_d = json.loads(ref_json.read_text(encoding="utf-8"))
    print(f"Reference targets in {ref_json} ({len(ref_d)} entries):")
    print(f"  {'target_key':24s} {'chains':>6s} {'total_aa':>8s} {'chain_lens':20s} {'N-X-S/T':>7s}  apo_template")
    for k, astr in ref_d.items():
        cs = astr.split("|")
        lens = "|".join(str(len(c)) for c in cs)
        nseq = sum(len(find_nglycan_sequons_1based(c)) for c in cs)
        tpl = DEFAULT_APO_TEMPLATES[k][0] if k in DEFAULT_APO_TEMPLATES else "-"
        print(f"  {k:24s} {len(cs):6d} {sum(len(c) for c in cs):8d} {lens:20s} {nseq:7d}  {tpl}")


def write_chai1_fasta(path: Path, vh: str, vl: str, ag_str: str) -> None:
    """Write Chai-1 multi-chain FASTA (`>protein|name=VH/VL/Ag*`)."""
    lines = [">protein|name=VH", vh, ">protein|name=VL", vl]
    for gi, cs in enumerate(ag_str.split("|")):
        lines.extend([f">protein|name=Ag{gi}", cs])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fuse_dual_model_scores(
    boltz_csv: Path, chai1_csv: Path, out_csv: Path,
    sort_by: str = "auto", b2_high_thr: float = 0.60, c1_high_thr: float = 0.25,
) -> pd.DataFrame:
    """Zero-tuning exact-tie-safe 50/50 rank fusion of Boltz-2.2.1 and Chai-1 v2 scores."""
    b2, c1 = pd.read_csv(boltz_csv), pd.read_csv(chai1_csv)
    b2_best = "ab_ag_iptm_best" if "ab_ag_iptm_best" in b2.columns else "iptm_best"
    b2_mean = "ab_ag_iptm_mean" if "ab_ag_iptm_mean" in b2.columns else "iptm_mean"
    b2_pae = "min_sym_pae_best" if "min_sym_pae_best" in b2.columns else ("min_pae_best" if "min_pae_best" in b2.columns else None)
    if b2_best not in b2.columns or "c1_iptm_best" not in c1.columns:
        raise ValueError("Need Boltz-2 `ab_ag_iptm_best`/`iptm_best` and Chai-1 `c1_iptm_best`.")
    if {"panel", "ab_key"}.issubset(b2.columns) and {"panel", "ab_key"}.issubset(c1.columns):
        jcols = ["panel", "ab_key"]
    elif "job_id" in b2.columns and "job_id" in c1.columns:
        jcols = ["job_id"]
    else:
        raise ValueError("Need shared (panel, ab_key) or job_id columns to align CSVs.")
    c1_keep = [c for c in c1.columns if c in jcols or c.startswith("c1_")]
    m = b2.merge(c1[c1_keep], on=jcols, how="inner").reset_index(drop=True)
    if len(m) == 0:
        raise RuntimeError(f"Zero overlapping rows between {boltz_csv} and {chai1_csv} on {jcols}.")
    if "panel" not in m.columns:
        m["panel"] = "default"
    m["dual_raw_iptm_50_50"] = np.round(0.5 * (m[b2_best] + m["c1_iptm_best"]), 4)
    m["dual_pooled_rank_50_50"] = np.round(0.5 * (_norm_rank_exact(m[b2_best]) + _norm_rank_exact(m["c1_iptm_best"])), 8)
    m["dual_panel_rank_50_50"] = np.round(0.5 * (_panel_rank_exact(m, b2_best) + _panel_rank_exact(m, "c1_iptm_best")), 8)
    if b2_mean in m.columns and "c1_iptm_mean" in m.columns:
        m["dual_panel_rank_mean_50_50"] = np.round(0.5 * (_panel_rank_exact(m, b2_mean) + _panel_rank_exact(m, "c1_iptm_mean")), 8)
    if b2_pae and "c1_min_pae_best" in m.columns:
        m["dual_panel_rank_pae_50_50"] = np.round(0.5 * (_panel_rank_exact(m, b2_pae, -1.0) + _panel_rank_exact(m, "c1_min_pae_best", -1.0)), 8)
    m["agreement_flag"] = [
        "BOTH_HIGH" if (b >= b2_high_thr and c >= c1_high_thr) else (
            "B2_ONLY_CHECK" if b >= b2_high_thr else ("C1_ONLY_CHECK" if c >= c1_high_thr else "BOTH_LOW")
        )
        for b, c in zip(m[b2_best], m["c1_iptm_best"])
    ]
    scol = "dual_panel_rank_50_50" if (sort_by == "auto" or sort_by not in m.columns) else sort_by
    m = m.sort_values(scol, ascending=False, na_position="last").reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(out_csv, index=False)
    print(f"Fused {len(m)} complexes (Boltz-2 + Chai-1) -> {out_csv} (sorted by {scol})")
    show = [c for c in ["panel", "ab_key", b2_best, "c1_iptm_best", "dual_panel_rank_50_50", "dual_pooled_rank_50_50", "agreement_flag", "sticky_ab_flag"] if c in m.columns]
    print(m[show].head(20).to_string(index=False))
    return m


def main():
    ap = argparse.ArgumentParser(description="Two-Stage Antibody-Antigen Screening CLI (v3 + Boltz-2.2.1)")
    ap.add_argument("--list_targets", action="store_true", help="List built-in viral antigen target keys and exit")
    ap.add_argument("--ref_json", default="data/processed/reference_viral_antigens.json")
    ap.add_argument("--checkpoint_dir", default="checkpoints")
    ap.add_argument("--input", default=None, help="CSV with columns: name (optional), vh, vl")
    ap.add_argument("--targets", nargs="*", default=["EBV_gB", "EBV_gH_gL_gp42", "EBV_EBNA1_DBD", "CHIKV_E2_AB_trimer"])
    ap.add_argument("--custom_ag", default=None, help="Custom antigen sequence (use '|' between chains)")
    ap.add_argument("--use_prod", action="store_true",
                    help="Use production replay-adapted v3_prod_dual_seed*.pt (prefer zero-shot for EBNA1/gB!)")
    ap.add_argument("--w_msmc", type=float, default=0.45)
    ap.add_argument("--out", default="results/stage1_v3_scores.csv")
    ap.add_argument("--emit_boltz_dir", default=None, help="Emit Boltz-2 YAMLs for top-K Stage-1 hits per target")
    ap.add_argument("--emit_chai1_dir", default=None, help="Emit Chai-1 FASTAs for top-K Stage-1 hits per target")
    ap.add_argument("--top_k", type=int, default=20)
    ap.add_argument("--template_dir", default="auto", help="Apo template dir (auto -> templates/ or boltz_c2/templates/)")
    ap.add_argument("--template_cif", default=None, help="Custom apo template .cif (used with --custom_ag)")
    ap.add_argument("--template_chains", nargs="*", default=None)
    ap.add_argument("--template_force", action="store_true", help="Set force: true on attached templates")
    ap.add_argument("--template_threshold", type=float, default=2.5)
    ap.add_argument("--dual_template_mode", action="store_true",
                    help="For targets with apo templates, emit BOTH un-templated AND force:true apo-templated YAMLs (captures rigid + flexible-loop quaternary epitopes!)")
    ap.add_argument("--no_templates", action="store_true", help="Emit un-templated Boltz-2 YAMLs")
    ap.add_argument("--add_nglycans", action="store_true",
                    help="Attach covalent NAG (Asn ND2 -> NAG C1) at N-X-S/T sequons. Use for 3D EPITOPE LOCALIZATION on hyper-glycosylated antigens (e.g. EBV_gp350), NOT binary ranking!")
    ap.add_argument("--emit_decoy_gfp", action="store_true",
                    help="Emit DECOY_GFP (1EMA, 221 aa) YAML per unique candidate Ab for multi-sample stickiness flag")
    ap.add_argument("--parse_boltz_dir", default=None,
                    help="Parse Boltz-2 output directory into strict Ab<->Ag ipTM + pAE + contact CSV")
    ap.add_argument("--fuse_boltz_csv", default=None, help="Boltz-2 parsed CSV for dual-model 50/50 rank fusion")
    ap.add_argument("--fuse_chai1_csv", default=None, help="Chai-1 CSV (from run_chai1.py) for dual-model rank fusion")
    ap.add_argument("--b2_high_thr", type=float, default=0.60)
    ap.add_argument("--c1_high_thr", type=float, default=0.25)
    ap.add_argument("--sort_by", default="auto",
                    help="Sort column (auto -> ab_ag_iptm_best; alternatives: ab_ag_iptm_mean, ab_ag_iptm_top2, phys_rank_eq3, delta_iptm_gfp_mean)")
    ap.add_argument("--sticky_mean_thr", type=float, default=0.55,
                    help="Multi-sample GFP mean ipTM threshold for HIGH_STICKY flag (default 0.55)")
    ap.add_argument("--sticky_frac_thr", type=float, default=0.50,
                    help="Multi-sample GFP fraction >=0.60 threshold for HIGH_STICKY flag (default 0.50)")
    ap.add_argument("--device", default="auto", help="cuda | cpu | auto")
    args = ap.parse_args()

    if args.list_targets:
        list_reference_targets(Path(args.ref_json))
        return
    if args.fuse_boltz_csv or args.fuse_chai1_csv:
        if not (args.fuse_boltz_csv and args.fuse_chai1_csv):
            raise ValueError("Provide BOTH --fuse_boltz_csv and --fuse_chai1_csv.")
        fuse_dual_model_scores(Path(args.fuse_boltz_csv), Path(args.fuse_chai1_csv), Path(args.out),
                               sort_by=args.sort_by, b2_high_thr=args.b2_high_thr, c1_high_thr=args.c1_high_thr)
        return
    if args.parse_boltz_dir:
        parse_boltz_outputs(
            Path(args.parse_boltz_dir), Path(args.out), sort_by=args.sort_by,
            sticky_mean_thr=args.sticky_mean_thr, sticky_frac_thr=args.sticky_frac_thr,
        )
        return
    if not args.input:
        raise ValueError("Provide --input CSV or --parse_boltz_dir DIR.")

    import torch
    try:
        from .models_v3 import MultiSAAIMCv3, CDRDualEncoderV3
    except ImportError:
        from models_v3 import MultiSAAIMCv3, CDRDualEncoderV3
    torch.set_grad_enabled(False)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(args.input)
    if "name" not in df.columns:
        df["name"] = [f"ab_{i}" for i in range(len(df))]
    df["vh_c"] = df["vh"].map(clean_seq)
    df["vl_c"] = df["vl"].map(clean_seq)

    ref_d = json.loads(Path(args.ref_json).read_text())
    tmap = (
        {"custom_ag": "|".join(clean_seq(c) for c in args.custom_ag.split("|") if clean_seq(c))}
        if args.custom_ag else {k: ref_d[k] for k in args.targets}
    )

    pairs = list(zip(df["vh_c"], df["vl_c"]))
    ag_chains = [c for s in tmap.values() for c in s.split("|")]
    print(f"Stage-1 v3 embedding {len(df)} antibodies (TRUE paired IgBert + ESM-2 650M) & {len(set(ag_chains))} unique antigen chains...")
    esm = embed_esm2(df["vh_c"].tolist() + df["vl_c"].tolist() + ag_chains, args.device)
    igb = embed_paired_igbert(pairs, args.device)

    ms_ckpts = sorted(Path(args.checkpoint_dir).glob("v3_msmc_fam_full_seed*.pt"))
    du_glob = "v3_prod_dual_seed*.pt" if args.use_prod else "v3_dual_cdr_exp_seed*.pt"
    du_ckpts = sorted(Path(args.checkpoint_dir).glob(du_glob))
    if not ms_ckpts or not du_ckpts:
        raise FileNotFoundError(f"Missing checkpoints: msmc={len(ms_ckpts)}, dual({du_glob})={len(du_ckpts)}")

    ms_models = []
    for p in ms_ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        m = MultiSAAIMCv3(cfg["d_ab_in"], cfg["d_ag_in"], cfg["d_model"], cfg["d_k"], cfg["n_glimpses"], cfg["dropout"]).to(args.device)
        m.load_state_dict(ck["state_dict"])
        ms_models.append(m.eval())
    du_models = []
    for p in du_ckpts:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=320, dropout=0.45).to(args.device)
        m.load_state_dict(ck["state_dict"])
        du_models.append(m.eval())

    if args.use_prod and any(t.startswith(("EBV_EBNA1", "EBV_gB")) for t in tmap):
        print("  [NOTE] For tiny-N targets (EBNA1 n=2, gB n=4), also compare zero-shot (omit --use_prod) to avoid small-N clone bias.")
    mode_tag = "PROD_REPLAY(+46 EBV/CHIKV)" if args.use_prod else "ZERO_SHOT_STRICT"
    print(f"Loaded Hybrid Ensemble [{mode_tag}]: {len(ms_models)}x MultiSAAI-MC v3 (w={args.w_msmc}) + {len(du_models)}x CDR-DualEncoder v3 (w={1-args.w_msmc:.2f})")

    def cdr_mean(arr, seq, is_h):
        c = annotate_cdr_approx(seq, is_h)
        w = 1.5*c[:,0] + 1.5*c[:,1] + 3.0*c[:,2]
        af = arr.astype(np.float32)
        return (af * w[:,None]).sum(0)/w.sum() if w.sum() > 0 else af.mean(0)

    # Deduplicate homooligomer sequences during Stage-1 sequence scoring (3 identical copies -> 1 copy for sequence model!)
    ag_pack = {}
    for tk, astr in tmap.items():
        chs_raw = astr.split("|")
        chs = [chs_raw[0]] if (len(chs_raw) > 1 and len(set(chs_raw)) == 1) else chs_raw
        tot = sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1)
        at = np.zeros((1, tot, 1280 + 30), np.float32)
        am = np.zeros((1, tot), bool)
        asub = np.zeros((1, tot), np.int64)
        cur = 0
        for ci, cs in enumerate(chs):
            L = len(cs)
            at[0, cur:cur+L, :1280] = esm[cs]
            at[0, cur:cur+L, 1280:] = compute_antigen_chain_bio(cs)
            am[0, cur:cur+L] = True
            asub[0, cur:cur+L] = 0 if len(chs) == 1 else min(ci + 1, 3)
            cur += L + CHAIN_GAP
        ws = np.array([len(c) for c in chs], np.float32)
        ag_m = (np.stack([esm[c].astype(np.float32).mean(0) for c in chs]) * ws[:,None]).sum(0) / ws.sum()
        ag_pack[tk] = (
            torch.from_numpy(at).to(args.device),
            torch.from_numpy(am).to(args.device),
            torch.from_numpy(asub).to(args.device),
            torch.from_numpy(ag_m[None]).to(args.device),
        )

    rows = []
    for r in df.itertuples():
        vh, vl = r.vh_c, r.vl_c
        ih, il = igb[(vh, vl)]
        hb, lb = compute_antibody_bio(vh, True), compute_antibody_bio(vl, False)
        hcw = (1.2*hb[:,29] + 1.2*hb[:,30] + 2.5*hb[:,31]).astype(np.float32)
        lcw = (1.2*lb[:,29] + 1.2*lb[:,30] + 2.2*lb[:,31]).astype(np.float32)
        vht = torch.from_numpy(np.concatenate([esm[vh], ih, hb], -1)[None].astype(np.float32)).to(args.device)
        vlt = torch.from_numpy(np.concatenate([esm[vl], il, lb], -1)[None].astype(np.float32)).to(args.device)
        vhm = torch.ones((1, len(vh)), dtype=torch.bool, device=args.device)
        vlm = torch.ones((1, len(vl)), dtype=torch.bool, device=args.device)
        vhct = torch.from_numpy(hcw[None]).to(args.device)
        vlct = torch.from_numpy(lcw[None]).to(args.device)

        ab_vec = np.concatenate([
            esm[vh].astype(np.float32).mean(0), esm[vl].astype(np.float32).mean(0),
            cdr_mean(esm[vh], vh, True), cdr_mean(esm[vl], vl, False),
            ih.astype(np.float32).mean(0), il.astype(np.float32).mean(0),
            cdr_mean(ih, vh, True), cdr_mean(il, vl, False),
        ])[None].astype(np.float32)
        ab_vt = torch.from_numpy(ab_vec).to(args.device)

        rec = {"name": r.name, "vh": vh, "vl": vl}
        hybs = {}
        for tk, (agt, agm, ags, ag_vt) in ag_pack.items():
            pm_l = []
            for m in ms_models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(args.device == "cuda")):
                    lg = m(vht, vhm, vhct, vlt, vlm, vlct, agt, agm, ags)[0]
                pm_l.append(float(torch.sigmoid(lg.float()).item()))
            pd_l = [float(torch.sigmoid(m(ab_vt, ag_vt)[0]).item()) for m in du_models]
            pm, pd_ = float(np.mean(pm_l)), float(np.mean(pd_l))
            hv = args.w_msmc * pm + (1 - args.w_msmc) * pd_
            hybs[tk] = hv
            rec[f"hybrid_{tk}"] = round(hv, 4)
            rec[f"msmc_{tk}"] = round(pm, 4)
            rec[f"dual_{tk}"] = round(pd_, 4)
        # Cross-target relative margin (exposes globally inflated long/aromatic CDR-H3 baselines!)
        if len(hybs) >= 2:
            rec["ab_global_mean_prob"] = round(float(np.mean(list(hybs.values()))), 4)
            for tk, hv in hybs.items():
                others = [v for k2, v in hybs.items() if k2 != tk]
                rec[f"rel_margin_{tk}"] = round(hv - float(np.mean(others)), 4)
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    # Batch column-wise z-score relative specificity when N >= 5 candidates & >= 2 targets
    if len(out_df) >= 5 and len(tmap) >= 2:
        tks = list(tmap.keys())
        zmat = np.column_stack([
            (out_df[f"hybrid_{tk}"].values - out_df[f"hybrid_{tk}"].mean()) / max(1e-6, out_df[f"hybrid_{tk}"].std())
            for tk in tks
        ])
        for j, tk in enumerate(tks):
            other_z = np.delete(zmat, j, axis=1).mean(axis=1)
            out_df[f"rel_z_{tk}"] = np.round(zmat[:, j] - other_z, 3)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.drop(columns=["vh", "vl"]).to_csv(args.out, index=False)
    print(f"Saved Stage-1 v3 predictions -> {args.out}")

    if args.emit_boltz_dir:
        bd = Path(args.emit_boltz_dir)
        bd.mkdir(parents=True, exist_ok=True)
        tdir = _resolve_template_dir(args.template_dir)
        n_em, emitted_abs = 0, {}
        for tk, astr in tmap.items():
            tpl_cif, tpl_ids = None, None
            if not args.no_templates:
                if tk == "custom_ag" and args.template_cif and Path(args.template_cif).exists():
                    tpl_cif = str(Path(args.template_cif).resolve())
                    n_c = len(astr.split("|"))
                    tpl_ids = args.template_chains if args.template_chains else [chr(ord("A") + i) for i in range(n_c)]
                elif tk in DEFAULT_APO_TEMPLATES:
                    fn, cids = DEFAULT_APO_TEMPLATES[tk]
                    cand = tdir / fn
                    if cand.exists():
                        tpl_cif, tpl_ids = str(cand.resolve()), cids
            top = out_df.sort_values(f"hybrid_{tk}", ascending=False).head(args.top_k)
            for r in top.itertuples():
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r.name))
                if args.dual_template_mode and tpl_cif:
                    write_boltz_yaml(bd / f"{tk}_notpl__{safe}.yaml", r.vh, r.vl, astr, add_nglycans=args.add_nglycans)
                    write_boltz_yaml(
                        bd / f"{tk}_tpl__{safe}.yaml", r.vh, r.vl, astr,
                        tpl_cif=tpl_cif, tpl_chain_ids=tpl_ids, tpl_force=True, tpl_threshold=args.template_threshold, add_nglycans=args.add_nglycans,
                    )
                    n_em += 2
                else:
                    write_boltz_yaml(
                        bd / f"{tk}__{safe}.yaml", r.vh, r.vl, astr,
                        tpl_cif=tpl_cif, tpl_chain_ids=tpl_ids,
                        tpl_force=args.template_force, tpl_threshold=args.template_threshold, add_nglycans=args.add_nglycans,
                    )
                    n_em += 1
                emitted_abs[safe] = (r.vh, r.vl)
        n_dec = 0
        if args.emit_decoy_gfp:
            gfp_cif = tdir / "decoy_gfp_1ema_apo.cif"
            if not gfp_cif.exists():
                print(f"[WARN] --emit_decoy_gfp skipped: missing {gfp_cif}")
            else:
                gfp_seq = _extract_gfp_seq(gfp_cif)
                for safe, (vh, vl) in emitted_abs.items():
                    write_boltz_yaml(
                        bd / f"DECOY_GFP__decoy_{safe}.yaml", vh, vl, gfp_seq,
                        tpl_cif=str(gfp_cif.resolve()), tpl_chain_ids=["A"],
                        tpl_force=True, tpl_threshold=2.0,
                    )
                    n_dec += 1
        tmode = "DUAL(notpl+force)" if args.dual_template_mode else ("OFF" if args.no_templates else ("FORCE" if args.template_force else "SOFT"))
        print(f"Emitted {n_em} viral + {n_dec} GFP decoy Boltz-2 YAMLs -> {bd}/ (templates={tmode})")
    if args.emit_chai1_dir:
        cd = Path(args.emit_chai1_dir); cd.mkdir(parents=True, exist_ok=True)
        n_c1 = 0
        for tk, astr in tmap.items():
            for r in out_df.sort_values(f"hybrid_{tk}", ascending=False).head(args.top_k).itertuples():
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(r.name))
                write_chai1_fasta(cd / f"{tk}__{safe}.fasta", r.vh, r.vl, astr)
                n_c1 += 1
        print(f"Emitted {n_c1} Chai-1 FASTAs -> {cd}/")


if __name__ == "__main__":
    main()
