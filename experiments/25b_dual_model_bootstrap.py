"""
Fast 10,000x paired bootstrap comparing:
  - Boltz-2.2.1 only (iptm_best, iptm_mean, -min_pae_best)
  - Chai-1 v2 only (c1_iptm_best, c1_iptm_mean, -c1_min_pae_best, c1_global_iptm_best)
  - ZERO-TUNING Boltz-2 + Chai-1 ensembles:
      * raw 50/50 avg ipTM (best & mean)
      * pooled 50/50 equal rank avg (best & mean)
      * within-panel 50/50 equal rank avg (best & mean)
      * conservative min(B2, C1) & geometric mean sqrt(B2 * C1)
      * dual-model 50/50 -min_pae rank avg
  - Independent biophysical replication on Chai-1 3D CIFs (+salt_bridges, -gly_hit_85A)!
  - ZERO-TUNING Physics + Dual-Model composite (tested honestly across C1_24, NEW_28, GRAND_52, GRAND_POST_45, NEW_POST_23).
"""
import json, re, time
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}
POS_AT = {"LYS": {"NZ"}, "ARG": {"NH1","NH2","NE"}}
NEG_AT = {"ASP": {"OD1","OD2"}, "GLU": {"OE1","OE2"}}

def fast_auc_batch(y_mat: np.ndarray, s_mat: np.ndarray) -> np.ndarray:
    """Exact tie-aware ROC-AUC for B bootstrap rows in vectorized numpy."""
    B, n = y_mat.shape
    out = np.full(B, np.nan, dtype=np.float64)
    n_pos = y_mat.sum(axis=1)
    n_neg = n - n_pos
    valid = (n_pos > 0) & (n_neg > 0)
    for b in np.where(valid)[0]:
        r = rankdata(s_mat[b])
        out[b] = (r[y_mat[b] == 1].sum() - n_pos[b] * (n_pos[b] + 1) / 2.0) / (n_pos[b] * n_neg[b])
    return out

def paired_bootstrap_all(y, base_s, cand_dict, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=np.int32)
    n = len(y)
    idx = rng.integers(0, n, size=(n_boot, n))
    yb = y[idx]
    a_base_pt = float(roc_auc_score(y, base_s))
    a_base_b = fast_auc_batch(yb, np.asarray(base_s, dtype=np.float64)[idx])
    res = {}
    for name, s in cand_dict.items():
        s = np.asarray(s, dtype=np.float64)
        pt = float(roc_auc_score(y, s))
        ab = fast_auc_batch(yb, s[idx])
        ok = ~np.isnan(ab) & ~np.isnan(a_base_b)
        diff = ab[ok] - a_base_b[ok]
        p = 1.0 if np.allclose(diff, 0.0) else float(min(1.0, 2.0 * min((diff <= 0).mean(), (diff >= 0).mean())))
        res[name] = {
            "auroc": round(pt, 4),
            "ci_lo": round(float(np.percentile(ab[ok], 2.5)), 4),
            "ci_hi": round(float(np.percentile(ab[ok], 97.5)), 4),
            "delta_vs_b2": round(pt - a_base_pt, 4),
            "delta_ci_lo": round(float(np.percentile(diff, 2.5)), 4),
            "delta_ci_hi": round(float(np.percentile(diff, 97.5)), 4),
            "p_two_sided": round(p, 4),
        }
    return res

def norm_rank(x):
    return np.round((rankdata(x) - 0.5) / len(x), 10)

def panel_rank(df, col, sign=1.0):
    out = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby("panel").groups.items():
        idx = list(idx)
        out[idx] = norm_rank(sign * df.loc[idx, col].to_numpy(dtype=float))
    return out

def sb_gly_from_cif(cif_p: Path, nuclear: bool = False):
    if not cif_p.exists():
        return np.nan, np.nan
    m = gemmi.read_structure(str(cif_p))[0]
    chains = [ch for ch in m if len(list(ch.get_polymer())) > 0]
    if len(chains) < 3:
        return np.nan, np.nan
    ab_pos, ab_neg, ab_all = [], [], []
    for ch in chains[:2]:
        for r in ch.get_polymer():
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                pt = (a.pos.x, a.pos.y, a.pos.z)
                ab_all.append(pt)
                if rn in POS_AT and a.name in POS_AT[rn]: ab_pos.append(pt)
                if rn in NEG_AT and a.name in NEG_AT[rn]: ab_neg.append(pt)
    ab_all = np.asarray(ab_all, np.float32)
    ag_pos, ag_neg = [], []
    g85 = 0
    for ch in chains[2:]:
        poly = list(ch.get_polymer())
        seq = "".join(AA3.get(r.name.upper(), "X") for r in poly)
        sidx = set() if nuclear else {mt.start() for mt in re.finditer(r"N(?=[^P][ST])", seq)}
        for i, r in enumerate(poly):
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                pt = (a.pos.x, a.pos.y, a.pos.z)
                if rn in POS_AT and a.name in POS_AT[rn]: ag_pos.append(pt)
                if rn in NEG_AT and a.name in NEG_AT[rn]: ag_neg.append(pt)
            if i in sidx:
                nd = [a for a in r if a.name in ("ND2","CG","CA")]
                if nd:
                    p0 = np.array([nd[0].pos.x, nd[0].pos.y, nd[0].pos.z], np.float32)
                    if float(((ab_all - p0)**2).sum(-1).min()) <= 72.25:
                        g85 += 1
    sb = 0
    for p1, p2 in ((ab_pos, ag_neg), (ab_neg, ag_pos)):
        if p1 and p2:
            a1, a2 = np.asarray(p1, np.float32), np.asarray(p2, np.float32)
            sb += int((((a1[:,None,:] - a2[None,:,:])**2).sum(-1) <= 16.0).sum())
    return sb, g85

def main():
    t0 = time.time()
    b2 = pd.read_csv("results/boltz2_grand52.csv")
    phy = pd.read_csv("results/grand52_dsasa_tap_glycan.csv")
    c1 = pd.read_csv("results/chai1_grand52_results.csv")
    assert len(c1) == 52, f"Expected 52 Chai-1 rows, found {len(c1)}"

    df = b2.merge(
        phy[["panel","ab_key","job_id","salt_bridges","gly_hit_55A","gly_hit_85A"]],
        on=["panel","ab_key"], how="inner"
    ).merge(
        c1.drop(columns=["cohort","panel","ab_key","cutoff_status","label"]),
        on="job_id", how="inner"
    )
    assert len(df) == 52, f"Merge mismatch: {len(df)}"

    # Compute independent +salt_bridges & -gly_hit_85A on Chai-1's best-ipTM 3D CIF!
    c1_sbs, c1_g85s = [], []
    out_root = Path("chai1_bench/out")
    for r in df.itertuples(index=False):
        vals = [float(x) for x in str(r.c1_iptm_all4).split(",")]
        bi = int(np.argmax(vals))
        jd = out_root / r.job_id
        if r.mode == "4x1":
            cp = jd / f"pred.model_idx_{bi}.cif"
        else:
            cp = (jd / "s42" / f"pred.model_idx_{bi}.cif") if bi < 2 else (jd / "s43" / f"pred.model_idx_{bi-2}.cif")
        sb, g85 = sb_gly_from_cif(cp, nuclear=("EBNA1" in r.panel.upper()))
        c1_sbs.append(sb); c1_g85s.append(g85)
    df["c1_salt_bridges"] = c1_sbs
    df["c1_gly_hit_85A"] = c1_g85s

    # Zero-tuning ensemble scores
    df["ens_raw_best_50_50"]  = 0.5 * df["iptm_best"] + 0.5 * df["c1_iptm_best"]
    df["ens_raw_mean_50_50"]  = 0.5 * df["iptm_mean"] + 0.5 * df["c1_iptm_mean"]
    df["ens_min_best"]        = np.minimum(df["iptm_best"], df["c1_iptm_best"])
    df["ens_geom_best"]       = np.sqrt(np.clip(df["iptm_best"], 0, 1) * np.clip(df["c1_iptm_best"], 0, 1))
    df["ens_prank_best"]      = 0.5 * panel_rank(df, "iptm_best") + 0.5 * panel_rank(df, "c1_iptm_best")
    df["ens_prank_mean"]      = 0.5 * panel_rank(df, "iptm_mean") + 0.5 * panel_rank(df, "c1_iptm_mean")
    df["ens_prank_pae"]       = 0.5 * panel_rank(df, "min_pae_best", -1) + 0.5 * panel_rank(df, "c1_min_pae_best", -1)
    df["b2_phys_prank_eq3"]   = np.round((panel_rank(df, "iptm_best") + panel_rank(df, "salt_bridges") + panel_rank(df, "gly_hit_85A", -1)) / 3.0, 8)
    df["c1_phys_prank_eq3"]   = (panel_rank(df, "c1_iptm_best") + panel_rank(df, "c1_salt_bridges") + panel_rank(df, "c1_gly_hit_85A", -1)) / 3.0
    df["dual_phys_prank_eq4"] = (
        panel_rank(df, "iptm_best") + panel_rank(df, "c1_iptm_best") +
        0.5 * (panel_rank(df, "salt_bridges") + panel_rank(df, "c1_salt_bridges")) +
        0.5 * (panel_rank(df, "gly_hit_85A", -1) + panel_rank(df, "c1_gly_hit_85A", -1))
    ) / 4.0

    # Pooled z-score & rank versions (computed strictly inside each subset during bootstrap!)
    df.to_csv("results/grand52_boltz2_chai1_merged.csv", index=False)

    # Correlation audit between Boltz-2 and Chai-1
    r_all, _ = pearsonr(df["iptm_best"], df["c1_iptm_best"])
    rho_all, _ = spearmanr(df["iptm_best"], df["c1_iptm_best"])
    pos = df[df["label"] == 1]; neg = df[df["label"] == 0]
    r_pos, _ = pearsonr(pos["iptm_best"], pos["c1_iptm_best"])
    r_neg, _ = pearsonr(neg["iptm_best"], neg["c1_iptm_best"])
    print(f"=== Boltz-2 vs Chai-1 ipTM Correlation (GRAND_52) ===")
    print(f"  ALL (n=52): r={r_all:.3f}, rho={rho_all:.3f} | POS (n=26): r={r_pos:.3f} | NEG (n=26): r={r_neg:.3f}")
    print(f"  Mean ipTM:  Boltz-2 POS={pos['iptm_best'].mean():.3f} NEG={neg['iptm_best'].mean():.3f} | "
          f"Chai-1 POS={pos['c1_iptm_best'].mean():.3f} NEG={neg['c1_iptm_best'].mean():.3f}")

    # 10,000x paired bootstrap across cohorts
    subsets = {
        "C1_24": df[df["cohort"] == "C1_24"].copy(),
        "NEW_28": df[df["cohort"] == "NEW_28"].copy(),
        "GRAND_52": df.copy(),
        "GRAND_POST_45": df[~df["cutoff_status"].str.startswith("pre_")].copy(),
        "NEW_POST_23": df[(df["cohort"] == "NEW_28") & (~df["cutoff_status"].str.startswith("pre_"))].copy(),
    }
    summary = {"correlation": {"r_all": round(r_all, 4), "rho_all": round(rho_all, 4), "r_pos": round(r_pos, 4), "r_neg": round(r_neg, 4)}, "cohorts": {}, "per_panel": {}}

    for sname, sub in subsets.items():
        r_b2 = norm_rank(sub["iptm_best"])
        r_c1 = norm_rank(sub["c1_iptm_best"])
        r_b2m = norm_rank(sub["iptm_mean"])
        r_c1m = norm_rank(sub["c1_iptm_mean"])
        cands = {
            "b2_iptm_best":       sub["iptm_best"],
            "b2_iptm_mean":       sub["iptm_mean"],
            "b2_neg_pae":        -sub["min_pae_best"],
            "c1_iptm_best":       sub["c1_iptm_best"],
            "c1_iptm_mean":       sub["c1_iptm_mean"],
            "c1_neg_pae":        -sub["c1_min_pae_best"],
            "c1_global_iptm":     sub["c1_global_iptm_best"],
            "c1_salt_bridges":    sub["c1_salt_bridges"],
            "c1_neg_gly85":      -sub["c1_gly_hit_85A"],
            "ens_raw_best_50_50": sub["ens_raw_best_50_50"],
            "ens_raw_mean_50_50": sub["ens_raw_mean_50_50"],
            "ens_rank_best_50_50": 0.5 * r_b2 + 0.5 * r_c1,
            "ens_rank_mean_50_50": 0.5 * r_b2m + 0.5 * r_c1m,
            "ens_geom_best":      sub["ens_geom_best"],
            "ens_min_best":       sub["ens_min_best"],
            "ens_prank_best":     sub["ens_prank_best"],
            "ens_prank_mean":     sub["ens_prank_mean"],
            "ens_prank_pae":      sub["ens_prank_pae"],
            "b2_phys_prank_eq3":  sub["b2_phys_prank_eq3"],
            "c1_phys_prank_eq3":  sub["c1_phys_prank_eq3"],
            "dual_phys_prank_eq4": sub["dual_phys_prank_eq4"],
        }
        res = paired_bootstrap_all(sub["label"], sub["iptm_best"], cands, n_boot=10000, seed=42)
        summary["cohorts"][sname] = {"n": int(len(sub)), "n_pos": int(sub["label"].sum()), "metrics": res}
        print(f"\n=== [{sname}] n={len(sub)}, pos={int(sub['label'].sum())} (10,000x paired boot vs b2_iptm_best) ===")
        for k, v in res.items():
            print(f"  {k:21s}: AUROC={v['auroc']:.4f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}]  d={v['delta_vs_b2']:+.4f}  p={v['p_two_sided']:.4f}")

    # Per-panel table + 7-panel macro-average
    print("\n=== Per-Panel AUROC Breakdown (Boltz-2 vs Chai-1 vs 50/50 Dual Ensemble) ===")
    mac = {k: [] for k in ["b2","c1","raw50","prank50","geom","c1_sb","c1_ngly","b2_eq3","dual_eq4"]}
    for pnl, g in df.groupby("panel", sort=False):
        y = g["label"].to_numpy()
        d = {
            "cohort": g["cohort"].iloc[0], "n": int(len(g)),
            "b2": float(roc_auc_score(y, g["iptm_best"])),
            "c1": float(roc_auc_score(y, g["c1_iptm_best"])),
            "raw50": float(roc_auc_score(y, g["ens_raw_best_50_50"])),
            "prank50": float(roc_auc_score(y, g["ens_prank_best"])),
            "geom": float(roc_auc_score(y, g["ens_geom_best"])),
            "c1_sb": float(roc_auc_score(y, g["c1_salt_bridges"])),
            "c1_ngly": float(roc_auc_score(y, -g["c1_gly_hit_85A"])),
            "b2_eq3": float(roc_auc_score(y, g["b2_phys_prank_eq3"])),
            "dual_eq4": float(roc_auc_score(y, g["dual_phys_prank_eq4"])),
        }
        summary["per_panel"][pnl] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}
        for k in mac: mac[k].append(d[k])
        print(f"  {pnl:15s} (n={len(g):2d}): B2={d['b2']:.3f} | C1={d['c1']:.3f} | raw50={d['raw50']:.3f} | rnk50={d['prank50']:.3f} | "
              f"C1_SB={d['c1_sb']:.3f} | C1_-gly={d['c1_ngly']:.3f} | B2_eq3={d['b2_eq3']:.3f} | Dual_eq4={d['dual_eq4']:.3f}")
    summary["macro_7panel"] = {k: round(float(np.mean(v)), 4) for k, v in mac.items()}
    print("  MACRO-7:", " | ".join(f"{k}={np.mean(v):.4f}" for k, v in mac.items()))

    # Positive epitope F1 summary on Chai-1
    ep_sub = df[(df["label"] == 1) & (df["c1_ep_f1_oracle4"].notna())]
    if len(ep_sub):
        print(f"\n=== Chai-1 <5A 3D Epitope Recovery (n={len(ep_sub)} PDB positives) ===")
        for r in ep_sub.itertuples(index=False):
            print(f"  {r.panel:13s} {r.ab_key:12s} ({r.cutoff_status:16s}): B2_ip={r.iptm_best:.3f} C1_ip={r.c1_iptm_best:.3f} | C1 ep_best={r.c1_ep_f1_best:.3f} ({r.c1_ep_tp_best}) oracle4={r.c1_ep_f1_oracle4:.3f}")

    Path("results/dual_model_bootstrap_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved results/dual_model_bootstrap_summary.json in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
