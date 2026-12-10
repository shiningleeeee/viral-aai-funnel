"""
Task #3 (CPU-only): Extract rich 3D physical/confidence features from ALL existing C1 (24) & C2 (32)
Boltz-2 predictions (no GPU recompute!) and evaluate:
  1) Per-panel & pooled AUROC (raw and ΔGFP-calibrated) of:
       - ab_ag_iptm (best / mean)
       - min_sym_pae (best / mean) and top10_mean_pae (lowest 10 cross-interface residue pairs)
       - complex_ipde, complex_iplddt
       - n_contacts_45A (heavy-atom residue pairs <=4.5A), cdr_frac, h3_contacts, polar_contacts (<=3.5A N/O)
       - pose_consensus_jaccard (mean pairwise Jaccard of <5A predicted antigen epitope residues across samples)
  2) Within-complex sample reranking (can physics pick 8tnt_2024 m3 [11/14] over m0 [0/14]?).
"""
import json, sys
from pathlib import Path
import gemmi
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
from features import annotate_cdr_approx

AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}


def analyze_model(cif_p: Path, conf_p: Path, pae_p: Path):
    c = json.loads(conf_p.read_text())
    pci = c.get("pair_chains_iptm", {})
    nt = len(pci) if pci else 3
    cr = []
    for a in (0, 1):
        row = pci.get(str(a), {})
        for g in range(2, nt):
            vs = [float(x) for x in (row.get(str(g)), (pci.get(str(g)) or {}).get(str(a))) if x is not None]
            if vs:
                cr.append(float(np.mean(vs)))
    iptm = max(cr) if cr else float(c.get("iptm", 0.0))

    st = gemmi.read_structure(str(cif_p))[0]
    ab_res_pts, ab_polar, ab_is_cdr, ab_is_h3 = [], [], [], []
    for cid, ish in (("A", True), ("B", False)):
        ch = st.find_chain(cid)
        if not ch: continue
        rs = list(ch.get_polymer())
        seq = "".join(AA3.get(r.name.upper(), "X") for r in rs)
        cm = annotate_cdr_approx(seq, ish)
        for i, r in enumerate(rs):
            pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name != "H"], np.float32)
            pol = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name in ("N", "O")], np.float32)
            if len(pts):
                ab_res_pts.append(pts)
                ab_polar.append(pol)
                ab_is_cdr.append(bool(cm[i].sum() > 0))
                ab_is_h3.append(bool(ish and cm[i, 2] > 0))
    nab_tok = len(ab_res_pts)
    ab_all = np.vstack(ab_res_pts)
    ab_pol_all = np.vstack([p for p in ab_polar if len(p)])

    # Antigen heavy-atom residue contact set (<=5.0A) & residue-pair counts (<=4.5A)
    ep_set = set()
    ag_pts_list, ag_pol_list = [], []
    n_ag_contact_45 = 0
    for ch in st:
        if ch.name in ("A", "B"): continue
        for i, r in enumerate(ch.get_polymer()):
            pts = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name != "H"], np.float32)
            if not len(pts): continue
            # Fast bounding-box check via centroid
            cen = pts.mean(0)
            dmin_ab = ((ab_all - cen)**2).sum(-1).min()
            if dmin_ab <= 121.0:  # 11A centroid gate
                d2 = ((ab_all[:, None, :] - pts[None, :, :])**2).sum(-1).min()
                if d2 <= 25.0:
                    ep_set.add((ch.name, i))
                    ag_pts_list.append(pts)
                    if d2 <= 20.25:
                        n_ag_contact_45 += 1
                    pol = np.array([[a.pos.x, a.pos.y, a.pos.z] for a in r if a.element.name in ("N", "O")], np.float32)
                    if len(pol):
                        ag_pol_list.append(pol)

    cdr_c, h3_c, fr_c = 0, 0, 0
    n_polar_35 = 0
    if ag_pts_list:
        ag_near = np.vstack(ag_pts_list)
        for pts, ic, ih3 in zip(ab_res_pts, ab_is_cdr, ab_is_h3):
            if ((pts[:, None, :] - ag_near[None, :, :])**2).sum(-1).min() <= 25.0:
                if ic:
                    cdr_c += 1
                    if ih3: h3_c += 1
                else:
                    fr_c += 1
        if ag_pol_list:
            ag_p = np.vstack(ag_pol_list)
            d2p = ((ab_pol_all[:, None, :] - ag_p[None, :, :])**2).sum(-1)
            n_polar_35 = int((d2p <= 12.25).sum())

    # Symmetric cross-interface pAE
    min_pae, top10_pae, p25_pae = np.nan, np.nan, np.nan
    if pae_p.exists():
        pae = np.load(pae_p)["pae"]
        if pae.shape[0] > nab_tok:
            sub = 0.5 * (pae[:nab_tok, nab_tok:] + pae[nab_tok:, :nab_tok].T)
            flat = np.sort(sub.ravel())
            min_pae = float(flat[0])
            top10_pae = float(flat[:min(10, len(flat))].mean())
            p25_pae = float(flat[:min(50, len(flat))].mean())

    # Also compute ipAE inside CDRs only (CDR <-> Ag min pAE)
    cdr_min_pae = np.nan
    if pae_p.exists() and any(ab_is_cdr):
        cidx = np.where(np.array(ab_is_cdr))[0]
        if cidx.max() < pae.shape[0] and pae.shape[0] > nab_tok:
            subc = 0.5 * (pae[cidx, nab_tok:] + pae[nab_tok:, cidx].T)
            cdr_min_pae = float(subc.min())

    return {
        "iptm": iptm,
        "ipde": float(c.get("complex_ipde", c.get("complex_pde", 0.0))),
        "iplddt": float(c.get("complex_iplddt", 0.0)),
        "min_pae": min_pae,
        "top10_pae": top10_pae,
        "top50_pae": p25_pae,
        "cdr_min_pae": cdr_min_pae,
        "n_ag_ep5": len(ep_set),
        "n_ag_45": n_ag_contact_45,
        "cdr_c": cdr_c,
        "h3_c": h3_c,
        "fr_c": fr_c,
        "cdr_frac": cdr_c / max(1, cdr_c + fr_c),
        "n_polar_35": n_polar_35,
        "ep_set": ep_set,
    }


def scan_run(run_tag: str, pred_root: Path):
    rows, mrows = [], []
    for jdir in sorted(pred_root.iterdir()):
        if not jdir.is_dir(): continue
        jid = jdir.name
        confs = sorted(jdir.glob(f"confidence_{jid}_model_*.json"))
        if not confs: continue
        ms = []
        for cp in confs:
            mi = int(cp.stem.split("_model_")[-1])
            cif = jdir / f"{jid}_model_{mi}.cif"
            pae = jdir / f"pae_{jid}_model_{mi}.npz"
            if not cif.exists(): continue
            info = analyze_model(cif, cp, pae)
            info["model_idx"] = mi
            ms.append(info)
            mrows.append({"run": run_tag, "job_id": jid, **{k: v for k, v in info.items() if k != "ep_set"}})
        if not ms: continue
        # Pairwise Jaccard consensus across samples
        jacs = []
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                a, b = ms[i]["ep_set"], ms[j]["ep_set"]
                u = len(a | b)
                jacs.append(len(a & b) / u if u else 0.0)
        bi = int(np.argmax([x["iptm"] for x in ms]))
        bm = ms[bi]
        rows.append({
            "run": run_tag, "job_id": jid, "n_samples": len(ms), "best_m": bm["model_idx"],
            "iptm_best": round(bm["iptm"], 4),
            "iptm_mean": round(float(np.mean([x["iptm"] for x in ms])), 4),
            "min_pae_best": round(float(np.nanmin([x["min_pae"] for x in ms])), 3),
            "min_pae_mean": round(float(np.nanmean([x["min_pae"] for x in ms])), 3),
            "cdr_min_pae_best": round(float(np.nanmin([x["cdr_min_pae"] for x in ms])), 3),
            "cdr_min_pae_mean": round(float(np.nanmean([x["cdr_min_pae"] for x in ms])), 3),
            "top10_pae_best": round(float(np.nanmin([x["top10_pae"] for x in ms])), 3),
            "top50_pae_best": round(float(np.nanmin([x["top50_pae"] for x in ms])), 3),
            "ipde_best": round(bm["ipde"], 3),
            "ipde_min": round(float(min(x["ipde"] for x in ms)), 3),
            "iplddt_best": round(bm["iplddt"], 4),
            "cdr_frac_best": round(bm["cdr_frac"], 3),
            "cdr_frac_mean": round(float(np.mean([x["cdr_frac"] for x in ms])), 3),
            "h3_c_best": bm["h3_c"],
            "h3_c_mean": round(float(np.mean([x["h3_c"] for x in ms])), 2),
            "n_ag_45_best": bm["n_ag_45"],
            "n_polar_35_best": bm["n_polar_35"],
            "n_polar_35_mean": round(float(np.mean([x["n_polar_35"] for x in ms])), 2),
            "pose_jaccard": round(float(np.mean(jacs)) if jacs else 0.0, 3),
        })
    return pd.DataFrame(rows), pd.DataFrame(mrows)


def main():
    c1_df, c1_m = scan_run("C1", Path("boltz_bench/out/boltz_results_yamls/predictions"))
    c2_df, c2_m = scan_run("C2", Path("boltz_c2/out/boltz_results_yamls/predictions"))
    all_df = pd.concat([c1_df, c2_df], ignore_index=True)
    all_m = pd.concat([c1_m, c2_m], ignore_index=True)
    all_df.to_csv("results/boltz_3d_physics_audit.csv", index=False)
    all_m.to_csv("results/boltz_3d_physics_per_model.csv", index=False)

    # Attach labels & GFP decoy baselines
    c1_meta = pd.read_csv("results/boltz2_c1_with_gfp_decoy.csv")
    c1_meta["job_id"] = c1_meta["panel"] + "__" + c1_meta["ab_name"]
    c2_meta = pd.read_csv("results/boltz2_c2_results.csv")
    c2_meta["job_id"] = c2_meta["panel"] + "__" + c2_meta["ab_name"]

    gfp_df = c2_df[c2_df["job_id"].str.startswith("DECOY_GFP__")].copy()
    gfp_df["ab_key"] = gfp_df["job_id"].str.replace("DECOY_GFP__decoy_", "", regex=False)
    gfp_idx = gfp_df.set_index("ab_key")

    for tag, meta, df in [("C1 (n=24)", c1_meta, c1_df), ("C2 (n=20 viral)", c2_meta[c2_meta["panel"]!="DECOY_GFP"], c2_df)]:
        m = meta[["job_id","panel","ab_key","cutoff_status","label"]].merge(df, on="job_id", how="inner")
        m["d_iptm_best"] = m["iptm_best"] - m["ab_key"].map(gfp_idx["iptm_best"])
        m["d_iptm_mean"] = m["iptm_mean"] - m["ab_key"].map(gfp_idx["iptm_mean"])
        m["d_min_pae_best"] = m["ab_key"].map(gfp_idx["min_pae_best"]) - m["min_pae_best"]      # higher = tighter than GFP!
        m["d_cdr_pae_best"] = m["ab_key"].map(gfp_idx["cdr_min_pae_best"]) - m["cdr_min_pae_best"]
        m["d_top10_pae"] = m["ab_key"].map(gfp_idx["top10_pae_best"]) - m["top10_pae_best"]
        m["d_top50_pae"] = m["ab_key"].map(gfp_idx["top50_pae_best"]) - m["top50_pae_best"]
        m["d_ipde_best"] = m["ab_key"].map(gfp_idx["ipde_best"]) - m["ipde_best"]
        m["d_polar"] = m["n_polar_35_mean"] - m["ab_key"].map(gfp_idx["n_polar_35_mean"])
        mp = m[(m["label"]==0) | (~m["cutoff_status"].str.startswith("pre_"))]
        print(f"\n=== {tag}: 3D PHYSICS FEATURE AUROC (POOLED / POST-CUTOFF / MACRO-PANEL) ===")
        feats = [
            ("iptm_best", +1), ("iptm_mean", +1), ("min_pae_best", -1), ("cdr_min_pae_best", -1),
            ("top10_pae_best", -1), ("top50_pae_best", -1), ("ipde_best", -1), ("iplddt_best", +1),
            ("cdr_frac_mean", +1), ("h3_c_mean", +1), ("n_polar_35_mean", +1), ("pose_jaccard", +1),
            ("d_iptm_best", +1), ("d_iptm_mean", +1), ("d_min_pae_best", +1), ("d_cdr_pae_best", +1),
            ("d_top10_pae", +1), ("d_top50_pae", +1), ("d_ipde_best", +1), ("d_polar", +1),
        ]
        for fn, sgn in feats:
            if m[fn].isna().any(): continue
            ap = roc_auc_score(m["label"], sgn * m[fn])
            apost = roc_auc_score(mp["label"], sgn * mp[fn])
            mac = float(np.mean([roc_auc_score(g["label"], sgn * g[fn]) for _, g in m.groupby("panel")]))
            p_str = " ".join(f"{p[:7]}={roc_auc_score(g['label'], sgn*g[fn]):.2f}" for p, g in m.groupby("panel"))
            print(f"  {fn:18s}: pool={ap:.4f} | post={apost:.4f} | macro={mac:.4f}  [{p_str}]")

    print("\n=== PER-MODEL CHECK FOR 8tnt_2024 (m3 had 11/14 F1=0.595!) & 8yy6_Fab5 (m1 had 10/17 F1=0.741!) ===")
    for jid in ("EBV_gHgLgp42_tpl__pos_8tnt_2024", "EBV_gB_tpl__pos_8yy6_Fab5", "CHIKV_E3E2E1_tpl__pos_9bhh_2025"):
        sub = c2_m[c2_m["job_id"]==jid][["model_idx","iptm","min_pae","cdr_min_pae","top10_pae","ipde","cdr_frac","h3_c","n_polar_35"]]
        print(f"  {jid}:")
        print(sub.to_string(index=False))

if __name__ == "__main__":
    main()
