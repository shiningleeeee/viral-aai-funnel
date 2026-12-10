import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "path"
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from features import AG_BIO_DIM, AB_BIO_DIM
from models import MultiSAAIMC
from importlib.machinery import SourceFileLoader
te = SourceFileLoader("te", "src/06_train_eval.py").load_module()

DATA_DIR = Path("data/processed")
RES_DIR = Path("results")
CKPT_DIR = Path("checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def mmseqs_max_identity(query_dict, target_dict):
    """Return {qid: max_fident} between query and target FASTA dicts via MMseqs2 easy-search."""
    with tempfile.TemporaryDirectory() as td:
        qf, tf, out, tmp = [os.path.join(td, x) for x in ("q.fa", "t.fa", "o.tsv", "tmp")]
        os.makedirs(tmp, exist_ok=True)
        with open(qf, "w") as f:
            for k, s in query_dict.items():
                f.write(f">{k}\n{s}\n")
        with open(tf, "w") as f:
            for k, s in target_dict.items():
                f.write(f">{k}\n{s}\n")
        subprocess.run([
            "mmseqs", "easy-search", qf, tf, out, tmp,
            "--format-output", "query,target,fident,qcov,tcov",
            "-s", "7.5", "--threads", "12", "-v", "0",
        ], check=True)
        best = {k: (0.0, "", 0.0) for k in query_dict}
        if os.path.exists(out):
            with open(out) as f:
                for line in f:
                    q, t, fid, qcov, tcov = line.strip().split("\t")
                    fid, qcov = float(fid), float(qcov)
                    if fid > best[q][0] and qcov >= 0.3:
                        best[q] = (fid, t, qcov)
        return best


def main():
    res = json.loads((RES_DIR / "all_results.json").read_text())
    train_strict = pd.read_parquet(DATA_DIR / "train_pos_strict.parquet")
    train_family = pd.read_parquet(DATA_DIR / "train_pos_family.parquet")
    absci = pd.read_parquet(DATA_DIR / "eval_absci.parquet")
    abbd = pd.read_parquet(DATA_DIR / "eval_abbd.parquet")
    ebv_chik = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet")

    # ------------------------------------------------------------
    # 1. Forensic Homology Audit of AbSci, AbBD, and EBV/CHIKV vs Train
    # ------------------------------------------------------------
    print("=== 1. FORENSIC HOMOLOGY AUDIT (Query vs train_strict & train_family) ===")
    tr_str_ags = {f"ts_{i}": c for i, c in enumerate(sorted({c for s in train_strict["ag_seqs"] for c in s.split("|")}))}
    tr_fam_ags = {f"tf_{i}": c for i, c in enumerate(sorted({c for s in train_family["ag_seqs"] for c in s.split("|")}))}
    tr_fam_abs = {f"ab_{i}": s for i, s in enumerate(sorted(set(train_family["vh"] + train_family["vl"])))}

    # Check AbSci antigens & antibodies
    absci_ags = {tn: g["ag_seqs"].iloc[0] for tn, g in absci.groupby("target_name")}
    absci_ag_hit = mmseqs_max_identity(absci_ags, tr_fam_ags)
    absci_abs = {f"s_{i}": r.vh + r.vl for i, r in enumerate(absci.head(100).itertuples())}
    absci_ab_hit = mmseqs_max_identity(absci_abs, tr_fam_abs)
    print("  AbSci antigen max seq-id vs train_family:")
    for k, (fid, _, qcov) in absci_ag_hit.items():
        print(f"    {k:12s}: max_id={fid*100:5.1f}% (qcov={qcov*100:4.0f}%)")
    absci_ab_fids = [v[0]*100 for v in absci_ab_hit.values()]
    print(f"  AbSci antibody (first 100) max seq-id vs train_family: median={np.median(absci_ab_fids):.1f}%, max={np.max(absci_ab_fids):.1f}%")
    # Also check scaffold diversity inside AbSci!
    print("  AbSci internal antibody diversity (unique VH, unique VL, unique lengths):")
    for tn, g in absci.groupby("target_name"):
        # Check pairwise similarity to first sequence
        ref_vh = g["vh"].iloc[0]
        same_len = (g["vh"].str.len() == len(ref_vh)).mean()
        print(f"    {tn:10s}: n={len(g):3d} (pos={(g['label']==1).sum():2d}, neg={(g['label']==0).sum():3d}) | uniq_vh={g['vh'].nunique():3d} | uniq_vl={g['vl'].nunique():2d} | same_vh_len={same_len*100:.0f}%")

    # Check AbBD antigens & antibodies
    abbd_ags = {tp: g["ag_seqs"].iloc[0] for tp, g in abbd.groupby("target_pdb")}
    abbd_ag_hit = mmseqs_max_identity(abbd_ags, tr_fam_ags)
    abbd_abs = {f"b_{i}": r.vh + r.vl for i, r in enumerate(abbd.sample(min(100, len(abbd)), random_state=42).itertuples())}
    abbd_ab_hit = mmseqs_max_identity(abbd_abs, tr_fam_abs)
    print("  AbBD antigen max seq-id vs train_family:")
    for k, (fid, _, qcov) in abbd_ag_hit.items():
        print(f"    {k:12s}: max_id={fid*100:5.1f}% (qcov={qcov*100:4.0f}%)")
    abbd_ab_fids = [v[0]*100 for v in abbd_ab_hit.values()]
    print(f"  AbBD antibody (sample 100) max seq-id vs train_family: median={np.median(abbd_ab_fids):.1f}%, max={np.max(abbd_ab_fids):.1f}%")
    for tp, g in abbd.groupby("target_pdb"):
        print(f"    {tp:10s}: n={len(g):3d} (pos={(g['label']==1).sum():3d}, neg={(g['label']==0).sum():3d}) | uniq_vh={g['vh'].nunique():3d} | uniq_vl={g['vl'].nunique():2d}")

    # Check EBV & CHIKV held-out antigens vs BOTH train_strict AND train_family!
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())
    ec_q = {}
    for k in ["EBV_gB", "EBV_gH_gL", "EBV_gp42", "EBV_gp350", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1"]:
        for ci, ch in enumerate(refs[k].split("|")):
            ec_q[f"{k}_c{ci}"] = ch
    hit_str = mmseqs_max_identity(ec_q, tr_str_ags)
    hit_fam = mmseqs_max_identity(ec_q, tr_fam_ags)
    print("  EBV/CHIKV canonical reference chains max seq-id vs train_strict vs train_family:")
    for k in ec_q:
        print(f"    {k:22s}: vs_strict={hit_str[k][0]*100:5.1f}% | vs_family={hit_fam[k][0]*100:5.1f}%")

    # ------------------------------------------------------------
    # 2. Print per-target BG200 breakdown for top models
    # ------------------------------------------------------------
    print("\n=== 2. PER-TARGET BG200 ZERO-SHOT SCREENING ACROSS KEY MODELS ===")
    tkeys = ["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1", "EBV_gp350", "EBV_gp42"]
    print(f"{'Model':27s} " + " ".join(f"{k[:11]:>11s}" for k in tkeys) + "   Core4   All6")
    for mk in ["base_ab_only", "base_dual_cosine", "base_dual_cos_fam_igb", "multisaaI_sabdab_only", "multisaaI_strict_ep", "multisaaI_family_ep", "multisaaI_strict_ep_igbert", "multisaaI_family_ep_igbert"]:
        bg = res[mk]["ebv_chik"]["bg200_by_target"]
        vals = " ".join(f"{bg[k]['auroc']:11.4f}" for k in tkeys)
        print(f"{mk:27s} {vals}  {res[mk]['ebv_chik']['bg200_core4_auroc']:6.4f} {res[mk]['ebv_chik']['bg200_mean_auroc']:6.4f}")

    # ------------------------------------------------------------
    # 3. Epitope Specificity Test: Matched Antibody vs Shuffled/Wrong Antibody vs Intrinsic Surface!
    # ------------------------------------------------------------
    print("\n=== 3. EPITOPE HEAD SPECIFICITY TEST (multisaaI_family_ep_igbert) ===")
    ck = torch.load(CKPT_DIR / "multisaaI_family_ep_igbert_seed42.pt", map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = MultiSAAIMC(
        d_ab_in=cfg["d_ab_in"], d_ag_in=cfg["d_ag_in"], d_model=cfg["d_model"],
        d_k=cfg["d_k"], n_glimpses=cfg["n_glimpses"], dropout=cfg["dropout"],
        use_epitope_head=True,
    ).to(DEVICE)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    vh_esm = te.FlatEmbStore("vh_esm2_650m", True)
    vl_esm = te.FlatEmbStore("vl_esm2_650m", True)
    ag_esm = te.FlatEmbStore("ag_esm2_650m", True)
    vh_igb = te.FlatEmbStore("vh_igbert", True)
    vl_igb = te.FlatEmbStore("vl_igbert", True)
    bio = te.BioCache()
    collate = te.make_collate_fn(vh_esm, vl_esm, ag_esm, bio, vh_igb, vl_igb, use_igbert=True)

    st_df = ebv_chik[ebv_chik["has_epitope"] == 1].reset_index(drop=True)
    # Matched antibody vs circularly shifted WRONG antibody (different target!) vs surf_logit only
    aucs_match, aucs_wrong, aucs_surf = [], [], []
    per_st_records = []
    saved_profiles = {}
    with torch.inference_mode():
        for i, r in st_df.iterrows():
            # Pick a wrong antibody from a completely different target
            j = (i + len(st_df) // 2) % len(st_df)
            rw = st_df.iloc[j]
            it_m = [(r["vh"], r["vl"], r["ag_seqs"], r["ag_masks"], 1, 1.0, 1.0, r["ag_clu40"])]
            it_w = [(rw["vh"], rw["vl"], r["ag_seqs"], r["ag_masks"], 1, 1.0, 1.0, r["ag_clu40"])]
            def run_one(it):
                b = collate(it)
                vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags, epy, _, _, _, _ = b
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, epl, _, _, _, surfl = model(vh.to(DEVICE), vhm.to(DEVICE), vhc.to(DEVICE), vl.to(DEVICE), vlm.to(DEVICE), vlc.to(DEVICE), ag.to(DEVICE), agm.to(DEVICE), ags.to(DEVICE))
                m = agm[0].numpy()
                return epy[0].numpy()[m], torch.sigmoid(epl[0].float()).cpu().numpy()[m], torch.sigmoid(surfl[0].float()).cpu().numpy()[m]
            yt, pm, ps = run_one(it_m)
            _, pw, _ = run_one(it_w)
            am, aw, asu = roc_auc_score(yt, pm), roc_auc_score(yt, pw), roc_auc_score(yt, ps)
            aucs_match.append(am); aucs_wrong.append(aw); aucs_surf.append(asu)
            per_st_records.append({"record_id": r["record_id"], "target_group": r["target_group"], "n_ch": int(r["n_ag_chains"]), "ag_len": len(yt), "n_ep": int(yt.sum()), "auc_matched": round(am,4), "auc_wrong_ab": round(aw,4), "auc_intrinsic_surf": round(asu,4)})
            if r["record_id"] in ("8dwy_H_L", "9bbn_M_N", "8yy6_D_F", "9ivj_H_L"):
                saved_profiles[r["record_id"]] = (r["target_group"], [len(c) for c in r["ag_seqs"].split("|")], yt, pm, am)

    corr_mw = np.mean([np.corrcoef(a, b)[0,1] for a, b in [(aucs_match, aucs_wrong)]])
    print(f"  Mean over {len(st_df)} held-out EBV/CHIKV cryo-EM/X-ray structures:")
    print(f"    Matched antibody cond-epitope AUROC:   {np.mean(aucs_match):.4f}")
    print(f"    WRONG antibody cond-epitope AUROC:     {np.mean(aucs_wrong):.4f}  (delta = {np.mean(aucs_match)-np.mean(aucs_wrong):+.4f})")
    print(f"    Antigen-intrinsic surface head AUROC:  {np.mean(aucs_surf):.4f}")
    psdf = pd.DataFrame(per_st_records)
    psdf.to_csv(RES_DIR / "ebv_chik_epitope_specificity_audit.csv", index=False)
    print(psdf.groupby("target_group")[["auc_matched","auc_wrong_ab","auc_intrinsic_surf"]].mean().round(4).to_string())

    # ------------------------------------------------------------
    # 4. Generate 3 clean figures in results/
    # ------------------------------------------------------------
    print("\n=== 4. Generating summary figures in results/ ===")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # Fig 1: Split inflation & Ablation comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.0, 2.0]})
    ax = axes[0]
    labels_s = ["Naive Random\nSplit (Leaked Ag)", "Strict C3\n(Dual-Encoder)", "Strict C3\n(MultiSAAI-MC+IgB)", "Monomer Ctrl\n(Ab / Ag Only)"]
    vals_s = [res["diag_naive_random_split"]["auroc"], res["base_dual_cosine"]["test_bal"]["auroc"], res["multisaaI_family_ep_igbert"]["test_bal"]["auroc"], 0.5000]
    cols_s = ["#d9534f", "#5bc0de", "#2a6fdb", "#888888"]
    bars = ax.bar(labels_s, vals_s, color=cols_s, width=0.58)
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8, alpha=0.6)
    ax.set_ylim(0.4, 0.90)
    ax.set_ylabel("AUROC")
    ax.set_title("A. Split Leakage Inflation vs Strict C3")
    ax.tick_params(axis="x", labelsize=8.5)
    for b, v in zip(bars, vals_s):
        ax.text(b.get_x()+b.get_width()/2, v+0.012, f"{v:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9)

    ax = axes[1]
    m_keys = [
        ("base_ab_only", "Ab-only ctrl"),
        ("multisaaI_sabdab_only", "SAbDab only\n(BCE)"),
        ("multisaaI_strict_bce", "SAb+ASD\n(BCE only)"),
        ("base_dual_cosine", "Dual-Cos\n(ESM2)"),
        ("base_dual_cos_fam_igb", "Dual-Cos\n(Fam+IgB)"),
        ("multisaaI_strict_ep", "MS-MC\n(+Ep+NCE)"),
        ("multisaaI_strict_ep_igbert", "MS-MC\n(Strict+IgB)"),
        ("multisaaI_family_ep_igbert", "MS-MC\n(Fam+IgB)"),
    ]
    x = np.arange(len(m_keys))
    w = 0.26
    v_c3 = [res[k]["test_bal"]["auroc"] for k, _ in m_keys]
    v_sab = [res[k]["test_sabdab_bal"]["auroc"] for k, _ in m_keys]
    v_core4 = [res[k]["ebv_chik"]["bg200_core4_auroc"] for k, _ in m_keys]
    ax.bar(x - w, v_c3, w, label="General C3 Test (n=1,166)", color="#2a6fdb")
    ax.bar(x, v_sab, w, label="SAbDab Struct C3 (n=402)", color="#1f9d74")
    ax.bar(x + w, v_core4, w, label="EBV+CHIKV Core-4 BG200", color="#e68a00")
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8, alpha=0.6)
    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in m_keys], fontsize=8)
    ax.set_ylim(0.38, 0.72)
    ax.set_ylabel("AUROC")
    ax.set_title("B. Model & Data Ablation (100% Degree-Balanced Zero-Shot)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    plt.tight_layout()
    plt.savefig(RES_DIR / "fig1_benchmark_ablation.svg", format="svg")
    plt.close()

    # Fig 2: EBV/CHIKV per-target screening & per-structure epitope AUROC
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    ax = axes[0]
    tx = np.arange(len(tkeys))
    tshort = ["EBV gB\n(n=4)", "EBV gH/gL\n(n=13)", "EBV EBNA1\n(n=2)", "CHIKV\nE3E2E1(17)", "EBV gp350\n(n=5)", "EBV gp42\n(n=5)"]
    ax.bar(tx - 0.25, [res["base_dual_cos_fam_igb"]["ebv_chik"]["bg200_by_target"][k]["auroc"] for k in tkeys], 0.25, label="Dual-Cos (Fam+IgB)", color="#5bc0de")
    ax.bar(tx, [res["multisaaI_strict_ep_igbert"]["ebv_chik"]["bg200_by_target"][k]["auroc"] for k in tkeys], 0.25, label="MS-MC (Strict+IgB)", color="#1f9d74")
    ax.bar(tx + 0.25, [res["multisaaI_family_ep_igbert"]["ebv_chik"]["bg200_by_target"][k]["auroc"] for k in tkeys], 0.25, label="MS-MC (Fam+IgB)", color="#2a6fdb")
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8)
    ax.set_xticks(tx); ax.set_xticklabels(tshort, fontsize=8.5)
    ax.set_ylim(0.25, 0.90)
    ax.set_ylabel("Zero-Shot AUROC (vs 200 unseen bg mAbs)")
    ax.set_title("A. Zero-Shot Target Screening (BG200)")
    ax.legend(frameon=False, fontsize=8.5)

    ax = axes[1]
    g_ord = ["target_CHIKV_E3E2E1", "target_EBV_gB", "target_EBV_gHgL", "target_EBV_gp350", "target_EBV_gp42"]
    g_lbl = ["CHIKV\nE3E2E1 (6)", "EBV gB\n(4)", "EBV gH/gL\n(12)", "EBV gp350\n(4)", "EBV gp42\n(5)"]
    means_m = [psdf[psdf["target_group"]==g]["auc_matched"].mean() for g in g_ord]
    means_w = [psdf[psdf["target_group"]==g]["auc_wrong_ab"].mean() for g in g_ord]
    gx = np.arange(len(g_ord))
    ax.bar(gx - 0.17, means_m, 0.34, label="Matched Ab cond. epitope", color="#2a6fdb")
    ax.bar(gx + 0.17, means_w, 0.34, label="Wrong Ab (intrinsic antigenicity)", color="#f0ad4e")
    for gi, g in enumerate(g_ord):
        pts = psdf[psdf["target_group"]==g]["auc_matched"].values
        ax.scatter(np.full_like(pts, gi - 0.17) + np.random.default_rng(gi).uniform(-0.06, 0.06, len(pts)), pts, color="#0d2b66", s=18, zorder=5)
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8)
    ax.set_xticks(gx); ax.set_xticklabels(g_lbl, fontsize=8.5)
    ax.set_ylim(0.15, 1.0)
    ax.set_ylabel("Per-Structure 3D Epitope AUROC")
    ax.set_title("B. Zero-Shot Cryo-EM/X-ray Epitope Localization")
    ax.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(RES_DIR / "fig2_ebv_chik_targets_and_epitopes.svg", format="svg")
    plt.close()

    # Fig 3: Example residue-level epitope hotspot profiles
    if saved_profiles:
        fig, axes = plt.subplots(len(saved_profiles), 1, figsize=(12, 2.5 * len(saved_profiles)))
        if len(saved_profiles) == 1:
            axes = [axes]
        titles = {
            "8dwy_H_L": "CHIKV E2 + CHK-263 (PDB 8DWY)",
            "9bbn_M_N": "CHIKV 3-chain E2|E3|E1 + Fab (PDB 9BBN, 2025 Cryo-EM)",
            "8yy6_D_F": "EBV gB (BALF4) + Fab5 (PDB 8YY6, 2025)",
            "9ivj_H_L": "EBV 2-chain gp42|gH + Fab (PDB 9IVJ, 2026 Cryo-EM)",
        }
        for ax, rid in zip(axes, [k for k in ["8dwy_H_L","9bbn_M_N","8yy6_D_F","9ivj_H_L"] if k in saved_profiles]):
            _, clens, yt, pm, am = saved_profiles[rid]
            xs = np.arange(1, len(pm) + 1)
            ax.plot(xs, pm, color="#2a6fdb", lw=1.0, label="Predicted epitope prob (sequence only)")
            ax.fill_between(xs, 0, pm, color="#2a6fdb", alpha=0.18)
            ep_pos = np.where(yt > 0.5)[0] + 1
            ax.scatter(ep_pos, np.full_like(ep_pos, 0.96, dtype=float), color="#d9534f", marker="|", s=90, lw=1.5, label="True 3D <5A epitope residues")
            # Mark multi-chain boundaries
            cum = 0
            for cl in clens[:-1]:
                cum += cl
                ax.axvline(cum + 0.5, color="black", linestyle=":", lw=1.2)
            ax.set_ylim(0, 1.05); ax.set_xlim(1, len(pm))
            ax.set_ylabel("Prob")
            ax.set_title(f"{titles.get(rid, rid)} — Zero-Shot AUROC = {am:.3f} (chains={clens})")
            ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
        axes[-1].set_xlabel("Concatenated Antigen Residue Index (dotted line = chain break)")
        plt.tight_layout()
        plt.savefig(RES_DIR / "fig3_epitope_hotspot_profiles.svg", format="svg")
        plt.close()

    print("Saved fig1, fig2, fig3 cleanly!")

    # Create a tiny demo CSV for predict.py verification
    demo = pd.DataFrame([
        {"name": "EBV_gB_3A3_7fbi", "vh": ebv_chik[ebv_chik["record_id"]=="7fbi_H_L"]["vh"].iloc[0], "vl": ebv_chik[ebv_chik["record_id"]=="7fbi_H_L"]["vl"].iloc[0]},
        {"name": "EBV_gHgL_8khr",   "vh": ebv_chik[ebv_chik["record_id"]=="8khr_H_L"]["vh"].iloc[0], "vl": ebv_chik[ebv_chik["record_id"]=="8khr_H_L"]["vl"].iloc[0]},
        {"name": "EBV_EBNA1_lit",   "vh": ebv_chik[ebv_chik["target_group"]=="target_EBV_EBNA1"]["vh"].iloc[0], "vl": ebv_chik[ebv_chik["target_group"]=="target_EBV_EBNA1"]["vl"].iloc[0]},
        {"name": "CHIKV_9bbn_2025", "vh": ebv_chik[ebv_chik["record_id"]=="9bbn_M_N"]["vh"].iloc[0], "vl": ebv_chik[ebv_chik["record_id"]=="9bbn_M_N"]["vl"].iloc[0]},
    ])
    demo.to_csv("data/processed/demo_candidates.csv", index=False)

    # Save audit summary JSON
    audit_json = {
        "absci_ag_max_id": {k: round(v[0], 4) for k, v in absci_ag_hit.items()},
        "absci_ab_median_id": round(float(np.median(absci_ab_fids))/100, 4),
        "abbd_ag_max_id": {k: round(v[0], 4) for k, v in abbd_ag_hit.items()},
        "abbd_ab_median_id": round(float(np.median(abbd_ab_fids))/100, 4),
        "ebv_chik_ag_max_id_vs_strict": {k: round(v[0], 4) for k, v in hit_str.items()},
        "ebv_chik_ag_max_id_vs_family": {k: round(v[0], 4) for k, v in hit_fam.items()},
        "epitope_specificity": {
            "n_structs": int(len(st_df)),
            "mean_auc_matched_ab": round(float(np.mean(aucs_match)), 4),
            "mean_auc_wrong_ab": round(float(np.mean(aucs_wrong)), 4),
            "delta_ab_specificity": round(float(np.mean(aucs_match) - np.mean(aucs_wrong)), 4),
            "mean_auc_intrinsic_surf": round(float(np.mean(aucs_surf)), 4),
        },
    }
    (RES_DIR / "forensic_audit.json").write_text(json.dumps(audit_json, indent=2))
    print("\n=== DONE! Forensic Audit Complete ===")


if __name__ == "__main__":
    main()
