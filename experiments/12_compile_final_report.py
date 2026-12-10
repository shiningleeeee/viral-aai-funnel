"""
Step 6: Compare Stage-1 (v2 & v3 sequence models) directly against Stage-2 (Boltz-2.2.1 3D co-folding)
on the exact same 24-complex EBV & CHIKV panel, compute post-cutoff-only metrics, and save publication
summary figures fig4_v2_vs_v3_progression.svg and fig5_stage1_vs_stage2_boltz2.svg.
"""
import json
import sys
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
from models_v3 import MultiSAAIMCv3, CDRDualEncoderV3
from importlib.machinery import SourceFileLoader

RES_DIR = Path("results")
DATA_DIR = Path("data/processed")
CKPT_DIR = Path("checkpoints")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def score_panel_with_v3(bz_df: pd.DataFrame):
    """Score the exact 24 Boltz-2 complexes using cached v3 embeddings for apples-to-apples AUROC."""
    t3 = SourceFileLoader("t3", "src/10_train_eval_v3.py").load_module()
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())
    panel_to_ref = {
        "EBV_gB": refs["EBV_gB"],
        "EBV_gHgL": refs["EBV_gH_gL"],
        "CHIKV_E2E1": refs["CHIKV_E2_E1"],
        "EBV_EBNA1": refs["EBV_EBNA1_DBD"],
    }
    mf = pd.read_csv("boltz_bench/manifest.csv")
    ab_seq_map = {r.job_id: (r.vh, r.vl) for r in mf.itertuples()}

    vh_esm = t3.FlatEmbStore("vh_esm2_v3", True)
    vl_esm = t3.FlatEmbStore("vl_esm2_v3", True)
    ag_esm = t3.FlatEmbStore("ag_esm2_v3", True)
    pair_igb = t3.PairedIgBertStore("pair_igbert_v3", True)
    bio = t3.BioCache()
    vh_cdr = t3.precompute_esm_cdr_means(vh_esm, True)
    vl_cdr = t3.precompute_esm_cdr_means(vl_esm, False)
    col = t3.make_collate_v3(vh_esm, vl_esm, ag_esm, pair_igb, bio, use_igbert=True)

    items = []
    for r in bz_df.itertuples():
        jid = f"{r.panel}__{r.ab_name}"
        vh, vl = ab_seq_map[jid]
        ag_s = panel_to_ref[r.panel]
        items.append((vh, vl, ag_s, "", 0, float(r.label), 1.0, r.panel, 0))

    # Load 3-seed MultiSAAI-MC v3
    ms_ps = []
    for cp in sorted(CKPT_DIR.glob("v3_msmc_fam_full_seed*.pt")):
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        m = MultiSAAIMCv3(cfg["d_ab_in"], cfg["d_ag_in"], cfg["d_model"], cfg["d_k"], cfg["n_glimpses"], cfg["dropout"]).to(DEVICE)
        m.load_state_dict(ck["state_dict"]); m.eval()
        p, _, _, _, _ = t3.predict_v3(m, items, col, 32, False)
        ms_ps.append(p)
    p_msmc = np.mean(ms_ps, axis=0) if ms_ps else np.full(len(items), 0.5)

    # Load 5-seed CDR-DualEncoder v3 (+exp)
    def get_ag_v(s):
        cs = s.split("|"); ws = np.array([len(c) for c in cs], np.float32)
        return (np.stack([ag_esm.get_mean(c).astype(np.float32) for c in cs]) * ws[:, None]).sum(0) / ws.sum()
    Xab, Xag = [], []
    for x in items:
        vh, vl, ag_s = x[0], x[1], x[2]
        hi, li = vh_esm.seq_to_i[vh], vl_esm.seq_to_i[vl]
        pp = pair_igb.get_pooled(vh, vl).astype(np.float32)
        Xab.append(np.concatenate([
            vh_esm.means[hi].astype(np.float32), vl_esm.means[li].astype(np.float32),
            vh_cdr[hi].astype(np.float32), vl_cdr[li].astype(np.float32),
            pp[0], pp[2], pp[1], pp[3],
        ]))
        Xag.append(get_ag_v(ag_s))
    Xab_t = torch.from_numpy(np.stack(Xab)).to(DEVICE)
    Xag_t = torch.from_numpy(np.stack(Xag)).to(DEVICE)

    du_ps = []
    for cp in sorted(CKPT_DIR.glob("v3_dual_cdr_exp_seed*.pt")):
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=320, dropout=0.45).to(DEVICE)
        m.load_state_dict(ck["state_dict"]); m.eval()
        with torch.inference_mode():
            du_ps.append(torch.sigmoid(m(Xab_t, Xag_t)[0]).cpu().numpy())
    p_dual = np.mean(du_ps, axis=0) if du_ps else np.full(len(items), 0.5)

    bz_df = bz_df.copy()
    bz_df["v3_msmc_prob"] = np.round(p_msmc, 4)
    bz_df["v3_dual_prob"] = np.round(p_dual, 4)
    bz_df["v3_hybrid_prob"] = np.round(0.45 * p_msmc + 0.55 * p_dual, 4)
    return bz_df


def main():
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    v2 = json.loads((RES_DIR / "all_results.json").read_text())
    v3 = json.loads((RES_DIR / "v3_results.json").read_text())

    # ------------------------------------------------------------
    # Figure 4: v2 -> v3 progression + Epitope Specificity Wall Proof
    # ------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.8, 1.1]})
    ax = axes[0]
    models_plot = [
        ("Ab-only\nctrl", 0.5000, 0.5000, 0.4446, 0.4712),
        ("[v2] SAbDab\nonly (BCE)", v2["multisaaI_sabdab_only"]["test_bal"]["auroc"], v2["multisaaI_sabdab_only"]["test_sabdab_bal"]["auroc"], v2["multisaaI_sabdab_only"]["ebv_chik"]["bg200_core4_auroc"], v2["multisaaI_sabdab_only"]["true_neg"]["absci_by_target_auroc"]["chi3l2"]),
        ("[v2] Dual-Cos\n(Fam+IgB)", v2["base_dual_cos_fam_igb"]["test_bal"]["auroc"], v2["base_dual_cos_fam_igb"]["test_sabdab_bal"]["auroc"], v2["base_dual_cos_fam_igb"]["ebv_chik"]["bg200_core4_auroc"], v2["base_dual_cos_fam_igb"]["true_neg"]["absci_by_target_auroc"]["chi3l2"]),
        ("[v2] MS-MC\n(Fam+IgB)", v2["multisaaI_family_ep_igbert"]["test_bal"]["auroc"], v2["multisaaI_family_ep_igbert"]["test_sabdab_bal"]["auroc"], v2["multisaaI_family_ep_igbert"]["ebv_chik"]["bg200_core4_auroc"], v2["multisaaI_family_ep_igbert"]["true_neg"]["absci_by_target_auroc"]["chi3l2"]),
        ("[v3] Dual-CDR\n(5-seed+Exp)", v3["v3_dual_paired_igb_cdr_exp"]["test_bal"]["auroc"], v3["v3_dual_paired_igb_cdr_exp"]["test_sabdab_bal"]["auroc"], v3["v3_dual_paired_igb_cdr_exp"]["bg200_core4"], v3["v3_dual_paired_igb_cdr_exp"]["absci_by_target"]["chi3l2"]),
        ("[v3] MS-MC\n(3-seed+AC)", v3["v3_msmc_fam_full_3seed"]["test_bal"]["auroc"], v3["v3_msmc_fam_full_3seed"]["test_sabdab_bal"]["auroc"], v3["v3_msmc_fam_full_3seed"]["bg200_core4"], v3["v3_msmc_fam_full_3seed"]["absci_by_target"]["chi3l2"]),
        ("[v3] Hybrid\nEnsemble", v3["v3_hybrid_ensemble"]["test_bal"]["auroc"], v3["v3_hybrid_ensemble"]["test_sabdab_bal"]["auroc"], v3["v3_hybrid_ensemble"]["bg200_core4"], v3["v3_hybrid_ensemble"]["absci_by_target"]["chi3l2"]),
    ]
    x = np.arange(len(models_plot))
    w = 0.20
    ax.bar(x - 1.5*w, [m[1] for m in models_plot], w, label="General C3 Test (n=1,166)", color="#2a6fdb")
    ax.bar(x - 0.5*w, [m[2] for m in models_plot], w, label="SAbDab Struct C3 (n=402)", color="#1f9d74")
    ax.bar(x + 0.5*w, [m[3] for m in models_plot], w, label="EBV+CHIKV Core-4 BG200", color="#e68a00")
    ax.bar(x + 1.5*w, [m[4] for m in models_plot], w, label="AbSci chi3l2 (0% id SPR/FACS)", color="#8e44ad")
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([m[0] for m in models_plot], fontsize=8)
    ax.set_ylim(0.32, 1.00)
    ax.set_ylabel("Zero-Shot AUROC")
    ax.set_title("A. Stage-1 Sequence Progression (v2 -> v3, Frozen C3 Splits)")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    ax = axes[1]
    aud = v3["v3_msmc_fam_full_3seed"]["ep_spec_audit"]
    cats = ["SAbDab C3\nUnseen (n=199)", "EBV/CHIKV\nCryo-EM (n=31)"]
    xm = np.arange(2)
    m_vals = [aud["sabdab_c3_unseen"]["spec_matched"], aud["ebv_chik_33"]["spec_matched"]]
    w_vals = [aud["sabdab_c3_unseen"]["spec_wrong"], aud["ebv_chik_33"]["spec_wrong"]]
    i_vals = [aud["sabdab_c3_unseen"]["intrinsic"], aud["ebv_chik_33"]["intrinsic"]]
    ax.bar(xm - 0.25, m_vals, 0.25, label="s_specific (Matched Ab)", color="#2a6fdb")
    ax.bar(xm, w_vals, 0.25, label="s_specific (WRONG Ab)", color="#d9534f")
    ax.bar(xm + 0.25, i_vals, 0.25, label="s_intrinsic (Ag-only)", color="#f0ad4e")
    for gi in range(2):
        delta = m_vals[gi] - w_vals[gi]
        ax.text(gi, max(m_vals[gi], w_vals[gi], i_vals[gi]) + 0.015, f"Δ = {delta:+.4f}", ha="center", fontweight="bold", fontsize=9, color="#b52b27")
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8)
    ax.set_xticks(xm); ax.set_xticklabels(cats, fontsize=9)
    ax.set_ylim(0.42, 0.78)
    ax.set_ylabel("Mean Per-Structure 3D Epitope AUROC")
    ax.set_title("B. 1D Sequence Epitope Specificity Wall\n(Even w/ 1,828 Diff-Epitope Pairs)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(RES_DIR / "fig4_v2_vs_v3_progression.svg", format="svg")
    plt.close()

    # ------------------------------------------------------------
    # Figure 5: Stage-1 (v3 Sequence) vs Stage-2 (Boltz-2.2.1 3D Co-Folding)
    # ------------------------------------------------------------
    bz_path = RES_DIR / "boltz2_stage2_results.csv"
    if not bz_path.exists():
        print("No boltz2_stage2_results.csv found; skipping fig5.")
        return

    bz = pd.read_csv(bz_path)
    bz = score_panel_with_v3(bz)
    bz.to_csv(RES_DIR / "stage1_vs_stage2_24panel.csv", index=False)

    print("\n=== DIRECT APPLES-TO-APPLES ON THE 24-COMPLEX EBV/CHIKV PANEL ===")
    panels = ["EBV_gB", "EBV_gHgL", "CHIKV_E2E1", "EBV_EBNA1"]
    comp_rows = []
    for pnl in panels:
        g = bz[bz["panel"] == pnl]
        if len(g) == 0 or g["label"].nunique() < 2: continue
        gp = g[(g["label"] == 0) | (~g["cutoff_status"].str.startswith("pre_"))]
        row = {
            "panel": pnl, "n": len(g),
            "s1_hybrid_auc": round(float(roc_auc_score(g["label"], g["v3_hybrid_prob"])), 4),
            "s1_msmc_auc": round(float(roc_auc_score(g["label"], g["v3_msmc_prob"])), 4),
            "s1_dual_auc": round(float(roc_auc_score(g["label"], g["v3_dual_prob"])), 4),
            "bz_ab_ag_iptm_all": round(float(roc_auc_score(g["label"], g["ab_ag_iptm_best"])), 4),
            "bz_ab_ag_iptm_post": round(float(roc_auc_score(gp["label"], gp["ab_ag_iptm_best"])), 4) if gp["label"].nunique()==2 else np.nan,
            "bz_global_iptm_naive": round(float(roc_auc_score(g["label"], g["global_iptm"])), 4),
            "bz_neg_ipde": round(float(roc_auc_score(g["label"], -g["complex_ipde"])), 4),
            "pos_mean_iptm": round(float(g[g["label"]==1]["ab_ag_iptm_best"].mean()), 3),
            "neg_mean_iptm": round(float(g[g["label"]==0]["ab_ag_iptm_best"].mean()), 3),
        }
        comp_rows.append(row)
    cdf = pd.DataFrame(comp_rows)
    print(cdf.to_string(index=False))

    # Overall across all 24 (and post-cutoff only!)
    gp_all = bz[(bz["label"]==0) | (~bz["cutoff_status"].str.startswith("pre_"))]
    # Rank-normalized within panel combined score (0.2*Stage1 + 0.8*Boltz2)
    bz["comb_z"] = bz.groupby("panel")["ab_ag_iptm_best"].transform(lambda s: (s-s.mean())/(s.std()+1e-6)) * 0.75 + \
                   bz.groupby("panel")["v3_hybrid_prob"].transform(lambda s: (s-s.mean())/(s.std()+1e-6)) * 0.25
    print(f"\nOVERALL ({len(bz)} complexes): Stage-1 v3_hybrid={roc_auc_score(bz['label'], bz['v3_hybrid_prob']):.4f} | "
          f"Stage-2 Boltz-2 ab_ag_iptm={roc_auc_score(bz['label'], bz['ab_ag_iptm_best']):.4f} "
          f"(POST-CUTOFF ONLY n={len(gp_all)}: {roc_auc_score(gp_all['label'], gp_all['ab_ag_iptm_best']):.4f}) | "
          f"Naive global_iptm={roc_auc_score(bz['label'], bz['global_iptm']):.4f} | "
          f"Two-Stage Comb={roc_auc_score(bz['label'], bz['comb_z']):.4f}")

    # Plot Fig 5
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9), gridspec_kw={"width_ratios": [1.15, 1.35]})
    ax = axes[0]
    px = np.arange(len(cdf))
    w = 0.26
    ax.bar(px - w, cdf["s1_hybrid_auc"], w, label="Stage-1: v3 Seq Hybrid", color="#5bc0de")
    ax.bar(px, cdf["bz_ab_ag_iptm_all"], w, label="Stage-2: Boltz-2 Ab-Ag ipTM (all)", color="#2a6fdb")
    ax.bar(px + w, cdf["bz_ab_ag_iptm_post"].fillna(0), w, label="Stage-2: Boltz-2 (Post-cutoff only)", color="#1f9d74")
    ax.axhline(0.5, color="black", linestyle="--", lw=0.8)
    ax.set_xticks(px); ax.set_xticklabels(cdf["panel"].tolist(), fontsize=9)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Panel AUROC (vs hard cross-viral negs)")
    ax.set_title("A. Stage-1 Sequence vs Stage-2 Boltz-2.2.1 (24-Complex Panel)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    for i, r in cdf.iterrows():
        ax.text(i - w, r["s1_hybrid_auc"]+0.02, f"{r['s1_hybrid_auc']:.2f}", ha="center", fontsize=7.5)
        ax.text(i, r["bz_ab_ag_iptm_all"]+0.02, f"{r['bz_ab_ag_iptm_all']:.2f}", ha="center", fontsize=7.5, fontweight="bold")
        if not np.isnan(r["bz_ab_ag_iptm_post"]):
            ax.text(i + w, r["bz_ab_ag_iptm_post"]+0.02, f"{r['bz_ab_ag_iptm_post']:.2f}", ha="center", fontsize=7.5)

    ax = axes[1]
    for pi, pnl in enumerate(panels):
        g = bz[bz["panel"] == pnl]
        neg = g[g["label"] == 0]
        pos_post = g[(g["label"] == 1) & (~g["cutoff_status"].str.startswith("pre_"))]
        pos_pre = g[(g["label"] == 1) & (g["cutoff_status"].str.startswith("pre_"))]
        rng = np.random.default_rng(pi)
        ax.scatter(np.full(len(neg), pi) + rng.uniform(-0.14, 0.14, len(neg)), neg["ab_ag_iptm_best"], color="#888888", marker="x", s=65, lw=2, label="Hard neg (other virus mAb)" if pi==0 else "")
        ax.scatter(np.full(len(pos_post), pi) + rng.uniform(-0.14, 0.14, len(pos_post)), pos_post["ab_ag_iptm_best"], color="#1f9d74", edgecolor="black", s=95, zorder=5, label="True binder (Post-cutoff 2024-26 / lit)" if pi==0 else "")
        if len(pos_pre):
            ax.scatter(np.full(len(pos_pre), pi) + rng.uniform(-0.10, 0.10, len(pos_pre)), pos_pre["ab_ag_iptm_best"], color="#e68a00", marker="^", edgecolor="black", s=105, zorder=6, label="True binder (Pre-cutoff 2022)" if pi==0 else "")
        for r in g[g["label"] == 1].itertuples():
            short = r.ab_name.replace("pos_", "")
            f1_txt = f" (F1={r.ep_f1_5A:.2f})" if pd.notna(r.ep_f1_5A) and r.ep_f1_5A > 0 else ""
            ax.annotate(f"{short}{f1_txt}", (pi, r.ab_ag_iptm_best), xytext=(8, 2), textcoords="offset points", fontsize=7)
    ax.set_xticks(range(len(panels))); ax.set_xticklabels(panels, fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Boltz-2 Cross-Interface Ab↔Ag ipTM (excl. VH–VL)")
    ax.set_title("B. Per-Complex Boltz-2 Ab↔Ag ipTM & <5Å Epitope F1")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    plt.tight_layout()
    plt.savefig(RES_DIR / "fig5_stage1_vs_stage2_boltz2.svg", format="svg")
    plt.close()
    print("Saved fig4_v2_vs_v3_progression.svg & fig5_stage1_vs_stage2_boltz2.svg!")


if __name__ == "__main__":
    main()
