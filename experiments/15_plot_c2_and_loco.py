"""
Generate publication-quality summary figures:
  - results/fig6_loco_fewshot_overfitting.svg  (from results/loco_fewshot_results.json)
  - results/fig7_boltz2_c1_vs_c2_templates.svg (from results/boltz2_stage2_results.csv, boltz2_c2_results.csv, boltz2_c1_with_gfp_decoy.csv)
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "path"
import numpy as np
import pandas as pd

RES_DIR = Path("results")


def plot_fig6():
    p = RES_DIR / "loco_fewshot_results.json"
    if not p.exists():
        print("[SKIP] fig6: missing", p)
        return
    d = json.loads(p.read_text())

    strat_order = [
        ("zero_shot_dual",        "Zero-shot\nDual v3"),
        ("proto_max_cos",         "Proto Max-Cos\n(0-param)"),
        ("l2_linear_probe",       "L2 Linear Probe\n(C=0.02, frozen)"),
        ("naive_target_only",     "Naive Fine-Tune\n(target-only)"),
        ("replay_dual_w5",        "Replay Dual\n(full, w=5)"),
        ("replay_dual_head_only", "Replay Dual\n(head-only)"),
    ]
    strat_keys = [k for k, _ in strat_order]
    strat_lbls = [lbl for _, lbl in strat_order]

    targets = [
        ("EBV_gB",          "EBV gB\n(n=4)"),
        ("EBV_gH_gL",       "EBV gH/gL\n(n=13)"),
        ("EBV_EBNA1_noGAr", "EBNA1\n(n=2)"),
        ("CHIKV_E3_E2_E1",  "CHIKV\n(n=17)"),
        ("EBV_gp350",       "gp350\n(n=5)"),
        ("EBV_gp42",        "gp42\n(n=5)"),
    ]

    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.2), gridspec_kw={"width_ratios": [1.18, 1.32, 0.95]})
    fig.patch.set_facecolor("white")

    # Panel A: Aggregate AUROCs
    ax = axes[0]
    x = np.arange(len(strat_keys))
    w = 0.255
    core4 = [d[k]["core4_bg200"] for k in strat_keys]
    all6 = [d[k]["all6_bg200"] for k in strat_keys]
    xvir = [d[k]["mean_xvir_specificity"] for k in strat_keys]

    b1 = ax.bar(x - w, core4, w, label="Core-4 BG200", color="#2563eb", edgecolor="white", linewidth=0.5)
    b2 = ax.bar(x,     all6,  w, label="All-6 BG200",  color="#0d9488", edgecolor="white", linewidth=0.5)
    b3 = ax.bar(x + w, xvir,  w, label="Cross-Viral Spec. (XVir)", color="#d97706", edgecolor="white", linewidth=0.5)
    ax.axhline(core4[0], color="#2563eb", ls="--", lw=0.9, alpha=0.55)
    ax.axhline(xvir[0],  color="#d97706", ls=":",  lw=0.9, alpha=0.55)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(strat_lbls, fontsize=7.8, rotation=18, ha="right")
    ax.set_ylim(0.48, 0.725)
    ax.set_ylabel("Mean AUROC (5-fold ab_clu85 LOCO)")
    ax.set_title("A. Few-Shot Aggregate Performance\n(Strict Clonotype-Grouped 5-Fold CV)", fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Per-target heatmap (value + delta vs zero-shot)
    ax = axes[1]
    mat = np.array([[d[sk]["bg200_by_target"][tk] for tk, _ in targets] for sk in strat_keys])
    zs = mat[0:1, :]
    dmat = mat - zs
    xe = np.arange(mat.shape[1] + 1) - 0.5
    ye = np.arange(mat.shape[0] + 1) - 0.5
    im = ax.pcolormesh(xe, ye, mat, cmap="YlGnBu", vmin=0.30, vmax=0.98, shading="flat", edgecolors="white", linewidth=0.4)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(len(targets)))
    ax.set_xticklabels([tl for _, tl in targets], fontsize=8.3)
    ax.set_yticks(np.arange(len(strat_keys)))
    ax.set_yticklabels([lbl.replace("\n", " ") for lbl in strat_lbls], fontsize=8.1)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            dv = dmat[i, j]
            txt = f"{val:.3f}" if i == 0 else f"{val:.3f}\n({dv:+.3f})"
            tc = "white" if val > 0.72 else "#111827"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.2, color=tc, fontweight="bold" if i in (0, 2, 5) else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label("BG200 AUROC", fontsize=8.5)
    ax.set_title("B. Per-Target BG200 AUROC (Δ vs Zero-Shot)\nNote: EBV gH/gL drops slightly (diverse epitopes)", fontweight="bold", pad=10)

    # Panel C: Catastrophic forgetting check on frozen TestC3
    ax = axes[2]
    c3_items = [
        ("Zero-shot\nDual v3",           d["zero_shot_dual"]["test_c3"],        "#64748b"),
        ("Naive FT\n(target-only)",      d["naive_target_only"]["test_c3"],     "#dc2626"),
        ("Replay\n(full, w=5)",          d["replay_dual_w5"]["test_c3"],        "#0d9488"),
        ("Replay\n(head-only)",          d["replay_dual_head_only"]["test_c3"], "#2563eb"),
        ("v3_prod_dual\n(all 46 pos)",   d.get("v3_prod_dual_test_c3", 0.5890), "#16a34a"),
    ]
    c_lbls = [it[0] for it in c3_items]
    c_vals = [it[1] for it in c3_items]
    c_cols = [it[2] for it in c3_items]
    base_c3 = c_vals[0]
    xc = np.arange(len(c3_items))
    bars = ax.bar(xc, c_vals, width=0.62, color=c_cols, edgecolor="white", linewidth=0.7)
    ax.axhline(base_c3, color="#475569", ls="--", lw=1.0, alpha=0.7)
    for bar, v in zip(bars, c_vals):
        dv = v - base_c3
        label = f"{v:.4f}" if abs(dv) < 1e-6 else f"{v:.4f}\n({dv:+.4f})"
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.0018, label, ha="center", va="bottom",
                fontsize=7.3, fontweight="bold", color="#b91c1c" if dv < -0.015 else "#111827")
    ax.set_xticks(xc)
    ax.set_xticklabels(c_lbls, fontsize=7.8, rotation=16, ha="right")
    ax.set_ylim(0.535, 0.612)
    ax.set_ylabel("General Unseen-Family TestC3 AUROC (n=1,166)")
    ax.set_title("C. Catastrophic Forgetting Audit\n(Frozen Strict C3 Test Set)", fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Strict 5-Fold Clonotype-Grouped (ab_clu85) Few-Shot Adaptation & Overfitting Audit (46 Public EBV/CHIKV Abs)",
                 fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = RES_DIR / "fig6_loco_fewshot_overfitting.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size // 1024} KB)")


def plot_fig7():
    p_c1 = RES_DIR / "boltz2_c1_with_gfp_decoy.csv"
    p_c2 = RES_DIR / "boltz2_c2_results.csv"
    p_sum = RES_DIR / "boltz2_c2_summary.json"
    if not (p_c1.exists() and p_c2.exists() and p_sum.exists()):
        print("[SKIP] fig7: missing C2 outputs yet")
        return
    c1 = pd.read_csv(p_c1)
    c2 = pd.read_csv(p_c2)
    summ = json.loads(p_sum.read_text())

    plt.rcParams.update({"font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), gridspec_kw={"width_ratios": [1.15, 1.18, 1.07]})
    fig.patch.set_facecolor("white")

    # Panel A: Per-panel AUROC (C1 raw vs C2 raw best vs C2 ΔGFP vs C1 ΔGFP)
    ax = axes[0]
    panels = [
        ("EBV_gB_tpl",       "EBV gB\n(n=8, +3FVC)"),
        ("EBV_gHgLgp42_tpl", "EBV gH/gL/gp42\n(n=6, +5T1D)"),
        ("CHIKV_E3E2E1_tpl", "CHIKV E3-E2-E1\n(n=6, +3N42)"),
    ]
    x = np.arange(len(panels) + 1)
    w = 0.21
    v_c1   = [summ[k]["c1_raw"] for k, _ in panels] + [summ.get("EBV_EBNA1_c1", {}).get("c1_raw", np.nan)]
    v_c1d  = [summ[k]["c1_dgfp"] for k, _ in panels] + [summ.get("EBV_EBNA1_c1", {}).get("c1_dgfp", np.nan)]
    v_c2   = [summ[k]["c2_best"] for k, _ in panels] + [np.nan]
    v_c2d  = [summ[k]["c2_dgfp_best"] for k, _ in panels] + [np.nan]

    b1 = ax.bar(x - 1.5*w, np.nan_to_num(v_c1, nan=0),  w, label="C1 Raw ipTM (no tpl)", color="#94a3b8")
    b2 = ax.bar(x - 0.5*w, np.nan_to_num(v_c1d, nan=0), w, label="C1 ΔipTM (vs GFP)",    color="#64748b", hatch="//", edgecolor="white")
    b3 = ax.bar(x + 0.5*w, np.nan_to_num(v_c2, nan=0),  w, label="C2 Raw ipTM (apo tpl)", color="#2563eb")
    b4 = ax.bar(x + 1.5*w, np.nan_to_num(v_c2d, nan=0), w, label="C2 ΔipTM (vs GFP)",     color="#0d9488", hatch="//", edgecolor="white")
    for bars, raw_vals in ((b1, v_c1), (b2, v_c1d), (b3, v_c2), (b4, v_c2d)):
        for bar, rv in zip(bars, raw_vals):
            if np.isnan(rv):
                bar.set_visible(False)
                continue
            ax.text(bar.get_x() + bar.get_width()/2, rv + 0.015, f"{rv:.2f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.axhline(0.5, color="#dc2626", ls="--", lw=0.9, alpha=0.55)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in panels] + ["EBNA1 DBD\n(n=4, C1 only)"], fontsize=8.1)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Per-Panel AUROC")
    ax.set_title("A. Stage-2 Boltz-2 AUROC: C1 vs C2\n(Apo Templates + Complete Subunits + ΔGFP)", fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7.3, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Scatter of C2 target ipTM vs GFP decoy ipTM (diagonal = ΔipTM 0)
    ax = axes[1]
    viral = c2[c2["panel"] != "DECOY_GFP"].copy()
    ebna = c1[c1["panel"] == "EBV_EBNA1"].copy()
    pmark = {"EBV_gB_tpl": "o", "EBV_gHgLgp42_tpl": "s", "CHIKV_E3E2E1_tpl": "^"}
    for pnl, mk in pmark.items():
        sub = viral[viral["panel"] == pnl]
        pos = sub[sub["label"] == 1]
        neg = sub[sub["label"] == 0]
        ax.scatter(pos["gfp_decoy_iptm"], pos["ab_ag_iptm_best"], marker=mk, s=75, c="#16a34a", edgecolor="#064e3b", lw=0.9, alpha=0.9, label=f"{pnl.replace('_tpl','')} (+)")
        ax.scatter(neg["gfp_decoy_iptm"], neg["ab_ag_iptm_best"], marker=mk, s=70, c="#ef4444", edgecolor="#7f1d1d", lw=0.9, alpha=0.85, label=f"{pnl.replace('_tpl','')} (−)")
    # Highlight C1 EBNA1 points as diamonds
    if len(ebna):
        ep, en = ebna[ebna["label"]==1], ebna[ebna["label"]==0]
        ax.scatter(ep["gfp_decoy_iptm"], ep["ab_ag_iptm_best"], marker="D", s=65, c="#0284c7", edgecolor="#0c4a6e", lw=0.9, label="EBNA1 C1 (+)")
        ax.scatter(en["gfp_decoy_iptm"], en["ab_ag_iptm_best"], marker="D", s=65, c="#f97316", edgecolor="#7c2d12", lw=0.9, label="EBNA1 C1 (−)")
    lo, hi = 0.05, 1.02
    ax.plot([lo, hi], [lo, hi], ls="--", color="#475569", lw=1.0, label="ΔipTM = 0")
    # Annotate key points
    for r in viral.itertuples():
        if r.ab_ag_iptm_best >= 0.72 or (r.label == 1 and r.delta_iptm_gfp >= 0.20) or r.ab_key == "8yy6_Fab5":
            ax.annotate(f"{r.ab_key.split('_')[0]}", (r.gfp_decoy_iptm, r.ab_ag_iptm_best),
                        textcoords="offset points", xytext=(4, 3), fontsize=6.6, alpha=0.85)
    for r in ebna.itertuples():
        if r.ab_ag_iptm_best >= 0.80:
            ax.annotate(f"{r.ab_key.split('_')[0]}(E)", (r.gfp_decoy_iptm, r.ab_ag_iptm_best),
                        textcoords="offset points", xytext=(4, -9), fontsize=6.6, color="#9a3412")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("Universal GFP Decoy (1EMA) Ab↔Ag ipTM (stickiness)")
    ax.set_ylabel("Target Viral Complex Ab↔Ag ipTM (best of 4)")
    ax.set_title("B. Target ipTM vs GFP Decoy ipTM\n(Above dashed line: ΔipTM > 0)", fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Positive cryo-EM 5Å Epitope F1 & Complex ipDE comparison (C1 vs C2)
    ax = axes[2]
    pos_c2 = viral[viral["label"] == 1].copy()
    c1_pos = c1[(c1["label"] == 1) & (c1["panel"] != "EBV_EBNA1")].set_index("ab_key")
    keys = pos_c2["ab_key"].tolist()
    f1_c1 = [float(c1_pos.loc[k, "ep_f1_5A"]) if (k in c1_pos.index and pd.notna(c1_pos.loc[k, "ep_f1_5A"])) else 0.0 for k in keys]
    f1_c2 = [float(v) if pd.notna(v) else 0.0 for v in pos_c2["ep_f1_5A"].tolist()]
    y = np.arange(len(keys))
    h = 0.36
    ax.barh(y + h/2, f1_c1, h, label="C1 (no template)", color="#94a3b8")
    ax.barh(y - h/2, f1_c2, h, label="C2 (apo tpl + full complex)", color="#2563eb")
    for yi, v1, v2, tp2 in zip(y, f1_c1, f1_c2, pos_c2["ep_tp"].fillna("").tolist()):
        if v1 > 0:
            ax.text(v1 + 0.015, yi + h/2, f"{v1:.2f}", va="center", fontsize=6.8, color="#475569")
        lbl2 = f"{v2:.2f} ({tp2})" if tp2 else f"{v2:.2f}"
        ax.text(v2 + 0.015, yi - h/2, lbl2, va="center", fontsize=6.8, color="#1e3a8a", fontweight="bold" if v2 > v1 + 0.05 else "normal")
    short_lbls = [f"{r.ab_key}\n[{r.panel.replace('_tpl','').replace('EBV_','').replace('CHIKV_','')}]" for r in pos_c2.itertuples()]
    ax.set_yticks(y)
    ax.set_yticklabels(short_lbls, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("3D <5 Å Cryo-EM Epitope Contact F1")
    ax.set_title("C. Exact 3D Epitope Recovery (Positives)\nC1 vs C2 (diffusion_samples=4)", fontweight="bold", pad=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Subtitle with ipDE & overall stats
    ov = summ.get("C2_OVERALL_20", {})
    ipde_txt = " | ".join(
        f"{p.replace('_tpl','')}: ipDE {summ[p]['c1_mean_ipde']:.1f}→{summ[p]['c2_mean_ipde']:.1f}"
        for p, _ in panels if p in summ
    )
    fig.suptitle(
        f"Boltz-2.2.1 Stage-2 Benchmark: C1 vs C2 (Overall n=20 raw={ov.get('raw_best',0):.3f}, post={ov.get('post_only',0):.3f}, ΔGFP={ov.get('delta_gfp_best',0):.3f})  |  {ipde_txt}",
        fontsize=10.7, fontweight="bold", y=0.99
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = RES_DIR / "fig7_boltz2_c1_vs_c2_templates.svg"
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size // 1024} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig6", action="store_true")
    ap.add_argument("--fig7", action="store_true")
    args = ap.parse_args()
    if not (args.fig6 or args.fig7):
        args.fig6 = args.fig7 = True
    if args.fig6:
        plot_fig6()
    if args.fig7:
        plot_fig7()


if __name__ == "__main__":
    main()
