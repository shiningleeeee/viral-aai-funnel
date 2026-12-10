"""Generate final publication figures fig8 (C3a/C3b ablation & trimer) and fig9 (Grand n=52 bootstrap audit)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "path"
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RES = Path("results")
plt.rcParams.update({"font.size": 9.2, "axes.spines.top": False, "axes.spines.right": False})

# ===== FIG 8: C3a Decoupling + C3b CHIKV Homotrimer + GFP vs BSA =====
fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1), gridspec_kw={"width_ratios": [1.12, 1.15, 0.98]})
fig.patch.set_facecolor("white")

# Panel A: 3-way ablation on EBV gH/gL(/gp42) (n=6, 100% post-cutoff)
ax = axes[0]
modes = ["C1: gH|gL\n(no tpl)", "C3a: gH|gL|gp42\n(no tpl)", "C2: gH|gL|gp42\n(+5T1D apo tpl)"]
x = np.arange(3); w = 0.25
f1_8tnt = [0.778, 0.757, 0.595]  # best/oracle (note C2 is m3 oracle)
f1_9ivj = [0.000, 0.118, 0.634]  # best/oracle (C3a m3=0.12, C2 m0=0.634)
auc_raw = [0.889, 0.667, 0.667]
b1 = ax.bar(x - w, auc_raw, w, label="Panel Raw AUROC", color="#64748b")
b2 = ax.bar(x,     f1_8tnt, w, label="8tnt_2024 <5Å F1 (best-of-4)", color="#2563eb")
b3 = ax.bar(x + w, f1_9ivj, w, label="9ivj_2026 <5Å F1 (best-of-4)", color="#16a34a")
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
ax.annotate("C2: m3 oracle\n(m0=0.00)", (2, 0.595), textcoords="offset points", xytext=(-2, 18), ha="center", fontsize=6.4, color="#1e3a8a")
ax.annotate("4/4 models hit!\n(13/23 res)", (2+w, 0.634), textcoords="offset points", xytext=(0, 18), ha="center", fontsize=6.4, color="#14532d", fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(modes, fontsize=8.3)
ax.set_ylim(0, 1.12); ax.set_ylabel("Score (AUROC / Epitope F1)")
ax.set_title("A. Decoupling gp42 Subunit vs 5T1D Template\n(EBV gH/gL/gp42, 100% Post-Cutoff)", fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=7.4, loc="upper left"); ax.grid(axis="y", alpha=0.25)

# Panel B: CHIKV Monomer vs Truncated (E2[0:265])_3 Homotrimer (100% post-cutoff)
ax = axes[1]
cmodes = ["C1: E2|E1\nmonomer", "C2: E3|E2|E1\n+3N42 mono", "C3b: (E2[0:265])₃\nhomotrimer"]
xc = np.arange(3); w = 0.20
aucs_c = [0.444, 0.333, 0.778]
rec_9bbn = [1/16, 5/22, 1/11]
rec_9bhh = [0.0,  5/15, 8/10]
rec_9iw2 = [0.0,  0.0,  7/11]
bb1 = ax.bar(xc - 1.5*w, aucs_c,   w, label="Panel Raw AUROC", color="#0f172a")
bb2 = ax.bar(xc - 0.5*w, rec_9bbn, w, label="9bbn <5Å Recall (best-of-4)", color="#0284c7")
bb3 = ax.bar(xc + 0.5*w, rec_9bhh, w, label="9bhh <5Å Recall (D/E bridge!)", color="#d97706")
bb4 = ax.bar(xc + 1.5*w, rec_9iw2, w, label="9iw2 <5Å Recall (E2 dom-B!)", color="#16a34a")
for bars in (bb1, bb2, bb3, bb4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
ax.axhline(0.5, color="#dc2626", ls="--", lw=0.8, alpha=0.5)
ax.set_xticks(xc); ax.set_xticklabels(cmodes, fontsize=8.3)
ax.set_ylim(0, 1.12); ax.set_ylabel("Score (AUROC / Symmetric <5Å Recall)")
ax.set_title("B. CHIKV Monomer vs (E2[0:265])₃ Homotrimer\n(2025 Post-Cutoff; Trimer CDE ipTM separates 3/3)", fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=7.0, loc="upper left"); ax.grid(axis="y", alpha=0.25)

# Panel C: GFP (221aa) vs BSA (581aa) decoy stickiness correlation (n=12 C1 Abs)
ax = axes[2]
c3a = pd.read_csv(RES / "boltz2_c3a_results.csv")
bsa = c3a[c3a["panel"]=="DECOY_BSA"].set_index("ab_key")["iptm_best"]
c2p = pd.read_csv(RES / "boltz_3d_physics_audit.csv")
gfp = c2p[(c2p["run"]=="C2") & (c2p["job_id"].str.startswith("DECOY_GFP__"))].copy()
gfp["ab_key"] = gfp["job_id"].str.replace("DECOY_GFP__decoy_", "", regex=False)
gfp_s = gfp.set_index("ab_key")["iptm_best"]
keys = [k for k in gfp_s.index if k in bsa.index]
gx = [gfp_s[k] for k in keys]; by = [bsa[k] for k in keys]
r_val = np.corrcoef(gx, by)[0, 1]
colors = ["#dc2626" if x >= 0.75 else "#2563eb" for x in gx]
ax.scatter(gx, by, s=75, c=colors, edgecolor="white", lw=0.8, zorder=3)
ax.axvline(0.75, color="#dc2626", ls=":", lw=1.0, label="Extreme sticky (GFP≥0.75)")
for k, x0, y0 in zip(keys, gx, by):
    ax.annotate(k.split("_")[0], (x0, y0), textcoords="offset points", xytext=(4, 3), fontsize=6.9)
ax.set_xlim(0.15, 0.96); ax.set_ylim(0.25, 0.85)
ax.set_xlabel("GFP (1EMA, 221 aa, β-barrel) Ab↔Ag ipTM")
ax.set_ylabel("BSA (3V03, 581 aa, α-helical) Ab↔Ag ipTM")
ax.set_title(f"C. GFP vs BSA Decoy Stickiness (n=12)\nPearson r = {r_val:.3f} (BSA fails: C1 0.556→0.472)", fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=7.5, loc="lower left"); ax.grid(alpha=0.25)

fig.suptitle("Plan C3a / C3b Mechanistic Ablations: Subunit vs Template, CHIKV Homotrimer, & Large BSA Decoy",
             fontsize=11.6, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out8 = RES / "fig8_c3_ablation_and_trimer.svg"
fig.savefig(out8, format="svg", bbox_inches="tight"); plt.close(fig)
print(f"Saved {out8} ({out8.stat().st_size//1024} KB)")

# ===== FIG 9: Grand n=52 Independent Expansion + 10,000x Bootstrap Audit =====
boot = json.loads((RES / "boltz2_grand52_bootstrap.json").read_text())
g52 = pd.read_csv(RES / "boltz2_grand52.csv")
nv = pd.read_csv(RES / "boltz2_c3c_new28.csv")

fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.2), gridspec_kw={"width_ratios": [1.18, 1.15, 1.02]})
fig.patch.set_facecolor("white")

# Panel A: Per-panel AUROC across ALL 7 panels (4 C1 + 3 NEW_28)
ax = axes[0]
pnls = [
    ("EBV_gB",         "C1: EBV gB\n(n=8)"),
    ("EBV_gHgL",       "C1: gH/gL\n(n=6)"),
    ("CHIKV_E2E1",     "C1: CHIKV\n(n=6)"),
    ("EBV_EBNA1",      "C1: EBNA1\n(n=4)"),
    ("EBV_gp350",      "NEW: gp350\n(n=10)"),
    ("EBV_gp42",       "NEW: gp42\n(n=10)"),
    ("CHIKV_E2E1_lit", "NEW: CHIKV lit\n(n=8, non-PDB)"),
]
xp = np.arange(len(pnls)); w = 0.26
vr, vdg, vdm = [], [], []
for pk, _ in pnls:
    sub = g52[g52["panel"]==pk]
    vr.append(roc_auc_score(sub["label"], sub["iptm_best"]))
    vdg.append(roc_auc_score(sub["label"], sub["d_gfp_iptm"]))
    vdm.append(roc_auc_score(sub["label"], sub["d_gfp_iptm_mean"]))
ax.bar(xp - w, vr,  w, label="Raw ipTM (best)", color="#2563eb")
ax.bar(xp,     vdg, w, label="ΔGFP ipTM (best)", color="#f59e0b")
ax.bar(xp + w, vdm, w, label="ΔGFP ipTM (mean)", color="#0d9488")
ax.axvline(3.5, color="#334155", ls="--", lw=1.1)
ax.text(1.5, 1.06, "Discovery C1 (n=24)", ha="center", fontsize=8.0, color="#334155", fontweight="bold")
ax.text(5.0, 1.06, "Independent NEW (n=28)", ha="center", fontsize=8.0, color="#065f46", fontweight="bold")
ax.axhline(0.5, color="#dc2626", ls=":", lw=0.9, alpha=0.6)
ax.set_xticks(xp); ax.set_xticklabels([l for _,l in pnls], fontsize=7.2, rotation=16, ha="right")
ax.set_ylim(0.0, 1.14); ax.set_ylabel("Per-Panel AUROC")
ax.set_title("A. Per-Panel AUROC Across 6 Viral Targets (n=52)\n(26 Unique Abs; NEW_28 Exact 1+/1− Balanced)", fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=7.2, loc="lower left"); ax.grid(axis="y", alpha=0.25)

# Panel B: 10,000x Paired Bootstrap 95% CI (Raw vs ΔGFP_best vs ΔGFP_mean vs Δtop10_pAE)
ax = axes[1]
cohorts = [
    ("C1_24",               "C1 Discovery\n(n=24)"),
    ("NEW_28_INDEPENDENT",  "NEW Independent\n(n=28)"),
    ("NEW_POST_NONPDB",     "NEW Post/Lit\n(n=23)"),
    ("GRAND_52_ALL",        "GRAND ALL\n(n=52)"),
    ("GRAND_POST_NONPDB",   "GRAND Post/Lit\n(n=45)"),
]
yc = np.arange(len(cohorts))
offsets = [-0.24, -0.08, 0.08, 0.24]
specs_b = [
    ("Raw ipTM (best)",   "d_gfp_iptm_vs_raw",      "base", "#2563eb", "o"),
    ("ΔGFP ipTM (best)",  "d_gfp_iptm_vs_raw",      "new",  "#f59e0b", "s"),
    ("ΔGFP ipTM (mean)",  "d_gfp_iptm_mean_vs_raw", "new",  "#0d9488", "^"),
    ("ΔGFP top10 pAE",    "d_gfp_top10_pae_vs_raw", "new",  "#dc2626", "D"),
]
for (lbl, bkey, side, col, mk), off in zip(specs_b, offsets):
    vals = [boot[ck][bkey][side] for ck,_ in cohorts]
    los = [boot[ck][bkey][side] - boot[ck][bkey][f"{side}_ci95"][0] for ck,_ in cohorts]
    his = [boot[ck][bkey][f"{side}_ci95"][1] - boot[ck][bkey][side] for ck,_ in cohorts]
    ax.errorbar(vals, yc + off, xerr=[los, his], fmt=mk, color=col, markersize=5.5, capsize=2.5, lw=1.3, label=lbl)
for i, (ck, _) in enumerate(cohorts):
    pb = boot[ck]["d_gfp_iptm_vs_raw"]["p_two_sided"]
    ax.text(0.965, i - 0.08, f"p={pb:.3f}", va="center", ha="right", fontsize=6.7, color="#92400e" if pb < 0.05 else "#475569")
ax.axvline(0.5, color="#94a3b8", ls="--", lw=1.0)
ax.set_yticks(yc); ax.set_yticklabels([l for _,l in cohorts], fontsize=8.0)
ax.invert_yaxis(); ax.set_xlim(0.28, 0.99); ax.set_xlabel("AUROC (95% Bootstrap CI, 10,000 resamples)")
ax.set_title("B. Paired Bootstrap Significance Audit\n(Naive ΔGFP fails to replicate on NEW_28!)", fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=7.0, loc="lower left"); ax.grid(axis="x", alpha=0.25)

# Panel C: Hard-negative target ipTM vs GFP decoy ipTM (n=26 negatives across C1 + NEW_28)
ax = axes[2]
neg_c1 = g52[(g52["cohort"]=="C1_24") & (g52["label"]==0)]
neg_nw = g52[(g52["cohort"]=="NEW_28") & (g52["label"]==0)]
ax.scatter(neg_c1["gfp_iptm_best"], neg_c1["iptm_best"], s=68, c="#ef4444", marker="o", alpha=0.85, edgecolor="#7f1d1d", label=f"C1 negs (n={len(neg_c1)}, reuses 8yy6/9iw2)")
ax.scatter(neg_nw["gfp_iptm_best"], neg_nw["iptm_best"], s=68, c="#2563eb", marker="s", alpha=0.85, edgecolor="#1e3a8a", label=f"NEW_28 negs (n={len(neg_nw)}, r=-0.160)")
ax.axvspan(0.75, 0.96, color="#fee2e2", alpha=0.55, zorder=0, label="HIGH_STICKY outlier (≥0.75)")
ax.axvline(0.75, color="#dc2626", ls="--", lw=1.0)
ax.set_xlim(0.24, 0.94); ax.set_ylim(0.18, 0.98)
ax.set_xlabel("GFP (1EMA) Decoy Ab↔Ag ipTM")
ax.set_ylabel("False-Positive Hard-Negative Target ipTM")
ax.set_title("C. Why Flag (≥0.75), Not Blind Subtraction\nNormal band (0.30–0.58): r = −0.160 (pure noise)", fontweight="bold", pad=10)
ax.legend(frameon=False, fontsize=6.8, loc="lower right"); ax.grid(alpha=0.25)

fig.suptitle("Grand Boltz-2.2.1 Benchmark (n = 52 Complexes, 6 Viral Targets): Raw ipTM Validates (NEW_28 = 0.745); Naive ΔGFP Over-subtracts",
             fontsize=11.0, fontweight="bold", y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out9 = RES / "fig9_grand52_bootstrap_audit.svg"
fig.savefig(out9, format="svg", bbox_inches="tight"); plt.close(fig)
print(f"Saved {out9} ({out9.stat().st_size//1024} KB)")
