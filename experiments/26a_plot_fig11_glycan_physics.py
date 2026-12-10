"""
Render pure-vector SVG figure: results/fig11_glycan_and_physics.svg
  - Panel A: GRAND_52 biophysical interface audit cross-cohort replication (C1_24 vs independent NEW_28)
  - Panel B: Protein-only N-X-S/T glycan-sequon collision rates (<=5.5 A of Asn ND2, POS vs NEG)
  - Panel C: Explicit covalent +NAG N-glycan shielding trade-off (EBV_gp350 <5 A epitope F1 rescue vs AUROC drop)
Policy: SVG ONLY (NO PNG!), svg.fonttype = 'path' for cross-device symbol fidelity.
"""
import xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

plt.rcParams.update({
    "svg.fonttype": "path",
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

phy = pd.read_csv("results/grand52_dsasa_tap_glycan.csv")
c3c = pd.read_csv("results/boltz2_c3c_new28.csv")
c1  = pd.read_csv("results/boltz2_c1_with_gfp_decoy.csv")
gly = pd.read_csv("results/boltz2_nglycan_results.csv")

fig = plt.figure(figsize=(16.8, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.25], wspace=0.30, left=0.055, right=0.985, top=0.84, bottom=0.17)

# ---- Panel A: Cross-cohort biophysical feature AUROC replication ----
axA = fig.add_subplot(gs[0, 0])
feats = [
    ("Boltz-2 ipTM",     "iptm_best",     +1),
    ("+Salt bridges\n(<=4.0 A)", "salt_bridges", +1),
    ("-Glycan hit\n(<=8.5 A)",   "gly_hit_85A",  -1),
    ("-Glycan hit\n(<=5.5 A)",   "gly_hit_55A",  -1),
    ("dSASA apolar",     "dsasa_apolar",  +1),
    ("dSASA total",      "dsasa_tot",     +1),
    ("Apolar frac.",     "apolar_frac",   +1),
    ("-Clashes\n(<=2.6 A)",      "clashes_26A",  -1),
]
c1_df = phy[phy["cohort"] == "C1_24"]
n28_df = phy[phy["cohort"] == "NEW_28"]
a_c1, a_n28, a_all = [], [], []
for _, col, sgn in feats:
    a_c1.append(roc_auc_score(c1_df["label"], sgn * c1_df[col]))
    a_n28.append(roc_auc_score(n28_df["label"], sgn * n28_df[col]))
    a_all.append(roc_auc_score(phy["label"], sgn * phy[col]))

y = np.arange(len(feats))[::-1]
h = 0.27
b1 = axA.barh(y + h, a_c1, height=h, color="#4C78A8", label="C1_24 (n=24)", edgecolor="white", lw=0.5)
b2 = axA.barh(y,     a_n28, height=h, color="#F58518", label="NEW_28 indep. (n=28)", edgecolor="white", lw=0.5)
b3 = axA.barh(y - h, a_all, height=h, color="#2E7D32", label="GRAND_52 pooled (n=52)", edgecolor="white", lw=0.5)
axA.axvline(0.50, color="#666666", ls="--", lw=1.0, zorder=0)
axA.set_yticks(y)
axA.set_yticklabels([f[0] for f in feats], fontsize=8.5)
axA.set_xlim(0.22, 0.90)
axA.set_xlabel("ROC-AUC (higher = better binder separation)")
axA.set_title("A. Interface Physics Replication (C1_24 vs NEW_28)")
for i in range(len(feats)):
    axA.text(a_all[i] + 0.009, y[i] - h, f"{a_all[i]:.3f}", va="center", fontsize=7.2, color="#1B5E20", fontweight="bold")
# Subtle highlight box around the two replicated physics metrics
axA.axhspan(4.55, 6.45, color="#E8F5E9", alpha=0.45, zorder=-1)
axA.text(0.885, 6.22, "Replicated\nboth cohorts", ha="right", va="top", fontsize=7.0, color="#1B5E20", style="italic")
axA.axhspan(-0.45, 1.45, color="#FFEBEE", alpha=0.45, zorder=-1)
axA.text(0.885, 0.45, "Flipped sign\non NEW_28", ha="right", va="center", fontsize=7.0, color="#B71C1C", style="italic")
axA.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.92)

# ---- Panel B: Protein-only N-X-S/T glycan-sequon collision rate (<=5.5 A) ----
axB = fig.add_subplot(gs[0, 1])
panel_order = [
    ("EBV_gp350",      "gp350\n(15 seq)"),
    ("EBV_gB",         "gB\n(9 seq)"),
    ("EBV_gHgL",       "gH/gL\n(8 seq)"),
    ("EBV_gp42",       "gp42\n(4 seq)"),
    ("CHIKV_E2E1_lit", "CHIKV lit\n(3 seq)"),
    ("CHIKV_E2E1",     "CHIKV\n(3 seq)"),
]
pos_rate, neg_rate, pos_avg, neg_avg = [], [], [], []
for pk, _ in panel_order:
    g = phy[phy["panel"] == pk]
    gp, gn = g[g["label"] == 1]["gly_hit_55A"], g[g["label"] == 0]["gly_hit_55A"]
    pos_rate.append(100.0 * (gp > 0).mean())
    neg_rate.append(100.0 * (gn > 0).mean())
    pos_avg.append(gp.mean())
    neg_avg.append(gn.mean())

x = np.arange(len(panel_order))
w = 0.36
axB.bar(x - w/2, pos_rate, width=w, color="#2A9D8F", label="True binders (POS)", edgecolor="white")
axB.bar(x + w/2, neg_rate, width=w, color="#E76F51", label="Hard negatives (NEG)", edgecolor="white")
for i in range(len(panel_order)):
    axB.text(x[i] - w/2, pos_rate[i] + 2.2, f"{pos_rate[i]:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#1D6F65")
    axB.text(x[i] + w/2, neg_rate[i] + 2.2, f"{neg_rate[i]:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#B24328")
axB.set_xticks(x)
axB.set_xticklabels([lb for _, lb in panel_order], fontsize=8.0)
axB.set_ylim(0, 120)
axB.set_ylabel("% models docking <=5.5 A of N-X-S/T Asn")
axB.set_title("B. Protein-Only Glycan-Sequon Collisions")
axB.annotate("100% POS hit sequons\n-> 0/19–0/29 epitopes!", xy=(0 - w/2, 100), xytext=(0.6, 108),
             fontsize=7.1, color="#B71C1C", fontweight="bold",
             arrowprops=dict(arrowstyle="->", color="#B71C1C", lw=0.8))
axB.legend(loc="upper right", fontsize=7.6, frameon=True)

# ---- Panel C: Explicit Covalent +NAG Shielding (split: Epitope F1 rescue vs AUROC drop) ----
sub_gs = gs[0, 2].subgridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.32)
axC1 = fig.add_subplot(sub_gs[0, 0])
axC2 = fig.add_subplot(sub_gs[0, 1])

# C1: EBV_gp350 oracle-4 <5A epitope F1 before vs after +15 covalent NAGs
ab_list = [
    ("gp350_8sgn", "8sgn\n(2023)"),
    ("gp350_8sic", "8sic\n(2023)"),
    ("gp350_9pf9", "9pf9*\n(2025)"),
    ("gp350_8sm1", "8sm1\n(2023)"),
]
f1_base, f1_gly, f1_gly_best = [], [], []
gp_base = c3c[c3c["panel"] == "EBV_gp350"].set_index("ab_key")
gp_gly  = gly[gly["panel"] == "EBV_gp350_gly"].set_index("ab_key")
for ak, _ in ab_list:
    f1_base.append(float(gp_base.loc[ak, "ep_f1_oracle4"]))
    f1_gly.append(float(gp_gly.loc[ak, "ep_f1_oracle4"]))
    f1_gly_best.append(float(gp_gly.loc[ak, "ep_f1_best"]))

xc = np.arange(len(ab_list))
wc = 0.36
axC1.bar(xc - wc/2, f1_base, width=wc, color="#90A4AE", label="Protein-only (oracle-4)", edgecolor="white")
axC1.bar(xc + wc/2, f1_gly,  width=wc, color="#1565C0", label="+15 NAG (oracle-4)", edgecolor="white")
axC1.scatter(xc + wc/2, f1_gly_best, color="#FFD54F", edgecolor="#0D47A1", s=34, zorder=5, label="+15 NAG (top-1 ipTM)")
for i in range(len(ab_list)):
    axC1.text(xc[i] - wc/2, f1_base[i] + 0.015, f"{f1_base[i]:.2f}", ha="center", va="bottom", fontsize=6.9, color="#455A64")
    axC1.text(xc[i] + wc/2, f1_gly[i] + 0.015, f"{f1_gly[i]:.2f}", ha="center", va="bottom", fontsize=7.0, color="#0D47A1", fontweight="bold")
axC1.set_xticks(xc)
axC1.set_xticklabels([lb for _, lb in ab_list], fontsize=7.9)
axC1.set_ylim(0, 0.72)
axC1.set_ylabel("3D Epitope F1 (<5 A heavy atom)")
axC1.set_title("C1. gp350 Epitope Rescue", fontsize=9.8)
axC1.legend(loc="upper right", fontsize=6.5, frameon=True)

# C2: Ranking AUROC before vs after covalent +NAG
au_base = [
    roc_auc_score(c3c[c3c["panel"]=="EBV_gp350"]["label"], c3c[c3c["panel"]=="EBV_gp350"]["iptm_best"]),
    roc_auc_score(phy[phy["panel"]=="EBV_gHgL"]["label"], phy[phy["panel"]=="EBV_gHgL"]["iptm_best"]),
]
au_gly = [
    roc_auc_score(gly[gly["panel"]=="EBV_gp350_gly"]["label"], gly[gly["panel"]=="EBV_gp350_gly"]["iptm_best"]),
    roc_auc_score(gly[gly["panel"]=="EBV_gHgL_gly"]["label"], gly[gly["panel"]=="EBV_gHgL_gly"]["iptm_best"]),
]
xa = np.arange(2)
axC2.bar(xa - wc/2, au_base, width=wc, color="#90A4AE", label="Protein-only", edgecolor="white")
axC2.bar(xa + wc/2, au_gly,  width=wc, color="#C62828", label="+Covalent NAG", edgecolor="white")
axC2.axhline(0.50, color="#666666", ls="--", lw=0.9)
for i in range(2):
    axC2.text(xa[i] - wc/2, au_base[i] + 0.02, f"{au_base[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#37474F")
    axC2.text(xa[i] + wc/2, au_gly[i] + 0.02, f"{au_gly[i]:.2f}", ha="center", va="bottom", fontsize=7.3, color="#B71C1C", fontweight="bold")
axC2.set_xticks(xa)
axC2.set_xticklabels(["gp350\n(n=10,\n+15 NAG)", "gH/gL*\n(n=6,\n+8 NAG)"], fontsize=7.7)
axC2.set_ylim(0, 1.08)
axC2.set_ylabel("Ranking AUROC (ipTM)")
axC2.set_title("C2. Ranking Trade-Off", fontsize=9.8)
axC2.legend(loc="upper left", fontsize=6.6, frameon=True)

fig.suptitle(
    "Biophysical Interface Audit & Explicit Covalent N-Glycan Shielding (Boltz-2.2.1; * = post-cutoff)",
    fontsize=12.5, fontweight="bold", y=0.955,
)
fig.text(
    0.5, 0.025,
    "Key operational rule: Use protein-only Boltz-2 (+ post-hoc salt-bridge / N-X-S/T audit) for binary binder ranking; "
    "enable --add_nglycans for 3D epitope localization on hyper-glycosylated antigens (e.g. gp350).",
    ha="center", fontsize=8.4, color="#37474F", style="italic",
)

out_svg = Path("results/fig11_glycan_and_physics.svg")
fig.savefig(out_svg, format="svg")
plt.close(fig)
# XML check
ET.fromstring(out_svg.read_text(encoding="utf-8"))
print(f"Saved & XML-verified {out_svg} ({out_svg.stat().st_size/1024:.1f} KB)")
