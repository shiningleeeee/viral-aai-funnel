"""
Render pure-vector SVG figure: results/fig12_boltz2_vs_chai1_ensemble.svg
  - Panel A: Boltz-2 vs Chai-1 cross-interface ipTM scatter (GRAND_52, POS r=0.421 vs NEG r=0.137)
  - Panel B: Per-panel (7 panels) & pooled cohort (with 10,000x bootstrap 95% CI) AUROC comparison
  - Panel C: Exact same-scorer <5 A 3D Epitope Recovery (oracle-4 F1) across all 19 PDB positives
             (Boltz-2 protein-only 6/19 vs Chai-1 8/19 vs Dual-Model Union 12/19 at F1 >= 0.40!)
Policy: SVG ONLY (NO PNG!), svg.fonttype = 'path' for crisp cross-device vector rendering.
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "svg.fonttype": "path",
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.4,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

m = pd.read_csv("results/grand52_boltz2_chai1_merged.csv")
summ = json.loads(Path("results/dual_model_bootstrap_summary.json").read_text())
edf = pd.read_csv("results/grand52_epitope_head_to_head.csv")

fig = plt.figure(figsize=(17.6, 5.9))
gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.28, 1.25], wspace=0.30, left=0.048, right=0.985, top=0.845, bottom=0.165)

# ---- Panel A: Boltz-2 vs Chai-1 cross-interface ipTM scatter ----
axA = fig.add_subplot(gs[0, 0])
pos = m[m["label"] == 1]
neg = m[m["label"] == 0]
axA.scatter(neg["iptm_best"], neg["c1_iptm_best"], c="#E76F51", marker="o", s=46, alpha=0.82,
            edgecolor="white", lw=0.6, label=f"Hard NEG (n=26, r={summ['correlation']['r_neg']:.3f})")
axA.scatter(pos["iptm_best"], pos["c1_iptm_best"], c="#1565C0", marker="^", s=58, alpha=0.90,
            edgecolor="white", lw=0.6, label=f"True POS (n=26, r={summ['correlation']['r_pos']:.3f})")

# OLS trend lines for POS & NEG separately
for sub, col, ls in [(pos, "#1565C0", "-"), (neg, "#E76F51", "--")]:
    coef = np.polyfit(sub["iptm_best"], sub["c1_iptm_best"], 1)
    xs = np.linspace(0.20, 0.96, 50)
    axA.plot(xs, np.polyval(coef, xs), color=col, ls=ls, lw=1.25, alpha=0.75)

# Annotate select instructive points
ann_keys = [
    ("EBV_gHgL", "8khr_2024", "8khr*", (-8, 6)),
    ("CHIKV_E2E1", "9bbn_2025", "9bbn*", (-12, 6)),
    ("EBV_gp350", "gp350_9pf9", "9pf9*\n(C1 F1=.53)", (-55, -24)),
    ("EBV_gHgL", "8tnt_2024", "8tnt*", (-34, 6)),
    ("EBV_gp42", "gp42_8too", "8too*", (-35, -14)),
    ("EBV_gp350", "gp42_8tnt", "neg 8tnt\n(B2=.90, C1=.14)", (-68, -22)),
]
for pnl, ak, lbl, (dx, dy) in ann_keys:
    sub = m[(m["panel"] == pnl) & (m["ab_key"] == ak)]
    if len(sub) == 1:
        rx, ry = float(sub["iptm_best"].iloc[0]), float(sub["c1_iptm_best"].iloc[0])
        axA.annotate(lbl, xy=(rx, ry), xytext=(dx, dy), textcoords="offset points",
                     fontsize=6.8, color="#263238",
                     arrowprops=dict(arrowstyle="-", color="#78909C", lw=0.6))

axA.set_xlim(0.18, 1.02)
axA.set_ylim(0.05, 0.65)
axA.set_xlabel("Boltz-2.2.1 cross-interface ipTM (best of 4)")
axA.set_ylabel("Chai-1 v2 cross-interface ipTM (best of 4)")
axA.set_title("A. Calibration & Uncorrelated Neg. Hallucinations")
axA.text(0.205, 0.60, f"All n=52: r={summ['correlation']['r_all']:.3f}, rho={summ['correlation']['rho_all']:.3f}\n"
                      f"POS r = 3.1x NEG r\n(Note different ipTM scales!)",
         fontsize=7.4, va="top", bbox=dict(boxstyle="round,pad=0.3", fc="#F5F7FA", ec="#CFD8DC"))
axA.legend(loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92)

# ---- Panel B: Per-panel (7) + Cohort AUROC (Boltz-2 vs Chai-1 vs 50/50 Dual Rank) ----
axB = fig.add_subplot(gs[0, 1])
items = [
    ("EBV_gB",         "EBV gB\n(n=8)",          "panel"),
    ("EBV_gHgL",       "EBV gH/gL*\n(n=6)",      "panel"),
    ("EBV_EBNA1",      "EBV EBNA1\n(n=4)",       "panel"),
    ("EBV_gp350",      "EBV gp350\n(n=10)",      "panel"),
    ("EBV_gp42",       "EBV gp42\n(n=10)",       "panel"),
    ("CHIKV_E2E1",     "CHIKV*\n(n=6)",          "panel"),
    ("CHIKV_E2E1_lit", "CHIKV lit*\n(n=8)",      "panel"),
    ("EBV_pooled",     "EBV All\n(n=38)",        "virus"),
    ("GRAND_52",       "GRAND_52\n(n=52)",       "cohort"),
    ("GRAND_POST_45",  "POST_45*\n(n=45)",       "cohort"),
    ("NEW_POST_23",    "NEW_23*\n(n=23)",        "cohort"),
]
v_b2, v_c1, v_en = [], [], []
lo_en, hi_en, p_en = [], [], []
for key, _, kind in items:
    if kind == "panel":
        pp = summ["per_panel"][key]
        v_b2.append(pp["b2"]); v_c1.append(pp["c1"]); v_en.append(pp["prank50"])
        lo_en.append(np.nan); hi_en.append(np.nan); p_en.append(np.nan)
    elif kind == "virus":
        vs = summ["virus_split"]["EBV_pooled_n38"]
        v_b2.append(vs["b2"]); v_c1.append(vs["c1"]); v_en.append(vs["prank50"])
        lo_en.append(np.nan); hi_en.append(np.nan); p_en.append(np.nan)
    else:
        cm = summ["cohorts"][key]["metrics"]
        v_b2.append(cm["b2_iptm_best"]["auroc"])
        v_c1.append(cm["c1_iptm_best"]["auroc"])
        v_en.append(cm["ens_prank_best"]["auroc"])
        lo_en.append(cm["ens_prank_best"]["ci_lo"])
        hi_en.append(cm["ens_prank_best"]["ci_hi"])
        p_en.append(cm["ens_prank_best"]["p_two_sided"])

xb = np.arange(len(items))
wb = 0.27
axB.bar(xb - wb, v_b2, width=wb, color="#4C78A8", label="Boltz-2.2.1 ipTM", edgecolor="white", lw=0.4)
axB.bar(xb,      v_c1, width=wb, color="#F58518", label="Chai-1 v2 ipTM (MSA)", edgecolor="white", lw=0.4)
axB.bar(xb + wb, v_en, width=wb, color="#2E7D32", label="50/50 Dual Panel-Rank", edgecolor="white", lw=0.4)
for i in range(len(items)):
    if not np.isnan(lo_en[i]):
        axB.errorbar(xb[i] + wb, v_en[i], yerr=[[v_en[i] - lo_en[i]], [hi_en[i] - v_en[i]]],
                     fmt="none", ecolor="#1B5E20", elinewidth=1.0, capsize=2.3, zorder=6)
        axB.text(xb[i] + wb, hi_en[i] + 0.015, f"{v_en[i]:.2f}\n(p={p_en[i]:.2f})",
                 ha="center", va="bottom", fontsize=5.8, color="#1B5E20", fontweight="bold")
    else:
        topv = max(v_b2[i], v_c1[i], v_en[i])
        axB.text(xb[i] + wb, v_en[i] + 0.012, f"{v_en[i]:.2f}", ha="center", va="bottom", fontsize=5.9, color="#1B5E20")

axB.axvline(6.5, color="#90A4AE", ls=":", lw=1.2)
axB.axhline(0.50, color="#666666", ls="--", lw=0.9)
axB.set_xticks(xb)
axB.set_xticklabels([lb for _, lb, _ in items], fontsize=6.8, rotation=24, ha="right")
axB.set_ylim(0.18, 1.13)
axB.set_ylabel("ROC-AUC (error bars = 10,000x boot 95% CI)")
axB.set_title("B. Per-Panel & Pooled AUROC (Zero-Tuning 50/50 Rank)")
axB.text(2.0, 1.08, "Per-panel (C1 beats B2 on 4/5 EBV; lags CHIKV)", ha="center", fontsize=6.8, color="#455A64", style="italic")
axB.text(9.0, 1.08, "Pooled cohorts (p > 0.5)", ha="center", fontsize=6.8, color="#455A64", style="italic")
axB.legend(loc="lower left", fontsize=7.1, frameon=True, framealpha=0.92)

# ---- Panel C: Exact same-scorer 19-PDB <5A 3D Epitope Recovery (oracle-4 F1) ----
axC = fig.add_subplot(gs[0, 2])
# Sort by panel order, drop exact 0/0 rows? No — show ALL 19 transparently!
labels_c = []
for r in edf.itertuples(index=False):
    star = "*" if not str(r.cutoff_status).startswith("pre_") else ""
    short_p = r.panel.replace("EBV_", "").replace("CHIKV_E2E1", "CHIKV")
    short_a = r.ab_key.replace("gp350_", "").replace("gp42_", "").replace("_2024","").replace("_2025","").replace("_2026","")
    labels_c.append(f"{short_p}:{short_a}{star}")

yc = np.arange(len(edf))[::-1]
hc = 0.37
axC.barh(yc + hc/2, edf["b2_ep_oracle4"], height=hc, color="#4C78A8", label="Boltz-2 protein-only (6/19 >=0.40)", edgecolor="white", lw=0.35)
axC.barh(yc - hc/2, edf["c1_ep_oracle4"], height=hc, color="#F58518", label="Chai-1 v2 protein-only (8/19 >=0.40)", edgecolor="white", lw=0.35)
# Overlay Boltz-2 +NAG oracle-4 diamond markers on gp350 & gHgL
gly_mask = edf["b2_gly_oracle4"].notna()
axC.scatter(edf.loc[gly_mask, "b2_gly_oracle4"], yc[gly_mask.to_numpy()] + hc/2,
            marker="D", s=24, color="#2E7D32", edgecolor="white", lw=0.4, zorder=6,
            label="Boltz-2 +covalent NAG (gp350 rescue)")

axC.axvline(0.40, color="#2E7D32", ls="--", lw=0.95, alpha=0.8)
axC.set_yticks(yc)
axC.set_yticklabels(labels_c, fontsize=7.0)
axC.set_xlim(0.0, 0.92)
axC.set_xlabel("3D Epitope F1 (<5 A heavy-atom, oracle of 4)")
axC.set_title("C. 19-PDB Epitope Union: 6/19 -> 12/19 (F1 >= 0.40)")
axC.text(0.415, 0.35, "F1=0.40\nDual union:\n12/19 (63%)\nPost-cutoff:\n8/11 (73%)",
         fontsize=6.5, color="#1B5E20", va="bottom",
         bbox=dict(boxstyle="round,pad=0.22", fc="#E8F5E9", ec="#A5D6A7", alpha=0.9))
axC.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.93)

fig.suptitle(
    "Heterogeneous Dual-Model Co-Folding Benchmark: Boltz-2.2.1 vs Chai-1 v2 on GRAND_52 (Identical Paired MSAs; * = post-cutoff)",
    fontsize=12.3, fontweight="bold", y=0.958,
)
fig.text(
    0.5, 0.022,
    "Pure-MSA comparison (Chai-1 use_esm_embeddings=False, 4 samples x 75 steps, 3 recycles, 0/52 failures). "
    "Chai-1 rescues 4/4 EBV_gp350 without explicit NAGs & 2/3 CHIKV 2025 monomers; Boltz-2 wins CHIKV ranking, gH/gL 8tnt, and gp42 8tnn.",
    ha="center", fontsize=8.2, color="#37474F", style="italic",
)

out_svg = Path("results/fig12_boltz2_vs_chai1_ensemble.svg")
fig.savefig(out_svg, format="svg")
plt.close(fig)
ET.fromstring(out_svg.read_text(encoding="utf-8"))
print(f"Saved & XML-verified {out_svg} ({out_svg.stat().st_size/1024:.1f} KB)")
