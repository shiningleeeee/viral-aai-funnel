"""Generate pure-vector SVG figure results/fig10_ebv_gb_domain_trimers.svg."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    df = pd.read_csv("results/boltz2_c3d_ebv_gb_trimers.csv")
    plt.rcParams.update({
        "font.size": 9.3, "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "path",
    })
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7), gridspec_kw={"width_ratios": [1.15, 1.0, 1.05]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    g34 = df[df["panel"]=="EBV_gB_D34_tri"].sort_values("iptm_best", ascending=True)
    cols = ["#16a34a" if r.dom_label==1 else ("#0284c7" if r.true_dom=="D1" else "#94a3b8") for r in g34.itertuples()]
    y = np.arange(len(g34))
    ax.barh(y, g34["iptm_best"], height=0.62, color=cols, label="best of 4")
    ax.scatter(g34["iptm_mean"], y, color="#0f172a", s=28, zorder=4, label="mean of 4")
    for yi, r in zip(y, g34.itertuples()):
        tag = f"{r.iptm_best:.3f}"
        if pd.notna(r.ep_f1_oracle4) and r.ep_f1_oracle4 > 0:
            tag += f" (F1={r.ep_f1_oracle4:.2f})"
        ax.text(r.iptm_best + 0.015, yi, tag, va="center", fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([f"{r.ab_key} [{r.true_dom}]" for r in g34.itertuples()], fontsize=8.0)
    ax.set_xlim(0, 1.08); ax.set_xlabel("Ab↔Ag ipTM")
    ax.set_title("A. EBV gB Crown (D-III/IV: 452–647)₃\nmean trimer CDE ipTM = 0.912 (AUROC=0.467)", fontweight="bold", pad=9)
    ax.legend(frameon=False, fontsize=7.3, loc="lower right"); ax.grid(axis="x", alpha=0.25)

    ax = axes[1]
    g1 = df[df["panel"]=="EBV_gB_D1_tri"].sort_values("iptm_best", ascending=True)
    cols1 = ["#16a34a" if r.dom_label==1 else ("#0284c7" if r.true_dom=="D34" else "#94a3b8") for r in g1.itertuples()]
    y1 = np.arange(len(g1))
    ax.barh(y1, g1["iptm_best"], height=0.60, color=cols1, label="best of 4")
    ax.scatter(g1["iptm_mean"], y1, color="#0f172a", s=28, zorder=4, label="mean of 4")
    for yi, r in zip(y1, g1.itertuples()):
        tag = f"{r.iptm_best:.3f}" + (" (16/17!)" if r.ab_key=="8yy6_Fab5" else "")
        ax.text(r.iptm_best + 0.015, yi, tag, va="center", fontsize=7.5)
    ax.set_yticks(y1); ax.set_yticklabels([f"{r.ab_key} [{r.true_dom}]" for r in g1.itertuples()], fontsize=8.0)
    ax.set_xlim(0, 1.05); ax.set_xlabel("Ab↔Ag ipTM")
    ax.set_title("B. EBV gB Fusion (D-I: 90–305)₃\n8yy6 (n=1 pos) vs 5 neg: Δmean = +0.462", fontweight="bold", pad=9)
    ax.legend(frameon=False, fontsize=7.3, loc="lower right"); ax.grid(axis="x", alpha=0.25)

    ax = axes[2]
    abs_p = ["8yy6_Fab5\n(D-I, post)", "7fbi_3A3\n(D-IV, pre)", "7fbi_3A5\n(D-IV, pre)", "9yka_nAb\n(D-IV+N, post)"]
    f_c1 = [0.789, 0.000, 0.000, 0.000]
    f_c2 = [0.741, 0.000, 0.000, 0.000]
    f_c3d = [0.842, 0.476, 0.522, 0.000]
    xp = np.arange(4); w = 0.25
    b1 = ax.bar(xp - w, f_c1, w, label="C1 monomer (no tpl)", color="#94a3b8")
    b2 = ax.bar(xp,     f_c2, w, label="C2 monomer (+3FVC)", color="#2563eb")
    b3 = ax.bar(xp + w, f_c3d, w, label="C3d domain trimer (oracle4)", color="#16a34a")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x()+bar.get_width()/2, h+0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xp); ax.set_xticklabels(abs_p, fontsize=7.8)
    ax.set_ylim(0, 1.05); ax.set_ylabel("Symmetric <5 Å Cryo-EM Epitope F1")
    ax.set_title("C. <5 Å Epitope Recovery: Mono vs Trimer\n(9yka misses N-terminal clasp 52–55)", fontweight="bold", pad=9)
    ax.legend(frameon=False, fontsize=7.2, loc="upper right"); ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Plan C3d: EBV gB Truncated Two-Domain Homotrimer Scan (14/14 Succeeded; Epitopes Rescued for 3/4 Abs)",
                 fontsize=11.3, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = Path("results/fig10_ebv_gb_domain_trimers.svg")
    fig.savefig(out, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} ({out.stat().st_size//1024} KB)")

if __name__ == "__main__":
    main()
