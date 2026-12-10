"""
Plan C3d: EBV gB Two-Domain Truncated Homotrimer Scan (un-templated, fits 24 GB RTX 4090 cleanly!):
  - Crown trimer (D-III/IV): P03188 452..647 (gb[430:626], 196 aa x 3 = 588 aa + Fab ~230 aa ~= 820 aa)
      Covers 9yka_nAb (2025 post, 16/20 res), 7fbi_3A3 (9/9), 7fbi_3A5 (9/9).
  - Fusion trimer (D-I):     P03188 90..305  (gb[68:284],  216 aa x 3 = 648 aa + Fab ~230 aa ~= 880 aa)
      Covers 8yy6_Fab5 (2025 post, 17/17 res).
  - Also evaluates symmetric C/D/E 3-protomer <5A cryo-EM epitope overlap AND intra-trimer C<->D<->E ipTM!
  - Registers optional keys 'EBV_gB_D1' & 'EBV_gB_D34' & 'CHIKV_E2_AB' in reference_viral_antigens.json.
"""
import importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
spec16 = importlib.util.spec_from_file_location("p16", "src/16_audit_3d_physics.py")
p16 = importlib.util.module_from_spec(spec16); spec16.loader.exec_module(p16)

BASE = Path("boltz_c3d_gb")
YDIR, ODIR, MDIR = BASE/"yamls", BASE/"out", BASE/"msa"
for d in (YDIR, ODIR, MDIR): d.mkdir(parents=True, exist_ok=True)
BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
BOLTZ_PY = os.environ.get("BOLTZ_PY", sys.executable)
AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}

def rq(p: Path) -> str:
    with open(p) as f: f.readline(); return f.readline().strip().split(",")[1].strip().upper()

def fetch_once(tag: str, seq: str) -> str:
    dst = MDIR / f"{tag}_L{len(seq)}.csv"
    if dst.exists() and dst.stat().st_size > 20 and rq(dst) == seq:
        return str(dst.resolve())
    code = f"""
from pathlib import Path
from boltz.main import compute_msa
out = Path({str(MDIR.resolve())!r}); tag = {f"{tag}_L{len(seq)}"!r}
compute_msa(data={{tag: {seq!r}}}, target_id=tag, msa_dir=out,
            msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy")
p = out / f"{{tag}}.csv"
ls = p.read_text().splitlines()
cl = [ls[0]] + [f"{{0 if i==0 else -1}},{{ln.split(',',1)[1]}}" for i,ln in enumerate(ls[1:]) if ',' in ln]
p.write_text("\\n".join(cl) + "\\n")
print(f"Saved {{p.name}}: {{len(cl)-1}} seqs", flush=True)
"""
    subprocess.run([BOLTZ_PY, "-c", code], check=True)
    return str(dst.resolve())

def sym_trimer_ep(cif_p: Path, native_seqs: str, native_masks: str):
    st = gemmi.read_structure(str(cif_p))[0]
    ab = np.array([[a.pos.x,a.pos.y,a.pos.z] for cid in ("A","B") for r in st[cid].get_polymer() for a in r if a.element.name!="H"], np.float32)
    pchains = []
    for cid in ("C","D","E"):
        seq, cidx = [], set()
        for r in st[cid].get_polymer():
            aa = AA3.get(r.name.upper())
            if not aa: continue
            ix = len(seq); seq.append(aa)
            pts = np.array([[a.pos.x,a.pos.y,a.pos.z] for a in r if a.element.name!="H"], np.float32)
            if len(pts) and ((ab[:,None,:]-pts[None,:,:])**2).sum(-1).min() <= 25.0:
                cidx.add(ix)
        pchains.append((cid, "".join(seq), cidx))
    tot_t, tp_u = 0, 0
    tp_per = {"C":0,"D":0,"E":0}
    tot_p = sum(len(ci) for _,_,ci in pchains)
    for ns, nm in zip(native_seqs.split("|"), native_masks.split("|")):
        if len(ns) != len(nm): continue
        for i, ch in enumerate(nm):
            if ch != "1": continue
            lo, hi = max(0,i-4), min(len(ns),i+5)
            mot = ns[lo:hi]
            if len(mot) < 6: continue
            f0 = pchains[0][1].find(mot)
            if f0 >= 0:
                pos = f0 + (i-lo)
                tot_t += 1
                hit = False
                for cid, _, ci in pchains:
                    if pos in ci:
                        tp_per[cid] += 1; hit = True
                if hit: tp_u += 1
    if tot_t == 0:
        return None
    pr, rc = tp_u/max(1,tot_p), tp_u/tot_t
    f1 = 2*pr*rc/max(1e-8, pr+rc)
    return {"tp": tp_u, "true_n": tot_t, "f1": round(f1,3), "per": tp_per}

def main():
    t0 = time.time()
    ref_p = Path("data/processed/reference_viral_antigens.json")
    refs = json.loads(ref_p.read_text())
    gb = refs["EBV_gB"]  # P03188 22..732 (711 aa)
    gb_d34 = gb[430:626] # P03188 452..647 (196 aa, D-III/IV crown)
    gb_d1  = gb[68:284]  # P03188 90..305  (216 aa, D-I fusion)
    changed = False
    for k, v in [("EBV_gB_D34_trimer", f"{gb_d34}|{gb_d34}|{gb_d34}"),
                 ("EBV_gB_D1_trimer",  f"{gb_d1}|{gb_d1}|{gb_d1}"),
                 ("CHIKV_E2_AB_trimer", "|".join([refs["CHIKV_E2"][:265]]*3))]:
        if k not in refs:
            refs[k] = v; changed = True
    if changed:
        ref_p.write_text(json.dumps(refs, indent=2) + "\n")
        print("Registered trimer domain keys in reference_viral_antigens.json")

    m_d34 = fetch_once("ebv_gb_d34", gb_d34)
    m_d1  = fetch_once("ebv_gb_d1",  gb_d1)

    c2m = Path("boltz_c2/reused_msa").resolve()
    ab_msa = {}
    for hp in sorted(c2m.glob("ab_*_vh_*.csv")):
        pr = hp.name.split("_vh_")[0]
        lp = list(c2m.glob(f"{pr}_vl_*.csv"))[0]
        ab_msa[(rq(hp), rq(lp))] = (str(hp), str(lp))

    ec = pd.read_parquet("data/processed/ebv_chik_pos.parquet")
    def gab(pref):
        r = ec[ec["record_id"].str.startswith(pref)].iloc[0]
        return r["vh"], r["vl"], str(r["ag_seqs"] or ""), str(r["ag_masks"] or "")

    ab_defs = {
        "9yka_nAb":  ("9yka_D_E", 1, "post_2025", "D34"),
        "7fbi_3A3":  ("7fbi_H_L", 1, "pre_2022",  "D34"),
        "7fbi_3A5":  ("7fbi_N_M", 1, "pre_2022",  "D34"),
        "8yy6_Fab5": ("8yy6_D_F", 1, "post_2025", "D1"),
        "8khr_2024": ("8khr_H_L", 0, "hard_neg",  "NONE"),
        "9ivj_2026": ("9ivj_H_L", 0, "hard_neg",  "NONE"),
        "9bbn_2025": ("9bbn_M_N", 0, "hard_neg",  "NONE"),
        "9iw2_C37":  ("9iw2_H_L", 0, "hard_neg",  "NONE"),
    }

    for old in YDIR.glob("*.yaml"): old.unlink()
    jobs = []
    def add_j(panel, dom_tag, seq, msa_p, ak):
        pref, gb_lbl, cs, true_dom = ab_defs[ak]
        vh, vl, aseq, amsk = gab(pref)
        hm, lm = ab_msa[(vh, vl)]
        dom_lbl = 1 if true_dom == dom_tag else 0
        jid = f"{panel}__{'pos' if dom_lbl else 'neg'}_{ak}"
        (YDIR / f"{jid}.yaml").write_text(f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {vh}
      msa: {hm}
  - protein:
      id: B
      sequence: {vl}
      msa: {lm}
  - protein:
      id: [C, D, E]
      sequence: {seq}
      msa: {msa_p}
""")
        jobs.append({"job_id": jid, "panel": panel, "ab_key": ak, "gb_label": gb_lbl, "dom_label": dom_lbl,
                     "true_dom": true_dom, "cutoff": cs, "ag_seqs": aseq, "ag_masks": amsk})

    # 8 on D-III/IV crown trimer (all 4 gB Abs + 4 hard negs)
    for ak in ab_defs:
        add_j("EBV_gB_D34_tri", "D34", gb_d34, m_d34, ak)
    # 6 on D-I fusion trimer (8yy6 [true D1] + 9yka [internal D34 ctrl] + 4 hard negs)
    for ak in ("8yy6_Fab5", "9yka_nAb", "8khr_2024", "9ivj_2026", "9bbn_2025", "9iw2_C37"):
        add_j("EBV_gB_D1_tri", "D1", gb_d1, m_d1, ak)

    jdf = pd.DataFrame(jobs)
    jdf.to_csv(BASE/"manifest.csv", index=False)
    print(f"Prepared {len(jdf)} EBV_gB homotrimer jobs (8 D-III/IV + 6 D-I, ~820-880 aa).", flush=True)

    env = dict(os.environ); env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subprocess.run([
        BOLTZ_BIN, "predict", str(YDIR), "--out_dir", str(ODIR),
        "--model", "boltz2", "--no_kernels", "--recycling_steps", "3", "--sampling_steps", "75",
        "--diffusion_samples", "4", "--max_parallel_samples", "1", "--num_subsampled_msa", "256",
        "--seed", "42", "--preprocessing-threads", "4", "--num_workers", "2", "--accelerator", "gpu", "--devices", "1",
    ], env=env, check=True)

    proot = list(ODIR.glob("boltz_results_*/predictions"))[0]
    phys, _ = p16.scan_run("C3d", proot)
    ex = []
    for r in jdf.itertuples():
        jd = proot / r.job_id
        pr = phys[phys["job_id"]==r.job_id].iloc[0]
        bi = int(pr["best_m"])
        c = json.loads((jd / f"confidence_{r.job_id}_model_{bi}.json").read_text())
        pci = c.get("pair_chains_iptm", {})
        tv = [float(pci[str(i)][str(j)]) for i in (2,3,4) for j in (2,3,4) if i!=j and str(i) in pci and str(j) in pci[str(i)]]
        tri_iptm = round(float(np.mean(tv)), 3) if tv else 0.0
        parts, f1s = [], []
        if r.dom_label == 1:
            for mi in range(4):
                ov = sym_trimer_ep(jd / f"{r.job_id}_model_{mi}.cif", r.ag_seqs, r.ag_masks)
                if ov:
                    f1s.append(ov["f1"])
                    p = ov["per"]
                    parts.append(f"m{mi}:{ov['tp']}/{ov['true_n']}(F1={ov['f1']:.2f},C{p['C']}D{p['D']}E{p['E']})")
        ex.append({
            "job_id": r.job_id, "trimer_cde_iptm": tri_iptm,
            "ep_f1_best": f1s[bi] if bi < len(f1s) else None,
            "ep_f1_oracle4": max(f1s) if f1s else None,
            "ep_all4": " | ".join(parts),
        })
    res = jdf.drop(columns=["ag_seqs","ag_masks"]).merge(phys, on="job_id").merge(pd.DataFrame(ex), on="job_id")
    res.to_csv("results/boltz2_c3d_ebv_gb_trimers.csv", index=False)

    summ = {}
    for pnl in ("EBV_gB_D34_tri", "EBV_gB_D1_tri"):
        g = res[res["panel"]==pnl].sort_values("iptm_best", ascending=False)
        print(f"\n=== {pnl} ===")
        print(g[["ab_key","true_dom","dom_label","iptm_best","iptm_mean","min_pae_best","trimer_cde_iptm","ep_f1_best","ep_f1_oracle4","ep_all4"]].to_string(index=False))
        # AUROC vs 4 cross-viral hard negs (and vs all domain-negatives incl. internal other-domain gB Ab)
        g_xv = g[(g["dom_label"]==1) | (g["gb_label"]==0)]
        summ[pnl] = {
            "n_dom": int(len(g)),
            "auroc_all_domneg_best": round(float(roc_auc_score(g["dom_label"], g["iptm_best"])),4),
            "auroc_all_domneg_mean": round(float(roc_auc_score(g["dom_label"], g["iptm_mean"])),4),
            "auroc_vs_xvir_best": round(float(roc_auc_score(g_xv["dom_label"], g_xv["iptm_best"])),4),
            "auroc_vs_xvir_mean": round(float(roc_auc_score(g_xv["dom_label"], g_xv["iptm_mean"])),4),
            "auroc_vs_xvir_pae": round(float(roc_auc_score(g_xv["dom_label"], -g_xv["min_pae_best"])),4),
            "mean_trimer_cde": round(float(g["trimer_cde_iptm"].mean()),3),
        }
    # Combined max(D34, D1) across all 8 EBV_gB benchmark Abs (using D34 for 3A3/3A5 which weren't run on D1)
    comb = []
    for ak, (_, gl, cs, td) in ab_defs.items():
        sub = res[res["ab_key"]==ak]
        comb.append({"ab_key": ak, "gb_label": gl, "cutoff": cs, "max_best": sub["iptm_best"].max(), "max_mean": sub["iptm_mean"].max(), "min_pae": sub["min_pae_best"].min()})
    cdf = pd.DataFrame(comb)
    cp = cdf[(cdf["gb_label"]==0) | (cdf["cutoff"]=="post_2025")]
    summ["COMBINED_2DOM_MAX_8"] = {
        "best": round(float(roc_auc_score(cdf["gb_label"], cdf["max_best"])),4),
        "mean": round(float(roc_auc_score(cdf["gb_label"], cdf["max_mean"])),4),
        "pae":  round(float(roc_auc_score(cdf["gb_label"], -cdf["min_pae"])),4),
        "post_best": round(float(roc_auc_score(cp["gb_label"], cp["max_best"])),4),
    }
    Path("results/boltz2_c3d_summary.json").write_text(json.dumps(summ, indent=2))
    print("\nC3d SUMMARY:", json.dumps(summ, indent=2))
    print(f"Done C3d in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
