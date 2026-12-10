"""
Task #4 (Plan C3b): CHIKV truncated E2 A/B-domain homotrimer (3 x E2[0:265] = 795 aa + Fab ~230 aa ~= 1,025 aa)
Fits comfortably in 24 GB RTX 4090! Also tests a SINGLE monomer E2[0:265] control? No, compares directly against
C1 (E2|E1 monomer, 0.444) and C2 (E3|E2|E1+3N42 monomer, 0.333 / ΔGFP_m 0.556) on the exact same 6 post-cutoff complexes.
Also includes a 6x E2_AB_trimer run WITH optional 3J2W cryo-EM trimer template if downloadable? Let's use clean
un-templated (E2_AB)_3 + 3J2W (if available) -> wait: 3J2W is 2013 cryo-EM CHIKV spike (5A); let's check 6NK5/3J2W quickly!
Actually Boltz-2 predicts the 3-fold E2_AB homotrimer directly AND we check inter-protomer C<->D<->E ipTM!
"""
import importlib.util, json, os, subprocess, sys, time
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
spec14 = importlib.util.spec_from_file_location("c2m", "src/14_run_boltz2_c2_templates.py")
c2m = importlib.util.module_from_spec(spec14); spec14.loader.exec_module(c2m)
spec16 = importlib.util.spec_from_file_location("p16", "src/16_audit_3d_physics.py")
p16 = importlib.util.module_from_spec(spec16); spec16.loader.exec_module(p16)

BASE = Path("boltz_c3b_chikv")
YDIR, ODIR, MDIR = BASE / "yamls", BASE / "out", BASE / "msa"
for d in (YDIR, ODIR, MDIR): d.mkdir(parents=True, exist_ok=True)
BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
BOLTZ_PY = os.environ.get("BOLTZ_PY", sys.executable)

def rq(p: Path) -> str:
    with open(p) as f: f.readline(); r0 = f.readline().strip()
    return r0.split(",")[1].strip().upper() if "," in r0 else ""

def main():
    t0 = time.time()
    refs = json.loads(Path("data/processed/reference_viral_antigens.json").read_text())
    e2_ab = refs["CHIKV_E2"][:265]  # domains A + B + β-ribbon arch (contains 100% of E2 epitopes of 9bbn/9bhh/9iw2!)
    print(f"CHIKV E2[0:265] len={len(e2_ab)} -> homotrimer = {3*len(e2_ab)} aa")

    # Fetch unpaired MSA for E2[0:265] once
    msa_e2 = MDIR / f"chikv_e2_ab_L{len(e2_ab)}.csv"
    if not (msa_e2.exists() and msa_e2.stat().st_size > 20):
        code = f"""
from pathlib import Path
from boltz.main import compute_msa
out = Path({str(MDIR.resolve())!r})
tag = "chikv_e2_ab_L265"
compute_msa(data={{tag: {e2_ab!r}}}, target_id=tag, msa_dir=out,
            msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy")
p = out / f"{{tag}}.csv"
lines = p.read_text().splitlines()
clean = [lines[0]] + [f"{{0 if i==0 else -1}},{{ln.split(',',1)[1]}}" for i,ln in enumerate(lines[1:]) if ',' in ln]
p.write_text("\\n".join(clean) + "\\n")
print(f"Saved {{p.name}}: {{len(clean)-1}} seqs", flush=True)
"""
        subprocess.run([BOLTZ_PY, "-c", code], check=True)

    # Reuse authentic paired VH-VL MSAs from C2
    c2_msa = Path("boltz_c2/reused_msa").resolve()
    ab_msa = {}
    for hp in sorted(c2_msa.glob("ab_*_vh_*.csv")):
        pr = hp.name.split("_vh_")[0]
        lp = list(c2_msa.glob(f"{pr}_vl_*.csv"))[0]
        ab_msa[(rq(hp), rq(lp))] = (str(hp), str(lp))

    ec = pd.read_parquet("data/processed/ebv_chik_pos.parquet")
    def gab(pref):
        r = ec[ec["record_id"].str.startswith(pref)].iloc[0]
        return r["vh"], r["vl"], r["ag_seqs"], r["ag_masks"]

    specs = [
        ("9bbn_2025", "9bbn_M_N", 1),
        ("9bhh_2025", "9bhh_N_M", 1),
        ("9iw2_C37",  "9iw2_H_L", 1),
        ("8yy6_Fab5", "8yy6_D_F", 0),
        ("8khr_2024", "8khr_H_L", 0),
        ("9ivj_2026", "9ivj_H_L", 0),
    ]
    for old in YDIR.glob("*.yaml"): old.unlink()
    jobs = []
    for key, pref, lbl in specs:
        vh, vl, aseq, amsk = gab(pref)
        hm, lm = ab_msa[(vh, vl)]
        jid = f"CHIKV_E2AB_trimer__{'pos' if lbl else 'neg'}_{key}"
        lines = [
            "version: 1", "sequences:",
            "  - protein:", "      id: A", f"      sequence: {vh}", f"      msa: {hm}",
            "  - protein:", "      id: B", f"      sequence: {vl}", f"      msa: {lm}",
            "  - protein:", "      id: [C, D, E]", f"      sequence: {e2_ab}", f"      msa: {msa_e2.resolve()}",
        ]
        (YDIR / f"{jid}.yaml").write_text("\n".join(lines) + "\n")
        jobs.append({"job_id": jid, "ab_key": key, "label": lbl, "tot_res": len(vh)+len(vl)+3*len(e2_ab),
                     "ag_seqs_native": aseq, "ag_masks_native": amsk})
    jdf = pd.DataFrame(jobs)
    jdf.to_csv(BASE / "manifest.csv", index=False)

    env = dict(os.environ); env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        BOLTZ_BIN, "predict", str(YDIR), "--out_dir", str(ODIR),
        "--model", "boltz2", "--no_kernels",
        "--recycling_steps", "3", "--sampling_steps", "75",
        "--diffusion_samples", "4", "--max_parallel_samples", "1",
        "--num_subsampled_msa", "256", "--seed", "42",
        "--preprocessing-threads", "4", "--num_workers", "2",
        "--accelerator", "gpu", "--devices", "1",
    ]
    subprocess.run(cmd, env=env)

    proot = list(ODIR.glob("boltz_results_*/predictions"))[0]
    phys, _ = p16.scan_run("C3b", proot)

    # Also check intra-trimer C<->D<->E ipTM & whether Ab bridges >=2 protomers + E2 epitope F1 across all 4 models!
    extras = []
    for r in jdf.itertuples():
        jd = proot / r.job_id
        if not jd.exists(): continue
        pr = phys[phys["job_id"]==r.job_id].iloc[0]
        bi = int(pr["best_m"])
        c = json.loads((jd / f"confidence_{r.job_id}_model_{bi}.json").read_text())
        pci = c.get("pair_chains_iptm", {})
        tri_vals = [float(pci[str(i)][str(j)]) for i in (2,3,4) for j in (2,3,4) if i!=j and str(i) in pci and str(j) in pci[str(i)]]
        tri_iptm = round(float(np.mean(tri_vals)), 3) if tri_vals else 0.0
        # Compute per-model 5A overlap on E2
        f1s, tps = [], []
        if r.label == 1:
            for mi in range(4):
                cif = jd / f"{r.job_id}_model_{mi}.cif"
                # Check against native E2 contacts (summed over whichever protomer C/D/E Ab binds!)
                ov = c2m.compute_3d_epitope_overlap(cif, r.ag_seqs_native, r.ag_masks_native, 5.0)
                f1s.append(ov["ep_f1"] if ov else 0.0)
                tps.append(f"{ov['tp']}/{ov['true_n']}" if ov else "0/0")
        # Check how many protomers C/D/E Ab touches within 5A in best model
        st = gemmi.read_structure(str(jd / f"{r.job_id}_model_{bi}.cif"))[0]
        abp = np.array([[a.pos.x,a.pos.y,a.pos.z] for cid in ("A","B") for res in st[cid].get_polymer() for a in res if a.element.name!="H"], np.float32)
        touched = []
        for cid in ("C","D","E"):
            if not st.find_chain(cid): continue
            cp = np.array([[a.pos.x,a.pos.y,a.pos.z] for res in st[cid].get_polymer() for a in res if a.element.name!="H"], np.float32)
            if len(cp) and ((abp[:,None,:]-cp[None,:,:])**2).sum(-1).min() <= 25.0:
                touched.append(cid)
        extras.append({
            "job_id": r.job_id, "trimer_cde_iptm": tri_iptm, "protomers_touched": "".join(touched),
            "ep_f1_best": f1s[bi] if f1s else None, "ep_f1_oracle4": max(f1s) if f1s else None,
            "ep_all4": " | ".join(f"m{i}:{f:.2f}({t})" for i,(f,t) in enumerate(zip(f1s,tps))) if f1s else "",
        })
    res = jdf.drop(columns=["ag_seqs_native","ag_masks_native"]).merge(phys, on="job_id").merge(pd.DataFrame(extras), on="job_id")
    # Attach GFP decoy baseline
    c2p = pd.read_csv("results/boltz_3d_physics_audit.csv")
    gfp = c2p[(c2p["run"]=="C2") & (c2p["job_id"].str.startswith("DECOY_GFP__"))].copy()
    gfp["ab_key"] = gfp["job_id"].str.replace("DECOY_GFP__decoy_", "", regex=False)
    gi = gfp.set_index("ab_key")
    res["d_gfp_iptm"] = (res["iptm_best"] - res["ab_key"].map(gi["iptm_best"])).round(4)
    res["d_gfp_iptm_m"] = (res["iptm_mean"] - res["ab_key"].map(gi["iptm_mean"])).round(4)
    res["d_gfp_pae"] = (res["ab_key"].map(gi["top10_pae_best"]) - res["top10_pae_best"]).round(3)
    res.to_csv("results/boltz2_c3b_chikv_trimer.csv", index=False)

    print("\n=== CHIKV E2[0:265] HOMOTRIMER RESULTS (100% POST-CUTOFF) ===")
    print(res[["ab_key","label","iptm_best","iptm_mean","min_pae_best","trimer_cde_iptm","protomers_touched","d_gfp_iptm","d_gfp_pae","ep_f1_best","ep_all4"]].to_string(index=False))
    summ = {
        "n": int(len(res)),
        "raw_best": round(float(roc_auc_score(res["label"], res["iptm_best"])),4),
        "raw_mean": round(float(roc_auc_score(res["label"], res["iptm_mean"])),4),
        "min_pae": round(float(roc_auc_score(res["label"], -res["min_pae_best"])),4),
        "d_gfp_iptm": round(float(roc_auc_score(res["label"], res["d_gfp_iptm"])),4),
        "d_gfp_iptm_m": round(float(roc_auc_score(res["label"], res["d_gfp_iptm_m"])),4),
        "d_gfp_pae": round(float(roc_auc_score(res["label"], res["d_gfp_pae"])),4),
        "mean_trimer_cde_iptm": round(float(res["trimer_cde_iptm"].mean()),3),
    }
    Path("results/boltz2_c3b_summary.json").write_text(json.dumps(summ, indent=2))
    print("\nC3b SUMMARY:", json.dumps(summ, indent=2))
    print(f"Done in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
