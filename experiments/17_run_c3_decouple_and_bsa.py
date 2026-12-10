"""
Task #1 (Plan C3a):
  1) 6x UN-TEMPLATED full-length EBV_gH|gL|gp42 (1187-1205 aa, zero template!)
     -> cleanly decouples 'adding gp42' vs 'force:true 5T1D template' (C1 vs C3a vs C2).
  2) 12x Size-matched LARGE unrelated decoy BSA (PDB 3V03 chain A, 581 aa, un-templated)
     -> compares small decoy GFP (221 aa) vs size-matched BSA (581 aa) vs dual-decoy (GFP+BSA)/2
        on BOTH ipTM and min_pAE / top10_pAE across C1 (n=24) and C2 (n=20).
  3) 4x Public baseline on monomeric EBV_EBNA1_380_641 (262 aa, user's assay construct range!)
     -> also registers optional key 'EBV_EBNA1_380_641' in reference_viral_antigens.json.
"""
import os
import importlib.util, json, shutil, subprocess, sys, time
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
spec14 = importlib.util.spec_from_file_location("c2m", "src/14_run_boltz2_c2_templates.py")
c2m = importlib.util.module_from_spec(spec14); spec14.loader.exec_module(c2m)
spec16 = importlib.util.spec_from_file_location("p16", "src/16_audit_3d_physics.py")
p16 = importlib.util.module_from_spec(spec16); spec16.loader.exec_module(p16)

DATA_DIR = Path("data/processed")
RES_DIR = Path("results")
C3_DIR = Path("boltz_c3")
TPL_DIR = C3_DIR / "templates"
MSA_DIR = C3_DIR / "msa"
YAML_DIR = C3_DIR / "yamls"
OUT_DIR = C3_DIR / "out"
for d in (TPL_DIR, MSA_DIR, YAML_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
BOLTZ_PY = os.environ.get("BOLTZ_PY", sys.executable)
AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}


def rq(p: Path) -> str:
    with open(p) as f:
        f.readline()
        r0 = f.readline().strip()
    return r0.split(",")[1].strip().upper() if "," in r0 else ""


def prefetch_unpaired(tag: str, seq: str) -> str:
    dst = MSA_DIR / f"{tag}_L{len(seq)}.csv"
    if dst.exists() and dst.stat().st_size > 20 and rq(dst) == seq:
        print(f"  Reusing cached MSA {dst.name}")
        return str(dst.resolve())
    code = f"""
from pathlib import Path
from boltz.main import compute_msa
out = Path({str(MSA_DIR.resolve())!r})
tag = {f"{tag}_L{len(seq)}"!r}
print(f"  Fetching unpaired MSA for {{tag}}...", flush=True)
compute_msa(data={{tag: {seq!r}}}, target_id=tag, msa_dir=out,
            msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy")
p = out / f"{{tag}}.csv"
lines = p.read_text().splitlines()
clean = [lines[0]]
for i, ln in enumerate(lines[1:]):
    if "," not in ln: continue
    _, sq = ln.split(",", 1)
    clean.append(f"{{0 if i==0 else -1}},{{sq}}")
p.write_text("\\n".join(clean) + "\\n")
print(f"    -> {{p.name}}: {{len(clean)-1}} seqs", flush=True)
"""
    subprocess.run([BOLTZ_PY, "-c", code], check=True)
    return str(dst.resolve())


def main():
    t0 = time.time()
    # 1) Clean BSA (3V03 chain A, 581 aa) apo cif & sequence
    bsa_cif = c2m.export_clean_apo_cif(TPL_DIR / "3v03_raw.cif.gz", {"A": "A"}, TPL_DIR / "decoy_bsa_3v03_apo.cif")
    bsa_seq = c2m.extract_seq_from_cif(bsa_cif, "A")
    print(f"  BSA 3V03 chain A sequence len={len(bsa_seq)}")

    # 2) Register EBV_EBNA1_380_641 in reference_viral_antigens.json (non-destructive!)
    ref_path = DATA_DIR / "reference_viral_antigens.json"
    refs = json.loads(ref_path.read_text())
    c326_641 = refs["EBV_EBNA1_noGAr"].split("|")[1]  # P03211 326..641 (316 aa)
    ebna_380_641 = c326_641[380 - 326:]               # P03211 380..641 (262 aa)
    assert len(ebna_380_641) == 262
    if "EBV_EBNA1_380_641" not in refs:
        refs["EBV_EBNA1_380_641"] = ebna_380_641
        ref_path.write_text(json.dumps(refs, indent=2) + "\n")
        print(f"  Added EBV_EBNA1_380_641 ({len(ebna_380_641)} aa) to {ref_path}")

    # 3) Load existing C2 reused MSAs (zero cross-chain pairing collision!)
    c2_msa = Path("boltz_c2/reused_msa").resolve()
    ab_msa, ag_msa = {}, {}
    for hp in sorted(c2_msa.glob("ab_*_vh_*.csv")):
        pref = hp.name.split("_vh_")[0]
        lps = list(c2_msa.glob(f"{pref}_vl_*.csv"))
        if lps:
            ab_msa[(rq(hp), rq(lps[0]))] = (str(hp), str(lps[0]))
    for ap in sorted(c2_msa.glob("ag_*.csv")) + sorted(c2_msa.glob("new_*.csv")):
        q = rq(ap)
        if q: ag_msa[q] = str(ap)

    ag_msa[bsa_seq] = prefetch_unpaired("bsa_3v03", bsa_seq)
    ag_msa[ebna_380_641] = prefetch_unpaired("ebna1_380_641", ebna_380_641)

    ec = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet")
    def get_ab(pref):
        r = ec[ec["record_id"].str.startswith(pref)].iloc[0]
        return {"record_id": r["record_id"], "vh": r["vh"], "vl": r["vl"],
                "ag_seqs_native": r["ag_seqs"], "ag_masks_native": r["ag_masks"]}
    ab_pool = {
        "8yy6_Fab5":  get_ab("8yy6_D_F"),
        "9yka_nAb":   get_ab("9yka_D_E"),
        "7fbi_3A3":   get_ab("7fbi_H_L"),
        "7fbi_3A5":   get_ab("7fbi_N_M"),
        "9ivj_2026":  get_ab("9ivj_H_L"),
        "8khr_2024":  get_ab("8khr_H_L"),
        "8tnt_2024":  get_ab("8tnt_E_D"),
        "9bbn_2025":  get_ab("9bbn_M_N"),
        "9bhh_2025":  get_ab("9bhh_N_M"),
        "9iw2_C37":   get_ab("9iw2_H_L"),
    }
    eb = ec[ec["target_group"]=="target_EBV_EBNA1"].reset_index(drop=True)
    ab_pool["ebna1_lit1"] = {"record_id": eb.iloc[0]["record_id"], "vh": eb.iloc[0]["vh"], "vl": eb.iloc[0]["vl"], "ag_seqs_native": "", "ag_masks_native": ""}
    ab_pool["ebna1_lit2"] = {"record_id": eb.iloc[1]["record_id"], "vh": eb.iloc[1]["vh"], "vl": eb.iloc[1]["vl"], "ag_seqs_native": "", "ag_masks_native": ""}

    for old in YAML_DIR.glob("*.yaml"): old.unlink()
    jobs = []
    def add_job(panel, ab_key, label, cutoff, ag_chains):
        ab = ab_pool[ab_key]
        tag = ("pos_" if label == 1 else ("decoy_" if panel.startswith("DECOY") else "neg_")) + ab_key
        jid = f"{panel}__{tag}"
        hm, lm = ab_msa[(ab["vh"], ab["vl"])]
        lines = ["version: 1", "sequences:",
                 "  - protein:", "      id: A", f"      sequence: {ab['vh']}", f"      msa: {hm}",
                 "  - protein:", "      id: B", f"      sequence: {ab['vl']}", f"      msa: {lm}"]
        for ci, sq in enumerate(ag_chains):
            lines += ["  - protein:", f"      id: {chr(ord('C')+ci)}", f"      sequence: {sq}", f"      msa: {ag_msa[sq]}"]
        (YAML_DIR / f"{jid}.yaml").write_text("\n".join(lines) + "\n")
        jobs.append({"job_id": jid, "panel": panel, "ab_key": ab_key, "label": label, "cutoff_status": cutoff,
                     "n_ag_chains": len(ag_chains), "tot_res": len(ab["vh"])+len(ab["vl"])+sum(len(s) for s in ag_chains),
                     "ag_seqs_native": ab["ag_seqs_native"], "ag_masks_native": ab["ag_masks_native"]})

    # A) 6x UN-TEMPLATED full 3-chain EBV_gH|gL|gp42 (100% post-cutoff!)
    gh3 = refs["EBV_gH_gL_gp42"].split("|")
    for k, cs in [("9ivj_2026","post_cutoff_2026"), ("8khr_2024","post_cutoff_2024"), ("8tnt_2024","post_cutoff_2024")]:
        add_job("EBV_gHgLgp42_notpl", k, 1, cs, gh3)
    for k in ["8yy6_Fab5", "9bbn_2025", "9iw2_C37"]:
        add_job("EBV_gHgLgp42_notpl", k, 0, "hard_neg", gh3)

    # B) 12x Size-matched LARGE decoy BSA (3V03, 581 aa, un-templated)
    for k in ab_pool:
        add_job("DECOY_BSA", k, 0, "decoy", [bsa_seq])

    # C) 4x Public baseline on monomeric EBV_EBNA1_380_641 (262 aa)
    for k in ["ebna1_lit1", "ebna1_lit2"]:
        add_job("EBV_EBNA1_380_641", k, 1, "lit_nonpdb", [ebna_380_641])
    for k in ["8yy6_Fab5", "9iw2_C37"]:
        add_job("EBV_EBNA1_380_641", k, 0, "hard_neg", [ebna_380_641])

    jdf = pd.DataFrame(jobs)
    jdf.to_csv(C3_DIR / "manifest_c3a.csv", index=False)
    print(f"Prepared {len(jdf)} C3a jobs (6 untemplated gH|gL|gp42 + 12 BSA 581aa decoys + 4 EBNA1_380_641; max tot_res={jdf['tot_res'].max()}).")

    env = dict(**__import__("os").environ)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cmd = [
        BOLTZ_BIN, "predict", str(YAML_DIR),
        "--out_dir", str(OUT_DIR),
        "--model", "boltz2", "--no_kernels",
        "--recycling_steps", "3", "--sampling_steps", "75",
        "--diffusion_samples", "4", "--max_parallel_samples", "1",
        "--num_subsampled_msa", "256", "--seed", "42",
        "--preprocessing-threads", "4", "--num_workers", "2",
        "--accelerator", "gpu", "--devices", "1",
    ]
    print("CMD:", " ".join(cmd), flush=True)
    subprocess.run(cmd, env=env)

    # Scan predictions with full 3D physics + 5A cryo-EM epitope overlap
    pred_root = list(OUT_DIR.glob("boltz_results_*/predictions"))[0]
    phys_df, phys_m = p16.scan_run("C3a", pred_root)
    phys_df.to_csv(RES_DIR / "boltz_c3a_physics.csv", index=False)

    ep_rows = []
    for r in jdf.itertuples():
        jd = pred_root / r.job_id
        if not jd.exists(): continue
        f1s, tps = [], []
        if r.label == 1 and r.ag_seqs_native:
            for mi in range(4):
                cif = jd / f"{r.job_id}_model_{mi}.cif"
                if cif.exists():
                    ov = c2m.compute_3d_epitope_overlap(cif, r.ag_seqs_native, r.ag_masks_native, 5.0)
                    f1s.append(ov["ep_f1"] if ov else 0.0)
                    tps.append(f"{ov['tp']}/{ov['true_n']}" if ov else "0/0")
        pr = phys_df[phys_df["job_id"]==r.job_id]
        bi = int(pr.iloc[0]["best_m"]) if len(pr) else 0
        ep_rows.append({
            "job_id": r.job_id,
            "ep_f1_best_iptm": f1s[bi] if bi < len(f1s) else None,
            "ep_tp_best_iptm": tps[bi] if bi < len(tps) else "",
            "ep_f1_oracle4": max(f1s) if f1s else None,
            "ep_tp_all4": " | ".join(f"m{i}:{f:.2f}({t})" for i,(f,t) in enumerate(zip(f1s,tps))) if f1s else "",
        })
    res = jdf.drop(columns=["ag_seqs_native","ag_masks_native"]).merge(phys_df, on="job_id", how="inner").merge(pd.DataFrame(ep_rows), on="job_id", how="left")

    # Merge GFP (from C2) and BSA (from C3a) decoy maps
    c2_phys = pd.read_csv(RES_DIR / "boltz_3d_physics_audit.csv")
    gfp = c2_phys[(c2_phys["run"]=="C2") & (c2_phys["job_id"].str.startswith("DECOY_GFP__"))].copy()
    gfp["ab_key"] = gfp["job_id"].str.replace("DECOY_GFP__decoy_", "", regex=False)
    gfp_i = gfp.set_index("ab_key")
    bsa = res[res["panel"]=="DECOY_BSA"].set_index("ab_key")

    res["gfp_iptm_best"] = res["ab_key"].map(gfp_i["iptm_best"])
    res["bsa_iptm_best"] = res["ab_key"].map(bsa["iptm_best"])
    res["gfp_min_pae"] = res["ab_key"].map(gfp_i["min_pae_best"])
    res["bsa_min_pae"] = res["ab_key"].map(bsa["min_pae_best"])
    res["d_gfp_iptm"] = (res["iptm_best"] - res["gfp_iptm_best"]).round(4)
    res["d_bsa_iptm"] = (res["iptm_best"] - res["bsa_iptm_best"]).round(4)
    res["d_dual_iptm"] = (res["iptm_best"] - 0.5*(res["gfp_iptm_best"] + res["bsa_iptm_best"])).round(4)
    res["d_gfp_pae"] = (res["gfp_min_pae"] - res["min_pae_best"]).round(3)
    res["d_bsa_pae"] = (res["bsa_min_pae"] - res["min_pae_best"]).round(3)
    res.to_csv(RES_DIR / "boltz2_c3a_results.csv", index=False)

    print("\n=== 1. UN-TEMPLATED EBV_gH|gL|gp42 (DECOUPLING SUBUNIT vs TEMPLATE!) ===")
    g3 = res[res["panel"]=="EBV_gHgLgp42_notpl"]
    print(g3[["ab_key","label","iptm_best","iptm_mean","min_pae_best","ipde_best","d_gfp_iptm","d_bsa_iptm","d_gfp_pae","ep_f1_best_iptm","ep_tp_all4"]].to_string(index=False))

    print("\n=== 2. DECOY COMPARISON: GFP (221aa) vs BSA (581aa) STICKINESS ===")
    dc = pd.DataFrame({
        "ab_key": list(ab_pool.keys()),
        "gfp_iptm": [gfp_i.loc[k,"iptm_best"] for k in ab_pool],
        "bsa_iptm": [bsa.loc[k,"iptm_best"] if k in bsa.index else np.nan for k in ab_pool],
        "gfp_pae":  [gfp_i.loc[k,"min_pae_best"] for k in ab_pool],
        "bsa_pae":  [bsa.loc[k,"min_pae_best"] if k in bsa.index else np.nan for k in ab_pool],
    }).sort_values("gfp_iptm", ascending=False)
    print(dc.to_string(index=False))
    if dc["bsa_iptm"].notna().sum() >= 5:
        r_pear = dc[["gfp_iptm","bsa_iptm"]].corr().iloc[0,1]
        r_spear = dc[["gfp_iptm","bsa_iptm"]].corr(method="spearman").iloc[0,1]
        print(f"  GFP vs BSA stickiness correlation: Pearson r={r_pear:.3f}, Spearman rho={r_spear:.3f}")

    print("\n=== 3. MONOMERIC EBV_EBNA1_380_641 PUBLIC BASELINE ===")
    ge = res[res["panel"]=="EBV_EBNA1_380_641"]
    print(ge[["ab_key","label","iptm_best","iptm_mean","min_pae_best","ipde_best","d_gfp_iptm","d_bsa_iptm","d_gfp_pae"]].to_string(index=False))

    # 4) Compare GFP vs BSA vs Dual-Decoy across C1 (n=24) AND C2 (n=20)!
    summary = {}
    if len(g3) == 6:
        summary["EBV_gHgLgp42_notpl"] = {
            "raw_best": round(float(roc_auc_score(g3["label"], g3["iptm_best"])),4),
            "raw_mean": round(float(roc_auc_score(g3["label"], g3["iptm_mean"])),4),
            "min_pae": round(float(roc_auc_score(g3["label"], -g3["min_pae_best"])),4),
            "d_gfp_iptm": round(float(roc_auc_score(g3["label"], g3["d_gfp_iptm"])),4),
            "d_bsa_iptm": round(float(roc_auc_score(g3["label"], g3["d_bsa_iptm"])),4),
            "d_dual_iptm": round(float(roc_auc_score(g3["label"], g3["d_dual_iptm"])),4),
            "d_gfp_pae": round(float(roc_auc_score(g3["label"], g3["d_gfp_pae"])),4),
            "d_bsa_pae": round(float(roc_auc_score(g3["label"], g3["d_bsa_pae"])),4),
            "mean_ipde": round(float(g3["ipde_best"].mean()),2),
        }
    if len(ge) == 4:
        summary["EBV_EBNA1_380_641"] = {
            "raw_best": round(float(roc_auc_score(ge["label"], ge["iptm_best"])),4),
            "d_gfp_iptm": round(float(roc_auc_score(ge["label"], ge["d_gfp_iptm"])),4),
            "d_bsa_iptm": round(float(roc_auc_score(ge["label"], ge["d_bsa_iptm"])),4),
            "d_gfp_pae": round(float(roc_auc_score(ge["label"], ge["d_gfp_pae"])),4),
        }

    c1_meta = pd.read_csv(RES_DIR / "boltz2_c1_with_gfp_decoy.csv")
    c1_meta["job_id"] = c1_meta["panel"] + "__" + c1_meta["ab_name"]
    c1_p = c1_meta[["job_id","panel","ab_key","cutoff_status","label"]].merge(c2_phys[c2_phys["run"]=="C1"], on="job_id")
    c2_meta = pd.read_csv(RES_DIR / "boltz2_c2_results.csv")
    c2_meta = c2_meta[c2_meta["panel"]!="DECOY_GFP"].copy()
    c2_meta["job_id"] = c2_meta["panel"] + "__" + c2_meta["ab_name"]
    c2_p = c2_meta[["job_id","panel","ab_key","cutoff_status","label"]].merge(c2_phys[c2_phys["run"]=="C2"], on="job_id")

    print("\n=== 4. GFP (221aa) vs BSA (581aa) vs DUAL DECOY ON C1 (n=24) & C2 (n=20) ===")
    for tag, dfp in [("C1_24", c1_p), ("C2_20", c2_p)]:
        dfp = dfp.copy()
        dfp["d_gfp_i"] = dfp["iptm_best"] - dfp["ab_key"].map(gfp_i["iptm_best"])
        dfp["d_bsa_i"] = dfp["iptm_best"] - dfp["ab_key"].map(bsa["iptm_best"])
        dfp["d_dual_i"] = dfp["iptm_best"] - 0.5*(dfp["ab_key"].map(gfp_i["iptm_best"]) + dfp["ab_key"].map(bsa["iptm_best"]))
        dfp["d_gfp_im"] = dfp["iptm_mean"] - dfp["ab_key"].map(gfp_i["iptm_mean"])
        dfp["d_bsa_im"] = dfp["iptm_mean"] - dfp["ab_key"].map(bsa["iptm_mean"])
        dfp["d_dual_im"] = dfp["iptm_mean"] - 0.5*(dfp["ab_key"].map(gfp_i["iptm_mean"]) + dfp["ab_key"].map(bsa["iptm_mean"]))
        dfp["d_gfp_p"] = dfp["ab_key"].map(gfp_i["top10_pae_best"]) - dfp["top10_pae_best"]
        dfp["d_bsa_p"] = dfp["ab_key"].map(bsa["top10_pae_best"]) - dfp["top10_pae_best"]
        dfp["d_dual_p"] = 0.5*(dfp["ab_key"].map(gfp_i["top10_pae_best"]) + dfp["ab_key"].map(bsa["top10_pae_best"])) - dfp["top10_pae_best"]
        dp = dfp[(dfp["label"]==0) | (~dfp["cutoff_status"].str.startswith("pre_"))]
        summary[tag] = {}
        print(f"  --- {tag} ---")
        for col, sgn in [("iptm_best",1),("d_gfp_i",1),("d_bsa_i",1),("d_dual_i",1),
                         ("d_gfp_im",1),("d_bsa_im",1),("d_dual_im",1),
                         ("top10_pae_best",-1),("d_gfp_p",1),("d_bsa_p",1),("d_dual_p",1)]:
            ap = roc_auc_score(dfp["label"], sgn*dfp[col])
            apo = roc_auc_score(dp["label"], sgn*dp[col])
            mac = float(np.mean([roc_auc_score(g["label"], sgn*g[col]) for _, g in dfp.groupby("panel")]))
            pstr = " ".join(f"{p[:7]}={roc_auc_score(g['label'], sgn*g[col]):.2f}" for p, g in dfp.groupby("panel"))
            summary[tag][col] = {"pool": round(float(ap),4), "post": round(float(apo),4), "macro": round(float(mac),4)}
            print(f"    {col:15s}: pool={ap:.4f} | post={apo:.4f} | macro={mac:.4f}  [{pstr}]")

    (RES_DIR / "boltz2_c3a_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone C3a in {time.time()-t0:.1f}s -> results/boltz2_c3a_results.csv")


if __name__ == "__main__":
    main()
