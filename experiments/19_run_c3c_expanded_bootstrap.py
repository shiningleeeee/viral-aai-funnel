"""
Task #2 (Plan C3c): STRICTLY INDEPENDENT, 100% EXACT DEGREE-BALANCED EXPANSION PANEL (28 viral + 14 GFP = 42 jobs)
  - 14 BRAND-NEW unique antibodies (ZERO overlap with C1's 12 antibodies — NO 8yy6 or 9iw2 reuse!).
  - EXACT degree balance: EVERY single antibody appears ONCE as positive and ONCE as hard cross-viral negative!
      * EBV_gp350 (425 aa): 5 pos + 5 hard neg = 10
      * EBV_gp42  (190 aa): 5 pos + 5 hard neg = 10
      * CHIKV_E2_E1 (782 aa, C1 exact): 4 non-PDB literature pos + 4 hard neg = 8
      * DECOY_GFP (1EMA, 221 aa, force:true 2.0A exact C2): 14 decoys
  - Evaluates paired 10,000-resample bootstrap 95% CI & two-sided p-value for ΔGFP_ipTM and Δtop10_pAE vs raw on:
      1) NEW_28 strictly independent held-out panel
      2) NEW_POST_NONPDB subgroup (only post-2023-09 PDBs + non-PDB literature)
      3) GRAND_52 combined panel (C1_24 + NEW_28, 26 unique Abs, 6 viral targets)
      4) GRAND_POST_NONPDB combined subgroup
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

BASE = Path("boltz_c3c_expand")
YDIR, ODIR, MDIR = BASE / "yamls", BASE / "out", BASE / "msa"
for d in (YDIR, ODIR, MDIR): d.mkdir(parents=True, exist_ok=True)
BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
BOLTZ_PY = os.environ.get("BOLTZ_PY", sys.executable)
AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}

def rq(p: Path) -> str:
    with open(p) as f: f.readline(); r0 = f.readline().strip()
    return r0.split(",")[1].strip().upper() if "," in r0 else ""

def paired_bootstrap_auc(y, s_base, s_new, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); sb = np.asarray(s_base); sn = np.asarray(s_new)
    n = len(y)
    a_b = float(roc_auc_score(y, sb))
    a_n = float(roc_auc_score(y, sn))
    diffs, ab_s, an_s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yi = y[idx]
        if yi.min() == yi.max(): continue
        vb = roc_auc_score(yi, sb[idx])
        vn = roc_auc_score(yi, sn[idx])
        ab_s.append(vb); an_s.append(vn); diffs.append(vn - vb)
    diffs = np.array(diffs)
    p_two = float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return {
        "base": round(a_b, 4), "base_ci95": [round(float(np.percentile(ab_s, 2.5)), 4), round(float(np.percentile(ab_s, 97.5)), 4)],
        "new":  round(a_n, 4), "new_ci95":  [round(float(np.percentile(an_s, 2.5)), 4), round(float(np.percentile(an_s, 97.5)), 4)],
        "delta": round(a_n - a_b, 4), "delta_ci95": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
        "p_two_sided": round(min(1.0, p_two), 4),
    }

def main():
    t0 = time.time()
    refs = json.loads(Path("data/processed/reference_viral_antigens.json").read_text())
    ec = pd.read_parquet("data/processed/ebv_chik_pos.parquet")

    # Select 14 BRAND-NEW unique antibodies (zero overlap with C1!)
    gp350_ids = [
        ("8sm1_H_L", "gp350_8sm1", "pre_cutoff_2023"),
        ("8sgn_H_L", "gp350_8sgn", "pre_cutoff_2023"),
        ("8sic_A_B", "gp350_8sic", "pre_cutoff_2023"),
        ("9pf9_H_L", "gp350_9pf9", "post_cutoff_2025"),
        ("literature_p03200_18162", "gp350_lit1", "nonpdb_lit"),
    ]
    gp42_ids = [
        ("8tnt_G_F", "gp42_8tnt", "post_cutoff_2024"),
        ("8tnn_H_G", "gp42_8tnn", "post_cutoff_2024"),
        ("8too_B_A", "gp42_8too", "post_cutoff_2024"),
        ("7yoy_E_I", "gp42_7yoyE", "pre_cutoff_2023"),
        ("7yoy_F_J", "gp42_7yoyF", "pre_cutoff_2023"),
    ]
    chik_ids = [
        ("literature_q8jux5_7200", "chik_lit1", "nonpdb_lit"),
        ("literature_q8jux5_8538", "chik_lit2", "nonpdb_lit"),
        ("literature_q8jux5_8687", "chik_lit3", "nonpdb_lit"),
        ("literature_q8jux5_9039", "chik_lit4", "nonpdb_lit"),
    ]

    ab_info = {}
    for rid, key, cs in gp350_ids + gp42_ids + chik_ids:
        sub = ec[ec["record_id"] == rid]
        if len(sub) == 0:
            sub = ec[ec["record_id"].str.startswith(rid)]
        r = sub.iloc[0]
        ab_info[key] = {"record_id": r["record_id"], "vh": r["vh"], "vl": r["vl"], "cutoff": cs,
                        "ag_seqs_native": str(r["ag_seqs"] or ""), "ag_masks_native": str(r["ag_masks"] or "")}
    print(f"Selected {len(ab_info)} brand-new unique antibodies (zero overlap with C1).")

    # Reuse cached antigen MSAs (gp42, E2, E1, GFP)
    ag_msa = {}
    c2_msa = Path("boltz_c2/reused_msa").resolve()
    for p in sorted(c2_msa.glob("ag_*.csv")) + sorted(c2_msa.glob("new_*.csv")):
        q = rq(p)
        if q: ag_msa[q] = str(p)

    gfp_cif = str(Path("boltz_c2/templates/decoy_gfp_1ema_apo.cif").resolve())
    st_g = gemmi.read_structure(gfp_cif)
    gfp_seq = "".join(AA3[r.name.upper()] for r in st_g[0]["A"].get_polymer() if r.name.upper() in AA3)
    gp350_seq = refs["EBV_gp350"]
    gp42_seq = refs["EBV_gp42"]
    e2_seq, e1_seq = refs["CHIKV_E2_E1"].split("|")

    # Pre-fetch gp350 (1 chain) + 14 paired VH+VL antibody MSAs ONCE!
    to_fetch_abs = {}
    for k, d in ab_info.items():
        hp, lp = MDIR / f"{k}_vh.csv", MDIR / f"{k}_vl.csv"
        if not (hp.exists() and lp.exists() and hp.stat().st_size > 20 and lp.stat().st_size > 20):
            to_fetch_abs[k] = (d["vh"], d["vl"])
    need_gp350 = not (MDIR / f"gp350_L{len(gp350_seq)}.csv").exists()

    if to_fetch_abs or need_gp350:
        payload = json.dumps({"abs": to_fetch_abs, "gp350": gp350_seq if need_gp350 else ""})
        code = f"""
import json, time
from pathlib import Path
from boltz.main import compute_msa
pl = json.loads({payload!r})
out = Path({str(MDIR.resolve())!r})
if pl["gp350"]:
    sq = pl["gp350"]; tag = f"gp350_L{{len(sq)}}"
    print(f"  Fetching gp350 ({{len(sq)}} aa)...", flush=True)
    compute_msa(data={{tag: sq}}, target_id=tag, msa_dir=out,
                msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy")
    p = out / f"{{tag}}.csv"
    ls = p.read_text().splitlines()
    cl = [ls[0]] + [f"{{0 if i==0 else -1}},{{ln.split(',',1)[1]}}" for i,ln in enumerate(ls[1:]) if ',' in ln]
    p.write_text("\\n".join(cl) + "\\n")
    print(f"    -> {{p.name}}: {{len(cl)-1}} seqs", flush=True)
for idx, (k, (vh, vl)) in enumerate(pl["abs"].items(), 1):
    print(f"  [{{idx}}/{{len(pl['abs'])}}] Fetching paired VH+VL for {{k}}...", flush=True)
    for attempt in range(3):
        try:
            compute_msa(data={{f"{{k}}_vh": vh, f"{{k}}_vl": vl}}, target_id=k, msa_dir=out,
                        msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy")
            break
        except Exception as e:
            print(f"    retry {{attempt+1}} after error: {{e}}", flush=True)
            time.sleep(10)
"""
        subprocess.run([BOLTZ_PY, "-c", code], check=True)

    ag_msa[gp350_seq] = str((MDIR / f"gp350_L{len(gp350_seq)}.csv").resolve())
    assert gp42_seq in ag_msa and e2_seq in ag_msa and e1_seq in ag_msa and gfp_seq in ag_msa

    for old in YDIR.glob("*.yaml"): old.unlink()
    jobs = []
    def add_job(panel, ab_key, label, ag_chains, tpl_cif=None, tpl_ids=None, thr=2.0):
        ab = ab_info[ab_key]
        tag = ("pos_" if label==1 else ("decoy_" if panel=="DECOY_GFP" else "neg_")) + ab_key
        jid = f"{panel}__{tag}"
        hm = str((MDIR / f"{ab_key}_vh.csv").resolve())
        lm = str((MDIR / f"{ab_key}_vl.csv").resolve())
        lines = ["version: 1", "sequences:",
                 "  - protein:", "      id: A", f"      sequence: {ab['vh']}", f"      msa: {hm}",
                 "  - protein:", "      id: B", f"      sequence: {ab['vl']}", f"      msa: {lm}"]
        ag_ids = []
        for ci, sq in enumerate(ag_chains):
            cid = chr(ord("C")+ci); ag_ids.append(cid)
            lines += ["  - protein:", f"      id: {cid}", f"      sequence: {sq}", f"      msa: {ag_msa[sq]}"]
        if tpl_cif:
            lines += ["templates:", f"  - cif: {tpl_cif}", f"    chain_id: [{', '.join(ag_ids)}]",
                      f"    template_id: [{', '.join(tpl_ids)}]", "    force: true", f"    threshold: {thr}"]
        (YDIR / f"{jid}.yaml").write_text("\n".join(lines) + "\n")
        jobs.append({
            "job_id": jid, "panel": panel, "ab_key": ab_key, "record_id": ab["record_id"],
            "label": label, "cutoff_status": ab["cutoff"] if label==1 else ("decoy" if panel=="DECOY_GFP" else "hard_neg"),
            "tot_res": len(ab["vh"])+len(ab["vl"])+sum(len(s) for s in ag_chains),
            "ag_seqs_native": ab["ag_seqs_native"], "ag_masks_native": ab["ag_masks_native"],
        })

    # Exact degree-balanced: EVERY ab appears 1x pos, 1x neg!
    for _, k, _ in gp350_ids:
        add_job("EBV_gp350", k, 1, [gp350_seq])
    for k in ("gp42_8tnt", "gp42_8tnn", "gp42_8too", "chik_lit1", "chik_lit2"):
        add_job("EBV_gp350", k, 0, [gp350_seq])

    for _, k, _ in gp42_ids:
        add_job("EBV_gp42", k, 1, [gp42_seq])
    for k in ("gp350_8sm1", "gp350_8sgn", "gp350_9pf9", "chik_lit3", "chik_lit4"):
        add_job("EBV_gp42", k, 0, [gp42_seq])

    for _, k, _ in chik_ids:
        add_job("CHIKV_E2E1_lit", k, 1, [e2_seq, e1_seq])
    for k in ("gp350_8sic", "gp350_lit1", "gp42_7yoyE", "gp42_7yoyF"):
        add_job("CHIKV_E2E1_lit", k, 0, [e2_seq, e1_seq])

    # 14 GFP (1EMA) decoys
    for k in ab_info:
        add_job("DECOY_GFP", k, 0, [gfp_seq], gfp_cif, ["A"], 2.0)

    jdf = pd.DataFrame(jobs)
    # Verify exact 1+ / 1- degree balance per antibody!
    vchk = jdf[jdf["panel"]!="DECOY_GFP"].groupby(["ab_key","label"]).size().unstack(fill_value=0)
    assert (vchk[0]==1).all() and (vchk[1]==1).all(), f"Degree imbalance!\n{vchk}"
    jdf.to_csv(BASE / "manifest.csv", index=False)
    print(f"Prepared {len(jdf)} jobs (28 EXACT degree-balanced viral + 14 GFP decoys; max tot_res={jdf['tot_res'].max()}).")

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
    phys, _ = p16.scan_run("C3c", proot)

    # Epitope overlap for structural positives
    eprows = []
    for r in jdf.itertuples():
        jd = proot / r.job_id
        if not jd.exists(): continue
        f1_b, tp_b, f1_o = None, "", None
        if r.label == 1 and r.ag_seqs_native and "1" in r.ag_masks_native:
            pr = phys[phys["job_id"]==r.job_id].iloc[0]
            bi = int(pr["best_m"])
            f1s, tps = [], []
            for mi in range(4):
                cif = jd / f"{r.job_id}_model_{mi}.cif"
                if cif.exists():
                    ov = c2m.compute_3d_epitope_overlap(cif, r.ag_seqs_native, r.ag_masks_native, 5.0)
                    f1s.append(ov["ep_f1"] if ov else 0.0)
                    tps.append(f"{ov['tp']}/{ov['true_n']}" if ov else "0/0")
            if f1s:
                f1_b = f1s[bi]; tp_b = tps[bi]; f1_o = max(f1s)
        eprows.append({"job_id": r.job_id, "ep_f1_best": f1_b, "ep_tp_best": tp_b, "ep_f1_oracle4": f1_o})

    new_df = jdf.drop(columns=["ag_seqs_native","ag_masks_native"]).merge(phys, on="job_id").merge(pd.DataFrame(eprows), on="job_id")
    gfp_n = new_df[new_df["panel"]=="DECOY_GFP"].set_index("ab_key")
    new_v = new_df[new_df["panel"]!="DECOY_GFP"].copy()
    new_v["gfp_iptm_best"] = new_v["ab_key"].map(gfp_n["iptm_best"])
    new_v["gfp_iptm_mean"] = new_v["ab_key"].map(gfp_n["iptm_mean"])
    new_v["gfp_min_pae"] = new_v["ab_key"].map(gfp_n["min_pae_best"])
    new_v["gfp_top10_pae"] = new_v["ab_key"].map(gfp_n["top10_pae_best"])
    new_v["d_gfp_iptm"] = (new_v["iptm_best"] - new_v["gfp_iptm_best"]).round(4)
    new_v["d_gfp_iptm_mean"] = (new_v["iptm_mean"] - new_v["gfp_iptm_mean"]).round(4)
    new_v["d_gfp_min_pae"] = (new_v["gfp_min_pae"] - new_v["min_pae_best"]).round(3)
    new_v["d_gfp_top10_pae"] = (new_v["gfp_top10_pae"] - new_v["top10_pae_best"]).round(3)
    new_v["cohort"] = "NEW_28"
    new_df.to_csv("results/boltz2_c3c_all42.csv", index=False)
    new_v.to_csv("results/boltz2_c3c_new28.csv", index=False)

    print("\n=== STRICTLY INDEPENDENT NEW_28 PANEL (14+ / 14-, EXACT DEGREE-BALANCED, 0 C1 OVERLAP!) ===")
    print(new_v[["panel","ab_key","cutoff_status","label","iptm_best","gfp_iptm_best","d_gfp_iptm","min_pae_best","d_gfp_top10_pae","ep_f1_best","ep_tp_best"]].to_string(index=False))

    print("\n--- Per-panel NEW_28 AUROC ---")
    for pnl, g in new_v.groupby("panel", sort=False):
        print(f"  {pnl:15s} (n={len(g):2d}): raw={roc_auc_score(g['label'],g['iptm_best']):.4f} | mean={roc_auc_score(g['label'],g['iptm_mean']):.4f} | -pae={roc_auc_score(g['label'],-g['min_pae_best']):.4f} | ΔGFP_i={roc_auc_score(g['label'],g['d_gfp_iptm']):.4f} | ΔGFP_im={roc_auc_score(g['label'],g['d_gfp_iptm_mean']):.4f} | ΔGFP_p={roc_auc_score(g['label'],g['d_gfp_top10_pae']):.4f}")

    # Combine with C1_24 -> GRAND_52!
    c1_m = pd.read_csv("results/boltz2_c1_with_gfp_decoy.csv")
    c1_m["job_id"] = c1_m["panel"] + "__" + c1_m["ab_name"]
    allp = pd.read_csv("results/boltz_3d_physics_audit.csv")
    c1_p = c1_m[["job_id","panel","ab_key","cutoff_status","label"]].merge(allp[allp["run"]=="C1"], on="job_id")
    gfp_o = allp[(allp["run"]=="C2") & (allp["job_id"].str.startswith("DECOY_GFP__"))].copy()
    gfp_o["ab_key"] = gfp_o["job_id"].str.replace("DECOY_GFP__decoy_", "", regex=False)
    go = gfp_o.set_index("ab_key")
    c1_p["gfp_iptm_best"] = c1_p["ab_key"].map(go["iptm_best"])
    c1_p["gfp_iptm_mean"] = c1_p["ab_key"].map(go["iptm_mean"])
    c1_p["gfp_min_pae"] = c1_p["ab_key"].map(go["min_pae_best"])
    c1_p["gfp_top10_pae"] = c1_p["ab_key"].map(go["top10_pae_best"])
    c1_p["d_gfp_iptm"] = c1_p["iptm_best"] - c1_p["gfp_iptm_best"]
    c1_p["d_gfp_iptm_mean"] = c1_p["iptm_mean"] - c1_p["gfp_iptm_mean"]
    c1_p["d_gfp_min_pae"] = c1_p["gfp_min_pae"] - c1_p["min_pae_best"]
    c1_p["d_gfp_top10_pae"] = c1_p["gfp_top10_pae"] - c1_p["top10_pae_best"]
    c1_p["cohort"] = "C1_24"

    cols = ["cohort","panel","ab_key","cutoff_status","label","iptm_best","iptm_mean","min_pae_best","top10_pae_best",
            "gfp_iptm_best","d_gfp_iptm","d_gfp_iptm_mean","d_gfp_min_pae","d_gfp_top10_pae"]
    grand = pd.concat([c1_p[cols], new_v[cols]], ignore_index=True)
    grand.to_csv("results/boltz2_grand52.csv", index=False)

    # Also check stickiness correlation on NEW_28: does gfp_iptm correlate with FALSE-POSITIVE target ipTM (label==0)?
    neg_new = new_v[new_v["label"]==0]
    neg_all = grand[grand["label"]==0]
    r_new = float(neg_new[["gfp_iptm_best","iptm_best"]].corr().iloc[0,1])
    rho_new = float(neg_new[["gfp_iptm_best","iptm_best"]].corr(method="spearman").iloc[0,1])
    r_all = float(neg_all[["gfp_iptm_best","iptm_best"]].corr().iloc[0,1])
    rho_all = float(neg_all[["gfp_iptm_best","iptm_best"]].corr(method="spearman").iloc[0,1])
    print(f"\n=== FALSE-POSITIVE STICKINESS CORRELATION (GFP ipTM vs hard-negative target ipTM) ===")
    print(f"  NEW_28 negs (n={len(neg_new)}): Pearson r={r_new:.3f}, Spearman rho={rho_new:.3f}")
    print(f"  GRAND_52 negs (n={len(neg_all)}): Pearson r={r_all:.3f}, Spearman rho={rho_all:.3f}")

    # 10,000-resample paired bootstrap tests!
    def is_post(df):
        return df[(df["label"]==0) | (~df["cutoff_status"].str.startswith("pre_"))]

    boot = {
        "fp_corr_new_negs": {"n": int(len(neg_new)), "pearson_r": round(r_new,3), "spearman_rho": round(rho_new,3)},
        "fp_corr_all_negs": {"n": int(len(neg_all)), "pearson_r": round(r_all,3), "spearman_rho": round(rho_all,3)},
    }
    for name, sub in [
        ("C1_24", c1_p),
        ("NEW_28_INDEPENDENT", new_v),
        ("NEW_POST_NONPDB", is_post(new_v)),
        ("GRAND_52_ALL", grand),
        ("GRAND_POST_NONPDB", is_post(grand)),
    ]:
        boot[name] = {
            "n": int(len(sub)), "n_pos": int(sub["label"].sum()), "n_neg": int((sub["label"]==0).sum()),
            "d_gfp_iptm_vs_raw": paired_bootstrap_auc(sub["label"], sub["iptm_best"], sub["d_gfp_iptm"]),
            "d_gfp_iptm_mean_vs_raw": paired_bootstrap_auc(sub["label"], sub["iptm_best"], sub["d_gfp_iptm_mean"]),
            "d_gfp_top10_pae_vs_raw": paired_bootstrap_auc(sub["label"], sub["iptm_best"], sub["d_gfp_top10_pae"]),
            "neg_min_pae_vs_raw": paired_bootstrap_auc(sub["label"], sub["iptm_best"], -sub["min_pae_best"]),
            "d_gfp_top10_pae_vs_pae": paired_bootstrap_auc(sub["label"], -sub["top10_pae_best"], sub["d_gfp_top10_pae"]),
        }
        print(f"\n=== BOOTSTRAP 10,000x: {name} (n={len(sub)}, {int(sub['label'].sum())}+/{int((sub['label']==0).sum())}-) ===")
        for k, v in boot[name].items():
            if isinstance(v, dict):
                print(f"  {k:24s}: {v['base']:.4f} {v['base_ci95']} -> {v['new']:.4f} {v['new_ci95']} | Δ={v['delta']:+.4f} {v['delta_ci95']} | p={v['p_two_sided']:.4f}")

    Path("results/boltz2_grand52_bootstrap.json").write_text(json.dumps(boot, indent=2))
    print(f"\nDone C3c in {time.time()-t0:.1f}s -> results/boltz2_grand52.csv & boltz2_grand52_bootstrap.json")

if __name__ == "__main__":
    main()
