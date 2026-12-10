"""
Task #2: Explicit Covalent N-Glycan Shielding (CCD: NAG bonded via Asn ND2 -> NAG C1) in Boltz-2.2.1!
  - EBV_gp350 (n=10, 425 aa + 15 covalent NAGs at all N-X-S/T sequons, 0/19-0/29 epitopes protein-only!)
  - EBV_gH/gL (n=6, 664|115 aa + 8 covalent NAGs [5 on gH + 3 on gL], 100% post-cutoff; 0% POS vs 66.7% NEG hit sequons!)
  * All MSAs 100% reused from boltz_c3c_expand/msa and boltz_c2/reused_msa (ZERO ColabFold calls!).
  * Cross-interface Ab<->Ag ipTM is extracted strictly on PROTEIN antigen chains (excluding NAG ligand chains!).
"""
import importlib.util, json, os, re, subprocess, sys, time
from pathlib import Path
import gemmi, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")
spec14 = importlib.util.spec_from_file_location("c2m", "src/14_run_boltz2_c2_templates.py")
c2m = importlib.util.module_from_spec(spec14); spec14.loader.exec_module(c2m)

BASE = Path("boltz_glycan")
YDIR, ODIR = BASE/"yamls", BASE/"out"
YDIR.mkdir(parents=True, exist_ok=True); ODIR.mkdir(parents=True, exist_ok=True)
BOLTZ_BIN = os.environ.get("BOLTZ_BIN", "boltz")
AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}

def rq(p: Path) -> str:
    with open(p) as f: f.readline(); return f.readline().strip().split(",")[1].strip().upper()

def find_sequons_1based(seq: str) -> list[int]:
    return [m.start() + 1 for m in re.finditer(r"N(?=[^P][ST])", seq)]

def write_glycan_yaml(path: Path, vh: str, vl: str, hm: str, lm: str, ag_chains: list[tuple[str, str]]):
    lines = [
        "version: 1", "sequences:",
        "  - protein:", "      id: A", f"      sequence: {vh}", f"      msa: {hm}",
        "  - protein:", "      id: B", f"      sequence: {vl}", f"      msa: {lm}",
    ]
    gly_ids, bonds = [], []
    # Unique single-letter IDs after protein antigen chains (C, D, ... -> E..Z)
    next_ord = ord("C") + len(ag_chains)
    for ci, (aseq, amsa) in enumerate(ag_chains):
        cid = chr(ord("C") + ci)
        lines += ["  - protein:", f"      id: {cid}", f"      sequence: {aseq}", f"      msa: {amsa}"]
        for pos1 in find_sequons_1based(aseq):
            assert aseq[pos1 - 1] == "N"
            gid = chr(next_ord); next_ord += 1
            gly_ids.append(gid)
            bonds.append((cid, pos1, gid))
    if gly_ids:
        lines += [
            "  - ligand:",
            f"      id: [{', '.join(gly_ids)}]",
            "      ccd: NAG",
        ]
        lines.append("constraints:")
        for cid, pos1, gid in bonds:
            lines += [
                "  - bond:",
                f"      atom1: [{cid}, {pos1}, ND2]",
                f"      atom2: [{gid}, 1, C1]",
            ]
    path.write_text("\n".join(lines) + "\n")
    return len(gly_ids)

def extract_prot_iptm(conf: dict, n_ag_prot: int):
    pci = conf.get("pair_chains_iptm", {})
    cr = []
    for a in (0, 1):
        row = pci.get(str(a), {})
        for g in range(2, 2 + n_ag_prot):
            vs = [float(x) for x in (row.get(str(g)), (pci.get(str(g)) or {}).get(str(a))) if x is not None]
            if vs: cr.append(float(np.mean(vs)))
    return max(cr) if cr else float(conf.get("iptm", 0.0))

def main():
    t0 = time.time()
    refs = json.loads(Path("data/processed/reference_viral_antigens.json").read_text())
    ec = pd.read_parquet("data/processed/ebv_chik_pos.parquet")

    # Index C2 & C3c MSAs
    c2_msa = Path("boltz_c2/reused_msa").resolve()
    c3c_msa = Path("boltz_c3c_expand/msa").resolve()
    ab_msa, ag_msa = {}, {}
    for hp in sorted(c2_msa.glob("ab_*_vh_*.csv")):
        pr = hp.name.split("_vh_")[0]
        lp = list(c2_msa.glob(f"{pr}_vl_*.csv"))[0]
        ab_msa[(rq(hp), rq(lp))] = (str(hp), str(lp))
    for hp in sorted(c3c_msa.glob("*_vh.csv")):
        lp = Path(str(hp).replace("_vh.csv", "_vl.csv"))
        if lp.exists():
            ab_msa[(rq(hp), rq(lp))] = (str(hp), str(lp))
    for ap in list(c2_msa.glob("ag_*.csv")) + list(c2_msa.glob("new_*.csv")) + list(c3c_msa.glob("gp350_*.csv")):
        ag_msa[rq(ap)] = str(ap)

    def get_row(rid):
        s = ec[ec["record_id"] == rid]
        if len(s) == 0: s = ec[ec["record_id"].str.startswith(rid)]
        return s.iloc[0]

    jobs = []
    # Panel 1: EBV_gp350 + 15 covalent NAGs (10 complexes)
    gp350_seq = refs["EBV_gp350"]
    gp350_panel = [
        ("8sm1_H_L", "gp350_8sm1", 1, "pre_2023"),
        ("8sgn_H_L", "gp350_8sgn", 1, "pre_2023"),
        ("8sic_A_B", "gp350_8sic", 1, "pre_2023"),
        ("9pf9_H_L", "gp350_9pf9", 1, "post_2025"),
        ("literature_p03200_18162", "gp350_lit1", 1, "nonpdb_lit"),
        ("8tnt_G_F", "gp42_8tnt", 0, "hard_neg"),
        ("8tnn_H_G", "gp42_8tnn", 0, "hard_neg"),
        ("8too_B_A", "gp42_8too", 0, "hard_neg"),
        ("literature_q8jux5_7200", "chik_lit1", 0, "hard_neg"),
        ("literature_q8jux5_8538", "chik_lit2", 0, "hard_neg"),
    ]
    for rid, ak, lbl, cs in gp350_panel:
        r = get_row(rid)
        hm, lm = ab_msa[(r["vh"], r["vl"])]
        jid = f"EBV_gp350_gly__{'pos' if lbl else 'neg'}_{ak}"
        ng = write_glycan_yaml(YDIR/f"{jid}.yaml", r["vh"], r["vl"], hm, lm, [(gp350_seq, ag_msa[gp350_seq])])
        jobs.append({"job_id": jid, "panel": "EBV_gp350_gly", "ab_key": ak, "label": lbl, "cutoff": cs,
                     "n_ag_prot": 1, "n_gly": ng, "ag_seqs": str(r["ag_seqs"] or ""), "ag_masks": str(r["ag_masks"] or "")})

    # Panel 2: EBV_gH/gL + 8 covalent NAGs (6 complexes, 100% post-cutoff!)
    gh_seq, gl_seq = refs["EBV_gH_gL"].split("|")
    ghgl_panel = [
        ("9ivj_H_L", "9ivj_2026", 1, "post_2026"),
        ("8khr_H_L", "8khr_2024", 1, "post_2024"),
        ("8tnt_E_D", "8tnt_2024", 1, "post_2024"),
        ("8yy6_D_F", "8yy6_Fab5", 0, "hard_neg"),
        ("9bbn_M_N", "9bbn_2025", 0, "hard_neg"),
        ("9iw2_H_L", "9iw2_C37",  0, "hard_neg"),
    ]
    for rid, ak, lbl, cs in ghgl_panel:
        r = get_row(rid)
        hm, lm = ab_msa[(r["vh"], r["vl"])]
        jid = f"EBV_gHgL_gly__{'pos' if lbl else 'neg'}_{ak}"
        ng = write_glycan_yaml(YDIR/f"{jid}.yaml", r["vh"], r["vl"], hm, lm, [(gh_seq, ag_msa[gh_seq]), (gl_seq, ag_msa[gl_seq])])
        jobs.append({"job_id": jid, "panel": "EBV_gHgL_gly", "ab_key": ak, "label": lbl, "cutoff": cs,
                     "n_ag_prot": 2, "n_gly": ng, "ag_seqs": str(r["ag_seqs"] or ""), "ag_masks": str(r["ag_masks"] or "")})

    jdf = pd.DataFrame(jobs)
    jdf.to_csv(BASE/"manifest.csv", index=False)
    print(f"Prepared {len(jdf)} covalent N-glycan Boltz-2 YAMLs (10 gp350+15NAG, 6 gH/gL+8NAG).", flush=True)

    # Quick 1-file schema validation before launching full GPU run
    chk_yaml = str((YDIR / f"{jobs[0]['job_id']}.yaml").resolve())
    subprocess.run([
        os.environ.get("BOLTZ_PY", sys.executable), "-c",
        f"from pathlib import Path; from boltz.data.parse.yaml import parse_yaml; "
        f"t = parse_yaml(Path({chk_yaml!r}), ccd={{}}, mol_dir=Path(os.environ.get('BOLTZ_CACHE', str(Path.home() / '.boltz'))) / 'mols', boltz2=True); "
        f"print('Schema check OK! chains=', len(t.record.chains), 'tokens=', len(t.structure.residues), 'bonds=', len(t.structure.bonds))"
    ], check=True)

    env = dict(os.environ); env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subprocess.run([
        BOLTZ_BIN, "predict", str(YDIR), "--out_dir", str(ODIR),
        "--model", "boltz2", "--no_kernels", "--recycling_steps", "3", "--sampling_steps", "75",
        "--diffusion_samples", "4", "--max_parallel_samples", "1", "--num_subsampled_msa", "256",
        "--seed", "42", "--preprocessing-threads", "4", "--num_workers", "2", "--accelerator", "gpu", "--devices", "1",
    ], env=env, check=True)

    proot = list(ODIR.glob("boltz_results_*/predictions"))[0]
    rows = []
    for r in jdf.itertuples():
        jd = proot / r.job_id
        confs = sorted(jd.glob(f"confidence_{r.job_id}_model_*.json"))
        if not confs:
            print(f"  MISSING: {r.job_id}"); continue
        iptms, ipdes, pae_mins = [], [], []
        for cp in confs:
            mi = int(cp.stem.split("_model_")[-1])
            c = json.loads(cp.read_text())
            iptms.append(extract_prot_iptm(c, int(r.n_ag_prot)))
            ipdes.append(float(c.get("complex_ipde", 0.0)))
            cif = jd / f"{r.job_id}_model_{mi}.cif"
            paep = jd / f"pae_{r.job_id}_model_{mi}.npz"
            if paep.exists() and cif.exists():
                m = gemmi.read_structure(str(cif))[0]
                nab = len(list(m["A"].get_polymer())) + len(list(m["B"].get_polymer()))
                nag = sum(len(list(m[chr(ord("C")+k)].get_polymer())) for k in range(int(r.n_ag_prot)))
                pae = np.load(paep)["pae"]
                sub = 0.5*(pae[:nab, nab:nab+nag] + pae[nab:nab+nag, :nab].T)
                pae_mins.append(float(sub.min()))
        bi = int(np.argmax(iptms))
        f1_b, tp_b, f1_o, all_ep = None, "", None, ""
        if r.label == 1 and r.ag_seqs and "1" in r.ag_masks:
            f1s, tps = [], []
            for mi in range(len(confs)):
                ov = c2m.compute_3d_epitope_overlap(jd / f"{r.job_id}_model_{mi}.cif", r.ag_seqs, r.ag_masks, 5.0)
                f1s.append(ov["ep_f1"] if ov else 0.0)
                tps.append(f"{ov['tp']}/{ov['true_n']}" if ov else "0/0")
            f1_b, tp_b, f1_o = f1s[bi], tps[bi], max(f1s)
            all_ep = " | ".join(f"m{i}:{f:.2f}({t})" for i,(f,t) in enumerate(zip(f1s,tps)))
        rows.append({
            "panel": r.panel, "ab_key": r.ab_key, "label": r.label, "cutoff": r.cutoff, "n_gly": r.n_gly,
            "iptm_best": round(iptms[bi], 4), "iptm_mean": round(float(np.mean(iptms)), 4),
            "min_pae_best": round(float(min(pae_mins)), 3) if pae_mins else np.nan,
            "ipde_best": round(ipdes[bi], 3),
            "ep_f1_best": f1_b, "ep_tp_best": tp_b, "ep_f1_oracle4": f1_o, "ep_all4": all_ep,
        })
    odf = pd.DataFrame(rows)
    odf.to_csv("results/boltz2_nglycan_results.csv", index=False)

    # Compare directly against un-glycosylated baselines!
    c3c = pd.read_csv("results/boltz2_c3c_new28.csv")
    c1  = pd.read_csv("results/boltz2_c1_with_gfp_decoy.csv")
    summ = {}
    for gpnl, base_df, bpnl in [("EBV_gp350_gly", c3c, "EBV_gp350"), ("EBV_gHgL_gly", c1, "EBV_gHgL")]:
        g = odf[odf["panel"]==gpnl]
        b = base_df[base_df["panel"]==bpnl]
        print(f"\n=== {gpnl} (n={len(g)}) ===")
        print(g[["ab_key","label","cutoff","iptm_best","iptm_mean","min_pae_best","ipde_best","ep_f1_best","ep_f1_oracle4","ep_all4"]].to_string(index=False))
        bcol = "iptm_best" if "iptm_best" in b.columns else "ab_ag_iptm_best"
        a_base = float(roc_auc_score(b["label"], b[bcol]))
        a_gly_b = float(roc_auc_score(g["label"], g["iptm_best"]))
        a_gly_m = float(roc_auc_score(g["label"], g["iptm_mean"]))
        a_gly_p = float(roc_auc_score(g["label"], -g["min_pae_best"]))
        summ[gpnl] = {"base_raw_best": round(a_base,4), "gly_best": round(a_gly_b,4), "gly_mean": round(a_gly_m,4), "gly_neg_pae": round(a_gly_p,4)}
        print(f"  [COMPARE] Protein-only={a_base:.4f} -> +NAG best={a_gly_b:.4f} | mean={a_gly_m:.4f} | -pAE={a_gly_p:.4f}")
    Path("results/boltz2_nglycan_summary.json").write_text(json.dumps(summ, indent=2))
    print(f"\nDone N-glycan experiment in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
