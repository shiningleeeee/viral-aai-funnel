"""
Step 3: Heterogeneous Dual-Model 3D Co-Folding Benchmark — Chai-1 v2 (chai_lab==0.6.1)
on ALL GRAND_52 complexes (C1_24 + independent NEW_28, 26+/26-, exact 1+/1- degree balance).

Fairness & Rigor:
  - Reuses the EXACT SAME paired MSAs (.csv -> .aligned.pqt) used by Boltz-2.2.1!
  - use_esm_embeddings=False (pure MSA mode, apples-to-apples with Boltz-2; avoids 5.6 GB ESM2-3B).
  - num_trunk_recycles=3, num_diffn_timesteps=75, num_diffn_samples=4, seed=42 (exact match to Boltz-2!).
  - Strict cross-interface Ab (chains 0,1) <-> Ag (chains 2..c-1) symmetrized per_chain_pair_iptm
    and symmetrized PAE/PDE (NEVER naive global ipTM which is contaminated by VH<->VL!).
  - Runs longest complexes FIRST to validate 24 GB VRAM headroom immediately, with automatic
    2x2 diffusion-sample OOM fallback (4 samples total via seeds 42 & 43).
  - Resume-safe: writes results/chai1_grand52_results.csv after every single complex.
"""
import gc, json, os, shutil, time
from pathlib import Path
import gemmi
import numpy as np
import pandas as pd
import torch
import chai_lab.chai1 as c1

AA3 = {
    "ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I",
    "LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S",
    "THR":"T","VAL":"V","TRP":"W","TYR":"Y",
}

# In-RAM CPU cache for TorchScript components (saves ~35s disk reload per complex!)
_MODEL_CACHE = {}
_ORIG_LOAD = c1.load_exported

def _cached_load_exported(comp_key: str, device: torch.device):
    if comp_key not in _MODEL_CACHE:
        torch.jit.set_fusion_strategy([("STATIC", 0), ("DYNAMIC", 0)])
        local_path = c1.chai1_component(comp_key)
        _MODEL_CACHE[comp_key] = torch.jit.load(local_path, map_location="cpu")
    mod = _MODEL_CACHE[comp_key].to(device)
    return c1.ModuleWrapper(mod)

c1.load_exported = _cached_load_exported

def offload_all_to_cpu():
    for k, mod in _MODEL_CACHE.items():
        mod.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()

def compute_epitope_f1(cif_path: Path, ag_seqs_str: str, ag_masks_str: str, cutoff: float = 5.0):
    """Align native epitope mask onto predicted Ag chains (2..), compute <5A heavy-atom contact F1."""
    if not ag_seqs_str or "1" not in ag_masks_str or not cif_path.exists():
        return None
    from Bio.Align import PairwiseAligner
    aligner = PairwiseAligner()
    aligner.mode = "local"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5

    st = gemmi.read_structure(str(cif_path))
    model = st[0]
    chains = [ch for ch in model if len(list(ch.get_polymer())) > 0]
    if len(chains) < 3:
        return None
    ab_xyz = []
    for ch in chains[:2]:
        for res in ch.get_polymer():
            for at in res:
                if at.element.name != "H":
                    ab_xyz.append((at.pos.x, at.pos.y, at.pos.z))
    ab_xyz = np.asarray(ab_xyz, dtype=np.float32)

    # Extract predicted Ag chains & per-residue contact flag (<5A to any Ab heavy atom)
    pred_chains = []
    c2 = cutoff * cutoff
    for ch in chains[2:]:
        poly = list(ch.get_polymer())
        seq = "".join(AA3.get(res.name, "X") for res in poly)
        hit = np.zeros(len(poly), dtype=bool)
        for ri, res in enumerate(poly):
            rxyz = np.array([(at.pos.x, at.pos.y, at.pos.z) for at in res if at.element.name != "H"], dtype=np.float32)
            if len(rxyz) == 0:
                continue
            # Vectorized min squared dist
            d2 = ((rxyz[:, None, :] - ab_xyz[None, :, :]) ** 2).sum(axis=-1)
            if float(d2.min()) <= c2:
                hit[ri] = True
        pred_chains.append((seq, hit))

    nat_seqs = ag_seqs_str.split("|")
    nat_masks = ag_masks_str.split("|")
    tp = fp = fn = true_n = 0
    for ns, nm in zip(nat_seqs, nat_masks):
        if len(ns) != len(nm) or "1" not in nm:
            continue
        true_pos = {i for i, ch in enumerate(nm) if ch == "1"}
        true_n += len(true_pos)
        best_aln, best_sc, best_pc = None, -1e9, None
        for pseq, phit in pred_chains:
            aln = aligner.align(ns, pseq)[0]
            if aln.score > best_sc:
                best_sc, best_aln, best_pc = aln.score, aln, (pseq, phit)
        if best_aln is None or best_sc < 30:
            fn += len(true_pos)
            continue
        n_blocks, p_blocks = best_aln.aligned
        nat_to_pred = {}
        for (na, nb), (pa, pb) in zip(n_blocks, p_blocks):
            for k in range(nb - na):
                nat_to_pred[na + k] = pa + k
        p_hit_set = {i for i, v in enumerate(best_pc[1]) if v}
        t_mapped = {nat_to_pred[i] for i in true_pos if i in nat_to_pred}
        hit_tp = len(t_mapped & p_hit_set)
        tp += hit_tp
        fp += len(p_hit_set - t_mapped)
        fn += len(true_pos) - hit_tp
    if true_n == 0:
        return None
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {"tp": tp, "true_n": true_n, "pred_n": tp + fp, "ep_f1": round(f1, 4)}

def run_one_job(fasta_p: Path, out_d: Path, msa_d: Path, vh_len: int, vl_len: int, n_ag: int):
    """Run Chai-1 (4 diffusion samples, 75 steps, 3 recycles). Falls back to 2+2 if OOM."""
    out_d.mkdir(parents=True, exist_ok=True)
    nab = vh_len + vl_len

    def run_batch(sub_dir: Path, n_samp: int, seed: int):
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
        sub_dir.mkdir(parents=True, exist_ok=True)
        cand = c1.run_inference(
            fasta_file=fasta_p,
            output_dir=sub_dir,
            use_esm_embeddings=False,
            use_msa_server=False,
            msa_directory=msa_d,
            num_trunk_recycles=3,
            num_diffn_timesteps=75,
            num_diffn_samples=n_samp,
            seed=seed,
            device="cuda:0",
            low_memory=True,
        )
        recs = []
        for i, rd in enumerate(cand.ranking_data):
            pcm = rd.ptm_scores.per_chain_pair_iptm[0].detach().cpu().numpy()
            assert pcm.shape[0] == 2 + n_ag, f"Unexpected chain count {pcm.shape}"
            cr = [0.5 * (float(pcm[a, g]) + float(pcm[g, a])) for a in (0, 1) for g in range(2, 2 + n_ag)]
            pae = cand.pae[i].detach().cpu().numpy()
            pde = cand.pde[i].detach().cpu().numpy()
            sub_pae = 0.5 * (pae[:nab, nab:] + pae[nab:, :nab].T)
            sub_pde = 0.5 * (pde[:nab, nab:] + pde[nab:, :nab].T)
            flat_pae = np.sort(sub_pae.ravel())
            recs.append({
                "ab_ag_iptm": max(cr),
                "ab_ag_iptm_mean_pairs": float(np.mean(cr)),
                "global_iptm": float(rd.ptm_scores.interface_ptm[0]),
                "complex_ptm": float(rd.ptm_scores.complex_ptm[0]),
                "agg_score": float(rd.aggregate_score[0]),
                "min_pae": float(flat_pae[0]),
                "top10_pae": float(flat_pae[:10].mean()),
                "min_pde": float(sub_pde.min()),
                "has_clash": bool(rd.clash_scores.has_clash[0].item()) if hasattr(rd.clash_scores, "has_clash") else False,
                "cif_path": cand.cif_paths[i],
            })
        del cand
        offload_all_to_cpu()
        return recs

    try:
        return run_batch(out_d, 4, 42), "4x1"
    except torch.cuda.OutOfMemoryError:
        offload_all_to_cpu()
        print(f"    [OOM guard] Retrying {fasta_p.stem} with 2+2 samples (seeds 42,43)...", flush=True)
        r1 = run_batch(out_d / "s42", 2, 42)
        r2 = run_batch(out_d / "s43", 2, 43)
        return r1 + r2, "2+2"

def main():
    t0 = time.time()
    mdf = pd.read_csv("chai1_bench/manifest.csv")
    # Load native epitope masks for positives
    ec = pd.read_parquet("data/processed/ebv_chik_pos.parquet")
    ec_map = {r.record_id: (str(r.ag_seqs or ""), str(r.ag_masks or "")) for r in ec.itertuples(index=False)}
    b1 = pd.read_csv("boltz_bench/manifest.csv", dtype=str)
    b3 = pd.read_csv("boltz_c3c_expand/manifest.csv", dtype=str)
    jid_to_rid = {}
    for _, rr in b1.iterrows():
        jid_to_rid[rr["job_id"]] = rr["record_id"]
    for _, rr in b3.iterrows():
        jid_to_rid[rr["job_id"]] = rr["record_id"]

    out_csv = Path("results/chai1_grand52_results.csv")
    done_rows = []
    done_ids = set()
    if out_csv.exists():
        prev = pd.read_csv(out_csv)
        done_rows = prev.to_dict("records")
        done_ids = set(prev["job_id"].tolist())
        print(f"Resuming: {len(done_ids)}/52 already completed.", flush=True)

    # Sort LONGEST first so max VRAM (1024 aa) is stress-tested on job #1!
    mdf_run = mdf.sort_values(["tot_len", "job_id"], ascending=[False, True]).reset_index(drop=True)
    msa_dir = Path("chai1_bench/msas").resolve()
    out_root = Path("chai1_bench/out")
    out_root.mkdir(parents=True, exist_ok=True)

    for idx, r in enumerate(mdf_run.itertuples(index=False), 1):
        if r.job_id in done_ids:
            continue
        jt0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        recs, mode = run_one_job(
            Path(r.fasta), out_root / r.job_id, msa_dir,
            int(r.vh_len), int(r.vl_len), int(r.n_ag),
        )
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        iptms = [x["ab_ag_iptm"] for x in recs]
        bi = int(np.argmax(iptms))
        top2 = float(np.mean(sorted(iptms, reverse=True)[:2]))
        paes = [x["min_pae"] for x in recs]
        t10s = [x["top10_pae"] for x in recs]
        pdes = [x["min_pde"] for x in recs]
        f1_b, tp_b, f1_o, all_ep = np.nan, "", np.nan, ""
        rid = jid_to_rid.get(r.job_id, "")
        aseqs, amasks = ec_map.get(rid, ("", ""))
        if int(r.label) == 1 and aseqs and "1" in amasks:
            f1s, tps = [], []
            for x in recs:
                ov = compute_epitope_f1(Path(x["cif_path"]), aseqs, amasks, 5.0)
                f1s.append(ov["ep_f1"] if ov else 0.0)
                tps.append(f"{ov['tp']}/{ov['true_n']}" if ov else "0/0")
            f1_b, tp_b, f1_o = f1s[bi], tps[bi], max(f1s)
            all_ep = " | ".join(f"m{i}:{f:.2f}({t})" for i, (f, t) in enumerate(zip(f1s, tps)))

        row = {
            "cohort": r.cohort, "panel": r.panel, "ab_key": r.ab_key, "job_id": r.job_id,
            "cutoff_status": r.cutoff_status, "label": int(r.label), "tot_len": int(r.tot_len),
            "mode": mode, "sec": round(time.time() - jt0, 1), "vram_gb": round(vram_gb, 2),
            "c1_iptm_best": round(iptms[bi], 4),
            "c1_iptm_top2": round(top2, 4),
            "c1_iptm_mean": round(float(np.mean(iptms)), 4),
            "c1_iptm_min": round(float(np.min(iptms)), 4),
            "c1_n_ge_060": int(sum(v >= 0.60 for v in iptms)),
            "c1_global_iptm_best": round(recs[bi]["global_iptm"], 4),
            "c1_agg_best": round(max(x["agg_score"] for x in recs), 4),
            "c1_min_pae_best": round(float(min(paes)), 3),
            "c1_min_pae_at_best": round(recs[bi]["min_pae"], 3),
            "c1_top10_pae_best": round(float(min(t10s)), 3),
            "c1_min_pde_best": round(float(min(pdes)), 3),
            "c1_any_clash": int(any(x["has_clash"] for x in recs)),
            "c1_ep_f1_best": f1_b, "c1_ep_tp_best": tp_b, "c1_ep_f1_oracle4": f1_o, "c1_ep_all4": all_ep,
            "c1_iptm_all4": ",".join(f"{v:.4f}" for v in iptms),
        }
        done_rows.append(row)
        done_ids.add(r.job_id)
        pd.DataFrame(done_rows).to_csv(out_csv, index=False)
        elapsed = time.time() - t0
        rem = (52 - len(done_ids)) * (elapsed / max(1, len(done_ids) - (52 - len(mdf_run))))
        ep_s = f" ep_f1={f1_b:.2f}/{f1_o:.2f}({tp_b})" if not pd.isna(f1_b) else ""
        print(f"[{len(done_ids):02d}/52] {r.job_id:38s} L={r.tot_len:4d} y={r.label} "
              f"iptm={row['c1_iptm_best']:.4f} (mean={row['c1_iptm_mean']:.4f}) "
              f"pae={row['c1_min_pae_best']:5.2f} {mode} {row['sec']:5.1f}s {vram_gb:.1f}GB{ep_s}", flush=True)

    print(f"\nALL {len(done_ids)}/52 CHAI-1 COMPLEXES COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)

if __name__ == "__main__":
    main()
