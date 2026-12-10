"""
Production Chai-1 v2 Co-Folding Runner (`chai_lab==0.6.1`).
  - Strict cross-interface `per_chain_pair_iptm` (Ab [0,1] <-> Ag [2..]) & symmetric PAE/PDE.
  - `--boltz_msa_dir`: auto-converts Boltz-2 `.csv` MSAs -> Chai-1 `.aligned.pqt` (collision-free keys).
  - Built-in in-process `pandas >= 3.0` groupby compatibility patch for `chai_lab`.
  - In-RAM TorchScript cache + longest-first ordering + `2+2` OOM fallback + resume-safe CSV.
"""
from __future__ import annotations
import argparse, gc, hashlib, re, shutil, time
from pathlib import Path
import numpy as np, pandas as pd

AA3 = {"ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"}
POS_AT = {"LYS":{"NZ"}, "ARG":{"NH1","NH2","NE"}}
NEG_AT = {"ASP":{"OD1","OD2"}, "GLU":{"OE1","OE2"}}

def seq_sha256_basename(seq: str) -> str:
    return f"{hashlib.sha256(seq.strip().upper().encode()).hexdigest()}.aligned.pqt"

def read_fasta_records(fp: Path) -> list[tuple[str, str]]:
    recs, hdr, buf = [], None, []
    for raw in fp.read_text(encoding="utf-8").splitlines():
        ln = raw.strip()
        if not ln: continue
        if ln.startswith(">"):
            if hdr is not None: recs.append((hdr, "".join(buf).upper()))
            hdr, buf = ln[1:], []
        else: buf.append(ln)
    if hdr is not None: recs.append((hdr, "".join(buf).upper()))
    return recs

def convert_boltz_csv_to_aligned_pqt(csv_p: Path, out_dir: Path, pair_prefix: str | None = None,
                                     max_unpaired: int = 8192, overwrite: bool = False) -> Path:
    df = pd.read_csv(csv_p)
    if not {"key", "sequence"}.issubset(df.columns):
        raise ValueError(f"Expected (key, sequence) columns in {csv_p}")
    qseq = str(df.iloc[0]["sequence"]).strip().upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / seq_sha256_basename(qseq)
    if out_p.exists() and not overwrite:
        return out_p
    seqs, srcs, pkeys, comms, n_unp = [qseq], ["query"], [""], ["query"], 0
    for row in df.iloc[1:].itertuples(index=False):
        k, s = int(row.key), str(row.sequence).strip()
        if not s: continue
        if k > 0 and pair_prefix is not None:
            seqs.append(s); srcs.append("uniprot"); pkeys.append(f"{pair_prefix}_{k}"); comms.append("")
        elif n_unp < max_unpaired:
            n_unp += 1; seqs.append(s); srcs.append("uniref90" if n_unp <= 4096 else "bfd_uniclust")
            pkeys.append(""); comms.append("")
    pd.DataFrame({
        "sequence": pd.Series(seqs, dtype="string"),
        "source_database": pd.Series(srcs, dtype="string"),
        "pairing_key": pd.Series(pkeys, dtype="string"),
        "comment": pd.Series(comms, dtype="string"),
    }).to_parquet(out_p, index=False)
    return out_p

def index_and_convert_boltz_msas(boltz_msa_dir: Path, msa_out_dir: Path, fastas: list[Path], max_unpaired: int = 8192) -> int:
    seq_to_csv: dict[str, Path] = {}
    for cp in sorted(boltz_msa_dir.rglob("*.csv")):
        try:
            with open(cp, encoding="utf-8") as fh:
                if not fh.readline().strip().lower().startswith("key,sequence"): continue
                parts = fh.readline().strip().split(",", 1)
                if len(parts) == 2 and len(parts[1]) >= 20:
                    seq_to_csv.setdefault(parts[1].strip().upper(), cp)
        except Exception:
            continue
    conv, ab_ids = set(), {}
    for fp in fastas:
        recs = read_fasta_records(fp)
        if len(recs) < 3: continue
        vh, vl, ags = recs[0][1], recs[1][1], [s for _, s in recs[2:]]
        apref = ab_ids.setdefault((vh, vl), f"ab{len(ab_ids):04d}")
        for s in (vh, vl):
            if s in seq_to_csv: conv.add(convert_boltz_csv_to_aligned_pqt(seq_to_csv[s], msa_out_dir, apref, max_unpaired))
        gpref = f"ag_{hashlib.sha1(('|'.join(ags)).encode()).hexdigest()[:8]}" if len(ags) > 1 else None
        for s in ags:
            if s in seq_to_csv: conv.add(convert_boltz_csv_to_aligned_pqt(seq_to_csv[s], msa_out_dir, gpref, max_unpaired))
    return len(conv)

def _patch_chai_pandas3_compat() -> None:
    if int(pd.__version__.split(".", 1)[0]) < 3:
        return
    import torch, chai_lab.data.parsing.msas.aligned_pqt as apqt
    from einops import repeat
    from chai_lab.data.dataset.msas.msa_context import MSAContext, NO_PAIRING_KEY
    from chai_lab.data.parsing.msas.a3m import tokenize_sequences_to_arrays
    from chai_lab.data.parsing.msas.data_source import (
        MSADataSource, msa_dataset_source_to_int, msa_dataset_source_to_priority, msa_dataset_source_to_quota,
    )
    def _safe_parse(aligned_pqt_path, quota_sizes=msa_dataset_source_to_quota):
        raw = pd.read_parquet(aligned_pqt_path)
        apqt.AlignedParquetModel.validate(raw, inplace=True)
        assert raw.iloc[0]["source_database"] == "query"
        if quota_sizes is not None:
            raw = pd.concat([t.head(quota_sizes.get(MSADataSource(nm), 1_000_000) - 1)
                             for nm, t in raw.groupby("source_database", sort=False)], ignore_index=True)
        raw = raw.sort_values("source_database", key=lambda s: pd.Series([msa_dataset_source_to_priority[MSADataSource(x)] for x in s]))
        seqs, dels = tokenize_sequences_to_arrays(raw["sequence"].tolist())
        nt = seqs.shape[1]
        ph = torch.asarray([apqt.stable_hash_for_pairkey(k) if k else NO_PAIRING_KEY for k in raw["pairing_key"]], dtype=torch.int32)
        sd = torch.asarray([msa_dataset_source_to_int[MSADataSource(x)] for x in raw["source_database"]], dtype=torch.uint8)
        tok = torch.from_numpy(seqs)
        return MSAContext(tokens=tok, pairing_key_hash=repeat(ph, "s -> s t", t=nt),
                          deletion_matrix=torch.from_numpy(dels), sequence_source=repeat(sd, "s -> s t", t=nt),
                          mask=torch.ones_like(tok, dtype=torch.bool))
    apqt.parse_aligned_pqt_to_msa_context = _safe_parse

def _cif_salt_gly(cif_p: Path, check_gly: bool = True) -> tuple[float, float]:
    import gemmi
    if not cif_p.exists(): return np.nan, np.nan
    chs = [c for c in gemmi.read_structure(str(cif_p))[0] if len(list(c.get_polymer())) > 0]
    if len(chs) < 3: return np.nan, np.nan
    ab_p, ab_n, ab_a = [], [], []
    for c in chs[:2]:
        for r in c.get_polymer():
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                pt = (a.pos.x, a.pos.y, a.pos.z); ab_a.append(pt)
                if rn in POS_AT and a.name in POS_AT[rn]: ab_p.append(pt)
                elif rn in NEG_AT and a.name in NEG_AT[rn]: ab_n.append(pt)
    aba = np.asarray(ab_a, np.float32); ag_p, ag_n, g85 = [], [], 0
    for c in chs[2:]:
        poly = list(c.get_polymer())
        sidx = {m.start() for m in re.finditer(r"N(?=[^P][ST])", "".join(AA3.get(r.name.upper(),"X") for r in poly))} if check_gly else set()
        for i, r in enumerate(poly):
            rn = r.name.upper()
            for a in r:
                if a.element.name == "H": continue
                pt = (a.pos.x, a.pos.y, a.pos.z)
                if rn in POS_AT and a.name in POS_AT[rn]: ag_p.append(pt)
                elif rn in NEG_AT and a.name in NEG_AT[rn]: ag_n.append(pt)
            if i in sidx:
                nd = [a for a in r if a.name in ("ND2","CG","CA")]
                if nd and float(((aba - np.array([nd[0].pos.x, nd[0].pos.y, nd[0].pos.z], np.float32))**2).sum(-1).min()) <= 72.25:
                    g85 += 1
    sb = sum(int((((np.asarray(x, np.float32)[:,None,:] - np.asarray(y, np.float32)[None,:,:])**2).sum(-1) <= 16.0).sum())
             for x, y in ((ab_p, ag_n), (ab_n, ag_p)) if x and y)
    return sb, g85

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Chai-1 v2 Runner (with Boltz MSA reuse & OOM fallback)")
    ap.add_argument("--fasta_dir", default=None); ap.add_argument("--fasta", default=None)
    ap.add_argument("--out_dir", default="chai1_out/preds"); ap.add_argument("--out_csv", default="chai1_out/chai1_scores.csv")
    ap.add_argument("--msa_dir", default=None); ap.add_argument("--boltz_msa_dir", default=None)
    ap.add_argument("--msa_cache_dir", default="chai1_out/msas"); ap.add_argument("--max_unpaired", type=int, default=8192)
    ap.add_argument("--use_msa_server", action="store_true"); ap.add_argument("--use_esm_embeddings", action="store_true")
    ap.add_argument("--recycles", type=int, default=3); ap.add_argument("--steps", type=int, default=75)
    ap.add_argument("--samples", type=int, default=4); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--convert_msa_only", action="store_true")
    args = ap.parse_args(argv)

    fastas = ([Path(args.fasta)] if args.fasta else []) + (sorted(Path(args.fasta_dir).glob("*.fasta")) if args.fasta_dir else [])
    if not fastas: raise ValueError("Provide --fasta or --fasta_dir with .fasta files.")
    msa_dir = Path(args.msa_dir).resolve() if args.msa_dir else None
    if args.boltz_msa_dir:
        cd = Path(args.msa_cache_dir).resolve()
        print(f"Converted/verified {index_and_convert_boltz_msas(Path(args.boltz_msa_dir), cd, fastas, args.max_unpaired)} .aligned.pqt MSAs -> {cd}")
        msa_dir = cd
    if args.convert_msa_only: return

    import torch, chai_lab.chai1 as c1
    _patch_chai_pandas3_compat()
    cache: dict[str, torch.jit.ScriptModule] = {}
    def _cached_load(k: str, dev: torch.device):
        if k not in cache:
            torch.jit.set_fusion_strategy([("STATIC", 0), ("DYNAMIC", 0)])
            cache[k] = torch.jit.load(c1.chai1_component(k), map_location="cpu")
        return c1.ModuleWrapper(cache[k].to(dev))
    c1.load_exported = _cached_load
    def _offload():
        for m in cache.values(): m.to("cpu")
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    out_root, out_csv = Path(args.out_dir), Path(args.out_csv)
    out_root.mkdir(parents=True, exist_ok=True); out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    done = {str(r["job_id"]) for r in rows}
    meta = sorted([(sum(len(s) for _, s in rc), fp, len(rc[0][1]), len(rc[1][1]), len(rc)-2)
                   for fp in fastas for rc in [read_fasta_records(fp)] if len(rc) >= 3], key=lambda x: (-x[0], x[1].name))

    def _batch(fp, sd, ns, seed, nab, nag):
        if sd.exists(): shutil.rmtree(sd)
        sd.mkdir(parents=True, exist_ok=True)
        cand = c1.run_inference(fasta_file=fp, output_dir=sd, use_esm_embeddings=args.use_esm_embeddings,
                                use_msa_server=args.use_msa_server, msa_directory=msa_dir,
                                num_trunk_recycles=args.recycles, num_diffn_timesteps=args.steps,
                                num_diffn_samples=ns, seed=seed, device=args.device, low_memory=True)
        res = []
        for i, rd in enumerate(cand.ranking_data):
            pcm = rd.ptm_scores.per_chain_pair_iptm[0].detach().cpu().numpy()
            cr = [0.5*(float(pcm[a,g])+float(pcm[g,a])) for a in (0,1) for g in range(2, 2+nag)]
            pae, pde = cand.pae[i].detach().cpu().numpy(), cand.pde[i].detach().cpu().numpy()
            fl = np.sort((0.5*(pae[:nab,nab:]+pae[nab:,:nab].T)).ravel())
            res.append({"ip": max(cr), "gip": float(rd.ptm_scores.interface_ptm[0]), "agg": float(rd.aggregate_score[0]),
                        "pae": float(fl[0]), "t10": float(fl[:min(10,len(fl))].mean()),
                        "pde": float((0.5*(pde[:nab,nab:]+pde[nab:,:nab].T)).min()),
                        "clash": bool(rd.clash_scores.has_clash[0].item()) if hasattr(rd.clash_scores,"has_clash") else False,
                        "cif": cand.cif_paths[i]})
        del cand; _offload(); return res

    t0 = time.time()
    for tot, fp, vhl, vll, nag in meta:
        jid = fp.stem
        if jid in done: continue
        jt0 = time.time()
        if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
        try:
            res, mode = _batch(fp, out_root/jid, args.samples, args.seed, vhl+vll, nag), f"{args.samples}x1"
        except torch.cuda.OutOfMemoryError:
            _offload(); h = max(1, args.samples//2)
            res = _batch(fp, out_root/jid/"s0", h, args.seed, vhl+vll, nag) + (
                  _batch(fp, out_root/jid/"s1", args.samples-h, args.seed+1, vhl+vll, nag) if args.samples > h else [])
            mode = f"{h}+{args.samples-h}"
        vram = torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else 0.0
        ips = [x["ip"] for x in res]; bi = int(np.argmax(ips))
        pnl, abk = (jid.split("__",1)[0], re.sub(r"^(pos_|neg_|decoy_)", "", jid.split("__",1)[1])) if "__" in jid else ("default", jid)
        sb, g85 = _cif_salt_gly(Path(res[bi]["cif"]), not any(k in pnl.upper() for k in ("EBNA1","DECOY_GFP")))
        rows.append({"job_id": jid, "panel": pnl, "ab_key": abk, "tot_len": tot, "mode": mode, "sec": round(time.time()-jt0,1),
                     "vram_gb": round(vram,2), "c1_iptm_best": round(ips[bi],4),
                     "c1_iptm_top2": round(float(np.mean(sorted(ips, reverse=True)[:min(2,len(ips))])),4),
                     "c1_iptm_mean": round(float(np.mean(ips)),4), "c1_n_ge_060": int(sum(v>=0.60 for v in ips)),
                     "c1_global_iptm_best": round(res[bi]["gip"],4), "c1_agg_best": round(max(x["agg"] for x in res),4),
                     "c1_min_pae_best": round(min(x["pae"] for x in res),3), "c1_top10_pae_best": round(min(x["t10"] for x in res),3),
                     "c1_min_pde_best": round(min(x["pde"] for x in res),3),
                     "c1_salt_bridges_best": int(sb) if not np.isnan(sb) else np.nan,
                     "c1_gly_hit_85A_best": int(g85) if not np.isnan(g85) else np.nan,
                     "c1_any_clash": int(any(x["clash"] for x in res)), "c1_iptm_all": ",".join(f"{v:.4f}" for v in ips)})
        done.add(jid); pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"[{len(done):02d}/{len(meta)}] {jid:34s} L={tot:4d} c1={ips[bi]:.4f} {mode} {time.time()-jt0:5.1f}s {vram:.1f}GB", flush=True)
    print(f"Done {len(done)}/{len(meta)} Chai-1 runs in {(time.time()-t0)/60:.1f} min -> {out_csv}")

if __name__ == "__main__":
    main()
