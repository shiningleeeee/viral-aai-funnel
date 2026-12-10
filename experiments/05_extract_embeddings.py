import os
import json
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

DATA_DIR = Path("data/processed")
CACHE_DIR = Path("data/cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def collect_unique_sequences():
    """Collect every unique VH, VL, paired (VH,VL), and individual antigen chain across all splits & eval sets."""
    vh_set, vl_set, pair_set, ag_set = set(), set(), set(), set()

    files = [
        "train_pos_strict.parquet",
        "train_pos_family.parquet",
        "train_pos_family_plus_close.parquet",
        "train_pos_sabdab_only.parquet",
        "val_bal.parquet",
        "test_bal.parquet",
        "test_sabdab_bal.parquet",
        "ebv_chik_pos.parquet",
        "ebv_chik_bal.parquet",
        "eval_absci.parquet",
        "eval_abbd.parquet",
    ]
    for fn in files:
        p = DATA_DIR / fn
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["vh", "vl", "ag_seqs"])
        vh_set.update(df["vh"].dropna().astype(str).tolist())
        vl_set.update(df["vl"].dropna().astype(str).tolist())
        pair_set.update(zip(df["vh"].dropna().astype(str), df["vl"].dropna().astype(str)))
        for s in df["ag_seqs"].dropna().astype(str):
            for c in s.split("|"):
                if c:
                    ag_set.add(c)

    ref_p = DATA_DIR / "reference_viral_antigens.json"
    if ref_p.exists():
        refs = json.loads(ref_p.read_text())
        for s in refs.values():
            for c in s.split("|"):
                if c:
                    ag_set.add(c)

    # Also include 200 non-EBV/non-CHIKV clinical antibodies from Thera-SAbDab if present (for background specificity eval)
    vh_list = sorted(vh_set)
    vl_list = sorted(vl_set)
    ag_list = sorted(ag_set)
    pair_list = sorted(pair_set)
    return vh_list, vl_list, ag_list, pair_list


@torch.inference_mode()
def extract_esm2_flat(seqs, model_name, out_prefix, device="cuda", max_tokens=16384):
    """
    Extract per-residue FP16 embeddings using ESM-2 and store in a flat contiguous .fp16.npy + .idx.json
    (offsets [start, length] in rows). Mean-pooled embeddings also saved as .mean.fp16.npy.
    """
    bin_path = CACHE_DIR / f"{out_prefix}.fp16.bin"
    mean_path = CACHE_DIR / f"{out_prefix}.mean.fp16.npy"
    idx_path = CACHE_DIR / f"{out_prefix}.idx.json"

    if bin_path.exists() and idx_path.exists() and mean_path.exists():
        meta = json.loads(idx_path.read_text())
        if meta.get("model") == model_name and meta.get("n_seqs") == len(seqs):
            print(f"[SKIP] {out_prefix} already cached ({len(seqs)} seqs, dim={meta['dim']})")
            return

    t0 = time.time()
    print(f"[ESM2] Loading {model_name} for {out_prefix} ({len(seqs)} seqs)...")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16)
    model.eval().to(device)
    dim = model.config.hidden_size

    # Sort by length for tight dynamic batching
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    total_res = sum(len(s) for s in seqs)
    print(f"  Total residues: {total_res:,} | max_len={max(len(s) for s in seqs)} | est size={total_res*dim*2/1e9:.2f} GB")

    # Pre-allocate memmap file on disk
    mm = np.memmap(bin_path, dtype=np.float16, mode="w+", shape=(total_res, dim))
    means = np.zeros((len(seqs), dim), dtype=np.float16)
    offsets = [None] * len(seqs)

    # Pre-assign contiguous offsets in original index order
    cur = 0
    for i, s in enumerate(seqs):
        offsets[i] = (cur, len(s))
        cur += len(s)

    # Form dynamic token-budget batches
    batches = []
    cur_b, cur_max = [], 0
    for idx in order:
        L = len(seqs[idx]) + 2
        nxt_max = max(cur_max, L)
        if cur_b and nxt_max * (len(cur_b) + 1) > max_tokens:
            batches.append(cur_b)
            cur_b, cur_max = [idx], L
        else:
            cur_b.append(idx)
            cur_max = nxt_max
    if cur_b:
        batches.append(cur_b)

    done = 0
    for bi, b_idx in enumerate(batches):
        b_seqs = [seqs[i] for i in b_idx]
        enc = tok(b_seqs, return_tensors="pt", padding=True, truncation=False, add_special_tokens=True)
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)

        out = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        # Strip <cls> at pos 0 and <eos> at pos L+1
        out_fp16 = out.to(torch.float16).cpu().numpy()
        for k, orig_i in enumerate(b_idx):
            st, L = offsets[orig_i]
            rep = out_fp16[k, 1:1+L, :]
            mm[st:st+L] = rep
            means[orig_i] = rep.astype(np.float32).mean(axis=0).astype(np.float16)
        done += len(b_idx)
        if (bi + 1) % max(1, len(batches) // 10) == 0 or bi == len(batches) - 1:
            print(f"  [{out_prefix}] {done}/{len(seqs)} ({100*done/len(seqs):.1f}%) elapsed={time.time()-t0:.1f}s")

    mm.flush()
    del mm
    np.save(mean_path, means)
    seq_to_i = {s: i for i, s in enumerate(seqs)}
    idx_meta = {
        "model": model_name,
        "n_seqs": len(seqs),
        "total_res": total_res,
        "dim": dim,
        "offsets": offsets,
        "seq_to_i": seq_to_i,
    }
    idx_path.write_text(json.dumps(idx_meta))
    del model
    torch.cuda.empty_cache()
    print(f"[DONE] {out_prefix} saved in {time.time()-t0:.1f}s ({bin_path.stat().st_size/1e9:.2f} GB)")


@torch.inference_mode()
def extract_igbert_paired(seqs, model_name, out_prefix, device="cuda", max_tokens=16384):
    """Extract per-residue FP16 embeddings for single antibody chains (VH or VL) using Exscientia/IgBert."""
    bin_path = CACHE_DIR / f"{out_prefix}.fp16.bin"
    mean_path = CACHE_DIR / f"{out_prefix}.mean.fp16.npy"
    idx_path = CACHE_DIR / f"{out_prefix}.idx.json"

    if bin_path.exists() and idx_path.exists() and mean_path.exists():
        meta = json.loads(idx_path.read_text())
        if meta.get("model") == model_name and meta.get("n_seqs") == len(seqs):
            print(f"[SKIP] {out_prefix} already cached ({len(seqs)} seqs, dim={meta['dim']})")
            return

    t0 = time.time()
    print(f"[IgBert] Loading {model_name} for {out_prefix} ({len(seqs)} seqs)...")
    tok = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    model = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16, add_pooling_layer=False)
    model.eval().to(device)
    dim = model.config.hidden_size

    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    total_res = sum(len(s) for s in seqs)
    print(f"  Total residues: {total_res:,} | dim={dim} | est size={total_res*dim*2/1e9:.2f} GB")

    mm = np.memmap(bin_path, dtype=np.float16, mode="w+", shape=(total_res, dim))
    means = np.zeros((len(seqs), dim), dtype=np.float16)
    offsets = []
    cur = 0
    for s in seqs:
        offsets.append((cur, len(s)))
        cur += len(s)

    batches, cur_b, cur_max = [], [], 0
    for idx in order:
        L = len(seqs[idx]) + 2
        nm = max(cur_max, L)
        if cur_b and nm * (len(cur_b) + 1) > max_tokens:
            batches.append(cur_b); cur_b, cur_max = [idx], L
        else:
            cur_b.append(idx); cur_max = nm
    if cur_b:
        batches.append(cur_b)

    done = 0
    for bi, b_idx in enumerate(batches):
        # ProtBert / IgBert expects space-separated amino acids
        b_spaced = [" ".join(list(seqs[i])) for i in b_idx]
        enc = tok(b_spaced, return_tensors="pt", padding=True, add_special_tokens=True)
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attn_mask = enc["attention_mask"].to(device, non_blocking=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        out_fp16 = out.to(torch.float16).cpu().numpy()
        for k, orig_i in enumerate(b_idx):
            st, L = offsets[orig_i]
            rep = out_fp16[k, 1:1+L, :]
            mm[st:st+L] = rep
            means[orig_i] = rep.astype(np.float32).mean(axis=0).astype(np.float16)
        done += len(b_idx)
        if (bi + 1) % max(1, len(batches) // 5) == 0 or bi == len(batches) - 1:
            print(f"  [{out_prefix}] {done}/{len(seqs)} ({100*done/len(seqs):.1f}%) elapsed={time.time()-t0:.1f}s")

    mm.flush()
    del mm
    np.save(mean_path, means)
    idx_meta = {
        "model": model_name,
        "n_seqs": len(seqs),
        "total_res": total_res,
        "dim": dim,
        "offsets": offsets,
        "seq_to_i": {s: i for i, s in enumerate(seqs)},
    }
    idx_path.write_text(json.dumps(idx_meta))
    del model
    torch.cuda.empty_cache()
    print(f"[DONE] {out_prefix} saved in {time.time()-t0:.1f}s ({bin_path.stat().st_size/1e9:.2f} GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--esm_model", default="facebook/esm2_t33_650M_UR50D")
    ap.add_argument("--ab_model", default="Exscientia/IgBert")
    ap.add_argument("--skip_igbert", action="store_true")
    args = ap.parse_args()

    vh_list, vl_list, ag_list, pair_list = collect_unique_sequences()
    print(f"Unique sequences collected: VH={len(vh_list)}, VL={len(vl_list)}, Ag_chains={len(ag_list)}, (VH,VL) pairs={len(pair_list)}")

    # Extract ESM-2 650M for VH, VL, and every individual antigen chain!
    extract_esm2_flat(vh_list, args.esm_model, "vh_esm2_650m", max_tokens=20480)
    extract_esm2_flat(vl_list, args.esm_model, "vl_esm2_650m", max_tokens=20480)
    extract_esm2_flat(ag_list, args.esm_model, "ag_esm2_650m", max_tokens=12288)

    if not args.skip_igbert:
        try:
            extract_igbert_paired(vh_list, args.ab_model, "vh_igbert", max_tokens=20480)
            extract_igbert_paired(vl_list, args.ab_model, "vl_igbert", max_tokens=20480)
        except Exception as e:
            print(f"[WARN] IgBert extraction failed ({e}); continuing with ESM-2 650M.")


if __name__ == "__main__":
    main()
