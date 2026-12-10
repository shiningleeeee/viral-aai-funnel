"""
Step 2 of Plan A (v3):
  1) Incrementally extend ESM-2 650M caches (reusing 100% of existing v2 embeddings!)
     for newly unlocked uncapped training & experimental hard-negative sequences.
  2) Extract TRUE PAIRED Exscientia/IgBert embeddings: [CLS] VH [SEP] VL [SEP]
     so every VH residue attends across its paired VL partner (and vice versa!),
     then save cleanly sliced per-residue FP16 embeddings (pair_igbert_v3) + mean/CDR-mean embeddings!
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, str(Path(__file__).parent))
from features import annotate_cdr_approx

DATA_DIR = Path("data/processed")
CACHE_DIR = Path("data/cache")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def collect_all_v3():
    vh_s, vl_s, ag_s, pair_s = set(), set(), set(), set()
    files = [
        "train_pos_strict_v3.parquet",
        "train_pos_family_v3.parquet",
        "train_hard_exp_v3.parquet",
        "train_pos_strict.parquet",
        "train_pos_family.parquet",
        "val_bal.parquet",
        "test_bal.parquet",
        "test_sabdab_bal.parquet",
        "ebv_chik_pos.parquet",
        "eval_absci.parquet",
        "eval_abbd.parquet",
    ]
    for fn in files:
        p = DATA_DIR / fn
        if not p.exists():
            continue
        df = pd.read_parquet(p, columns=["vh", "vl", "ag_seqs"])
        vhs = df["vh"].dropna().astype(str).tolist()
        vls = df["vl"].dropna().astype(str).tolist()
        vh_s.update(vhs)
        vl_s.update(vls)
        pair_s.update(f"{h}|{l}" for h, l in zip(vhs, vls))
        for s in df["ag_seqs"].dropna().astype(str):
            for c in s.split("|"):
                if c:
                    ag_s.add(c)
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())
    for s in refs.values():
        for c in s.split("|"):
            if c:
                ag_s.add(c)
    return sorted(vh_s), sorted(vl_s), sorted(ag_s), sorted(pair_s)


@torch.inference_mode()
def extend_esm2_incremental(all_seqs, old_prefix, new_prefix, model_name="facebook/esm2_t33_650M_UR50D", max_tokens=16384):
    new_bin = CACHE_DIR / f"{new_prefix}.fp16.bin"
    new_idx = CACHE_DIR / f"{new_prefix}.idx.json"
    new_mean = CACHE_DIR / f"{new_prefix}.mean.fp16.npy"
    if new_bin.exists() and new_idx.exists() and new_mean.exists():
        m = json.loads(new_idx.read_text())
        if m.get("n_seqs") == len(all_seqs):
            print(f"[SKIP] {new_prefix} already complete ({len(all_seqs)} seqs)")
            return

    t0 = time.time()
    old_meta = json.loads((CACHE_DIR / f"{old_prefix}.idx.json").read_text())
    dim = int(old_meta["dim"])
    old_s2i = old_meta["seq_to_i"]
    old_offs = old_meta["offsets"]
    old_mm = np.memmap(CACHE_DIR / f"{old_prefix}.fp16.bin", dtype=np.float16, mode="r", shape=(int(old_meta["total_res"]), dim))
    old_means = np.load(CACHE_DIR / f"{old_prefix}.mean.fp16.npy")

    missing = [i for i, s in enumerate(all_seqs) if s not in old_s2i]
    print(f"[ESM2-INC] {new_prefix}: total={len(all_seqs)}, reused={len(all_seqs)-len(missing)}, NEW={len(missing)}")

    tot_res = sum(len(s) for s in all_seqs)
    mm = np.memmap(new_bin, dtype=np.float16, mode="w+", shape=(tot_res, dim))
    means = np.zeros((len(all_seqs), dim), dtype=np.float16)
    offsets = []
    cur = 0
    for s in all_seqs:
        offsets.append((cur, len(s)))
        cur += len(s)

    # Copy cached embeddings fast
    for i, s in enumerate(all_seqs):
        oi = old_s2i.get(s)
        if oi is not None:
            ost, oL = old_offs[oi]
            nst, nL = offsets[i]
            mm[nst:nst+nL] = old_mm[ost:ost+oL]
            means[i] = old_means[oi]
    del old_mm

    if missing:
        tok = AutoTokenizer.from_pretrained(model_name)
        mod = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16).eval().to(DEVICE)
        order = sorted(missing, key=lambda i: len(all_seqs[i]))
        batches, cb, cm = [], [], 0
        for idx in order:
            L = len(all_seqs[idx]) + 2
            nm = max(cm, L)
            if cb and nm * (len(cb) + 1) > max_tokens:
                batches.append(cb); cb, cm = [idx], L
            else:
                cb.append(idx); cm = nm
        if cb: batches.append(cb)
        done = 0
        for bi, b_idx in enumerate(batches):
            bs = [all_seqs[i] for i in b_idx]
            enc = tok(bs, return_tensors="pt", padding=True, add_special_tokens=True)
            out = mod(input_ids=enc["input_ids"].to(DEVICE), attention_mask=enc["attention_mask"].to(DEVICE)).last_hidden_state
            out_np = out.to(torch.float16).cpu().numpy()
            for k, orig_i in enumerate(b_idx):
                st, L = offsets[orig_i]
                rep = out_np[k, 1:1+L]
                mm[st:st+L] = rep
                means[orig_i] = rep.astype(np.float32).mean(axis=0).astype(np.float16)
            done += len(b_idx)
            if (bi + 1) % max(1, len(batches)//4) == 0 or bi == len(batches)-1:
                print(f"  [{new_prefix}] embedded {done}/{len(missing)} new seqs ({time.time()-t0:.1f}s)")
        del mod
        torch.cuda.empty_cache()

    mm.flush(); del mm
    np.save(new_mean, means)
    new_idx.write_text(json.dumps({
        "model": model_name, "n_seqs": len(all_seqs), "total_res": tot_res,
        "dim": dim, "offsets": offsets, "seq_to_i": {s: i for i, s in enumerate(all_seqs)},
    }))
    print(f"[DONE] {new_prefix} ({new_bin.stat().st_size/1e9:.2f} GB, {time.time()-t0:.1f}s)")


@torch.inference_mode()
def extract_paired_igbert(pair_keys, out_prefix="pair_igbert_v3", model_name="Exscientia/IgBert", max_tokens=16384):
    """
    TRUE PAIRED IgBert encoding: [CLS] H_1 ... H_Lh [SEP] L_1 ... L_Ll [SEP]
    Saves concatenated residue embeddings of length (Lh + Ll) per pair (so VH=[:Lh], VL=[Lh:]),
    plus separate full-mean & CDR-mean embeddings [N, 4, dim] for fast CDR-focused Dual-Encoders!
    """
    bin_path = CACHE_DIR / f"{out_prefix}.fp16.bin"
    idx_path = CACHE_DIR / f"{out_prefix}.idx.json"
    pool_path = CACHE_DIR / f"{out_prefix}.pooled.fp16.npy"  # [N, 4, dim]: vh_mean, vh_cdr, vl_mean, vl_cdr
    if bin_path.exists() and idx_path.exists() and pool_path.exists():
        m = json.loads(idx_path.read_text())
        if m.get("n_seqs") == len(pair_keys):
            print(f"[SKIP] {out_prefix} already cached ({len(pair_keys)} pairs)")
            return

    t0 = time.time()
    print(f"[PAIRED-IgBert] Loading {model_name} for {len(pair_keys)} TRUE paired (VH [SEP] VL) antibodies...")
    tok = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    mod = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16, add_pooling_layer=False).eval().to(DEVICE)
    dim = int(mod.config.hidden_size)
    sep_id = tok.sep_token_id
    cls_id = tok.cls_token_id

    pairs = [k.split("|") for k in pair_keys]
    tot_res = sum(len(h) + len(l) for h, l in pairs)
    print(f"  Total paired residues: {tot_res:,} | dim={dim} | est size={tot_res*dim*2/1e9:.2f} GB")

    mm = np.memmap(bin_path, dtype=np.float16, mode="w+", shape=(tot_res, dim))
    pooled = np.zeros((len(pair_keys), 4, dim), dtype=np.float16)
    offsets = []
    cur = 0
    for h, l in pairs:
        offsets.append((cur, len(h), len(l)))
        cur += len(h) + len(l)

    order = sorted(range(len(pair_keys)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    batches, cb, cm = [], [], 0
    for idx in order:
        L = len(pairs[idx][0]) + len(pairs[idx][1]) + 3
        nm = max(cm, L)
        if cb and nm * (len(cb) + 1) > max_tokens:
            batches.append(cb); cb, cm = [idx], L
        else:
            cb.append(idx); cm = nm
    if cb: batches.append(cb)

    checked = False
    done = 0
    for bi, b_idx in enumerate(batches):
        # Use HuggingFace pair tokenization: [CLS] H... [SEP] L... [SEP] with token_type_ids!
        h_txts = [" ".join(list(pairs[i][0])) for i in b_idx]
        l_txts = [" ".join(list(pairs[i][1])) for i in b_idx]
        enc = tok(h_txts, l_txts, return_tensors="pt", padding=True, add_special_tokens=True)
        ids = enc["input_ids"]
        if not checked:
            lh0, ll0 = len(pairs[b_idx[0]][0]), len(pairs[b_idx[0]][1])
            assert ids[0, 0].item() == cls_id, f"Expected CLS at 0, got {ids[0,0].item()}"
            assert ids[0, 1 + lh0].item() == sep_id, f"Expected SEP at {1+lh0}, got {ids[0,1+lh0].item()}"
            assert ids[0, 2 + lh0 + ll0].item() == sep_id, f"Expected SEP at {2+lh0+ll0}"
            print(f"  [PASS] Verified exact paired tokenization: [CLS] VH({lh0}) [SEP] VL({ll0}) [SEP] (token_type_ids present: {'token_type_ids' in enc})")
            checked = True

        kwargs = {
            "input_ids": ids.to(DEVICE, non_blocking=True),
            "attention_mask": enc["attention_mask"].to(DEVICE, non_blocking=True),
        }
        if "token_type_ids" in enc:
            kwargs["token_type_ids"] = enc["token_type_ids"].to(DEVICE, non_blocking=True)
        out = mod(**kwargs).last_hidden_state.to(torch.float16).cpu().numpy()

        for k, orig_i in enumerate(b_idx):
            st, lh, ll = offsets[orig_i]
            vh_s, vl_s = pairs[orig_i]
            vh_rep = out[k, 1:1+lh]
            vl_rep = out[k, 2+lh:2+lh+ll]
            mm[st:st+lh] = vh_rep
            mm[st+lh:st+lh+ll] = vl_rep

            vf, lf = vh_rep.astype(np.float32), vl_rep.astype(np.float32)
            pooled[orig_i, 0] = vf.mean(axis=0).astype(np.float16)
            pooled[orig_i, 2] = lf.mean(axis=0).astype(np.float16)
            hc = annotate_cdr_approx(vh_s, True)
            lc = annotate_cdr_approx(vl_s, False)
            # CDR-weighted mean: emphasize CDR3 (3x) and CDR1/2 (1.5x) over FR (0.0)
            hw = 1.5 * hc[:, 0] + 1.5 * hc[:, 1] + 3.0 * hc[:, 2]
            lw = 1.5 * lc[:, 0] + 1.5 * lc[:, 1] + 3.0 * lc[:, 2]
            pooled[orig_i, 1] = ((vf * hw[:, None]).sum(0) / hw.sum()).astype(np.float16) if hw.sum() > 0 else pooled[orig_i, 0]
            pooled[orig_i, 3] = ((lf * lw[:, None]).sum(0) / lw.sum()).astype(np.float16) if lw.sum() > 0 else pooled[orig_i, 2]

        done += len(b_idx)
        if (bi + 1) % max(1, len(batches)//6) == 0 or bi == len(batches)-1:
            print(f"  [{out_prefix}] {done}/{len(pair_keys)} ({100*done/len(pair_keys):.1f}%) elapsed={time.time()-t0:.1f}s")

    mm.flush(); del mm
    np.save(pool_path, pooled)
    idx_path.write_text(json.dumps({
        "model": model_name, "paired": True, "n_seqs": len(pair_keys), "total_res": tot_res,
        "dim": dim, "offsets": offsets, "seq_to_i": {k: i for i, k in enumerate(pair_keys)},
    }))
    del mod
    torch.cuda.empty_cache()
    print(f"[DONE] {out_prefix} ({bin_path.stat().st_size/1e9:.2f} GB, {time.time()-t0:.1f}s)")


def main():
    vhs, vls, ags, pairs = collect_all_v3()
    print(f"v3 unique counts: VH={len(vhs)}, VL={len(vls)}, Ag_chains={len(ags)}, (VH|VL) pairs={len(pairs)}")
    extend_esm2_incremental(vhs, "vh_esm2_650m", "vh_esm2_v3", max_tokens=20480)
    extend_esm2_incremental(vls, "vl_esm2_650m", "vl_esm2_v3", max_tokens=20480)
    extend_esm2_incremental(ags, "ag_esm2_650m", "ag_esm2_v3", max_tokens=12288)
    extract_paired_igbert(pairs, "pair_igbert_v3", max_tokens=16384)
    # Remove redundant old v2 bins ONLY after v3 builds? Keep old small files clean later to save disk (we have 160GB free anyway!)
    print("\nALL v3 embedding caches complete!")

if __name__ == "__main__":
    main()
