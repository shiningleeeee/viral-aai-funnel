"""
Step 3 & 4 of Plan A (v3): Controlled ablations of MultiSAAI-MC v3 & CDR-DualEncoder v3,
val-calibrated Hybrid Ensemble, exact side-by-side comparison vs v2, and Disentangled
Epitope Specificity Audit (matched Ab vs WRONG Ab on s_intrinsic, s_specific, ep_combined).
"""
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
from features import compute_antibody_bio, compute_antigen_chain_bio, annotate_cdr_approx, AG_BIO_DIM, AB_BIO_DIM
from models_v3 import MultiSAAIMCv3, CDRDualEncoderV3

DATA_DIR = Path("data/processed")
CACHE_DIR = Path("data/cache")
CKPT_DIR = Path("checkpoints")
RES_DIR = Path("results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHAIN_GAP = 3


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class FlatEmbStore:
    def __init__(self, prefix: str, load_residue: bool = True):
        meta = json.loads((CACHE_DIR / f"{prefix}.idx.json").read_text())
        self.dim = int(meta["dim"])
        self.offsets = meta["offsets"]
        self.seq_to_i = meta["seq_to_i"]
        mp = CACHE_DIR / f"{prefix}.mean.fp16.npy"
        self.means = np.load(mp) if mp.exists() else None
        self.data = None
        if load_residue:
            t0 = time.time()
            raw = np.fromfile(CACHE_DIR / f"{prefix}.fp16.bin", dtype=np.float16)
            self.data = raw.reshape(int(meta["total_res"]), self.dim)
            print(f"  Loaded {prefix}: {self.data.shape} ({self.data.nbytes/1e9:.2f} GB, {time.time()-t0:.1f}s)")

    def get_res(self, seq: str):
        st, L = self.offsets[self.seq_to_i[seq]]
        return self.data[st:st + L]

    def get_mean(self, seq: str):
        return self.means[self.seq_to_i[seq]]


class PairedIgBertStore:
    def __init__(self, prefix: str = "pair_igbert_v3", load_residue: bool = True):
        meta = json.loads((CACHE_DIR / f"{prefix}.idx.json").read_text())
        self.dim = int(meta["dim"])
        self.offsets = meta["offsets"]
        self.seq_to_i = meta["seq_to_i"]
        self.pooled = np.load(CACHE_DIR / f"{prefix}.pooled.fp16.npy")  # [N, 4, dim]
        self.data = None
        if load_residue:
            t0 = time.time()
            raw = np.fromfile(CACHE_DIR / f"{prefix}.fp16.bin", dtype=np.float16)
            self.data = raw.reshape(int(meta["total_res"]), self.dim)
            print(f"  Loaded {prefix} (TRUE PAIRED VH[SEP]VL): {self.data.shape} ({self.data.nbytes/1e9:.2f} GB, {time.time()-t0:.1f}s)")

    def get_pair_res(self, vh: str, vl: str):
        st, lh, ll = self.offsets[self.seq_to_i[f"{vh}|{vl}"]]
        return self.data[st:st + lh], self.data[st + lh:st + lh + ll]

    def get_pooled(self, vh: str, vl: str):
        return self.pooled[self.seq_to_i[f"{vh}|{vl}"]]  # [4, dim]: vh_m, vh_cdr, vl_m, vl_cdr


class BioCache:
    def __init__(self):
        self.vh, self.vl, self.ag, self.vh_cdrw, self.vl_cdrw = {}, {}, {}, {}, {}

    def get_vh(self, s):
        v = self.vh.get(s)
        if v is None:
            b = compute_antibody_bio(s, True).astype(np.float16)
            w = (1.2 * b[:, 29] + 1.2 * b[:, 30] + 2.5 * b[:, 31]).astype(np.float16)
            self.vh[s] = b; self.vh_cdrw[s] = w
            return b
        return v

    def get_vl(self, s):
        v = self.vl.get(s)
        if v is None:
            b = compute_antibody_bio(s, False).astype(np.float16)
            w = (1.2 * b[:, 29] + 1.2 * b[:, 30] + 2.2 * b[:, 31]).astype(np.float16)
            self.vl[s] = b; self.vl_cdrw[s] = w
            return b
        return v

    def get_ag(self, s):
        v = self.ag.get(s)
        if v is None:
            v = compute_antigen_chain_bio(s).astype(np.float16)
            self.ag[s] = v
        return v


def ag_len_of(ag_seqs: str) -> int:
    chs = ag_seqs.split("|")
    return sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1)


def sample_epoch_positives_weighted(df: pd.DataFrame, rng: np.random.Generator, cap_eff: int = 35):
    """
    Instead of discarding >80 antibodies per cluster forever (v2), keep ALL clusters & ALL antibodies
    in df, and each epoch sample up to `cap_eff` antibodies per large cluster WITHOUT replacement!
    Every single SARS-CoV-2 / HIV / Flu clone rotates through training across epochs while keeping
    per-epoch cluster distribution balanced!
    """
    keep_idx = []
    for _, grp_idx in df.groupby("ag_clu40").groups.items():
        arr = np.asarray(grp_idx)
        if len(arr) > cap_eff:
            keep_idx.append(rng.choice(arr, size=cap_eff, replace=False))
        else:
            keep_idx.append(arr)
    sel = np.concatenate(keep_idx)
    rng.shuffle(sel)
    return df.iloc[sel].reset_index(drop=True)


def sample_degree_balanced_negatives_v3(pos_df: pd.DataFrame, rng: np.random.Generator, neg_ratio: int = 1, length_matched: bool = True, hard_frac: float = 0.65):
    """
    Exact degree-balanced cross-cluster negatives with optional LENGTH-MATCHED HARD PAIRING!
    For length_matched=True, sorts rows by log(ag_len) + small noise so swaps happen primarily
    between antigens of SIMILAR length & chain topology (killing length/chain shortcuts!).
    """
    n = len(pos_df)
    ab_c = pos_df["ab_clu85"].values
    ag_c = pos_df["ag_clu40"].values
    pos_set = set(zip(ab_c, ag_c))
    vh_a = pos_df["vh"].values
    vl_a = pos_df["vl"].values
    ag_a = pos_df["ag_seqs"].values
    w_a = pos_df["weight"].values if "weight" in pos_df.columns else np.ones(n, dtype=np.float32)
    lens = np.array([ag_len_of(s) for s in ag_a], dtype=np.float32)
    nch = np.array([s.count("|") for s in ag_a], dtype=np.float32)

    out = []
    for _ in range(neg_ratio):
        if length_matched:
            # Sort indices by log(len) + small chain indicator + Gaussian jitter -> permute inside windows of ~140!
            order = np.argsort(np.log(lens + 10.0) + 0.15 * nch + rng.normal(0, 0.18, n))
            perm_ord = order.copy()
            win = max(40, min(180, n // 15))
            for st in range(0, n, win):
                en = min(n, st + win)
                seg = perm_ord[st:en].copy()
                rng.shuffle(seg)
                perm_ord[st:en] = seg
            # Mix (1 - hard_frac) global swaps so negatives also cover distant-length cross-pairs
            n_glob = int((1.0 - hard_frac) * n * 0.5)
            if n_glob > 0:
                g1 = rng.integers(0, n, n_glob)
                g2 = rng.integers(0, n, n_glob)
                for a, b in zip(g1, g2):
                    perm_ord[a], perm_ord[b] = perm_ord[b], perm_ord[a]
            perm = np.empty(n, dtype=np.int64)
            perm[order] = perm_ord
        else:
            perm = rng.permutation(n)

        # 2-opt repair any same-cluster collision (preferring nearby-length swaps first)
        for _it in range(15):
            bad = np.where(ag_c[perm] == ag_c)[0]
            if len(bad) == 0:
                break
            for i in bad:
                for _t in range(20):
                    j = int(rng.integers(0, n))
                    if ag_c[perm[j]] != ag_c[i] and ag_c[perm[i]] != ag_c[j]:
                        perm[i], perm[j] = perm[j], perm[i]
                        break
        for i in range(n):
            pi = perm[i]
            if ag_c[pi] != ag_c[i] and (ab_c[i], ag_c[pi]) not in pos_set:
                out.append((vh_a[i], vl_a[i], ag_a[pi], "", 0, 0.0, float(0.5 * (w_a[i] + w_a[pi])), ag_c[pi], 0))
    return out


def df_to_items(df: pd.DataFrame, is_exp: int = 0):
    items = []
    hm = "ag_masks" in df.columns
    he = "has_epitope" in df.columns
    hl = "label" in df.columns
    hw = "weight" in df.columns
    hc = "ag_clu40" in df.columns
    for r in df.itertuples(index=False):
        items.append((
            r.vh, r.vl, r.ag_seqs,
            r.ag_masks if (hm and isinstance(r.ag_masks, str)) else "",
            int(r.has_epitope) if he else 0,
            float(r.label) if hl else 1.0,
            float(r.weight) if hw else 1.0,
            str(r.ag_clu40) if hc else f"exp_{is_exp}",
            is_exp,
        ))
    return items


def make_length_batches(items, batch_size, rng=None, shuffle=True, jitter=75):
    n = len(items)
    lens = np.array([ag_len_of(x[2]) for x in items], dtype=np.float32)
    keys = (lens + rng.uniform(-jitter, jitter, n)) if (shuffle and rng is not None) else lens
    order = np.argsort(keys)
    batches = [order[i:i + batch_size].tolist() for i in range(0, n, batch_size)]
    if shuffle and rng is not None:
        rng.shuffle(batches)
    return batches


def make_collate_v3(vh_esm, vl_esm, ag_esm, pair_igb, bio, use_igbert=True, max_ag_len=1420):
    d_ab_plm = vh_esm.dim + (pair_igb.dim if use_igbert else 0)
    d_ab = d_ab_plm + AB_BIO_DIM
    d_ag = ag_esm.dim + AG_BIO_DIM

    def collate(batch):
        B = len(batch)
        max_h = max(len(x[0]) for x in batch)
        max_l = max(len(x[1]) for x in batch)
        ag_info, ag_lens = [], []
        for x in batch:
            chs = x[2].split("|")
            ms = x[3].split("|") if (x[4] == 1 and x[3]) else ["" for _ in chs]
            if len(ms) != len(chs): ms = ["" for _ in chs]
            ag_info.append((chs, ms, x[4]))
            ag_lens.append(min(sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1), max_ag_len))
        max_a = max(ag_lens)

        vh_t = np.zeros((B, max_h, d_ab), dtype=np.float16)
        vh_m = np.zeros((B, max_h), dtype=bool)
        vh_cw = np.zeros((B, max_h), dtype=np.float16)
        vl_t = np.zeros((B, max_l, d_ab), dtype=np.float16)
        vl_m = np.zeros((B, max_l), dtype=bool)
        vl_cw = np.zeros((B, max_l), dtype=np.float16)

        ag_t = np.zeros((B, max_a, d_ag), dtype=np.float16)
        ag_m = np.zeros((B, max_a), dtype=bool)
        ag_sub = np.zeros((B, max_a), dtype=np.int64)
        ep_y = np.zeros((B, max_a), dtype=np.float32)
        has_ep = np.zeros((B,), dtype=bool)
        labels = np.zeros((B,), dtype=np.float32)
        weights = np.zeros((B,), dtype=np.float32)
        is_exp = np.zeros((B,), dtype=bool)
        ag_clus = []

        for b, (vh, vl, _, _, hep, lbl, wt, aclu, expf) in enumerate(batch):
            lh, ll = len(vh), len(vl)
            hb, lb = bio.get_vh(vh), bio.get_vl(vl)
            vh_t[b, :lh, :vh_esm.dim] = vh_esm.get_res(vh)
            vl_t[b, :ll, :vl_esm.dim] = vl_esm.get_res(vl)
            if use_igbert:
                ih, il = pair_igb.get_pair_res(vh, vl)
                vh_t[b, :lh, vh_esm.dim:d_ab_plm] = ih
                vl_t[b, :ll, vl_esm.dim:d_ab_plm] = il
            vh_t[b, :lh, d_ab_plm:] = hb
            vl_t[b, :ll, d_ab_plm:] = lb
            vh_m[b, :lh] = True; vl_m[b, :ll] = True
            vh_cw[b, :lh] = bio.vh_cdrw[vh]; vl_cw[b, :ll] = bio.vl_cdrw[vl]

            chs, ms, hep_f = ag_info[b]
            cur, any_p = 0, False
            for ci, (cs, cm) in enumerate(zip(chs, ms)):
                if cur >= max_a: break
                tk = min(len(cs), max_a - cur)
                ag_t[b, cur:cur+tk, :ag_esm.dim] = ag_esm.get_res(cs)[:tk]
                ag_t[b, cur:cur+tk, ag_esm.dim:] = bio.get_ag(cs)[:tk]
                ag_m[b, cur:cur+tk] = True
                ag_sub[b, cur:cur+tk] = 0 if len(chs) == 1 else min(ci + 1, 3)
                if hep_f == 1 and len(cm) == len(cs):
                    ae = (np.frombuffer(cm[:tk].encode("ascii"), dtype=np.uint8) == 49).astype(np.float32)
                    ep_y[b, cur:cur+tk] = ae
                    if ae.sum() > 0: any_p = True
                cur += tk + CHAIN_GAP
            has_ep[b] = (hep_f == 1 and any_p and lbl > 0.5)
            labels[b] = lbl; weights[b] = wt; is_exp[b] = (expf == 1); ag_clus.append(aclu)

        return (
            torch.from_numpy(vh_t), torch.from_numpy(vh_m), torch.from_numpy(vh_cw),
            torch.from_numpy(vl_t), torch.from_numpy(vl_m), torch.from_numpy(vl_cw),
            torch.from_numpy(ag_t), torch.from_numpy(ag_m), torch.from_numpy(ag_sub),
            torch.from_numpy(ep_y), torch.from_numpy(has_ep),
            torch.from_numpy(labels), torch.from_numpy(weights), torch.from_numpy(is_exp), ag_clus,
        )
    return collate


def cluster_masked_infonce(za, zg, labels, ag_clus, temp, is_exp=None):
    if is_exp is not None:
        pos_idx = torch.where((labels > 0.5) & (~is_exp))[0]
    else:
        pos_idx = torch.where(labels > 0.5)[0]
    m = len(pos_idx)
    if m < 4:
        return torch.tensor(0.0, device=za.device)
    a, g = za[pos_idx].float(), zg[pos_idx].float()
    clus = [ag_clus[int(i)] for i in pos_idx.cpu().tolist()]
    sim = (a @ g.T) * temp.exp().clamp(2.0, 30.0)
    same = torch.zeros((m, m), dtype=torch.bool, device=sim.device)
    for i in range(m):
        ci = clus[i]
        for j in range(m):
            if i != j and clus[j] == ci:
                same[i, j] = True
    sim_m = sim.masked_fill(same, -1e4)
    tgt = torch.arange(m, device=sim.device)
    return 0.5 * (F.cross_entropy(sim_m, tgt) + F.cross_entropy(sim_m.T, tgt))


def compute_diff_epitope_loss(model, dp_batch_rows, tr_fam_df, collate):
    """
    ANTI-COLLAPSE DIFFERENTIAL EPITOPE LOSS on same-antigen non-overlapping epitope pairs (Ab_1, Ab_2, Ag)!
    Computes d = s_spec(Ab_1, Ag) - s_spec(Ab_2, Ag) where ANY antibody-invariant bias cancels to 0!
      - Residues exclusively in ep_1 (ep_1=1, ep_2=0) -> target 1
      - Residues exclusively in ep_2 (ep_1=0, ep_2=1) -> target 0
    """
    items1, items2, offsets = [], [], []
    for i1, i2, off in dp_batch_rows:
        r1 = tr_fam_df.iloc[i1]
        r2 = tr_fam_df.iloc[i2]
        # Feed BOTH antibodies against r1's exact antigen sequence!
        # Map r2's epitope mask into r1's coordinate system via offset (0 if same-length aligned!)
        m1_flat = r1["ag_masks"]
        if off == 0 and len(r1["ag_seqs"]) == len(r2["ag_seqs"]):
            m2_mapped = r2["ag_masks"]
        elif r1["n_ag_chains"] == 1 and r2["n_ag_chains"] == 1:
            L1 = len(r1["ag_seqs"]); m2s = r2["ag_masks"]
            arr = ["0"] * L1
            for k, ch in enumerate(m2s):
                if ch == "1" and 0 <= k - off < L1:
                    arr[k - off] = "1"
            m2_mapped = "".join(arr)
        else:
            continue
        items1.append((r1["vh"], r1["vl"], r1["ag_seqs"], m1_flat, 1, 1.0, 1.0, r1["ag_clu40"], 0))
        items2.append((r2["vh"], r2["vl"], r1["ag_seqs"], m2_mapped, 1, 1.0, 1.0, r1["ag_clu40"], 0))
        offsets.append(off)
    if not items1:
        return torch.tensor(0.0, device=DEVICE)

    b1 = collate(items1)
    b2 = collate(items2)
    vh1, vhm1, vhc1, vl1, vlm1, vlc1, ag, agm, ags, ep1, _, _, _, _, _ = [x.to(DEVICE, non_blocking=True) if torch.is_tensor(x) else x for x in b1]
    vh2, vhm2, vhc2, vl2, vlm2, vlc2, _, _, _, ep2, _, _, _, _, _ = [x.to(DEVICE, non_blocking=True) if torch.is_tensor(x) else x for x in b2]

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        a, s_intr = model.encode_ag(ag, agm, ags)
        h1, l1 = model.encode_ab(vh1, vhm1, vl1, vlm1)
        h2, l2 = model.encode_ab(vh2, vhm2, vl2, vlm2)
        _, _, _, sp1, _, _, _ = model.interact(h1, vhm1, vhc1, l1, vlm1, vlc1, a, agm, s_intr)
        _, _, _, sp2, _, _, _ = model.interact(h2, vhm2, vhc2, l2, vlm2, vlc2, a, agm, s_intr)

    # Exclusive epitope positions!
    ex1 = (ep1 > 0.5) & (ep2 < 0.5) & agm
    ex2 = (ep2 > 0.5) & (ep1 < 0.5) & agm
    sel = ex1 | ex2
    if sel.sum() < 8:
        return torch.tensor(0.0, device=DEVICE)
    diff = (sp1.float() - sp2.float())[sel]
    tgt = ex1[sel].float()
    return F.binary_cross_entropy_with_logits(diff, tgt)


@torch.inference_mode()
def predict_v3(model, items, collate, batch_size=64, return_ep=False):
    model.eval()
    n = len(items)
    if n == 0:
        return np.array([]), np.zeros((0, 2)), [], [], []
    batches = make_length_batches(items, batch_size, shuffle=False)
    probs = np.zeros(n, dtype=np.float32)
    gates = np.zeros((n, 2), dtype=np.float32)
    ep_comb_m, ep_intr_m, ep_spec_m = {}, {}, {}

    for idxs in batches:
        b = collate([items[i] for i in idxs])
        vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags, epy, hep = [x.to(DEVICE, non_blocking=True) for x in b[:11]]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, epc, epi, eps, _, _, g = model(vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags)
        bp = torch.sigmoid(lg.float()).cpu().numpy()
        bg = g.float().cpu().numpy()
        for k, oi in enumerate(idxs):
            probs[oi] = bp[k]; gates[oi] = bg[k]
        if return_ep and hep.any():
            pc = torch.sigmoid(epc.float()).cpu().numpy()
            pi = torch.sigmoid(epi.float()).cpu().numpy()
            ps = torch.sigmoid(eps.float()).cpu().numpy()
            am = agm.cpu().numpy(); ey = epy.cpu().numpy(); hf = hep.cpu().numpy()
            for k, oi in enumerate(idxs):
                if hf[k]:
                    m = am[k]; yt = ey[k][m]
                    if yt.sum() >= 2 and (yt == 0).sum() >= 5:
                        ep_comb_m[oi] = roc_auc_score(yt, pc[k][m])
                        ep_intr_m[oi] = roc_auc_score(yt, pi[k][m])
                        ep_spec_m[oi] = roc_auc_score(yt, ps[k][m])
    ks = sorted(ep_comb_m.keys())
    return probs, gates, [ep_comb_m[k] for k in ks], [ep_intr_m[k] for k in ks], [ep_spec_m[k] for k in ks]


def bin_metrics(yt, yp):
    yt, yp = np.asarray(yt, int), np.asarray(yp, float)
    pred = (yp >= 0.5).astype(int)
    return {
        "auroc": round(float(roc_auc_score(yt, yp)), 4),
        "auprc": round(float(average_precision_score(yt, yp)), 4),
        "f1": round(float(f1_score(yt, pred, zero_division=0)), 4),
        "bacc": round(float(balanced_accuracy_score(yt, pred)), 4),
    }


def eval_all_suites(pred_fn, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd, check_ep_spec=False, raw_model_collate=None):
    vp, _, _, _, _ = pred_fn(df_to_items(val_bal), False)
    tp, _, _, _, _ = pred_fn(df_to_items(test_bal), False)
    tcp, _, _, _, _ = pred_fn(df_to_items(test_clean), False)
    tsp, _, ts_ec, ts_ei, ts_es = pred_fn(df_to_items(test_sab), True)

    # EBV/CHIKV 46x46 matrix
    n = len(ebv_chik)
    all_it = []
    for i in range(n):
        ri = ebv_chik.iloc[i]
        for j in range(n):
            rj = ebv_chik.iloc[j]
            all_it.append((ri["vh"], ri["vl"], rj["ag_seqs"], rj["ag_masks"] if i==j else "", int(rj["has_epitope"]) if i==j else 0, 1.0 if i==j else 0.0, 1.0, rj["ag_clu40"], 0))
    sf, gf, ec_comb, ec_intr, ec_spec = pred_fn(all_it, True)
    mat = sf.reshape(n, n)
    mat_z = (mat - mat.mean(0, keepdims=True)) / (mat.std(0, keepdims=True) + 1e-6)
    yt_m, ys_r, ys_z = [], [], []
    for i in range(n):
        tgi = ebv_chik.iloc[i]["target_group"]
        for j in range(n):
            if i == j: yt_m.append(1); ys_r.append(mat[i,j]); ys_z.append(mat_z[i,j])
            elif ebv_chik.iloc[j]["target_group"] != tgi: yt_m.append(0); ys_r.append(mat[i,j]); ys_z.append(mat_z[i,j])

    # BG200 zero-shot screening against same 200 unseen antibodies as v2!
    canon_map = {
        "target_EBV_gB": "EBV_gB", "target_EBV_gHgL": "EBV_gH_gL",
        "target_EBV_gp42": "EBV_gp42", "target_EBV_gp350": "EBV_gp350",
        "target_EBV_EBNA1": "EBV_EBNA1_noGAr", "target_CHIKV_E3E2E1": "CHIKV_E3_E2_E1",
    }
    bg_s = bg_ab[["vh","vl"]].drop_duplicates().head(200).reset_index(drop=True)
    bg_by = {}
    for tg, ck in canon_map.items():
        ps = ebv_chik[ebv_chik["target_group"]==tg]
        ag_s = refs[ck]
        its = [(r.vh, r.vl, ag_s, "", 0, 1.0, 1.0, ck, 0) for r in ps.itertuples()] + \
              [(r.vh, r.vl, ag_s, "", 0, 0.0, 1.0, ck, 0) for r in bg_s.itertuples()]
        sp, _, _, _, _ = pred_fn(its, False)
        sy = np.array([1]*len(ps) + [0]*len(bg_s))
        k10 = max(1, int(0.10*len(sy)))
        ef10 = (sy[np.argsort(-sp)[:k10]].sum()/k10) / (sy.sum()/len(sy))
        bg_by[ck] = {"n_pos": int(len(ps)), "auroc": round(float(roc_auc_score(sy, sp)), 4), "auprc": round(float(average_precision_score(sy, sp)), 4), "ef10": round(float(ef10), 2)}
    core4 = ["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1"]

    # AbSci & AbBD per-target real experimental AUROC
    ap, _, _, _, _ = pred_fn(df_to_items(absci), False)
    absci_by = {tn: round(float(roc_auc_score(g["label"].values, ap[g.index])), 4) for tn, g in absci.groupby("target_name")}
    bp, _, _, _, _ = pred_fn(df_to_items(abbd), False)
    abbd_by = {tp_: round(float(roc_auc_score(g["label"].values, bp[g.index])), 4) for tp_, g in abbd.groupby("target_pdb")}

    # Wrong-antibody epitope specificity test (does s_specific actually beat shuffled antibody?!)
    ep_spec_audit = None
    if check_ep_spec and raw_model_collate is not None:
        m_list, col = raw_model_collate
        st_df = ebv_chik[ebv_chik["has_epitope"]==1].reset_index(drop=True)
        # Also test on test_sab_bal unseen structural positives (n~200 -> much higher statistical power!)
        for s_lbl, sdf in [("ebv_chik_33", st_df), ("sabdab_c3_unseen", test_sab[test_sab["has_epitope"]==1].reset_index(drop=True))]:
            am_c, aw_c, am_s, aw_s, a_i = [], [], [], [], []
            ns = len(sdf)
            if ns < 4: continue
            it_m, it_w = [], []
            for i in range(ns):
                r = sdf.iloc[i]; rw = sdf.iloc[(i + ns//2) % ns]
                it_m.append((r["vh"], r["vl"], r["ag_seqs"], r["ag_masks"], 1, 1.0, 1.0, r["ag_clu40"], 0))
                it_w.append((rw["vh"], rw["vl"], r["ag_seqs"], r["ag_masks"], 1, 1.0, 1.0, r["ag_clu40"], 0))
            mc_l, wc_l, ms_l, ws_l, mi_l = [], [], [], [], []
            for m in m_list:
                _, _, mc, mi, ms = predict_v3(m, it_m, col, 64, True)
                _, _, wc, _, ws = predict_v3(m, it_w, col, 64, True)
                mc_l.append(mc); wc_l.append(wc); ms_l.append(ms); ws_l.append(ws); mi_l.append(mi)
            ep_spec_audit = ep_spec_audit or {}
            ep_spec_audit[s_lbl] = {
                "n": len(mc_l[0]),
                "comb_matched": round(float(np.mean(mc_l)), 4),
                "comb_wrong": round(float(np.mean(wc_l)), 4),
                "comb_delta": round(float(np.mean(mc_l) - np.mean(wc_l)), 4),
                "spec_matched": round(float(np.mean(ms_l)), 4),
                "spec_wrong": round(float(np.mean(ws_l)), 4),
                "spec_delta": round(float(np.mean(ms_l) - np.mean(ws_l)), 4),
                "intrinsic": round(float(np.mean(mi_l)), 4),
            }

    diag_g = gf.reshape(n, n, -1)[np.arange(n), np.arange(n)] if len(gf) else np.full((1, 2), 0.5)
    return {
        "val_bal": bin_metrics(val_bal["label"].values, vp),
        "test_bal": bin_metrics(test_bal["label"].values, tp),
        "test_clean_no_pept": bin_metrics(test_clean["label"].values, tcp),
        "test_sabdab_bal": bin_metrics(test_sab["label"].values, tsp),
        "sab_ep_comb": round(float(np.mean(ts_ec)), 4) if ts_ec else None,
        "sab_ep_spec": round(float(np.mean(ts_es)), 4) if ts_es else None,
        "ec_mat_raw": round(float(roc_auc_score(yt_m, ys_r)), 4),
        "ec_mat_colz": round(float(roc_auc_score(yt_m, ys_z)), 4),
        "bg200_mean": round(float(np.mean([v["auroc"] for v in bg_by.values()])), 4),
        "bg200_core4": round(float(np.mean([bg_by[k]["auroc"] for k in core4])), 4),
        "bg200_by_target": bg_by,
        "ec_ep_comb": round(float(np.mean(ec_comb)), 4) if ec_comb else None,
        "ec_ep_spec": round(float(np.mean(ec_spec)), 4) if ec_spec else None,
        "absci_mean_pt": round(float(np.mean(list(absci_by.values()))), 4),
        "absci_by_target": absci_by,
        "abbd_mean_pt": round(float(np.mean(list(abbd_by.values()))), 4),
        "abbd_by_pdb": abbd_by,
        "gate_heavy": round(float(diag_g[:, 0].mean()), 3),
        "ep_spec_audit": ep_spec_audit,
        "_raw_probs": {"val": vp, "test": tp, "clean": tcp, "sab": tsp, "ec_mat": sf, "absci": ap, "abbd": bp},
    }


def precompute_esm_cdr_means(store: FlatEmbStore, is_heavy: bool):
    """Precompute CDR-weighted ESM-2 650M pooled vectors [N, dim] in ~1s."""
    out = np.zeros_like(store.means)
    for seq, idx in store.seq_to_i.items():
        st, L = store.offsets[idx]
        rep = store.data[st:st+L].astype(np.float32)
        c = annotate_cdr_approx(seq, is_heavy)
        w = 1.5*c[:,0] + 1.5*c[:,1] + 3.0*c[:,2]
        out[idx] = ((rep * w[:,None]).sum(0)/w.sum()).astype(np.float16) if w.sum() > 0 else store.means[idx]
    return out


def train_cdr_dual_ensemble(
    tag, tr_df, exp_df, val_bal, vh_esm, vl_esm, ag_esm, pair_igb,
    vh_esm_cdr, vl_esm_cdr, use_paired_igb=True, use_cdr=True, use_exp=False,
    length_matched=True, fam_w=2.0, seeds=(42, 102, 202, 302, 402), epochs=32, save_prefix=None
):
    def get_ag_vec(s):
        chs = s.split("|"); ws = np.array([len(c) for c in chs], np.float32)
        return (np.stack([ag_esm.get_mean(c).astype(np.float32) for c in chs]) * ws[:,None]).sum(0) / ws.sum()

    def get_ab_vec(vh, vl):
        hi, li = vh_esm.seq_to_i[vh], vl_esm.seq_to_i[vl]
        parts = [vh_esm.means[hi].astype(np.float32), vl_esm.means[li].astype(np.float32)]
        if use_cdr:
            # Blend residual CDR difference so dim stays compact or concat both!
            parts.extend([vh_esm_cdr[hi].astype(np.float32), vl_esm_cdr[li].astype(np.float32)])
        if use_paired_igb:
            pp = pair_igb.get_pooled(vh, vl).astype(np.float32)  # [4, 1024]: vh_m, vh_c, vl_m, vl_c
            if use_cdr:
                parts.extend([pp[0], pp[2], pp[1], pp[3]])
            else:
                parts.extend([pp[0], pp[2]])
        return np.concatenate(parts, axis=-1)

    ag_cache, ab_cache = {}, {}
    def feat_xy(items):
        ab_l, ag_l = [], []
        for x in items:
            ak = (x[0], x[1])
            v = ab_cache.get(ak)
            if v is None: v = get_ab_vec(x[0], x[1]); ab_cache[ak] = v
            ab_l.append(v)
            gk = x[2]
            g = ag_cache.get(gk)
            if g is None: g = get_ag_vec(gk); ag_cache[gk] = g
            ag_l.append(g)
        return (
            torch.from_numpy(np.stack(ab_l)),
            torch.from_numpy(np.stack(ag_l)),
            torch.from_numpy(np.array([x[5] for x in items], np.float32)),
            torch.from_numpy(np.array([x[6] for x in items], np.float32)),
            torch.from_numpy(np.array([x[8]==1 for x in items], bool)),
            [x[7] for x in items],
        )

    v_ab, v_ag, v_y, _, _, _ = feat_xy(df_to_items(val_bal))
    d_ab, d_ag = v_ab.shape[1], v_ag.shape[1]
    tdf = tr_df.copy()
    w = np.ones(len(tdf), np.float32)
    w[tdf["target_group"].isin(["family_herpes","family_alpha"]).values] = fam_w
    tdf["weight"] = w
    exp_items = df_to_items(exp_df, is_exp=1) if (use_exp and exp_df is not None and len(exp_df)) else []

    models = []
    for sd in seeds:
        set_seed(sd)
        rng = np.random.default_rng(sd)
        mod = CDRDualEncoderV3(d_ab, d_ag, hidden=320, dropout=0.45).to(DEVICE)
        opt = torch.optim.AdamW(mod.parameters(), lr=4e-4, weight_decay=4e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        best_a, best_st = -1.0, None
        for ep in range(epochs):
            ep_pos_df = sample_epoch_positives_weighted(tdf, rng, cap_eff=40)
            p_its = df_to_items(ep_pos_df, is_exp=0)
            n_its = sample_degree_balanced_negatives_v3(ep_pos_df, rng, neg_ratio=2, length_matched=length_matched)
            its = p_its + n_its + exp_items
            rng.shuffle(its)
            Xab, Xag, Y, W, Iexp, AC = feat_xy(its)
            mod.train()
            bs = 256
            for i in range(0, len(its), bs):
                ba, bg = Xab[i:i+bs].to(DEVICE), Xag[i:i+bs].to(DEVICE)
                by, bw, be = Y[i:i+bs].to(DEVICE), W[i:i+bs].to(DEVICE), Iexp[i:i+bs].to(DEVICE)
                lg, za, zg = mod(ba, bg)
                by_sm = by * 0.94 + 0.03
                cw = torch.where(be, bw * 0.35, torch.where(by > 0.5, bw * 2.0, bw))
                lbce = (F.binary_cross_entropy_with_logits(lg, by_sm, reduction="none") * cw).sum() / cw.sum().clamp(min=1e-6)
                lnce = cluster_masked_infonce(za, zg, by, AC[i:i+bs], mod.scale, is_exp=be)
                loss = lbce + 0.45 * lnce
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
            mod.eval()
            with torch.inference_mode():
                vp = torch.sigmoid(mod(v_ab.to(DEVICE), v_ag.to(DEVICE))[0]).cpu().numpy()
            va = roc_auc_score(v_y.numpy(), vp)
            if va > best_a:
                best_a = va
                best_st = {k: v.cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        mod.eval()
        models.append(mod)
        if save_prefix:
            torch.save({"state_dict": best_st, "d_ab": d_ab, "d_ag": d_ag, "use_paired_igb": use_paired_igb, "use_cdr": use_cdr, "val_auroc": best_a, "seed": sd}, CKPT_DIR / f"{save_prefix}_seed{sd}.pt")

    def pred_fn(items, return_ep=False):
        Xab, Xag, _, _, _, _ = feat_xy(items)
        ps = []
        with torch.inference_mode():
            for m in models:
                chunks = [torch.sigmoid(m(Xab[i:i+512].to(DEVICE), Xag[i:i+512].to(DEVICE))[0]).cpu().numpy() for i in range(0, len(items), 512)]
                ps.append(np.concatenate(chunks))
        p = np.mean(ps, axis=0)
        return p, np.full((len(p), 2), 0.5), [], [], []

    print(f"  Trained {tag} ({len(seeds)} seeds, d_ab={d_ab}, d_ag={d_ag})")
    return pred_fn


def train_msmc_v3(
    run_name, tr_df, dp_df, exp_df, val_bal,
    vh_esm, vl_esm, ag_esm, pair_igb, bio,
    use_igbert=True, length_matched=True, use_anticollapse=True, use_exp=True,
    fam_w=2.0, seeds=(42,), epochs=18, batch_size=48, save_ckpt=False
):
    tdf = tr_df.copy()
    w = np.ones(len(tdf), np.float32)
    w[tdf["target_group"].isin(["family_herpes","family_alpha"]).values] = fam_w
    tdf["weight"] = w

    d_ab_in = vh_esm.dim + (pair_igb.dim if use_igbert else 0) + AB_BIO_DIM
    d_ag_in = ag_esm.dim + AG_BIO_DIM
    collate = make_collate_v3(vh_esm, vl_esm, ag_esm, pair_igb, bio, use_igbert=use_igbert)
    val_items = df_to_items(val_bal)
    val_y = val_bal["label"].values
    exp_items = df_to_items(exp_df, is_exp=1) if (use_exp and exp_df is not None and len(exp_df)) else []
    dp_tuples = list(zip(dp_df["idx1"].values, dp_df["idx2"].values, dp_df["offset_2_minus_1"].values)) if (use_anticollapse and dp_df is not None and len(dp_df)) else []

    models = []
    for sd in seeds:
        set_seed(sd)
        rng = np.random.default_rng(sd)
        t0 = time.time()
        model = MultiSAAIMCv3(d_ab_in, d_ag_in, d_model=192, d_k=96, n_glimpses=4, dropout=0.33).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=4.5e-4, weight_decay=3e-2)
        def lr_fn(e):
            if e < 2: return 0.35 + 0.65 * ((e + 1) / 2.0)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (e - 1) / max(1, epochs - 1)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

        best_auc, best_ep, best_st, no_imp = -1.0, 0, None, 0
        print(f"\n>>> [{run_name}] seed={sd} | pool={len(tdf)} | hard_neg={length_matched} | anti_col={use_anticollapse} ({len(dp_tuples)} pairs) | exp={len(exp_items)}")

        for ep in range(1, epochs + 1):
            et0 = time.time()
            # Weighted rotation over ALL clusters (cap_eff=40 per epoch -> sees ~5,000 balanced diverse positives/epoch!)
            ep_pos = sample_epoch_positives_weighted(tdf, rng, cap_eff=40)
            pos_it = df_to_items(ep_pos, is_exp=0)
            neg_it = sample_degree_balanced_negatives_v3(ep_pos, rng, neg_ratio=1, length_matched=length_matched)
            ep_it = pos_it + neg_it + exp_items
            b_list = make_length_batches(ep_it, batch_size, rng=rng, shuffle=True, jitter=80)

            model.train()
            sb, si, sd_l, sn, ns = 0.0, 0.0, 0.0, 0.0, 0
            for step_i, idxs in enumerate(b_list):
                b = collate([ep_it[i] for i in idxs])
                vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags, epy, hep, lbl, wt, is_e = [x.to(DEVICE, non_blocking=True) for x in b[:14]]
                aclu = b[14]

                lbl_sm = lbl * 0.94 + 0.03
                cw = torch.where(is_e, wt * 0.30, wt)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, epc, s_intr, s_spec, za, zg, _ = model(vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags)
                    l_bce = (F.binary_cross_entropy_with_logits(lg.float(), lbl_sm, reduction="none") * cw).sum() / cw.sum().clamp(min=1e-6)

                    # 1) Intrinsic surface propensity loss (positive structures only)
                    l_intr = torch.tensor(0.0, device=DEVICE)
                    l_spec_pos = torch.tensor(0.0, device=DEVICE)
                    if hep.any():
                        em, ey = agm[hep], epy[hep]
                        npe = ey[em].sum().clamp(min=1.0)
                        pw = ((em.sum() - npe).clamp(min=1.0) / npe).clamp(2.0, 14.0)
                        l_intr = F.binary_cross_entropy_with_logits(s_intr[hep].float()[em], ey[em], pos_weight=pw)
                        l_spec_pos = F.binary_cross_entropy_with_logits(s_spec[hep].float()[em], ey[em], pos_weight=pw)

                    # 2) Negative-pair epitope suppression (wrong Ab should NOT fire s_spec peaks!)
                    l_neg_sup = torch.tensor(0.0, device=DEVICE)
                    if use_anticollapse:
                        neg_m = (lbl < 0.5) & (~is_e)
                        if neg_m.any():
                            sn_t = s_spec[neg_m].float().masked_fill(~agm[neg_m], -1e4)
                            k10 = min(10, sn_t.shape[1])
                            top_neg = sn_t.topk(k10, dim=1).values
                            valid_tn = top_neg > -100
                            if valid_tn.any():
                                l_neg_sup = F.binary_cross_entropy_with_logits(top_neg[valid_tn], torch.zeros_like(top_neg[valid_tn]))

                    l_nce = cluster_masked_infonce(za, zg, lbl, aclu, model.dual_temp, is_exp=is_e)
                    loss = l_bce + 0.25 * l_intr + 0.15 * l_spec_pos + 0.12 * l_neg_sup + 0.35 * l_nce

                # 3) Every 4 steps, inject exact Same-Antigen DIFFERENT-Epitope Differential Loss (c - c = 0)!
                l_diff_val = 0.0
                if dp_tuples and (step_i % 4 == 0):
                    picks = [dp_tuples[int(k)] for k in rng.integers(0, len(dp_tuples), size=12)]
                    l_diff = compute_diff_epitope_loss(model, picks, tr_df, collate)
                    loss = loss + 0.45 * l_diff
                    l_diff_val = float(l_diff.item())

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

                sb += float(l_bce.item()); si += float(l_intr.item()); sd_l += l_diff_val; sn += float(l_nce.item()); ns += 1

            sched.step()
            vp, _, v_ec, v_ei, v_es = predict_v3(model, val_items, collate, 64, True)
            va = roc_auc_score(val_y, vp)
            if va > best_auc:
                best_auc, best_ep, no_imp = va, ep, 0
                best_st = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_imp += 1
            if ep in (1, 3, 6, 9, 12, epochs) or no_imp == 0:
                print(f"  ep {ep:2d}/{epochs} ({time.time()-et0:4.1f}s) | bce={sb/ns:.4f} intr={si/ns:.3f} diff={sd_l/max(1,ns/4):.3f} nce={sn/ns:.3f} | val_auc={va:.4f} ep_c={np.mean(v_ec):.3f} ep_s={np.mean(v_es):.3f}{'*' if no_imp==0 else ''}")
            if no_imp >= 5 and ep >= 9:
                print(f"  Early stop ep {ep} (best ep={best_ep}, val_auc={best_auc:.4f}, {time.time()-t0:.0f}s)")
                break

        model.load_state_dict({k: v.to(DEVICE) for k, v in best_st.items()})
        model.eval()
        models.append(model)
        if save_ckpt:
            torch.save({
                "state_dict": best_st,
                "config": {"d_ab_in": d_ab_in, "d_ag_in": d_ag_in, "d_model": 192, "d_k": 96, "n_glimpses": 4, "dropout": 0.33, "use_igbert": use_igbert, "paired_igbert": True},
                "best_val_auroc": best_auc, "best_ep": best_ep, "seed": sd,
            }, CKPT_DIR / f"{run_name}_seed{sd}.pt")

    def pred_fn(items, return_ep=False):
        ps, gs, ecl, eil, esl = [], [], [], [], []
        for m in models:
            p, g, ec, ei, es = predict_v3(m, items, collate, 64, return_ep)
            ps.append(p); gs.append(g)
            if return_ep and ec: ecl.append(ec); eil.append(ei); esl.append(es)
        return (
            np.mean(ps, 0), np.mean(gs, 0),
            list(np.mean(ecl, 0)) if ecl else [],
            list(np.mean(eil, 0)) if eil else [],
            list(np.mean(esl, 0)) if esl else [],
        )
    return pred_fn, (models, collate)


def main():
    print(f"=== Loading frozen v2 eval splits + new v3 uncapped pools (device={DEVICE}) ===")
    tr_str = pd.read_parquet(DATA_DIR / "train_pos_strict_v3.parquet")
    tr_fam = pd.read_parquet(DATA_DIR / "train_pos_family_v3.parquet")
    dp_df = pd.read_parquet(DATA_DIR / "train_diff_epitope_pairs_v3.parquet")
    exp_df = pd.read_parquet(DATA_DIR / "train_hard_exp_v3.parquet")

    val_bal = pd.read_parquet(DATA_DIR / "val_bal.parquet")
    test_bal = pd.read_parquet(DATA_DIR / "test_bal.parquet")
    test_clean = pd.read_parquet(DATA_DIR / "test_bal_no_cov_hiv_peptides.parquet")
    test_sab = pd.read_parquet(DATA_DIR / "test_sabdab_bal.parquet")
    ebv_chik = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet")
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())
    absci = pd.read_parquet(DATA_DIR / "eval_absci.parquet")
    abbd = pd.read_parquet(DATA_DIR / "eval_abbd.parquet")
    bg_ab = test_bal[test_bal["label"] == 1].reset_index(drop=True)

    print("=== Loading v3 embeddings into RAM ===")
    vh_esm = FlatEmbStore("vh_esm2_v3", True)
    vl_esm = FlatEmbStore("vl_esm2_v3", True)
    ag_esm = FlatEmbStore("ag_esm2_v3", True)
    pair_igb = PairedIgBertStore("pair_igbert_v3", True)
    bio = BioCache()
    t_c = time.time()
    vh_esm_cdr = precompute_esm_cdr_means(vh_esm, True)
    vl_esm_cdr = precompute_esm_cdr_means(vl_esm, False)
    print(f"  Precomputed CDR-weighted ESM-2 means in {time.time()-t_c:.1f}s")

    v3_res = {}
    def strip_raw(d):
        return {k: v for k, v in d.items() if k != "_raw_probs"}

    # 1) Dual-Encoder v3 progression (5-seed low-variance ensembles — ~15s each!)
    print("\n================ 1. DUAL-ENCODER v3 PROGRESSION (5-SEED ENSEMBLES) ================")
    fn_d1 = train_cdr_dual_ensemble("v3_dual_uncap_esm2", tr_fam, None, val_bal, vh_esm, vl_esm, ag_esm, pair_igb, vh_esm_cdr, vl_esm_cdr, use_paired_igb=False, use_cdr=False, use_exp=False, length_matched=False)
    r_d1 = eval_all_suites(fn_d1, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd)
    v3_res["v3_dual_uncap_esm2"] = strip_raw(r_d1)

    fn_d2 = train_cdr_dual_ensemble("v3_dual_paired_igb_cdr", tr_fam, None, val_bal, vh_esm, vl_esm, ag_esm, pair_igb, vh_esm_cdr, vl_esm_cdr, use_paired_igb=True, use_cdr=True, use_exp=False, length_matched=True, save_prefix="v3_dual_cdr")
    r_d2 = eval_all_suites(fn_d2, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd)
    v3_res["v3_dual_paired_igb_cdr"] = strip_raw(r_d2)

    fn_d3 = train_cdr_dual_ensemble("v3_dual_paired_igb_cdr_exp", tr_fam, exp_df, val_bal, vh_esm, vl_esm, ag_esm, pair_igb, vh_esm_cdr, vl_esm_cdr, use_paired_igb=True, use_cdr=True, use_exp=True, length_matched=True, save_prefix="v3_dual_cdr_exp")
    r_d3 = eval_all_suites(fn_d3, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd)
    v3_res["v3_dual_paired_igb_cdr_exp"] = strip_raw(r_d3)

    for nm in ["v3_dual_uncap_esm2", "v3_dual_paired_igb_cdr", "v3_dual_paired_igb_cdr_exp"]:
        rr = v3_res[nm]
        print(f"  => [{nm:27s}] val={rr['val_bal']['auroc']:.4f} testC3={rr['test_bal']['auroc']:.4f} (clean={rr['test_clean_no_pept']['auroc']:.4f}) sab={rr['test_sabdab_bal']['auroc']:.4f} | ec_z={rr['ec_mat_colz']:.4f} bg200={rr['bg200_mean']:.4f} core4={rr['bg200_core4']:.4f} | chi3l2={rr['absci_by_target']['chi3l2']:.4f} absci={rr['absci_mean_pt']:.4f} abbd={rr['abbd_mean_pt']:.4f}")

    # Pick better 5-seed dual encoder STRICTLY by val_bal AUROC
    best_dual_fn, best_dual_name, best_dual_r = (fn_d3, "v3_dual_paired_igb_cdr_exp", r_d3) if r_d3["val_bal"]["auroc"] >= r_d2["val_bal"]["auroc"] else (fn_d2, "v3_dual_paired_igb_cdr", r_d2)
    print(f"  Selected best Dual-Encoder by val_bal: {best_dual_name} (val={best_dual_r['val_bal']['auroc']:.4f})")

    # 2) MultiSAAI-MC v3 controlled ablations
    print("\n================ 2. MULTISAAI-MC v3 CONTROLLED ABLATIONS ================")
    # 2A: Strict zero-shot (<40% id, NO Herpes/Alpha) w/ Paired IgBert + HardNeg + AntiCollapse (1 seed)
    # Filter dp_df to indices inside tr_str? Simply match by record_id!
    rid_to_str = {rid: i for i, rid in enumerate(tr_str["record_id"])}
    dp_str_rows = []
    for r in dp_df.itertuples():
        r1 = tr_fam.iloc[r.idx1]["record_id"]; r2 = tr_fam.iloc[r.idx2]["record_id"]
        if r1 in rid_to_str and r2 in rid_to_str:
            dp_str_rows.append((rid_to_str[r1], rid_to_str[r2], r.iou, r.ag_len, r.offset_2_minus_1))
    dp_str = pd.DataFrame(dp_str_rows, columns=dp_df.columns)

    fn_m_noac, mc_noac = train_msmc_v3("v3_msmc_fam_no_anticol", tr_fam, None, None, val_bal, vh_esm, vl_esm, ag_esm, pair_igb, bio, use_igbert=True, length_matched=True, use_anticollapse=False, use_exp=False, seeds=(42,), epochs=18)
    r_m_noac = eval_all_suites(fn_m_noac, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd, check_ep_spec=True, raw_model_collate=mc_noac)
    v3_res["v3_msmc_fam_no_anticol"] = strip_raw(r_m_noac)

    fn_m_str, mc_str = train_msmc_v3("v3_msmc_strict_full", tr_str, dp_str, exp_df, val_bal, vh_esm, vl_esm, ag_esm, pair_igb, bio, use_igbert=True, length_matched=True, use_anticollapse=True, use_exp=True, fam_w=1.0, seeds=(42,), epochs=18)
    r_m_str = eval_all_suites(fn_m_str, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd, check_ep_spec=True, raw_model_collate=mc_str)
    v3_res["v3_msmc_strict_full"] = strip_raw(r_m_str)

    # 2C: Full Family-Enhanced MultiSAAI-MC v3 (3-seed ensemble!)
    fn_m_fam3, mc_fam3 = train_msmc_v3("v3_msmc_fam_full", tr_fam, dp_df, exp_df, val_bal, vh_esm, vl_esm, ag_esm, pair_igb, bio, use_igbert=True, length_matched=True, use_anticollapse=True, use_exp=True, fam_w=2.0, seeds=(42, 102, 202), epochs=18, save_ckpt=True)
    r_m_fam3 = eval_all_suites(fn_m_fam3, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd, check_ep_spec=True, raw_model_collate=mc_fam3)
    v3_res["v3_msmc_fam_full_3seed"] = strip_raw(r_m_fam3)

    # 3) Val-Calibrated Hybrid Ensemble (MultiSAAI-MC v3 3-seed + CDR-DualEncoder v3 5-seed!)
    print("\n================ 3. VAL-CALIBRATED HYBRID ENSEMBLE ================")
    yv = val_bal["label"].values
    pv_m = r_m_fam3["_raw_probs"]["val"]
    pv_d = best_dual_r["_raw_probs"]["val"]
    best_w, best_va = 0.5, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        va = roc_auc_score(yv, w * pv_m + (1.0 - w) * pv_d)
        if va > best_va:
            best_va, best_w = va, float(w)
    print(f"  Optimal blend weight on val_bal (ZERO test peeking!): w_msmc={best_w:.2f}, w_dual={1-best_w:.2f} -> val_auroc={best_va:.4f}")

    def hybrid_fn(items, return_ep=False):
        pm, gm, ec, ei, es = fn_m_fam3(items, return_ep=return_ep)
        pd_, _, _, _, _ = best_dual_fn(items, return_ep=False)
        return best_w * pm + (1.0 - best_w) * pd_, gm, ec, ei, es

    r_hyb = eval_all_suites(hybrid_fn, val_bal, test_bal, test_clean, test_sab, ebv_chik, bg_ab, refs, absci, abbd, check_ep_spec=False)
    r_hyb["blend_weights"] = {"w_msmc": round(best_w, 3), "w_dual": round(1 - best_w, 3), "dual_name": best_dual_name}
    v3_res["v3_hybrid_ensemble"] = strip_raw(r_hyb)

    (RES_DIR / "v3_results.json").write_text(json.dumps(v3_res, indent=2))

    # Load v2 results for direct apples-to-apples table!
    v2 = json.loads((RES_DIR / "all_results.json").read_text())

    print("\n" + "="*138)
    print(f"{'Model (v2 vs v3, SAME frozen C3 test!)':32s} {'ValC3':>6s} {'TestC3':>7s} {'NoPept':>7s} {'SAbC3':>6s} {'SAbEp':>6s} {'EC_Z':>6s} {'BG200':>6s} {'Core4':>6s} {'ECEp':>6s} {'chi3l2':>6s} {'AbSci':>6s} {'AbBD':>6s}")
    print("-"*138)
    for vk, vlbl in [
        ("base_ab_only", "[v2] ab_only ctrl"),
        ("multisaaI_sabdab_only", "[v2] SAbDab-only (BCE)"),
        ("base_dual_cos_fam_igb", "[v2] Dual-Cos (Fam+IgB)"),
        ("multisaaI_family_ep_igbert", "[v2] MS-MC (Fam+IgB)"),
    ]:
        x = v2[vk]; ec = x["ebv_chik"]; tn = x["true_neg"]
        se = f"{x['test_sabdab_ep_auroc']:.4f}" if x.get("test_sabdab_ep_auroc") else "  -   "
        ee = f"{ec['epitope_mean_auroc']:.4f}" if ec.get("epitope_mean_auroc") else "  -   "
        print(f"{vlbl:32s} {x['val_auroc']:6.4f} {x['test_bal']['auroc']:7.4f} {'   -   ':>7s} {x['test_sabdab_bal']['auroc']:6.4f} {se:>6s} {ec['matrix_colz_auroc']:6.4f} {ec['bg200_mean_auroc']:6.4f} {ec['bg200_core4_auroc']:6.4f} {ee:>6s} {tn['absci_by_target_auroc']['chi3l2']:6.4f} {tn['absci_mean_per_target_auroc']:6.4f} {tn['abbd_mean_per_pdb_auroc']:6.4f}")
    print("-"*138)
    for k, rr in v3_res.items():
        se = f"{rr['sab_ep_comb']:.4f}" if rr.get("sab_ep_comb") else "  -   "
        ee = f"{rr['ec_ep_comb']:.4f}" if rr.get("ec_ep_comb") else "  -   "
        print(f"{('[v3] '+k):32s} {rr['val_bal']['auroc']:6.4f} {rr['test_bal']['auroc']:7.4f} {rr['test_clean_no_pept']['auroc']:7.4f} {rr['test_sabdab_bal']['auroc']:6.4f} {se:>6s} {rr['ec_mat_colz']:6.4f} {rr['bg200_mean']:6.4f} {rr['bg200_core4']:6.4f} {ee:>6s} {rr['absci_by_target']['chi3l2']:6.4f} {rr['absci_mean_pt']:6.4f} {rr['abbd_mean_pt']:6.4f}")
    print("="*138)

    print("\n--- Per-Target EBV/CHIKV BG200 Screening (v3 models) ---")
    tks = ["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1", "EBV_gp350", "EBV_gp42"]
    print(f"{'Model':28s} " + " ".join(f"{t[:10]:>10s}" for t in tks) + "   Core4")
    for k, rr in v3_res.items():
        vs = " ".join(f"{rr['bg200_by_target'][t]['auroc']:10.4f}" for t in tks)
        print(f"{k:28s} {vs}  {rr['bg200_core4']:6.4f}")

    print("\n--- Disentangled Epitope Specificity Audit (Did anti-collapse loss beat wrong Ab?!) ---")
    for k in ["v3_msmc_fam_no_anticol", "v3_msmc_strict_full", "v3_msmc_fam_full_3seed"]:
        print(f"  [{k}] (gateH={v3_res[k]['gate_heavy']}):", json.dumps(v3_res[k]["ep_spec_audit"], indent=4))

if __name__ == "__main__":
    main()
