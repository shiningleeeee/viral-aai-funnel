import os
import sys
import json
import time
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, balanced_accuracy_score

sys.path.insert(0, str(Path(__file__).parent))
from features import compute_antigen_chain_bio, compute_antibody_bio, AG_BIO_DIM, AB_BIO_DIM
from models import MultiSAAIMC, PooledBaseline

DATA_DIR = Path("data/processed")
CACHE_DIR = Path("data/cache")
CKPT_DIR = Path("checkpoints")
RES_DIR = Path("results")
CKPT_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHAIN_GAP = 3  # >= max conv radius (k=7 -> r=3) => ZERO cross-chain conv bleed!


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
        self.means = np.load(CACHE_DIR / f"{prefix}.mean.fp16.npy")
        self.data = None
        if load_residue:
            t0 = time.time()
            raw = np.fromfile(CACHE_DIR / f"{prefix}.fp16.bin", dtype=np.float16)
            self.data = raw.reshape(int(meta["total_res"]), self.dim)
            print(f"  Loaded {prefix} into RAM: shape={self.data.shape} ({self.data.nbytes/1e9:.2f} GB, {time.time()-t0:.1f}s)")

    def get_res(self, seq: str) -> np.ndarray:
        i = self.seq_to_i[seq]
        st, L = self.offsets[i]
        return self.data[st:st + L]

    def get_mean(self, seq: str) -> np.ndarray:
        return self.means[self.seq_to_i[seq]]


class BioCache:
    def __init__(self):
        self.vh, self.vl, self.ag = {}, {}, {}

    def get_vh(self, s):
        v = self.vh.get(s)
        if v is None:
            v = compute_antibody_bio(s, is_heavy=True).astype(np.float16)
            self.vh[s] = v
        return v

    def get_vl(self, s):
        v = self.vl.get(s)
        if v is None:
            v = compute_antibody_bio(s, is_heavy=False).astype(np.float16)
            self.vl[s] = v
        return v

    def get_ag(self, s):
        v = self.ag.get(s)
        if v is None:
            v = compute_antigen_chain_bio(s).astype(np.float16)
            self.ag[s] = v
        return v


def item_ag_len(item):
    chs = item[2].split("|")
    return sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1)


def make_length_bucket_batches(items, batch_size, rng=None, shuffle=True, jitter=60):
    """Group items by approximate antigen length to slash wasted padding (~4-5x speedup!)."""
    n = len(items)
    lens = np.array([item_ag_len(x) for x in items], dtype=np.float32)
    if shuffle and rng is not None:
        keys = lens + rng.uniform(-jitter, jitter, size=n)
    else:
        keys = lens
    order = np.argsort(keys)
    batches = [order[i:i + batch_size].tolist() for i in range(0, n, batch_size)]
    if shuffle and rng is not None:
        rng.shuffle(batches)
    return batches


def sample_epoch_negatives_fast(pos_df: pd.DataFrame, rng: np.random.Generator, neg_ratio: int = 1):
    n = len(pos_df)
    ab_c = pos_df["ab_clu85"].values
    ag_c = pos_df["ag_clu40"].values
    pos_set = set(zip(ab_c, ag_c))
    vh_arr = pos_df["vh"].values
    vl_arr = pos_df["vl"].values
    ag_arr = pos_df["ag_seqs"].values
    w_arr = pos_df["weight"].values if "weight" in pos_df.columns else np.ones(n, dtype=np.float32)

    neg_items = []
    for _ in range(neg_ratio):
        perm = rng.permutation(n)
        for _it in range(12):
            bad = np.where(ag_c[perm] == ag_c)[0]
            if len(bad) == 0:
                break
            for i in bad:
                for _t in range(15):
                    j = int(rng.integers(0, n))
                    if ag_c[perm[j]] != ag_c[i] and ag_c[perm[i]] != ag_c[j]:
                        perm[i], perm[j] = perm[j], perm[i]
                        break
        for i in range(n):
            pi = perm[i]
            if ag_c[pi] != ag_c[i] and (ab_c[i], ag_c[pi]) not in pos_set:
                neg_items.append((vh_arr[i], vl_arr[i], ag_arr[pi], "", 0, 0.0, float(0.5 * (w_arr[i] + w_arr[pi])), ag_c[pi]))
    return neg_items


def make_collate_fn(vh_esm, vl_esm, ag_esm, bio, vh_igb=None, vl_igb=None, use_igbert=False, max_ag_len=1420):
    d_ab_plm = vh_esm.dim + (vh_igb.dim if use_igbert else 0)
    d_ab = d_ab_plm + AB_BIO_DIM
    d_ag = ag_esm.dim + AG_BIO_DIM

    def collate(batch):
        B = len(batch)
        max_h = max(len(x[0]) for x in batch)
        max_l = max(len(x[1]) for x in batch)

        ag_chains_list, ag_tot_lens = [], []
        for x in batch:
            chs = x[2].split("|")
            ms = x[3].split("|") if (x[4] == 1 and x[3]) else ["" for _ in chs]
            if len(ms) != len(chs):
                ms = ["" for _ in chs]
            tot = sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1)
            ag_chains_list.append((chs, ms, x[4]))
            ag_tot_lens.append(min(tot, max_ag_len))
        max_a = max(ag_tot_lens)

        vh_t = np.zeros((B, max_h, d_ab), dtype=np.float16)
        vh_m = np.zeros((B, max_h), dtype=bool)
        vh_cdr = np.zeros((B, max_h), dtype=np.float16)
        vl_t = np.zeros((B, max_l, d_ab), dtype=np.float16)
        vl_m = np.zeros((B, max_l), dtype=bool)
        vl_cdr = np.zeros((B, max_l), dtype=np.float16)

        ag_t = np.zeros((B, max_a, d_ag), dtype=np.float16)
        ag_m = np.zeros((B, max_a), dtype=bool)
        ag_sub = np.zeros((B, max_a), dtype=np.int64)
        ep_y = np.zeros((B, max_a), dtype=np.float32)
        has_ep = np.zeros((B,), dtype=bool)
        labels = np.zeros((B,), dtype=np.float32)
        weights = np.zeros((B,), dtype=np.float32)
        ag_clus = []

        for b, (vh, vl, _, _, hep, lbl, wt, aclu) in enumerate(batch):
            lh, ll = len(vh), len(vl)
            hb, lb = bio.get_vh(vh), bio.get_vl(vl)
            vh_t[b, :lh, :vh_esm.dim] = vh_esm.get_res(vh)
            vl_t[b, :ll, :vl_esm.dim] = vl_esm.get_res(vl)
            if use_igbert:
                vh_t[b, :lh, vh_esm.dim:d_ab_plm] = vh_igb.get_res(vh)
                vl_t[b, :ll, vl_esm.dim:d_ab_plm] = vl_igb.get_res(vl)
            vh_t[b, :lh, d_ab_plm:] = hb
            vl_t[b, :ll, d_ab_plm:] = lb
            vh_m[b, :lh] = True
            vl_m[b, :ll] = True
            vh_cdr[b, :lh] = (hb[:, 29:32].max(axis=1) > 0.5).astype(np.float16)
            vl_cdr[b, :ll] = (lb[:, 29:32].max(axis=1) > 0.5).astype(np.float16)

            chs, ms, hep_flag = ag_chains_list[b]
            n_ch = len(chs)
            cur = 0
            any_ep_pos = False
            for ci, (cs, cm) in enumerate(zip(chs, ms)):
                if cur >= max_a:
                    break
                take = min(len(cs), max_a - cur)
                ag_t[b, cur:cur+take, :ag_esm.dim] = ag_esm.get_res(cs)[:take]
                ag_t[b, cur:cur+take, ag_esm.dim:] = bio.get_ag(cs)[:take]
                ag_m[b, cur:cur+take] = True
                ag_sub[b, cur:cur+take] = 0 if n_ch == 1 else min(ci + 1, 3)
                if hep_flag == 1 and len(cm) == len(cs):
                    arr_ep = (np.frombuffer(cm[:take].encode("ascii"), dtype=np.uint8) == 49).astype(np.float32)
                    ep_y[b, cur:cur+take] = arr_ep
                    if arr_ep.sum() > 0:
                        any_ep_pos = True
                cur += take + CHAIN_GAP
            has_ep[b] = (hep_flag == 1 and any_ep_pos and lbl > 0.5)
            labels[b] = lbl
            weights[b] = wt
            ag_clus.append(aclu)

        return (
            torch.from_numpy(vh_t), torch.from_numpy(vh_m), torch.from_numpy(vh_cdr),
            torch.from_numpy(vl_t), torch.from_numpy(vl_m), torch.from_numpy(vl_cdr),
            torch.from_numpy(ag_t), torch.from_numpy(ag_m), torch.from_numpy(ag_sub),
            torch.from_numpy(ep_y), torch.from_numpy(has_ep),
            torch.from_numpy(labels), torch.from_numpy(weights), ag_clus,
        )
    return collate


def df_to_items(df: pd.DataFrame, default_weight: float = 1.0):
    items = []
    has_mask = "ag_masks" in df.columns
    has_ep = "has_epitope" in df.columns
    has_lbl = "label" in df.columns
    has_w = "weight" in df.columns
    has_clu = "ag_clu40" in df.columns
    for r in df.itertuples(index=False):
        items.append((
            r.vh, r.vl, r.ag_seqs,
            r.ag_masks if (has_mask and isinstance(r.ag_masks, str)) else "",
            int(r.has_epitope) if has_ep else 0,
            float(r.label) if has_lbl else 1.0,
            float(r.weight) if has_w else default_weight,
            str(r.ag_clu40) if has_clu else "none",
        ))
    return items


def cluster_masked_infonce(z_ab, z_ag, labels, ag_clus, temp):
    pos_idx = torch.where(labels > 0.5)[0]
    m = len(pos_idx)
    if m < 4:
        return torch.tensor(0.0, device=z_ab.device)
    za = z_ab[pos_idx].float()
    zg = z_ag[pos_idx].float()
    clus = [ag_clus[int(i)] for i in pos_idx.cpu().tolist()]
    sim = (za @ zg.T) * temp.exp().clamp(2.0, 28.0)
    same = torch.zeros((m, m), dtype=torch.bool, device=sim.device)
    for i in range(m):
        ci = clus[i]
        for j in range(m):
            if i != j and clus[j] == ci:
                same[i, j] = True
    sim_m = sim.masked_fill(same, -1e4)
    tgt = torch.arange(m, device=sim.device)
    return 0.5 * (F.cross_entropy(sim_m, tgt) + F.cross_entropy(sim_m.T, tgt))


@torch.inference_mode()
def predict_multisaai(model, items, collate_fn, batch_size=64, return_ep=False):
    model.eval()
    n = len(items)
    if n == 0:
        return np.array([]), np.zeros((0, 2)), [], [], []
    # Sort by length for blazing-fast batched inference, then un-permute!
    batches = make_length_bucket_batches(items, batch_size, shuffle=False)
    probs = np.zeros(n, dtype=np.float32)
    gates = np.zeros((n, 2), dtype=np.float32)
    ep_map = {}

    for idxs in batches:
        batch = collate_fn([items[i] for i in idxs])
        vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags, epy, hep, _, _, _ = batch
        vh, vhm, vhc = vh.to(DEVICE, non_blocking=True), vhm.to(DEVICE, non_blocking=True), vhc.to(DEVICE, non_blocking=True)
        vl, vlm, vlc = vl.to(DEVICE, non_blocking=True), vlm.to(DEVICE, non_blocking=True), vlc.to(DEVICE, non_blocking=True)
        ag, agm, ags = ag.to(DEVICE, non_blocking=True), agm.to(DEVICE, non_blocking=True), ags.to(DEVICE, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, ep_logits, _, _, gate, _ = model(vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags)
        bp = torch.sigmoid(logits.float()).cpu().numpy()
        bg = gate.float().cpu().numpy()
        for k, orig_i in enumerate(idxs):
            probs[orig_i] = bp[k]
            gates[orig_i] = bg[k]
        if return_ep and ep_logits is not None and hep.any():
            ep_p = torch.sigmoid(ep_logits.float()).cpu().numpy()
            agm_np = agm.cpu().numpy()
            epy_np = epy.numpy()
            hep_np = hep.numpy()
            for k, orig_i in enumerate(idxs):
                if hep_np[k]:
                    m = agm_np[k]
                    yt, yp = epy_np[k][m], ep_p[k][m]
                    if yt.sum() >= 2 and (yt == 0).sum() >= 5:
                        ep_map[orig_i] = (roc_auc_score(yt, yp), average_precision_score(yt, yp), yt, yp)

    ordered_ep = [ep_map[i] for i in sorted(ep_map.keys())]
    ep_aucs = [x[0] for x in ordered_ep]
    ep_aps = [x[1] for x in ordered_ep]
    ep_profs = [(x[2], x[3]) for x in ordered_ep]
    return probs, gates, ep_aucs, ep_aps, ep_profs


def compute_binary_metrics(y_true, y_prob):
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_true)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"), "f1": float("nan"), "bacc": float("nan"), "n": int(len(y_true))}
    yp = (y_prob >= 0.5).astype(int)
    return {
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, yp, zero_division=0)), 4),
        "bacc": round(float(balanced_accuracy_score(y_true, yp)), 4),
        "n": int(len(y_true)),
    }


def eval_ebv_chik_suite(predict_fn, ebv_chik_df, bg_ab_df, ref_antigens):
    n = len(ebv_chik_df)
    all_items = []
    for i in range(n):
        ri = ebv_chik_df.iloc[i]
        for j in range(n):
            rj = ebv_chik_df.iloc[j]
            all_items.append((
                ri["vh"], ri["vl"], rj["ag_seqs"],
                rj["ag_masks"] if i == j else "",
                int(rj["has_epitope"]) if i == j else 0,
                1.0 if i == j else 0.0, 1.0, rj["ag_clu40"],
            ))
    scores_flat, gates_flat, ep_aucs, ep_aps, _ = predict_fn(all_items, return_ep=True)
    mat = scores_flat.reshape(n, n)

    # Also compute column-centered matrix (removes global antigen-length offset across 46 structures!)
    mat_colz = (mat - mat.mean(axis=0, keepdims=True)) / (mat.std(axis=0, keepdims=True) + 1e-6)
    yt_all, ys_all, ys_colz = [], [], []
    ab_conc_raw, ab_conc_z = [], []
    for i in range(n):
        tgi = ebv_chik_df.iloc[i]["target_group"]
        neg_raw, neg_z = [], []
        for j in range(n):
            if i == j:
                yt_all.append(1); ys_all.append(mat[i, j]); ys_colz.append(mat_colz[i, j])
            elif ebv_chik_df.iloc[j]["target_group"] != tgi:
                yt_all.append(0); ys_all.append(mat[i, j]); ys_colz.append(mat_colz[i, j])
                neg_raw.append(mat[i, j]); neg_z.append(mat_colz[i, j])
        ab_conc_raw.append(np.mean([1.0 if mat[i,i] > v else (0.5 if mat[i,i]==v else 0.0) for v in neg_raw]))
        ab_conc_z.append(np.mean([1.0 if mat_colz[i,i] > v else (0.5 if mat_colz[i,i]==v else 0.0) for v in neg_z]))

    canon_map = {
        "target_EBV_gB": "EBV_gB",
        "target_EBV_gHgL": "EBV_gH_gL",
        "target_EBV_gp42": "EBV_gp42",
        "target_EBV_gp350": "EBV_gp350",
        "target_EBV_EBNA1": "EBV_EBNA1_noGAr",
        "target_CHIKV_E3E2E1": "CHIKV_E3_E2_E1",
    }
    canon_keys = ["EBV_gB", "EBV_gH_gL", "EBV_gp42", "EBV_gp350", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1"]
    ref_items = []
    for i in range(n):
        ri = ebv_chik_df.iloc[i]
        for ck in canon_keys:
            ref_items.append((ri["vh"], ri["vl"], ref_antigens[ck], "", 0, 1.0 if canon_map[ri["target_group"]]==ck else 0.0, 1.0, ck))
    ref_scores, _, _, _, _ = predict_fn(ref_items, return_ep=False)
    ref_mat = ref_scores.reshape(n, len(canon_keys))
    col_z = (ref_mat - ref_mat.mean(axis=0, keepdims=True)) / (ref_mat.std(axis=0, keepdims=True) + 1e-6)

    top1_raw, top2_raw, top1_z, top2_z = [], [], [], []
    for i in range(n):
        tci = canon_keys.index(canon_map[ebv_chik_df.iloc[i]["target_group"]])
        oraw, oz = np.argsort(-ref_mat[i]), np.argsort(-col_z[i])
        top1_raw.append(int(oraw[0] == tci)); top2_raw.append(int(tci in oraw[:2]))
        top1_z.append(int(oz[0] == tci)); top2_z.append(int(tci in oz[:2]))

    # Virtual screening against 200 unseen non-target antibodies per canonical reference antigen (ZERO antigen bias!)
    bg_sample = bg_ab_df[["vh", "vl"]].drop_duplicates().head(200).reset_index(drop=True)
    bg_scr = {}
    for tg_grp, ck in canon_map.items():
        pos_sub = ebv_chik_df[ebv_chik_df["target_group"] == tg_grp]
        ag_seq = ref_antigens[ck]
        scr_items = [(r.vh, r.vl, ag_seq, "", 0, 1.0, 1.0, ck) for r in pos_sub.itertuples()] + \
                    [(r.vh, r.vl, ag_seq, "", 0, 0.0, 1.0, ck) for r in bg_sample.itertuples()]
        scr_p, _, _, _, _ = predict_fn(scr_items, return_ep=False)
        scr_y = np.array([1]*len(pos_sub) + [0]*len(bg_sample))
        k10 = max(1, int(0.10 * len(scr_y)))
        ef10 = (scr_y[np.argsort(-scr_p)[:k10]].sum() / k10) / (scr_y.sum() / len(scr_y))
        bg_scr[ck] = {
            "n_pos": int(len(pos_sub)),
            "auroc": round(float(roc_auc_score(scr_y, scr_p)), 4),
            "auprc": round(float(average_precision_score(scr_y, scr_p)), 4),
            "ef10": round(float(ef10), 2),
        }

    # Focus 4-core-target mean (the user's exact 4 antigens: EBV_gB, EBV_gH_gL, EBV_EBNA1_noGAr, CHIKV_E3_E2_E1)
    core4 = ["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1"]
    diag_g = gates_flat.reshape(n, n, -1)[np.arange(n), np.arange(n)] if len(gates_flat) else np.full((1, 2), 0.5)
    out = {
        "matrix_allpairs_auroc": round(float(roc_auc_score(yt_all, ys_all)), 4),
        "matrix_colz_auroc": round(float(roc_auc_score(yt_all, ys_colz)), 4),
        "matrix_per_ab_conc_raw": round(float(np.mean(ab_conc_raw)), 4),
        "matrix_per_ab_conc_z": round(float(np.mean(ab_conc_z)), 4),
        "canon6_top1_raw": round(float(np.mean(top1_raw)), 4),
        "canon6_top2_raw": round(float(np.mean(top2_raw)), 4),
        "canon6_top1_colz": round(float(np.mean(top1_z)), 4),
        "canon6_top2_colz": round(float(np.mean(top2_z)), 4),
        "bg200_mean_auroc": round(float(np.mean([v["auroc"] for v in bg_scr.values()])), 4),
        "bg200_core4_auroc": round(float(np.mean([bg_scr[k]["auroc"] for k in core4])), 4),
        "bg200_weighted_auroc": round(float(sum(v["auroc"]*v["n_pos"] for v in bg_scr.values()) / sum(v["n_pos"] for v in bg_scr.values())), 4),
        "bg200_by_target": bg_scr,
        "epitope_n_structs": int(len(ep_aucs)),
        "epitope_mean_auroc": round(float(np.mean(ep_aucs)), 4) if ep_aucs else None,
        "epitope_mean_auprc": round(float(np.mean(ep_aps)), 4) if ep_aps else None,
        "mean_gate_heavy": round(float(diag_g[:, 0].mean()), 4),
        "mean_gate_light": round(float(diag_g[:, 1].mean()), 4),
    }
    return out, ref_mat, col_z, canon_keys


def eval_true_neg_sets(predict_fn, absci_df, abbd_df):
    res = {}
    if absci_df is not None and len(absci_df):
        p, _, _, _, _ = predict_fn(df_to_items(absci_df), return_ep=False)
        res["absci_overall"] = compute_binary_metrics(absci_df["label"].values, p)
        by_t = {tn: compute_binary_metrics(g["label"].values, p[g.index])["auroc"] for tn, g in absci_df.groupby("target_name")}
        res["absci_by_target_auroc"] = by_t
        res["absci_mean_per_target_auroc"] = round(float(np.mean(list(by_t.values()))), 4)
    if abbd_df is not None and len(abbd_df):
        p, _, _, _, _ = predict_fn(df_to_items(abbd_df), return_ep=False)
        res["abbd_overall"] = compute_binary_metrics(abbd_df["label"].values, p)
        by_p = {tp: compute_binary_metrics(g["label"].values, p[g.index])["auroc"] for tp, g in abbd_df.groupby("target_pdb")}
        res["abbd_by_pdb_auroc"] = by_p
        res["abbd_mean_per_pdb_auroc"] = round(float(np.mean(list(by_p.values()))), 4)
    return res


def run_pooled_baseline(mode, train_pos_df, val_bal, test_bal, test_sab_bal, ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df, vh_esm, vl_esm, ag_esm, vh_igb=None, vl_igb=None, use_igbert=False, seed=42, epochs=30, label_tag=None):
    set_seed(seed)
    rng = np.random.default_rng(seed)

    def get_ag_mean(ag_seqs):
        chs = ag_seqs.split("|")
        ws = np.array([len(c) for c in chs], dtype=np.float32)
        ms = np.stack([ag_esm.get_mean(c).astype(np.float32) for c in chs], axis=0)
        return (ms * ws[:, None]).sum(axis=0) / ws.sum()

    def build_xy(items):
        if use_igbert:
            vh_m = np.stack([np.concatenate([vh_esm.get_mean(x[0]), vh_igb.get_mean(x[0])]).astype(np.float32) for x in items])
            vl_m = np.stack([np.concatenate([vl_esm.get_mean(x[1]), vl_igb.get_mean(x[1])]).astype(np.float32) for x in items])
        else:
            vh_m = np.stack([vh_esm.get_mean(x[0]).astype(np.float32) for x in items])
            vl_m = np.stack([vl_esm.get_mean(x[1]).astype(np.float32) for x in items])
        ag_m = np.stack([get_ag_mean(x[2]) for x in items])
        y = np.array([x[5] for x in items], dtype=np.float32)
        ac = [x[7] for x in items]
        return torch.from_numpy(vh_m), torch.from_numpy(vl_m), torch.from_numpy(ag_m), torch.from_numpy(y), ac

    d_ab = vh_esm.dim + (vh_igb.dim if use_igbert else 0)
    model = PooledBaseline(d_ab, ag_esm.dim, mode=mode, hidden=256, dropout=0.35).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    val_items = df_to_items(val_bal)
    v_vh, v_vl, v_ag, v_y, _ = build_xy(val_items)
    pos_items = df_to_items(train_pos_df)

    best_auc, best_state = -1.0, None
    for ep in range(epochs):
        neg_items = sample_epoch_negatives_fast(train_pos_df, rng, neg_ratio=2)
        ep_items = pos_items + neg_items
        rng.shuffle(ep_items)
        t_vh, t_vl, t_ag, t_y, t_ac = build_xy(ep_items)
        model.train()
        bs = 256
        for i in range(0, len(ep_items), bs):
            bvh, bvl, bag, by = t_vh[i:i+bs].to(DEVICE), t_vl[i:i+bs].to(DEVICE), t_ag[i:i+bs].to(DEVICE), t_y[i:i+bs].to(DEVICE)
            logit, zab, zag = model(bvh, bvl, bag)
            loss = F.binary_cross_entropy_with_logits(logit, by, pos_weight=torch.tensor(2.0, device=DEVICE))
            if mode == "dual_cosine" and zab is not None:
                loss = loss + 0.4 * cluster_masked_infonce(zab, zag, by, t_ac[i:i+bs], model.scale)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.inference_mode():
            vl_p = torch.sigmoid(model(v_vh.to(DEVICE), v_vl.to(DEVICE), v_ag.to(DEVICE))[0]).cpu().numpy()
        v_auc = roc_auc_score(v_y.numpy(), vl_p)
        if v_auc > best_auc:
            best_auc = v_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    model.eval()

    def pred_fn(items, return_ep=False):
        pvh, pvl, pag, _, _ = build_xy(items)
        out_p = []
        with torch.inference_mode():
            for i in range(0, len(items), 512):
                out_p.append(torch.sigmoid(model(pvh[i:i+512].to(DEVICE), pvl[i:i+512].to(DEVICE), pag[i:i+512].to(DEVICE))[0]).cpu().numpy())
        p = np.concatenate(out_p)
        return p, np.full((len(p), 2), 0.5), [], [], []

    tag = label_tag or mode
    res = {
        "val_auroc": round(float(best_auc), 4),
        "test_bal": compute_binary_metrics(test_bal["label"].values, pred_fn(df_to_items(test_bal))[0]),
        "test_sabdab_bal": compute_binary_metrics(test_sab_bal["label"].values, pred_fn(df_to_items(test_sab_bal))[0]),
    }
    ebv_res, _, _, _ = eval_ebv_chik_suite(pred_fn, ebv_chik_df, bg_ab_df, ref_antigens)
    tn_res = eval_true_neg_sets(pred_fn, absci_df, abbd_df)
    res["ebv_chik"] = ebv_res
    res["true_neg"] = tn_res
    print(f"  [{tag:22s}] val={res['val_auroc']:.4f} | testC3={res['test_bal']['auroc']:.4f} | sab={res['test_sabdab_bal']['auroc']:.4f} | "
          f"ec_z={ebv_res['matrix_colz_auroc']:.4f} bg200={ebv_res['bg200_mean_auroc']:.4f} core4={ebv_res['bg200_core4_auroc']:.4f} | "
          f"absci_pt={tn_res['absci_mean_per_target_auroc']:.4f} (all={tn_res['absci_overall']['auroc']:.4f}) | "
          f"abbd_pt={tn_res['abbd_mean_per_pdb_auroc']:.4f} {tn_res['absci_by_target_auroc']}")
    return res, pred_fn


def run_naive_random_split_diagnostic(train_strict, val_bal, test_bal, vh_esm, vl_esm, ag_esm):
    """
    Quick 5-second demonstration of WHY naive random-split benchmarks in papers look inflated (~0.80-0.90)
    even on the EXACT SAME simple Dual-Encoder model, compared to our strict C3 double-unseen split!
    """
    set_seed(42)
    rng = np.random.default_rng(42)
    # Use un-clustered random 80/20 split of all structural+literature positives (simulating typical AAI paper split)
    all_pos = pd.concat([
        train_strict[["vh","vl","ag_seqs","ab_clu85","ag_clu40"]],
        val_bal[val_bal["label"]==1][["vh","vl","ag_seqs","ab_clu85","ag_clu40"]],
        test_bal[test_bal["label"]==1][["vh","vl","ag_seqs","ab_clu85","ag_clu40"]],
    ], ignore_index=True)
    # Random row split (allows same antigen family across train and test!)
    idx = rng.permutation(len(all_pos))
    cut = int(0.8 * len(all_pos))
    tr_p = all_pos.iloc[idx[:cut]].reset_index(drop=True)
    te_p = all_pos.iloc[idx[cut:]].reset_index(drop=True)
    te_n = sample_epoch_negatives_fast(te_p, rng, neg_ratio=1)
    te_items = [(r.vh, r.vl, r.ag_seqs, "", 0, 1.0, 1.0, r.ag_clu40) for r in te_p.itertuples()] + te_n

    def get_ag_m(s):
        cs = s.split("|"); ws = np.array([len(c) for c in cs], np.float32)
        return (np.stack([ag_esm.get_mean(c).astype(np.float32) for c in cs]) * ws[:,None]).sum(0) / ws.sum()
    def bxy(its):
        return (
            torch.from_numpy(np.stack([vh_esm.get_mean(x[0]).astype(np.float32) for x in its])),
            torch.from_numpy(np.stack([vl_esm.get_mean(x[1]).astype(np.float32) for x in its])),
            torch.from_numpy(np.stack([get_ag_m(x[2]) for x in its])),
            torch.from_numpy(np.array([x[5] for x in its], np.float32)),
            [x[7] for x in its],
        )
    mod = PooledBaseline(vh_esm.dim, ag_esm.dim, mode="dual_cosine", hidden=256, dropout=0.25).to(DEVICE)
    opt = torch.optim.AdamW(mod.parameters(), lr=6e-4, weight_decay=1e-2)
    tr_pi = [(r.vh, r.vl, r.ag_seqs, "", 0, 1.0, 1.0, r.ag_clu40) for r in tr_p.itertuples()]
    for _ in range(25):
        its = tr_pi + sample_epoch_negatives_fast(tr_p, rng, 2)
        rng.shuffle(its)
        a, b, c, y, ac = bxy(its)
        mod.train()
        for i in range(0, len(its), 256):
            lg, za, zg = mod(a[i:i+256].to(DEVICE), b[i:i+256].to(DEVICE), c[i:i+256].to(DEVICE))
            by = y[i:i+256].to(DEVICE)
            loss = F.binary_cross_entropy_with_logits(lg, by, pos_weight=torch.tensor(2.0, device=DEVICE)) + 0.4 * cluster_masked_infonce(za, zg, by, ac[i:i+256], mod.scale)
            opt.zero_grad(); loss.backward(); opt.step()
    mod.eval()
    ta, tb, tc, ty, _ = bxy(te_items)
    with torch.inference_mode():
        tp = torch.sigmoid(mod(ta.to(DEVICE), tb.to(DEVICE), tc.to(DEVICE))[0]).cpu().numpy()
    auc = round(float(roc_auc_score(ty.numpy(), tp)), 4)
    ap = round(float(average_precision_score(ty.numpy(), tp)), 4)
    print(f"  [DIAGNOSTIC Naive Random Split (shared Ag families, n={len(te_items)})] AUROC={auc:.4f} | AUPRC={ap:.4f}  <-- illustrates split inflation vs C3!")
    return {"auroc": auc, "auprc": ap, "n": len(te_items)}


def train_multisaai_run(
    run_name,
    train_pos_df,
    val_bal, test_bal, test_sab_bal,
    ebv_chik_df, bg_ab_df, ref_antigens,
    absci_df, abbd_df,
    vh_esm, vl_esm, ag_esm, bio,
    vh_igb=None, vl_igb=None,
    use_igbert=False,
    lambda_ep=0.35,
    lambda_nce=0.30,
    fam_weight=1.0,
    d_model=192,
    dropout=0.30,
    lr=5e-4,
    weight_decay=2.5e-2,
    epochs=20,
    batch_size=48,
    neg_ratio=1,
    seed=42,
    save_ckpt=False,
):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    tdf = train_pos_df.copy()
    w = np.ones(len(tdf), dtype=np.float32)
    if fam_weight != 1.0:
        w[tdf["target_group"].isin(["family_herpes", "family_alpha"]).values] = fam_weight
    tdf["weight"] = w

    d_ab_in = vh_esm.dim + (vh_igb.dim if use_igbert else 0) + AB_BIO_DIM
    d_ag_in = ag_esm.dim + AG_BIO_DIM
    model = MultiSAAIMC(
        d_ab_in=d_ab_in, d_ag_in=d_ag_in,
        d_model=d_model, d_k=d_model // 2, n_glimpses=4,
        dropout=dropout, use_epitope_head=(lambda_ep > 0),
    ).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n>>> Training [{run_name}] seed={seed} | n_pos={len(tdf)} | params={n_params/1e6:.2f}M | igbert={use_igbert} | lam_ep={lambda_ep} lam_nce={lambda_nce} fam_w={fam_weight}")

    collate = make_collate_fn(vh_esm, vl_esm, ag_esm, bio, vh_igb, vl_igb, use_igbert=use_igbert)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def lr_lambda(ep_idx):
        if ep_idx < 2:
            return 0.35 + 0.65 * ((ep_idx + 1) / 2.0)
        prog = (ep_idx - 1) / max(1, epochs - 1)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pos_items = df_to_items(tdf)
    val_items = df_to_items(val_bal)
    val_y = val_bal["label"].values

    best_auc, best_ep, best_state = -1.0, 0, None
    patience, no_imp = 6, 0
    history = []

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        neg_items = sample_epoch_negatives_fast(tdf, rng, neg_ratio=neg_ratio)
        ep_items = pos_items + neg_items
        # Length-bucketed batches (~4-5x faster!)
        b_list = make_length_bucket_batches(ep_items, batch_size, rng=rng, shuffle=True, jitter=80)

        model.train()
        sb, se, sn, ns = 0.0, 0.0, 0.0, 0
        for idxs in b_list:
            batch = collate([ep_items[i] for i in idxs])
            vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags, epy, hep, lbl, wt, aclu = batch
            vh, vhm, vhc = vh.to(DEVICE, non_blocking=True), vhm.to(DEVICE, non_blocking=True), vhc.to(DEVICE, non_blocking=True)
            vl, vlm, vlc = vl.to(DEVICE, non_blocking=True), vlm.to(DEVICE, non_blocking=True), vlc.to(DEVICE, non_blocking=True)
            ag, agm, ags = ag.to(DEVICE, non_blocking=True), agm.to(DEVICE, non_blocking=True), ags.to(DEVICE, non_blocking=True)
            epy, hep = epy.to(DEVICE, non_blocking=True), hep.to(DEVICE, non_blocking=True)
            lbl, wt = lbl.to(DEVICE, non_blocking=True), wt.to(DEVICE, non_blocking=True)

            lbl_sm = lbl * 0.94 + 0.03
            cls_w = torch.where(lbl > 0.5, wt * float(neg_ratio), wt)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, ep_logits, zab, zag, _, surf_l = model(vh, vhm, vhc, vl, vlm, vlc, ag, agm, ags)
                bce_raw = F.binary_cross_entropy_with_logits(logits.float(), lbl_sm, reduction="none")
                loss_bce = (bce_raw * cls_w).sum() / cls_w.sum().clamp(min=1e-6)

                loss_ep = torch.tensor(0.0, device=DEVICE)
                if lambda_ep > 0 and ep_logits is not None and hep.any():
                    em, ey = agm[hep], epy[hep]
                    n_pe = ey[em].sum().clamp(min=1.0)
                    pw = ((em.sum() - n_pe).clamp(min=1.0) / n_pe).clamp(2.0, 14.0)
                    l_cond = F.binary_cross_entropy_with_logits(ep_logits[hep].float()[em], ey[em], pos_weight=pw)
                    l_surf = F.binary_cross_entropy_with_logits(surf_l[hep].float()[em], ey[em], pos_weight=pw)
                    loss_ep = 0.7 * l_cond + 0.3 * l_surf

                loss_nce = torch.tensor(0.0, device=DEVICE)
                if lambda_nce > 0:
                    loss_nce = cluster_masked_infonce(zab, zag, lbl, aclu, model.dual_temp)

                loss = loss_bce + lambda_ep * loss_ep + lambda_nce * loss_nce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()

            sb += float(loss_bce.item()); se += float(loss_ep.item()); sn += float(loss_nce.item()); ns += 1

        sched.step()
        vp, _, v_ea, _, _ = predict_multisaai(model, val_items, collate, batch_size=64, return_ep=(lambda_ep > 0))
        v_auc = roc_auc_score(val_y, vp)
        v_ap = average_precision_score(val_y, vp)
        v_ep = float(np.mean(v_ea)) if v_ea else 0.0
        history.append({"ep": ep, "bce": round(sb/ns,4), "epL": round(se/ns,4), "nce": round(sn/ns,4), "val_auc": round(v_auc,4), "val_ep": round(v_ep,4)})

        if v_auc > best_auc:
            best_auc, best_ep = v_auc, ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1

        if ep in (1, 3, 5, 8, 12, 16, epochs) or no_imp == 0:
            print(f"  ep {ep:2d}/{epochs} ({time.time()-ep_t0:4.1f}s) | bce={sb/ns:.4f} epL={se/ns:.3f} nce={sn/ns:.3f} | val_auc={v_auc:.4f} val_ap={v_ap:.4f} val_ep={v_ep:.4f}{'*' if no_imp==0 else ''}")
        if no_imp >= patience and ep >= 10:
            print(f"  Early stop at ep {ep} (best ep={best_ep}, val_auc={best_auc:.4f})")
            break

    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
    if save_ckpt:
        torch.save({
            "state_dict": best_state,
            "config": {
                "d_ab_in": d_ab_in, "d_ag_in": d_ag_in, "d_model": d_model,
                "d_k": d_model // 2, "n_glimpses": 4, "dropout": dropout,
                "use_epitope_head": (lambda_ep > 0), "use_igbert": use_igbert,
            },
            "best_val_auroc": best_auc, "best_ep": best_ep, "seed": seed,
        }, CKPT_DIR / f"{run_name}_seed{seed}.pt")

    def pred_fn(items, return_ep=False):
        return predict_multisaai(model, items, collate, batch_size=64, return_ep=return_ep)

    tb_p, _, _, _, _ = pred_fn(df_to_items(test_bal), return_ep=False)
    ts_p, _, ts_ea, ts_eap, _ = pred_fn(df_to_items(test_sab_bal), return_ep=(lambda_ep > 0))
    ebv_res, ref_mat, col_z, canon_keys = eval_ebv_chik_suite(pred_fn, ebv_chik_df, bg_ab_df, ref_antigens)
    tn_res = eval_true_neg_sets(pred_fn, absci_df, abbd_df)

    res = {
        "run_name": run_name, "seed": seed, "elapsed_s": round(time.time() - t0, 1),
        "best_ep": best_ep, "val_auroc": round(float(best_auc), 4),
        "test_bal": compute_binary_metrics(test_bal["label"].values, tb_p),
        "test_sabdab_bal": compute_binary_metrics(test_sab_bal["label"].values, ts_p),
        "test_sabdab_ep_auroc": round(float(np.mean(ts_ea)), 4) if ts_ea else None,
        "test_sabdab_ep_auprc": round(float(np.mean(ts_eap)), 4) if ts_eap else None,
        "ebv_chik": ebv_res, "true_neg": tn_res, "history": history,
    }
    print(f"  ==> [{run_name}] DONE ({res['elapsed_s']}s) | testC3={res['test_bal']['auroc']:.4f} | sab={res['test_sabdab_bal']['auroc']:.4f} "
          f"(ep={res['test_sabdab_ep_auroc']}) | ec_raw={ebv_res['matrix_allpairs_auroc']:.4f} ec_z={ebv_res['matrix_colz_auroc']:.4f} "
          f"bg200={ebv_res['bg200_mean_auroc']:.4f} core4={ebv_res['bg200_core4_auroc']:.4f} top1z={ebv_res['canon6_top1_colz']:.3f} ec_ep={ebv_res['epitope_mean_auroc']} | "
          f"absci_pt={tn_res['absci_mean_per_target_auroc']:.4f} (all={tn_res['absci_overall']['auroc']:.4f}) | abbd_pt={tn_res['abbd_mean_per_pdb_auroc']:.4f}")
    return res, model, collate


def main():
    print(f"=== Loading processed splits (device={DEVICE}) ===")
    train_sab = pd.read_parquet(DATA_DIR / "train_pos_sabdab_only.parquet")
    train_strict = pd.read_parquet(DATA_DIR / "train_pos_strict.parquet")
    train_family = pd.read_parquet(DATA_DIR / "train_pos_family.parquet")
    val_bal = pd.read_parquet(DATA_DIR / "val_bal.parquet")
    test_bal = pd.read_parquet(DATA_DIR / "test_bal.parquet")
    test_sab_bal = pd.read_parquet(DATA_DIR / "test_sabdab_bal.parquet")
    ebv_chik_df = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet")
    ref_antigens = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())
    absci_df = pd.read_parquet(DATA_DIR / "eval_absci.parquet")
    abbd_df = pd.read_parquet(DATA_DIR / "eval_abbd.parquet")
    bg_ab_df = test_bal[test_bal["label"] == 1].reset_index(drop=True)

    print("=== Loading cached FP16 residue embeddings into RAM ===")
    vh_esm = FlatEmbStore("vh_esm2_650m", load_residue=True)
    vl_esm = FlatEmbStore("vl_esm2_650m", load_residue=True)
    ag_esm = FlatEmbStore("ag_esm2_650m", load_residue=True)
    has_igb = (CACHE_DIR / "vh_igbert.fp16.bin").exists() and (CACHE_DIR / "vl_igbert.fp16.bin").exists()
    vh_igb = FlatEmbStore("vh_igbert", load_residue=True) if has_igb else None
    vl_igb = FlatEmbStore("vl_igbert", load_residue=True) if has_igb else None
    bio = BioCache()

    all_results = {}

    print("\n================ 0. SPLIT INFLATION DIAGNOSTIC ================")
    all_results["diag_naive_random_split"] = run_naive_random_split_diagnostic(train_strict, val_bal, test_bal, vh_esm, vl_esm, ag_esm)

    print("\n================ 1. SANITY CONTROLS & POOLED BASELINES ================")
    for mode in ["ab_only", "ag_only", "concat_mlp", "dual_cosine"]:
        r, _ = run_pooled_baseline(mode, train_strict, val_bal, test_bal, test_sab_bal, ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df, vh_esm, vl_esm, ag_esm, seed=42)
        all_results[f"base_{mode}"] = r
    r_dfam, dual_fam_pred = run_pooled_baseline(
        "dual_cosine", train_family, val_bal, test_bal, test_sab_bal, ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
        vh_esm, vl_esm, ag_esm, vh_igb, vl_igb, use_igbert=has_igb, seed=42, label_tag="dual_cos_fam_igb",
    )
    all_results["base_dual_cos_fam_igb"] = r_dfam

    print("\n================ 2. MULTISAAI-MC v2 ABLATION SERIES ================")
    r_sab, _, _ = train_multisaai_run(
        "multisaaI_sabdab_only", train_sab, val_bal, test_bal, test_sab_bal,
        ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
        vh_esm, vl_esm, ag_esm, bio, lambda_ep=0.0, lambda_nce=0.0, seed=42, epochs=20,
    )
    all_results["multisaaI_sabdab_only"] = r_sab

    r_str_bce, _, _ = train_multisaai_run(
        "multisaaI_strict_bce", train_strict, val_bal, test_bal, test_sab_bal,
        ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
        vh_esm, vl_esm, ag_esm, bio, lambda_ep=0.0, lambda_nce=0.0, seed=42, epochs=20,
    )
    all_results["multisaaI_strict_bce"] = r_str_bce

    r_str_ep, _, _ = train_multisaai_run(
        "multisaaI_strict_ep", train_strict, val_bal, test_bal, test_sab_bal,
        ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
        vh_esm, vl_esm, ag_esm, bio, lambda_ep=0.35, lambda_nce=0.30, seed=42, epochs=20, save_ckpt=True,
    )
    all_results["multisaaI_strict_ep"] = r_str_ep

    r_fam_ep, m_fam, col_fam = train_multisaai_run(
        "multisaaI_family_ep", train_family, val_bal, test_bal, test_sab_bal,
        ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
        vh_esm, vl_esm, ag_esm, bio, lambda_ep=0.35, lambda_nce=0.30, fam_weight=2.0, seed=42, epochs=20, save_ckpt=True,
    )
    all_results["multisaaI_family_ep"] = r_fam_ep

    best_use_igb = False
    if has_igb:
        r_str_igb, _, _ = train_multisaai_run(
            "multisaaI_strict_ep_igbert", train_strict, val_bal, test_bal, test_sab_bal,
            ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
            vh_esm, vl_esm, ag_esm, bio, vh_igb, vl_igb, use_igbert=True,
            lambda_ep=0.35, lambda_nce=0.30, fam_weight=1.0, seed=42, epochs=20,
        )
        all_results["multisaaI_strict_ep_igbert"] = r_str_igb

        r_fam_igb, m_igb, col_igb = train_multisaai_run(
            "multisaaI_family_ep_igbert", train_family, val_bal, test_bal, test_sab_bal,
            ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
            vh_esm, vl_esm, ag_esm, bio, vh_igb, vl_igb, use_igbert=True,
            lambda_ep=0.35, lambda_nce=0.30, fam_weight=2.0, seed=42, epochs=20, save_ckpt=True,
        )
        all_results["multisaaI_family_ep_igbert"] = r_fam_igb
        best_use_igb = (r_fam_igb["val_auroc"] >= r_fam_ep["val_auroc"])

    win_name = "multisaaI_family_ep_igbert" if best_use_igb else "multisaaI_family_ep"
    print(f"\n================ 3. 3-SEED ENSEMBLE ({win_name}, selected strictly by val_auroc) ================")
    ens_models = [m_igb if best_use_igb else m_fam]
    ens_col = col_igb if best_use_igb else col_fam
    for sd in [102, 202]:
        rs, ms, _ = train_multisaai_run(
            win_name, train_family, val_bal, test_bal, test_sab_bal,
            ebv_chik_df, bg_ab_df, ref_antigens, absci_df, abbd_df,
            vh_esm, vl_esm, ag_esm, bio,
            vh_igb if best_use_igb else None, vl_igb if best_use_igb else None,
            use_igbert=best_use_igb, lambda_ep=0.35, lambda_nce=0.30, fam_weight=2.0,
            seed=sd, epochs=20, save_ckpt=True,
        )
        all_results[f"{win_name}_seed{sd}"] = rs
        ens_models.append(ms)

    def ens_pred_fn(items, return_ep=False):
        ps, gs, eas, eaps = [], [], [], []
        for m in ens_models:
            p, g, ea, eap, _ = predict_multisaai(m, items, ens_col, batch_size=64, return_ep=return_ep)
            ps.append(p); gs.append(g)
            if return_ep and ea:
                eas.append(ea); eaps.append(eap)
        return (
            np.mean(ps, axis=0), np.mean(gs, axis=0),
            list(np.mean(eas, axis=0)) if eas else [],
            list(np.mean(eaps, axis=0)) if eaps else [], [],
        )

    tb_p, _, _, _, _ = ens_pred_fn(df_to_items(test_bal))
    ts_p, _, ts_ea, ts_eap, _ = ens_pred_fn(df_to_items(test_sab_bal), return_ep=True)
    ebv_ens, ref_mat_ens, col_z_ens, canon_keys = eval_ebv_chik_suite(ens_pred_fn, ebv_chik_df, bg_ab_df, ref_antigens)
    tn_ens = eval_true_neg_sets(ens_pred_fn, absci_df, abbd_df)
    all_results["ensemble3_best"] = {
        "base_model": win_name, "seeds": [42, 102, 202],
        "test_bal": compute_binary_metrics(test_bal["label"].values, tb_p),
        "test_sabdab_bal": compute_binary_metrics(test_sab_bal["label"].values, ts_p),
        "test_sabdab_ep_auroc": round(float(np.mean(ts_ea)), 4) if ts_ea else None,
        "test_sabdab_ep_auprc": round(float(np.mean(ts_eap)), 4) if ts_eap else None,
        "ebv_chik": ebv_ens, "true_neg": tn_ens,
    }

    # Save canonical 6-antigen score matrix + per-structure 3D epitope AUROC!
    hm_df = pd.DataFrame(ref_mat_ens, columns=canon_keys)
    hm_df.insert(0, "record_id", ebv_chik_df["record_id"].values)
    hm_df.insert(1, "target_group", ebv_chik_df["target_group"].values)
    hm_df.insert(2, "source", ebv_chik_df["source"].values)
    hm_df.to_csv(RES_DIR / "ebv_chik_canon6_scores_ensemble.csv", index=False)

    struct_rows = []
    for _, r in ebv_chik_df[ebv_chik_df["has_epitope"] == 1].iterrows():
        it = [(r["vh"], r["vl"], r["ag_seqs"], r["ag_masks"], 1, 1.0, 1.0, r["ag_clu40"])]
        ep_preds, yt_ref = [], None
        for m in ens_models:
            _, _, _, _, profs = predict_multisaai(m, it, ens_col, batch_size=1, return_ep=True)
            if profs:
                yt_ref = profs[0][0]; ep_preds.append(profs[0][1])
        if ep_preds and yt_ref is not None:
            yp_m = np.mean(ep_preds, axis=0)
            struct_rows.append({
                "record_id": r["record_id"], "target_group": r["target_group"],
                "n_ag_chains": int(r["n_ag_chains"]), "ag_len": int(len(yt_ref)),
                "n_ep_res": int(yt_ref.sum()),
                "ep_auroc": round(float(roc_auc_score(yt_ref, yp_m)), 4),
                "ep_auprc": round(float(average_precision_score(yt_ref, yp_m)), 4),
            })
    sdf = pd.DataFrame(struct_rows)
    sdf.to_csv(RES_DIR / "ebv_chik_epitope_per_struct.csv", index=False)

    (RES_DIR / "all_results_full.json").write_text(json.dumps(all_results, indent=2))
    compact = {k: ({kk: vv for kk, vv in v.items() if kk != "history"} if isinstance(v, dict) else v) for k, v in all_results.items()}
    (RES_DIR / "all_results.json").write_text(json.dumps(compact, indent=2))

    # Print crystal-clear final table
    print("\n" + "="*134)
    print(f"{'Model':27s} {'ValC3':>6s} {'TestC3':>7s} {'SAbDab':>7s} {'SAb_Ep':>7s} {'EC_Raw':>7s} {'EC_ColZ':>7s} {'BG200':>6s} {'Core4':>6s} {'Top1z':>6s} {'EC_Ep':>6s} {'AbSci*':>7s} {'AbBD*':>6s}")
    print("-"*134)
    for k, v in compact.items():
        if k == "diag_naive_random_split" or k.endswith(("_seed102", "_seed202")):
            continue
        ec, tn = v["ebv_chik"], v["true_neg"]
        va = f"{v['val_auroc']:.4f}" if "val_auroc" in v else "  -   "
        se = f"{v['test_sabdab_ep_auroc']:.4f}" if v.get("test_sabdab_ep_auroc") else "   -   "
        ee = f"{ec['epitope_mean_auroc']:.4f}" if ec.get("epitope_mean_auroc") else "  -   "
        print(f"{k:27s} {va:>6s} {v['test_bal']['auroc']:7.4f} {v['test_sabdab_bal']['auroc']:7.4f} {se:>7s} "
              f"{ec['matrix_allpairs_auroc']:7.4f} {ec['matrix_colz_auroc']:7.4f} {ec['bg200_mean_auroc']:6.4f} {ec['bg200_core4_auroc']:6.4f} "
              f"{ec['canon6_top1_colz']:6.3f} {ee:>6s} {tn['absci_mean_per_target_auroc']:7.4f} {tn['abbd_mean_per_pdb_auroc']:6.4f}")
    print("="*134)
    print(f"Diagnostic Naive Random Split (shared Ag families, same Dual-Encoder): AUROC = {compact['diag_naive_random_split']['auroc']:.4f}")
    print("* AbSci* and AbBD* report MEAN PER-TARGET AUROC (eliminates cross-target class-imbalance shift!).")
    print("\n--- Ensemble-3 BG200 Zero-Shot Virtual Screening Breakdown ---")
    print(json.dumps(ebv_ens["bg200_by_target"], indent=2))
    print("\n--- Ensemble-3 AbSci & AbBD Per-Target Real Experimental AUROC ---")
    print("  AbSci:", tn_ens["absci_by_target_auroc"], "| overall:", tn_ens["absci_overall"])
    print("  AbBD: ", tn_ens["abbd_by_pdb_auroc"], "| overall:", tn_ens["abbd_overall"])
    print("\n--- Ensemble-3 EBV/CHIKV Zero-Shot 3D Cryo-EM/X-ray Epitope AUROC ---")
    print(sdf.groupby("target_group")[["ep_auroc","ep_auprc","n_ep_res"]].agg(["count","mean"]).to_string())
    print("\nIndividual EBV/CHIKV structure epitope AUROCs:")
    print(sdf.sort_values(["target_group","ep_auroc"], ascending=[True,False]).to_string(index=False))


if __name__ == "__main__":
    main()
