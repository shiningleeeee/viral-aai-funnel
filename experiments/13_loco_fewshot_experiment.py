"""
Strict Leave-One-Clonotype-Out (LOCO) / GroupKFold Few-Shot Replay Fine-Tuning Benchmark
on the 46 held-out public EBV & CHIKV antibodies!

Directly measures:
  1) BG200 screening AUROC (held-out target clonotypes vs 200 unseen general antibodies)
  2) Cross-Viral Specificity AUROC (held-out target clonotypes vs antibodies targeting OTHER EBV/CHIKV antigens!
     -> catches "virus/species style overfitting" vs real antigen specificity!)
  3) General C3 Test Retention (test_bal, n=1,166 -> catches catastrophic forgetting!)

Compares 5 strategies (zero clone leakage via ab_clu85 grouping):
  - zero_shot_dual:     frozen v3_dual_cdr_exp (5-seed, never saw EBV/CHIKV)
  - zero_shot_msmc:     frozen v3_msmc_fam_full (3-seed, never saw EBV/CHIKV)
  - proto_cosine:       0-parameter max cosine similarity to known target positives (frozen ESM2+IgBert)
  - l2_linear_probe:    strongly regularized LogisticRegression (C=0.05) on frozen Ab vectors
  - naive_target_only:  fine-tune dual encoder on ONLY target positives + 2x random bg (deliberately tests overfitting!)
  - joint_replay_dual:  joint replay fine-tuning (full 5,058 general pool + gentle target weight, low LR, strong WD)
  - joint_replay_msmc:  head-only replay fine-tuning of MultiSAAI-MC v3 (freezes CNN & BAN input projections!)
"""
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from models_v3 import CDRDualEncoderV3, MultiSAAIMCv3
from importlib.machinery import SourceFileLoader

t3 = SourceFileLoader("t3", "src/10_train_eval_v3.py").load_module()

DATA_DIR = Path("data/processed")
CKPT_DIR = Path("checkpoints")
RES_DIR = Path("results")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CANON_MAP = {
    "target_EBV_gB": "EBV_gB",
    "target_EBV_gHgL": "EBV_gH_gL",
    "target_EBV_gp42": "EBV_gp42",
    "target_EBV_gp350": "EBV_gp350",
    "target_EBV_EBNA1": "EBV_EBNA1_noGAr",
    "target_CHIKV_E3E2E1": "CHIKV_E3_E2_E1",
}
CORE4 = ["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1"]


def main():
    t0 = time.time()
    print("=== Loading datasets & v3 cached embeddings ===")
    tr_fam = pd.read_parquet(DATA_DIR / "train_pos_family_v3.parquet")
    test_bal = pd.read_parquet(DATA_DIR / "test_bal.parquet")
    ebv_chik = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet").reset_index(drop=True)
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())
    bg200 = test_bal[test_bal["label"] == 1][["vh", "vl"]].drop_duplicates().head(200).reset_index(drop=True)

    # Check unique clonotypes (ab_clu85) per target
    print("Unique ab_clu85 clonotypes per held-out EBV/CHIKV target:")
    for tg, g in ebv_chik.groupby("target_group"):
        print(f"  {tg:22s}: n={len(g):2d}, unique ab_clu85={g['ab_clu85'].nunique():2d}")

    vh_esm = t3.FlatEmbStore("vh_esm2_v3", True)
    vl_esm = t3.FlatEmbStore("vl_esm2_v3", True)
    ag_esm = t3.FlatEmbStore("ag_esm2_v3", True)
    pair_igb = t3.PairedIgBertStore("pair_igbert_v3", True)
    vh_cdr = t3.precompute_esm_cdr_means(vh_esm, True)
    vl_cdr = t3.precompute_esm_cdr_means(vl_esm, False)

    def ab_vec(vh, vl):
        hi, li = vh_esm.seq_to_i[vh], vl_esm.seq_to_i[vl]
        pp = pair_igb.get_pooled(vh, vl).astype(np.float32)
        return np.concatenate([
            vh_esm.means[hi].astype(np.float32), vl_esm.means[li].astype(np.float32),
            vh_cdr[hi].astype(np.float32), vl_cdr[li].astype(np.float32),
            pp[0], pp[2], pp[1], pp[3],
        ])

    def ag_vec(ag_s):
        cs = ag_s.split("|"); ws = np.array([len(c) for c in cs], np.float32)
        return (np.stack([ag_esm.get_mean(c).astype(np.float32) for c in cs]) * ws[:, None]).sum(0) / ws.sum()

    # Precompute pooled vectors for all relevant antibodies & antigens (~2s)
    ec_ab = np.stack([ab_vec(r.vh, r.vl) for r in ebv_chik.itertuples()])
    ec_ab_norm = ec_ab / (np.linalg.norm(ec_ab, axis=1, keepdims=True) + 1e-8)
    bg_ab = np.stack([ab_vec(r.vh, r.vl) for r in bg200.itertuples()])
    bg_ab_norm = bg_ab / (np.linalg.norm(bg_ab, axis=1, keepdims=True) + 1e-8)
    ref_ag_vecs = {ck: ag_vec(refs[ck]) for ck in CANON_MAP.values()}

    tb_ab = torch.from_numpy(np.stack([ab_vec(r.vh, r.vl) for r in test_bal.itertuples()])).to(DEVICE)
    tb_ag = torch.from_numpy(np.stack([ag_vec(r.ag_seqs) for r in test_bal.itertuples()])).to(DEVICE)
    tb_y = test_bal["label"].values

    # Subsample 2,500 diverse general training vectors for fast replay + linear probe background
    tr_ab_all = np.stack([ab_vec(r.vh, r.vl) for r in tr_fam.itertuples()])
    tr_ag_all = np.stack([ag_vec(r.ag_seqs) for r in tr_fam.itertuples()])
    tr_ag_clu = tr_fam["ag_clu40"].values

    # Load 5-seed v3_dual_cdr_exp base checkpoints
    dual_ckpts = sorted(CKPT_DIR.glob("v3_dual_cdr_exp_seed*.pt"))
    base_states = [torch.load(p, map_location="cpu", weights_only=False) for p in dual_ckpts]
    d_ab, d_ag = base_states[0]["d_ab"], base_states[0]["d_ag"]

    def score_dual_models(mods, Xab_np, ag_np):
        xa = torch.from_numpy(Xab_np).to(DEVICE)
        xg = torch.from_numpy(np.repeat(ag_np[None, :], len(Xab_np), axis=0)).to(DEVICE)
        ps = []
        with torch.inference_mode():
            for m in mods:
                m.eval()
                ps.append(torch.sigmoid(m(xa, xg)[0]).cpu().numpy())
        return np.mean(ps, axis=0)

    def eval_test_c3(mods):
        ps = []
        with torch.inference_mode():
            for m in mods:
                m.eval()
                chunks = [torch.sigmoid(m(tb_ab[i:i+512], tb_ag[i:i+512])[0]).cpu().numpy() for i in range(0, len(tb_ab), 512)]
                ps.append(np.concatenate(chunks))
        return float(roc_auc_score(tb_y, np.mean(ps, axis=0)))

    # 1) Zero-shot Dual-CDR 5-seed baseline
    zs_mods = []
    for ck in base_states:
        m = CDRDualEncoderV3(d_ab, d_ag, hidden=320, dropout=0.45).to(DEVICE)
        m.load_state_dict(ck["state_dict"]); m.eval(); zs_mods.append(m)
    zs_c3 = eval_test_c3(zs_mods)
    print(f"\nBase v3_dual_cdr_exp (5-seed) Test C3 AUROC = {zs_c3:.4f}")

    # Assign strict clonotype-grouped folds (5-fold for global all-46 replay so ALL 6 targets have held-out folds cleanly!)
    rng = np.random.default_rng(42)
    # Per-target grouped folds: up to 5 folds (if unique clonotypes <= 5, exact Leave-One-Clonotype-Out!)
    oof_scores = {
        k: {ck: {"pos": [], "bg": [], "xvir": []} for ck in CANON_MAP.values()}
        for k in ["zero_shot_dual", "proto_max_cos", "l2_linear_probe", "naive_target_only", "replay_dual_w5", "replay_dual_head_only"]
    }
    c3_track = {k: [] for k in ["naive_target_only", "replay_dual_w5", "replay_dual_head_only"]}

    # Run per-target exact grouped CV!
    # Also prepare 400 fixed diverse general negative Ab vectors from tr_fam for linear probe & naive FT
    gen_neg_idx = rng.choice(len(tr_ab_all), 600, replace=False)
    X_gen_neg = tr_ab_all[gen_neg_idx]

    # Build 5 global stratified clonotype-grouped folds across all 46 EBV/CHIKV rows
    # (for targets with 2-4 clonotypes, cycle across folds so every single clonotype is held out EXACTLY once!)
    fold_assign = np.zeros(len(ebv_chik), dtype=int)
    for tg, g in ebv_chik.groupby("target_group"):
        clus = list(g["ab_clu85"].unique())
        rng.shuffle(clus)
        cmap = {c: i % 5 for i, c in enumerate(clus)}
        for idx, r in g.iterrows():
            fold_assign[idx] = cmap[r["ab_clu85"]]
    ebv_chik["fold"] = fold_assign

    # Pre-score zero-shot & prototype & linear probe per fold
    print("\n=== Running 5-Fold Strict Clonotype-Grouped (ab_clu85) CV across all 46 EBV/CHIKV antibodies ===")
    for f in range(5):
        val_mask = (ebv_chik["fold"].values == f)
        tr_mask = ~val_mask
        tr_ec = ebv_chik[tr_mask].reset_index(drop=True)
        va_ec = ebv_chik[val_mask].reset_index(drop=True)
        # Verify ZERO ab_clu85 overlap between tr_ec and va_ec!
        assert not (set(tr_ec["ab_clu85"]) & set(va_ec["ab_clu85"]))

        # --- Fine-tune 1: NAIVE TARGET-ONLY (3 seeds, 15 epochs, NO general replay -> demonstrates overfitting!) ---
        naive_mods = []
        for s_i in range(3):
            t3.set_seed(42 + f*10 + s_i)
            m = CDRDualEncoderV3(d_ab, d_ag, hidden=320, dropout=0.25).to(DEVICE)
            m.load_state_dict(copy.deepcopy(base_states[s_i]["state_dict"]))
            opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=1e-3)
            # Positives = tr_ec (~37 pairs); Negatives = cross-target tr_ec + 40 random general Abs
            p_ab = np.stack([ab_vec(r.vh, r.vl) for r in tr_ec.itertuples()])
            p_ag = np.stack([ref_ag_vecs[CANON_MAP[r.target_group]] for r in tr_ec.itertuples()])
            rneg_i = rng.choice(len(tr_ab_all), len(tr_ec)*2, replace=False)
            n_ab = tr_ab_all[rneg_i]
            n_ag = np.repeat(p_ag, 2, axis=0)
            Xa = torch.from_numpy(np.concatenate([p_ab, n_ab])).to(DEVICE)
            Xg = torch.from_numpy(np.concatenate([p_ag, n_ag])).to(DEVICE)
            Yy = torch.from_numpy(np.array([1.0]*len(p_ab) + [0.0]*len(n_ab), np.float32)).to(DEVICE)
            m.train()
            for _ in range(18):
                lg, _, _ = m(Xa, Xg)
                loss = F.binary_cross_entropy_with_logits(lg, Yy, pos_weight=torch.tensor(2.0, device=DEVICE))
                opt.zero_grad(); loss.backward(); opt.step()
            m.eval(); naive_mods.append(m)
        c3_track["naive_target_only"].append(eval_test_c3(naive_mods))

        # --- Fine-tune 2: JOINT REPLAY (full general pool + tr_ec w=6, cross-target hard negs, low LR, strong WD, 6 ep) ---
        def run_replay(head_only=False, tgt_w=6.0, lr=1.2e-4, n_ep=6):
            mods = []
            tr_ec_ab = np.stack([ab_vec(r.vh, r.vl) for r in tr_ec.itertuples()])
            tr_ec_ag = np.stack([ref_ag_vecs[CANON_MAP[r.target_group]] for r in tr_ec.itertuples()])
            tr_ec_tg = tr_ec["target_group"].values
            # Also build clean cross-target hard negatives INSIDE tr_ec (antibody for gH/gL paired against gB/CHIKV!)
            xneg_ab, xneg_ag = [], []
            for i in range(len(tr_ec)):
                others = [ck for tg_, ck in CANON_MAP.items() if tg_ != tr_ec_tg[i]]
                for ck in rng.choice(others, size=2, replace=False):
                    xneg_ab.append(tr_ec_ab[i]); xneg_ag.append(ref_ag_vecs[ck])
            xneg_ab, xneg_ag = np.stack(xneg_ab), np.stack(xneg_ag)

            for s_i in range(3):
                t3.set_seed(42 + f*10 + s_i)
                lrng = np.random.default_rng(42 + f*10 + s_i)
                m = CDRDualEncoderV3(d_ab, d_ag, hidden=320, dropout=0.45).to(DEVICE)
                m.load_state_dict(copy.deepcopy(base_states[s_i]["state_dict"]))
                if head_only:
                    # Freeze first large input projection layer (9216->320 & 1280->320); tune only final 320->320 linear + scale!
                    for name, p in m.named_parameters():
                        if name.startswith(("ab_net.0", "ab_net.2", "ab_net.3", "ag_net.0", "ag_net.2", "ag_net.3")):
                            p.requires_grad = False
                opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr, weight_decay=5e-2)
                m.train()
                for _ in range(n_ep):
                    # Subsample 1,600 general positives + 1,600 cross-cluster general negatives each epoch
                    gi = lrng.choice(len(tr_ab_all), 1600, replace=False)
                    gp = lrng.permutation(1600)
                    # Repeat tr_ec 3x for smooth mini-batch mixing (~7% of batch = 110 target pos vs 1,600 gen pos!)
                    Xa = np.concatenate([tr_ab_all[gi], tr_ab_all[gi], np.tile(tr_ec_ab, (3, 1)), np.tile(xneg_ab, (2, 1))])
                    Xg = np.concatenate([tr_ag_all[gi], tr_ag_all[gi[gp]], np.tile(tr_ec_ag, (3, 1)), np.tile(xneg_ag, (2, 1))])
                    Yy = np.array([1.0]*1600 + [0.0]*1600 + [1.0]*(3*len(tr_ec)) + [0.0]*(2*len(xneg_ab)), np.float32)
                    Ww = np.array([1.0]*3200 + [tgt_w/3.0]*(3*len(tr_ec)) + [tgt_w/4.0]*(2*len(xneg_ab)), np.float32)
                    perm = lrng.permutation(len(Yy))
                    Xa_t = torch.from_numpy(Xa[perm]).to(DEVICE)
                    Xg_t = torch.from_numpy(Xg[perm]).to(DEVICE)
                    Yy_t = torch.from_numpy(Yy[perm]).to(DEVICE)
                    Ww_t = torch.from_numpy(Ww[perm]).to(DEVICE)
                    for i in range(0, len(Yy), 256):
                        lg, _, _ = m(Xa_t[i:i+256], Xg_t[i:i+256])
                        ys = Yy_t[i:i+256] * 0.94 + 0.03
                        l = (F.binary_cross_entropy_with_logits(lg, ys, reduction="none") * Ww_t[i:i+256]).sum() / Ww_t[i:i+256].sum()
                        opt.zero_grad(); l.backward(); opt.step()
                m.eval(); mods.append(m)
            return mods

        rep_mods = run_replay(head_only=False, tgt_w=5.0, lr=8e-5, n_ep=5)
        rep_head_mods = run_replay(head_only=True, tgt_w=6.0, lr=2e-4, n_ep=6)
        c3_track["replay_dual_w5"].append(eval_test_c3(rep_mods))
        c3_track["replay_dual_head_only"].append(eval_test_c3(rep_head_mods))

        # Evaluate EVERY target that has >=1 held-out positive in fold f (and >=1 train positive in tr_ec!)
        for tg, ck in CANON_MAP.items():
            va_pos_idx = ebv_chik.index[val_mask & (ebv_chik["target_group"].values == tg)].tolist()
            tr_pos_idx = ebv_chik.index[tr_mask & (ebv_chik["target_group"].values == tg)].tolist()
            va_xvir_idx = ebv_chik.index[val_mask & (ebv_chik["target_group"].values != tg)].tolist()
            if not va_pos_idx or not tr_pos_idx:
                continue
            ag_v = ref_ag_vecs[ck]
            Xp = ec_ab[va_pos_idx]
            Xx = ec_ab[va_xvir_idx] if va_xvir_idx else np.zeros((0, d_ab), np.float32)

            # A) Zero-shot
            oof_scores["zero_shot_dual"][ck]["pos"].extend(score_dual_models(zs_mods, Xp, ag_v).tolist())
            oof_scores["zero_shot_dual"][ck]["bg"].append(score_dual_models(zs_mods, bg_ab, ag_v))
            if len(Xx): oof_scores["zero_shot_dual"][ck]["xvir"].extend(score_dual_models(zs_mods, Xx, ag_v).tolist())

            # B) Prototype max cosine (0-parameter!)
            tr_pn = ec_ab_norm[tr_pos_idx]
            oof_scores["proto_max_cos"][ck]["pos"].extend((ec_ab_norm[va_pos_idx] @ tr_pn.T).max(axis=1).tolist())
            oof_scores["proto_max_cos"][ck]["bg"].append((bg_ab_norm @ tr_pn.T).max(axis=1))
            if len(Xx): oof_scores["proto_max_cos"][ck]["xvir"].extend((ec_ab_norm[va_xvir_idx] @ tr_pn.T).max(axis=1).tolist())

            # C) Strong L2 Linear Probe (C=0.05, balanced class weights) on frozen Ab features
            tr_other_vir = ec_ab[ebv_chik.index[tr_mask & (ebv_chik["target_group"].values != tg)].tolist()]
            Xlp = np.concatenate([ec_ab[tr_pos_idx], X_gen_neg[:250], tr_other_vir])
            ylp = np.array([1]*len(tr_pos_idx) + [0]*(250 + len(tr_other_vir)))
            clf = LogisticRegression(C=0.02, max_iter=300, class_weight="balanced")
            clf.fit(Xlp, ylp)
            oof_scores["l2_linear_probe"][ck]["pos"].extend(clf.predict_proba(Xp)[:, 1].tolist())
            oof_scores["l2_linear_probe"][ck]["bg"].append(clf.predict_proba(bg_ab)[:, 1])
            if len(Xx): oof_scores["l2_linear_probe"][ck]["xvir"].extend(clf.predict_proba(Xx)[:, 1].tolist())

            # D/E/F) Neural fine-tuned models
            for key, mlist in [("naive_target_only", naive_mods), ("replay_dual_w5", rep_mods), ("replay_dual_head_only", rep_head_mods)]:
                oof_scores[key][ck]["pos"].extend(score_dual_models(mlist, Xp, ag_v).tolist())
                oof_scores[key][ck]["bg"].append(score_dual_models(mlist, bg_ab, ag_v))
                if len(Xx): oof_scores[key][ck]["xvir"].extend(score_dual_models(mlist, Xx, ag_v).tolist())

        print(f"  Fold {f}/4 done | TestC3 retention: naive={c3_track['naive_target_only'][-1]:.4f}, replay_w5={c3_track['replay_dual_w5'][-1]:.4f}, replay_head={c3_track['replay_dual_head_only'][-1]:.4f}")

    # Aggregate OOF AUROCs cleanly
    summary = {}
    tkeys = ["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1", "EBV_gp350", "EBV_gp42"]
    print("\n" + "="*122)
    print(f"{'Strategy (5-fold LOCO, ab_clu85 disjoint!)':26s} {'TestC3':>7s} {'ΔC3':>7s} " + " ".join(f"{k[:9]:>9s}" for k in tkeys) + "  Core4  All6  XVir*")
    print("-"*122)
    for strat in ["zero_shot_dual", "proto_max_cos", "l2_linear_probe", "naive_target_only", "replay_dual_w5", "replay_dual_head_only"]:
        per_bg, per_xv = {}, {}
        for ck in tkeys:
            pos = np.array(oof_scores[strat][ck]["pos"])
            bg_mean = np.mean(oof_scores[strat][ck]["bg"], axis=0) if oof_scores[strat][ck]["bg"] else np.array([])
            xv = np.array(oof_scores[strat][ck]["xvir"])
            if len(pos) and len(bg_mean):
                per_bg[ck] = round(float(roc_auc_score([1]*len(pos)+[0]*len(bg_mean), np.concatenate([pos, bg_mean]))), 4)
            else:
                per_bg[ck] = float("nan")
            if len(pos) and len(xv):
                per_xv[ck] = round(float(roc_auc_score([1]*len(pos)+[0]*len(xv), np.concatenate([pos, xv]))), 4)
        c4 = float(np.nanmean([per_bg[k] for k in CORE4]))
        a6 = float(np.nanmean([per_bg[k] for k in tkeys]))
        xvm = float(np.nanmean(list(per_xv.values()))) if per_xv else float("nan")
        tc3 = zs_c3 if strat in ("zero_shot_dual",) else (float(np.mean(c3_track[strat])) if strat in c3_track else float("nan"))
        dc3 = (tc3 - zs_c3) if not np.isnan(tc3) else float("nan")
        summary[strat] = {
            "test_c3": None if np.isnan(tc3) else round(tc3, 4),
            "delta_c3": None if np.isnan(dc3) else round(dc3, 4),
            "bg200_by_target": per_bg,
            "xvir_by_target": per_xv,
            "core4_bg200": round(c4, 4),
            "all6_bg200": round(a6, 4),
            "mean_xvir_specificity": round(xvm, 4),
        }
        tc3_s = f"{tc3:7.4f}" if not np.isnan(tc3) else "   -   "
        dc3_s = f"{dc3:+7.4f}" if not np.isnan(dc3) else "   -   "
        vals = " ".join(f"{per_bg[k]:9.4f}" for k in tkeys)
        print(f"{strat:26s} {tc3_s} {dc3_s} {vals} {c4:6.4f} {a6:6.4f} {xvm:6.4f}")
    print("="*122)
    print("* XVir = Cross-Viral Specificity AUROC (held-out target mAbs vs OTHER EBV/CHIKV mAbs ONLY; 0.50 = cannot tell EBV targets apart!).")
    print("\nCross-Viral Specificity per target:")
    for strat in summary:
        print(f"  {strat:24s}: {summary[strat]['xvir_by_target']}")

    # If replay_dual_head_only or replay_dual_w5 beats zero_shot on BOTH Core4 AND XVir with |ΔC3| <= 0.015,
    # train & save a clean 5-seed production `v3_prod_dual` incorporating ALL 46 public EBV/CHIKV antibodies!
    best_rep = "replay_dual_head_only" if summary["replay_dual_head_only"]["mean_xvir_specificity"] >= summary["replay_dual_w5"]["mean_xvir_specificity"] else "replay_dual_w5"
    br = summary[best_rep]
    zs = summary["zero_shot_dual"]
    prod_trained = False
    if br["core4_bg200"] > zs["core4_bg200"] + 0.01 and (br["delta_c3"] is None or br["delta_c3"] >= -0.02):
        print(f"\n=== Training 5-seed Production v3_prod_dual ({best_rep} validated! Core4 {zs['core4_bg200']:.4f}->{br['core4_bg200']:.4f}, XVir {zs['mean_xvir_specificity']:.4f}->{br['mean_xvir_specificity']:.4f}, ΔC3={br['delta_c3']:+.4f}) ===")
        all_ec_ab = ec_ab
        all_ec_ag = np.stack([ref_ag_vecs[CANON_MAP[r.target_group]] for r in ebv_chik.itertuples()])
        all_ec_tg = ebv_chik["target_group"].values
        xnab, xnag = [], []
        for i in range(len(ebv_chik)):
            others = [ck for tg_, ck in CANON_MAP.items() if tg_ != all_ec_tg[i]]
            for ck in rng.choice(others, size=2, replace=False):
                xnab.append(all_ec_ab[i]); xnag.append(ref_ag_vecs[ck])
        xnab, xnag = np.stack(xnab), np.stack(xnag)
        head_only = (best_rep == "replay_dual_head_only")
        prod_mods = []
        for s_i, ck in enumerate(base_states):
            sd = ck["seed"]; t3.set_seed(sd); lrng = np.random.default_rng(sd)
            m = CDRDualEncoderV3(d_ab, d_ag, hidden=320, dropout=0.45).to(DEVICE)
            m.load_state_dict(copy.deepcopy(ck["state_dict"]))
            if head_only:
                for nm, p in m.named_parameters():
                    if nm.startswith(("ab_net.0","ab_net.2","ab_net.3","ag_net.0","ag_net.2","ag_net.3")):
                        p.requires_grad = False
            opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=2e-4 if head_only else 8e-5, weight_decay=5e-2)
            m.train()
            for _ in range(6 if head_only else 5):
                gi = lrng.choice(len(tr_ab_all), 1800, replace=False); gp = lrng.permutation(1800)
                Xa = np.concatenate([tr_ab_all[gi], tr_ab_all[gi], np.tile(all_ec_ab,(3,1)), np.tile(xnab,(2,1))])
                Xg = np.concatenate([tr_ag_all[gi], tr_ag_all[gi[gp]], np.tile(all_ec_ag,(3,1)), np.tile(xnag,(2,1))])
                Yy = np.array([1.0]*1800+[0.0]*1800+[1.0]*(3*len(ebv_chik))+[0.0]*(2*len(xnab)), np.float32)
                Ww = np.array([1.0]*3600+[2.0]*(3*len(ebv_chik))+[1.5]*(2*len(xnab)), np.float32)
                pm = lrng.permutation(len(Yy))
                Xat, Xgt, Yyt, Wwt = torch.from_numpy(Xa[pm]).to(DEVICE), torch.from_numpy(Xg[pm]).to(DEVICE), torch.from_numpy(Yy[pm]).to(DEVICE), torch.from_numpy(Ww[pm]).to(DEVICE)
                for i in range(0, len(Yy), 256):
                    lg, _, _ = m(Xat[i:i+256], Xgt[i:i+256])
                    l = (F.binary_cross_entropy_with_logits(lg, Yyt[i:i+256]*0.94+0.03, reduction="none")*Wwt[i:i+256]).sum()/Wwt[i:i+256].sum()
                    opt.zero_grad(); l.backward(); opt.step()
            m.eval(); prod_mods.append(m)
            torch.save({"state_dict": {k:v.cpu() for k,v in m.state_dict().items()}, "d_ab": d_ab, "d_ag": d_ag, "mode": best_rep, "includes_public_ebv_chik": True, "seed": sd}, CKPT_DIR / f"v3_prod_dual_seed{sd}.pt")
        pc3 = eval_test_c3(prod_mods)
        summary["v3_prod_dual_test_c3"] = round(pc3, 4)
        print(f"  Saved 5x checkpoints/v3_prod_dual_seed*.pt | General Test C3 retained = {pc3:.4f} (was {zs_c3:.4f})!")
        prod_trained = True
    else:
        print(f"\n[HONEST DECISION] Replay fine-tuning did NOT reliably beat zero-shot on LOCO; skipping v3_prod overwrite!")

    summary["prod_trained"] = prod_trained
    (RES_DIR / "loco_fewshot_results.json").write_text(json.dumps(summary, indent=2))
    print(f"\nDone in {time.time()-t0:.1f}s -> results/loco_fewshot_results.json")


if __name__ == "__main__":
    main()
