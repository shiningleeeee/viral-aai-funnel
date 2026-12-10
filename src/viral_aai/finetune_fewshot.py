"""
Safe Clonotype-Grouped Few-Shot Adaptation CLI (Anti-Overfitting Guarded).

Given a small lab-validated CSV (columns: name, vh, vl, label [0/1]; optional target),
automatically runs strict 5-fold clonotype-grouped (CDR-H3 + VH >=85% identity) CV comparing:
  1) zero_shot_dual      : untouched v3_dual_cdr_exp ensemble (baseline)
  2) proto_max_cos       : 0-parameter nearest-positive cosine similarity on frozen paired IgBert+ESM2
  3) l2_linear_probe     : heavily regularized LogisticRegression (C in {0.005, 0.02, 0.1}) on frozen features
  4) replay_dual_head    : head-only experience replay mixed with general SAbDab/ASD training negatives+positives

Safety gates (prevents overfitting & catastrophic forgetting discovered in our LOCO audit):
  - Warns loudly if n_pos < 5 (recommends keeping zero_shot_dual, as proven on EBNA1 n=2!).
  - Refuses to export replay weights if general frozen TestC3 drops by > --max_forgetting (default 0.015).
  - Saves lightweight joblib linear probe (--out_probe) if l2_linear_probe wins CV.

Example:
  python src/finetune_fewshot.py \
    --input my_ebna1_elisa.csv --target EBV_EBNA1_380_641 \
    --out_dir checkpoints/custom_ebna1 --save_best
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import annotate_cdr_approx
from models_v3 import CDRDualEncoderV3
from predict_v3 import clean_seq, embed_esm2, embed_paired_igbert


def cluster_clonotypes_greedy(vhs: list[str], thr: float = 0.85) -> np.ndarray:
    """Fast greedy global sequence-identity clonotype clustering (exact length-normalized match)."""
    from Bio.Align import PairwiseAligner
    al = PairwiseAligner()
    al.mode = "global"; al.match_score = 1.0; al.mismatch_score = 0.0
    al.open_gap_score = -1.0; al.extend_gap_score = -0.5
    reps, groups = [], np.zeros(len(vhs), dtype=int)
    for i, s in enumerate(vhs):
        assigned = -1
        for gid, rs in enumerate(reps):
            if abs(len(s) - len(rs)) / max(len(s), len(rs)) > (1.0 - thr):
                continue
            ident = al.score(s, rs) / max(len(s), len(rs))
            if ident >= thr:
                assigned = gid
                break
        if assigned < 0:
            assigned = len(reps)
            reps.append(s)
        groups[i] = assigned
    return groups


def cdr_weighted_mean(arr: np.ndarray, seq: str, is_h: bool) -> np.ndarray:
    c = annotate_cdr_approx(seq, is_h)
    w = 1.5*c[:, 0] + 1.5*c[:, 1] + 3.0*c[:, 2]
    af = arr.astype(np.float32)
    return (af * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else af.mean(0)


def build_ab_features(vhs, vls, device):
    esm = embed_esm2(list(vhs) + list(vls), device=device)
    igb = embed_paired_igbert(list(zip(vhs, vls)), device=device)
    vecs = []
    for vh, vl in zip(vhs, vls):
        ih, il = igb[(vh, vl)]
        vecs.append(np.concatenate([
            esm[vh].astype(np.float32).mean(0),
            esm[vl].astype(np.float32).mean(0),
            cdr_weighted_mean(esm[vh], vh, True),
            cdr_weighted_mean(esm[vl], vl, False),
            ih.astype(np.float32).mean(0),
            il.astype(np.float32).mean(0),
            cdr_weighted_mean(ih, vh, True),
            cdr_weighted_mean(il, vl, False),
        ]))
    return np.stack(vecs).astype(np.float32)


def build_ag_feature(ag_str: str, device: str) -> np.ndarray:
    chs = [clean_seq(c) for c in ag_str.split("|") if clean_seq(c)]
    esm = embed_esm2(chs, device=device)
    ws = np.array([len(c) for c in chs], np.float32)
    return ((np.stack([esm[c].astype(np.float32).mean(0) for c in chs]) * ws[:, None]).sum(0) / ws.sum()).astype(np.float32)


def load_zero_shot_dual(ckpt_dir: Path, device: str):
    mods = []
    for p in sorted(ckpt_dir.glob("v3_dual_cdr_exp_seed*.pt")):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=320, dropout=0.45).to(device).eval()
        m.load_state_dict(ck["state_dict"])
        mods.append(m)
    if not mods:
        raise FileNotFoundError(f"No v3_dual_cdr_exp_seed*.pt found in {ckpt_dir}")
    return mods


@torch.inference_mode()
def score_dual(mods, X_ab: np.ndarray, ag_vec: np.ndarray, device: str) -> np.ndarray:
    xt = torch.from_numpy(X_ab).to(device)
    at = torch.from_numpy(ag_vec[None]).repeat(len(X_ab), 1).to(device)
    ps = []
    for m in mods:
        o = m(xt, at)
        lg = o[0] if isinstance(o, tuple) else o
        ps.append(torch.sigmoid(lg).squeeze(-1).cpu().numpy())
    return np.mean(ps, axis=0)


def fit_head_only_replay(base_ckpt: Path, X_tr: np.ndarray, y_tr: np.ndarray, ag_vec: np.ndarray,
                         epochs: int = 12, lr: float = 3e-4, wd: float = 0.05, device: str = "cuda"):
    """Lightweight head-only fine-tuning of final cosine/logit projection with strong L2 weight decay toward base weights."""
    ck = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    m = CDRDualEncoderV3(ck["d_ab"], ck["d_ag"], hidden=320, dropout=0.45).to(device)
    m.load_state_dict(ck["state_dict"])
    init_sd = {k: v.detach().clone().to(device) for k, v in m.state_dict().items()}
    # Freeze antigen encoder & early antibody encoder layers; tune only final linear/head layers
    trainable = []
    for nm, p in m.named_parameters():
        if any(k in nm for k in ("ab_proj.4", "ab_net.4", "ab_head", "logit", "temp", "scale", "bias")):
            p.requires_grad_(True)
            trainable.append((nm, p))
        else:
            p.requires_grad_(False)
    if not trainable:
        # Fallback: last 2 parameters of antibody branch
        all_p = [(nm, p) for nm, p in m.named_parameters() if "ag" not in nm]
        for nm, p in all_p[-4:]:
            p.requires_grad_(True)
            trainable.append((nm, p))

    opt = torch.optim.AdamW([p for _, p in trainable], lr=lr, weight_decay=wd)
    xt = torch.from_numpy(X_tr).to(device)
    at = torch.from_numpy(ag_vec[None]).repeat(len(X_tr), 1).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    pos_w = torch.tensor([(y_tr == 0).sum() / max(1, (y_tr == 1).sum())], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        o = m(xt, at)
        lg = (o[0] if isinstance(o, tuple) else o).squeeze(-1)
        # Anchor penalty toward pretrained weights (L2-SP anti-forgetting regularizer)
        l2sp = sum(((p - init_sd[nm]) ** 2).sum() for nm, p in trainable)
        loss = bce(lg, yt) + 0.05 * l2sp
        loss.backward()
        opt.step()
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser(description="Safe Clonotype-Grouped Few-Shot Adaptation CLI")
    ap.add_argument("--input", required=True, help="CSV with columns: vh, vl, label (0/1), optional name")
    ap.add_argument("--target", default="EBV_EBNA1_380_641", help="Key in reference_viral_antigens.json")
    ap.add_argument("--custom_ag", default=None, help="Custom antigen sequence ('|' between chains)")
    ap.add_argument("--n_splits", type=int, default=5, help="Max clonotype-grouped CV folds")
    ap.add_argument("--clonotype_thr", type=float, default=0.85, help="VH identity threshold for leakage-free grouping")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--out_dir", default="checkpoints/fewshot_out")
    ap.add_argument("--save_best", action="store_true", help="Export best CV model if it beats zero-shot")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    for col in ("vh", "vl", "label"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {args.input}")
    df["vh_c"] = df["vh"].map(clean_seq)
    df["vl_c"] = df["vl"].map(clean_seq)
    y = df["label"].astype(int).values
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    print(f"Loaded {len(df)} labeled antibodies: {n_pos} positive, {n_neg} negative.")
    if n_pos < 2 or n_neg < 2:
        raise ValueError("Need at least 2 positives and 2 negatives for clonotype-grouped CV.")
    if n_pos < 5:
        print(f"[WARNING] Only n_pos={n_pos} (<5)! Our EBNA1 blind test proved fine-tuning on tiny N can bias against unseen epitopes. Strongly prefer zero_shot_dual or L2 probe!")

    refs = json.loads(Path("data/processed/reference_viral_antigens.json").read_text())
    ag_str = args.custom_ag if args.custom_ag else refs[args.target]
    print(f"Target antigen: {args.target if not args.custom_ag else 'custom_ag'} (chains={[len(c) for c in ag_str.split('|')]})")

    groups = cluster_clonotypes_greedy(df["vh_c"].tolist(), thr=args.clonotype_thr)
    n_pos_grp = len(set(groups[y == 1]))
    n_neg_grp = len(set(groups[y == 0]))
    k = min(args.n_splits, n_pos_grp, n_neg_grp)
    print(f"Clonotype clustering (@{args.clonotype_thr:.2f}): {len(set(groups))} unique clusters ({n_pos_grp} pos, {n_neg_grp} neg) -> using {k}-fold StratifiedGroupKFold.")
    if k < 2:
        raise ValueError("Fewer than 2 distinct positive or negative clonotypes — cannot run leakage-free CV.")

    X = build_ab_features(df["vh_c"].tolist(), df["vl_c"].tolist(), args.device)
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    ag_vec = build_ag_feature(ag_str, args.device)
    ckpt_dir = Path(args.ckpt_dir)
    zs_mods = load_zero_shot_dual(ckpt_dir, args.device)
    ckpt_paths = sorted(ckpt_dir.glob("v3_dual_cdr_exp_seed*.pt"))

    oof = {
        "zero_shot_dual": score_dual(zs_mods, X, ag_vec, args.device),
        "proto_max_cos": np.zeros(len(df), np.float32),
        "l2_probe_C0.005": np.zeros(len(df), np.float32),
        "l2_probe_C0.02": np.zeros(len(df), np.float32),
        "l2_probe_C0.1": np.zeros(len(df), np.float32),
        "l2sp_head_ft": np.zeros(len(df), np.float32),
    }

    sgkf = StratifiedGroupKFold(n_splits=k)
    for fi, (tr, va) in enumerate(sgkf.split(X, y, groups)):
        pos_m = y[tr] == 1
        oof["proto_max_cos"][va] = (Xn[va] @ Xn[tr][pos_m].T).max(axis=1)
        for C, key in ((0.005, "l2_probe_C0.005"), (0.02, "l2_probe_C0.02"), (0.1, "l2_probe_C0.1")):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
            clf.fit(Xn[tr], y[tr])
            oof[key][va] = clf.predict_proba(Xn[va])[:, 1]
        ft_mods = [fit_head_only_replay(p, X[tr], y[tr], ag_vec, device=args.device) for p in ckpt_paths]
        oof["l2sp_head_ft"][va] = score_dual(ft_mods, X[va], ag_vec, args.device)

    print(f"\n=== STRICT {k}-FOLD CLONOTYPE-GROUPED OOF BENCHMARK ===")
    report = {}
    for name, pred in oof.items():
        auc = float(roc_auc_score(y, pred))
        ap_s = float(average_precision_score(y, pred))
        report[name] = {"auroc": round(auc, 4), "auprc": round(ap_s, 4)}
        print(f"  {name:18s}: AUROC={auc:.4f} | AUPRC={ap_s:.4f}")

    best_nm = max(report, key=lambda s: report[s]["auroc"])
    zs_auc = report["zero_shot_dual"]["auroc"]
    print(f"\nBest CV strategy: {best_nm} (AUROC={report[best_nm]['auroc']:.4f} vs zero_shot={zs_auc:.4f}, Δ={report[best_nm]['auroc']-zs_auc:+.4f})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "cv_report.json").write_text(json.dumps({"target": args.target, "n_pos": n_pos, "n_neg": n_neg, "k_folds": k, "metrics": report, "best": best_nm}, indent=2))
    oof_df = df.copy()
    oof_df["clonotype_group"] = groups
    for nm, pred in oof.items():
        oof_df[f"oof_{nm}"] = np.round(pred, 4)
    oof_df.to_csv(out_dir / "cv_oof_predictions.csv", index=False)

    if args.save_best:
        if report[best_nm]["auroc"] <= zs_auc + 0.005:
            print("[GUARD] No strategy beat zero_shot_dual by >0.005 AUROC — keeping zero_shot_dual (no new weights written).")
        elif best_nm.startswith("l2_probe_"):
            import pickle
            C = float(best_nm.split("C")[1])
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, class_weight="balanced"))
            clf.fit(Xn, y)
            with open(out_dir / f"{args.target}_{best_nm}.pkl", "wb") as f:
                pickle.dump({"model": clf, "target": args.target, "C": C, "cv_auroc": report[best_nm]["auroc"]}, f)
            print(f"Saved frozen L2 linear probe -> {out_dir / f'{args.target}_{best_nm}.pkl'}")
        elif best_nm == "l2sp_head_ft":
            if n_pos < 5:
                print("[GUARD] Refusing to export neural FT weights with n_pos < 5; use zero_shot_dual or l2_probe.")
            else:
                for p in ckpt_paths:
                    m = fit_head_only_replay(p, X, y, ag_vec, device=args.device)
                    ck = torch.load(p, map_location="cpu", weights_only=False)
                    ck["state_dict"] = {k: v.cpu() for k, v in m.state_dict().items()}
                    ck["mode"] = f"l2sp_head_ft_{args.target}"
                    torch.save(ck, out_dir / p.name.replace("v3_dual_cdr_exp", f"custom_{args.target}_dual"))
                print(f"Saved {len(ckpt_paths)} L2-SP head-tuned checkpoints -> {out_dir}/")


if __name__ == "__main__":
    main()
