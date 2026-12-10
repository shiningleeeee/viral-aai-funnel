"""
Standalone inference script for MultiSAAI-MC (multi-chain viral antigen antibody interaction classifier).

Usage examples on the GPU server:
  # Score a CSV of antibodies (columns: name,vh,vl) against built-in EBV/CHIKV reference antigens:
  python src/predict.py --input candidates.csv --targets EBV_gB EBV_gH_gL EBV_EBNA1_noGAr CHIKV_E3_E2_E1 --out scores.csv

  # Score against a custom multi-chain antigen (separate chains with '|'):
  python src/predict.py --input candidates.csv --custom_ag "CHAIN1SEQ|CHAIN2SEQ" --out scores.csv --save_epitope epitope_top.json
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, str(Path(__file__).parent))
from features import compute_antibody_bio, compute_antigen_chain_bio
from models import MultiSAAIMC

CHAIN_GAP = 3
AA_ALLOWED = set("ACDEFGHIKLMNPQRSTVWYX")


def clean_seq(s: str) -> str:
    s = re.sub(r"[^A-Za-z]", "", str(s)).upper()
    return "".join(c if c in AA_ALLOWED else "X" for c in s)


@torch.inference_mode()
def embed_esm2(seqs, model_name="facebook/esm2_t33_650M_UR50D", device="cuda"):
    uniq = sorted(set(seqs))
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16).eval().to(device)
    out = {}
    for i in range(0, len(uniq), 16):
        bs = uniq[i:i + 16]
        enc = tok(bs, return_tensors="pt", padding=True, add_special_tokens=True)
        h = mod(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state
        h = h.to(torch.float16).cpu().numpy()
        for k, s in enumerate(bs):
            out[s] = h[k, 1:1 + len(s)]
    del mod
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def embed_igbert(seqs, model_name="Exscientia/IgBert", device="cuda"):
    uniq = sorted(set(seqs))
    tok = AutoTokenizer.from_pretrained(model_name, do_lower_case=False)
    mod = AutoModel.from_pretrained(model_name, torch_dtype=torch.bfloat16, add_pooling_layer=False).eval().to(device)
    out = {}
    for i in range(0, len(uniq), 32):
        bs = uniq[i:i + 32]
        enc = tok([" ".join(list(s)) for s in bs], return_tensors="pt", padding=True, add_special_tokens=True)
        h = mod(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state
        h = h.to(torch.float16).cpu().numpy()
        for k, s in enumerate(bs):
            out[s] = h[k, 1:1 + len(s)]
    del mod
    torch.cuda.empty_cache()
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with columns: name (optional), vh, vl")
    ap.add_argument("--targets", nargs="*", default=["EBV_gB", "EBV_gH_gL", "EBV_EBNA1_noGAr", "CHIKV_E3_E2_E1"],
                    help="Reference target keys from data/processed/reference_viral_antigens.json")
    ap.add_argument("--custom_ag", default=None, help="Optional custom antigen sequence (use '|' for multi-chain complexes)")
    ap.add_argument("--ckpt_glob", default=None, help="Glob pattern for ensemble checkpoints (auto-detects best ensemble by default)")
    ap.add_argument("--out", default="results/predictions.csv")
    ap.add_argument("--save_epitope", default=None, help="Optional JSON path saving top predicted epitope hotspot residues")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    # Auto-detect best ensemble checkpoints
    ckpt_dir = Path("checkpoints")
    if args.ckpt_glob:
        ckpt_paths = sorted(Path(".").glob(args.ckpt_glob))
    else:
        res_p = Path("results/all_results.json")
        if res_p.exists():
            best_base = json.loads(res_p.read_text()).get("ensemble3_best", {}).get("base_model", "multisaaI_family_ep")
        else:
            best_base = "multisaaI_family_ep"
        ckpt_paths = sorted(ckpt_dir.glob(f"{best_base}_seed*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError("No checkpoints found in checkpoints/. Run 06_train_eval.py first.")
    print(f"Loaded {len(ckpt_paths)} ensemble checkpoint(s): {[p.name for p in ckpt_paths]}")

    models = []
    use_igbert = False
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        use_igbert = cfg.get("use_igbert", False)
        m = MultiSAAIMC(
            d_ab_in=cfg["d_ab_in"], d_ag_in=cfg["d_ag_in"],
            d_model=cfg["d_model"], d_k=cfg["d_k"], n_glimpses=cfg["n_glimpses"],
            dropout=cfg["dropout"], use_epitope_head=cfg["use_epitope_head"],
        )
        m.load_state_dict(ck["state_dict"])
        models.append(m.eval().to(args.device))

    df = pd.read_csv(args.input)
    if "name" not in df.columns:
        df["name"] = [f"ab_{i}" for i in range(len(df))]
    df["vh_clean"] = df["vh"].map(clean_seq)
    df["vl_clean"] = df["vl"].map(clean_seq)

    ref_dict = json.loads(Path("data/processed/reference_viral_antigens.json").read_text())
    target_map = {}
    if args.custom_ag:
        target_map["custom_antigen"] = "|".join(clean_seq(c) for c in args.custom_ag.split("|") if clean_seq(c))
    else:
        for k in args.targets:
            if k not in ref_dict:
                raise KeyError(f"Unknown target '{k}'. Available: {list(ref_dict.keys())}")
            target_map[k] = ref_dict[k]

    all_ab_seqs = df["vh_clean"].tolist() + df["vl_clean"].tolist()
    all_ag_chains = [c for s in target_map.values() for c in s.split("|")]
    print("Embedding antibodies & target antigen chains with ESM-2 650M...")
    esm_map = embed_esm2(all_ab_seqs + all_ag_chains, device=args.device)
    igb_map = embed_igbert(all_ab_seqs, device=args.device) if use_igbert else None

    # Pre-build antigen tensors
    ag_tensors = {}
    for tk, ag_str in target_map.items():
        chs = ag_str.split("|")
        tot = sum(len(c) for c in chs) + CHAIN_GAP * max(0, len(chs) - 1)
        d_ag = next(iter(esm_map.values())).shape[-1] + 30
        at = np.zeros((1, tot, d_ag), dtype=np.float32)
        am = np.zeros((1, tot), dtype=bool)
        asub = np.zeros((1, tot), dtype=np.int64)
        cur = 0
        pos_map = []
        for ci, cs in enumerate(chs):
            L = len(cs)
            at[0, cur:cur + L, :-30] = esm_map[cs]
            at[0, cur:cur + L, -30:] = compute_antigen_chain_bio(cs)
            am[0, cur:cur + L] = True
            asub[0, cur:cur + L] = 0 if len(chs) == 1 else min(ci + 1, 3)
            for ri, aa in enumerate(cs):
                pos_map.append((cur + ri, ci, ri + 1, aa))
            cur += L + CHAIN_GAP
        ag_tensors[tk] = (
            torch.from_numpy(at).to(args.device),
            torch.from_numpy(am).to(args.device),
            torch.from_numpy(asub).to(args.device),
            pos_map,
        )

    rows = []
    ep_out = {}
    for r in df.itertuples():
        vh, vl = r.vh_clean, r.vl_clean
        hb = compute_antibody_bio(vh, True)
        lb = compute_antibody_bio(vl, False)
        if use_igbert:
            vf = np.concatenate([esm_map[vh], igb_map[vh], hb], axis=-1)[None]
            lf = np.concatenate([esm_map[vl], igb_map[vl], lb], axis=-1)[None]
        else:
            vf = np.concatenate([esm_map[vh], hb], axis=-1)[None]
            lf = np.concatenate([esm_map[vl], lb], axis=-1)[None]
        vht = torch.from_numpy(vf.astype(np.float32)).to(args.device)
        vlt = torch.from_numpy(lf.astype(np.float32)).to(args.device)
        vhm = torch.ones((1, len(vh)), dtype=torch.bool, device=args.device)
        vlm = torch.ones((1, len(vl)), dtype=torch.bool, device=args.device)
        vhc = torch.from_numpy((hb[:, 29:32].max(axis=1) > 0.5).astype(np.float32))[None].to(args.device)
        vlc = torch.from_numpy((lb[:, 29:32].max(axis=1) > 0.5).astype(np.float32))[None].to(args.device)

        rec = {"name": r.name, "vh_len": len(vh), "vl_len": len(vl)}
        for tk, (agt, agm, ags, pos_map) in ag_tensors.items():
            ps, eps, whs = [], [], []
            for m in models:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(args.device == "cuda")):
                    logit, ep_l, _, _, gate, _ = m(vht, vhm, vhc, vlt, vlm, vlc, agt, agm, ags)
                ps.append(float(torch.sigmoid(logit.float()).item()))
                whs.append(float(gate[0, 0].float().item()))
                if ep_l is not None:
                    eps.append(torch.sigmoid(ep_l[0].float()).cpu().numpy())
            rec[f"prob_{tk}"] = round(float(np.mean(ps)), 4)
            rec[f"std_{tk}"] = round(float(np.std(ps)), 4)
            rec[f"heavy_gate_{tk}"] = round(float(np.mean(whs)), 3)
            if args.save_epitope and eps:
                ep_mean = np.mean(eps, axis=0)
                scored = [(float(ep_mean[idx]), ci, pos1, aa) for (idx, ci, pos1, aa) in pos_map]
                scored.sort(reverse=True)
                ep_out.setdefault(r.name, {})[tk] = [
                    {"chain_idx": ci, "res_idx_1based": pos1, "aa": aa, "epitope_prob": round(sc, 4)}
                    for sc, ci, pos1, aa in scored[:25]
                ]
        rows.append(rec)

    out_df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(f"Saved predictions ({len(out_df)} antibodies x {len(target_map)} targets) -> {args.out}")
    print(out_df.head(10).to_string(index=False))
    if args.save_epitope:
        Path(args.save_epitope).write_text(json.dumps(ep_out, indent=2))
        print(f"Saved top-25 predicted epitope hotspots -> {args.save_epitope}")


if __name__ == "__main__":
    main()
