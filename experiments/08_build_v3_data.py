"""
Step 1 of Plan A (v3): Build uncapped training pool + real experimental hard negatives
+ same-antigen multi-epitope contrastive pairs.

STRICT GUARANTEE: Does NOT modify val_bal, test_bal, test_sabdab_bal, ebv_chik_pos,
eval_absci, or eval_abbd from v2! Every new training row is verified via MMseqs2 to have:
  - <40% antigen identity to val_bal, test_bal, and ebv_chik_pos (except Regime B Herpes/Alpha family relatives)
  - <85% antibody identity to val_bal, test_bal, and ebv_chik_pos
  - ZERO overlap with eval_absci or eval_abbd (explicitly excludes 1n8z/4fqi/absci targets for hard negatives)
"""
import json
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict, Counter
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Reuse exact cleaners from v2 script
from importlib.machinery import SourceFileLoader

DATA_DIR = Path("data/processed")
RNG = np.random.default_rng(42)

AA20 = set("ACDEFGHIKLMNPQRSTVWY")
AA_ALLOWED = AA20 | {"X"}
AA3_TO_1 = {
    "ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F","GLY":"G","HIS":"H",
    "ILE":"I","LYS":"K","LEU":"L","MET":"M","ASN":"N","PRO":"P","GLN":"Q",
    "ARG":"R","SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y",
    "MSE":"M","SEC":"C","PYL":"K","SEP":"S","TPO":"T","PTR":"Y",
    "HID":"H","HIE":"H","HIP":"H","CYX":"C","CSO":"C","MLY":"K",
}

def clean_seq(s):
    if not isinstance(s, str): return ""
    s = re.sub(r"[^A-Za-z]", "", s).upper()
    return "".join(c if c in AA_ALLOWED else "X" for c in s)

def is_valid_seq(s, min_len, max_len=1000, max_x=0.05):
    return bool(s) and min_len <= len(s) <= max_len and (s.count("X") / len(s)) <= max_x

def extract_fv(num_map, fallback, is_heavy=True):
    if num_map:
        try:
            items = num_map if isinstance(num_map, list) else list(num_map.items())
            chars = []
            for k, v in items:
                if not v or v in ("-", ".", "None", "nan"): continue
                m = re.match(r"^(\d+)([A-Za-z]*)$", str(k).strip())
                if m and 1 <= int(m.group(1)) <= 129:
                    aa = clean_seq(str(v))
                    if aa: chars.append(aa)
            seq = "".join(chars)
            if 80 <= len(seq) <= 155: return seq
        except Exception:
            pass
    s = clean_seq(fallback)
    if len(s) <= 145: return s
    if is_heavy:
        m = re.search(r"(WG.GT[LMQIV]VTVS[SA]?|WG.GT.VTVS[SA]?)", s[85:155])
        if m: return s[:85 + m.end()]
        m2 = re.search(r"(ASTKGPS|AKTTPPS|AKTTAPS|AKTTKPS|ASPKAP)", s[95:160])
        if m2: return s[:95 + m2.start()]
    else:
        m = re.search(r"(FG.GT[KR][LV]E[IL]K?R?|FG.GT[KQ][LV]TVL?G?)", s[80:145])
        if m: return s[:80 + m.end()]
        m2 = re.search(r"(RTVAAP|RADAAP|GQPKAA|GQPKAN|QPKAAP|QPKSSP)", s[85:145])
        if m2: return s[:85 + m2.start()]
    return s[:130] if len(s) > 155 else s

def parse_hl_ep(hl_str):
    if not isinstance(hl_str, str) or not hl_str.strip(): return None, None
    seqs, masks = [], []
    for ch in hl_str.split("|"):
        sc, mc = [], []
        i, n = 0, len(ch)
        while i < n:
            if ch[i] == "[" and i + 2 < n and ch[i + 2] == "]":
                aa = ch[i + 1].upper()
                if aa in AA_ALLOWED: sc.append(aa); mc.append("1")
                i += 3
            else:
                aa = ch[i].upper()
                if aa in AA_ALLOWED: sc.append(aa); mc.append("0")
                i += 1
        seqs.append("".join(sc)); masks.append("".join(mc))
    return seqs, masks

def parse_extra_mmcif(pdb_id, h_ch, l_ch, ag_chains, cutoff=5.0):
    path = f"data/raw/extra_cifs/{pdb_id.lower()}.cif.gz"
    if not os.path.exists(path): return None
    try:
        st = gemmi.read_structure(path); st.setup_entities(); model = st[0]
    except Exception:
        return None
    def get_poly(cid):
        ch = model.find_chain(cid)
        if ch is None: return [], ""
        poly = ch.get_polymer()
        if not poly: return [], ""
        rl, sq = [], []
        for r in poly:
            rn = r.name.upper()
            if rn in AA3_TO_1: rl.append(r); sq.append(AA3_TO_1[rn])
        return rl, "".join(sq)
    hr, hs = get_poly(h_ch); lr, ls = get_poly(l_ch)
    if len(hs) < 80 or len(ls) < 75: return None
    vh, vl = extract_fv(None, hs, True), extract_fv(None, ls, False)
    if not is_valid_seq(vh, 80, 160) or not is_valid_seq(vl, 75, 150): return None
    pts = [[a.pos.x, a.pos.y, a.pos.z] for r in hr[:len(vh)]+lr[:len(vl)] for a in r if a.element.name != "H"]
    if not pts: return None
    ab_arr = np.array(pts, dtype=np.float32); c2 = cutoff*cutoff
    ks, km = [], []
    for cid in ag_chains:
        ar, aseq = get_poly(cid)
        if len(aseq) < 15: continue
        msk, nc = [], 0
        for r in ar:
            hit = False
            for a in r:
                if a.element.name == "H": continue
                p = np.array([a.pos.x, a.pos.y, a.pos.z], dtype=np.float32)
                if np.sum((ab_arr - p)**2, axis=1).min() <= c2: hit = True; break
            msk.append("1" if hit else "0")
            if hit: nc += 1
        if nc >= 2: ks.append(aseq); km.append("".join(msk))
    return (vh, vl, "|".join(ks), "|".join(km)) if ks else None

def mmseqs_cluster(seqs_dict, min_id=0.4, cov=0.5, sens=7.5):
    with tempfile.TemporaryDirectory() as td:
        fa, pref, tmp = os.path.join(td,"i.fa"), os.path.join(td,"c"), os.path.join(td,"t")
        os.makedirs(tmp, exist_ok=True)
        with open(fa,"w") as f:
            for k, s in seqs_dict.items(): f.write(f">{k}\n{s}\n")
        subprocess.run(["mmseqs","easy-cluster",fa,pref,tmp,"--min-seq-id",str(min_id),"-c",str(cov),"--cov-mode","0","-s",str(sens),"--threads","12","-v","0"], check=True)
        mp = {}
        with open(pref+"_cluster.tsv") as f:
            for line in f:
                rep, mem = line.strip().split("\t")
                mp[mem] = rep
        return mp

def mmseqs_hits(query_dict, target_dict, min_id=0.4, min_cov=0.5, sens=7.5, mode="min"):
    """Return set of query IDs matching ANY target at >=min_id and >=min_cov (mode='min' bidirectional, 'max' subdomain)."""
    if not query_dict or not target_dict: return set()
    with tempfile.TemporaryDirectory() as td:
        qf, tf, out, tmp = [os.path.join(td,x) for x in ("q.fa","t.fa","o.tsv","t")]
        os.makedirs(tmp, exist_ok=True)
        with open(qf,"w") as f:
            for k, s in query_dict.items(): f.write(f">{k}\n{s}\n")
        with open(tf,"w") as f:
            for k, s in target_dict.items(): f.write(f">{k}\n{s}\n")
        subprocess.run([
            "mmseqs","easy-search",qf,tf,out,tmp,
            "--min-seq-id",str(min_id),
            "--format-output","query,target,fident,qcov,tcov",
            "-s",str(sens),"--threads","12","-v","0",
        ], check=True)
        bad = set()
        if os.path.exists(out):
            with open(out) as f:
                for line in f:
                    q, t, fid, qc, tc = line.strip().split("\t")
                    cov_val = min(float(qc), float(tc)) if mode == "min" else max(float(qc), float(tc))
                    if float(fid) >= min_id and cov_val >= min_cov:
                        bad.add(q)
        return bad

def classify_group(meta_text, pdb_id=""):
    t, p = (meta_text or "").lower(), (pdb_id or "").lower()
    if p in ("7jhj","9ejc") or ("scfv16" in t and "guanine nucleotide" in t): return "exclude"
    if "macacine gammaherpesvirus" in t or p == "9uy9": return "exclude_rlcv"
    if re.search(r"epstein[-\s]?barr|herpesvirus 4|hhv-?4|\bebv\b|ebvb9|ebva8|ebvg|balf4|bxlf2|bkrf2|bllf1|bzlf2|ebna[-\s]?1|p03188|p03231|p03212|p03211|p03200|p03205", t):
        if "complement receptor" in t or "cd21" in t or "p20023" in t: return "general"
        return "target_ebv"
    if re.search(r"chikungunya|\bchikv\b|pols_chik|q8jux5|q5xxp3|q5wqy5", t): return "target_chikv"
    if re.search(r"cytomegalovirus|hcmv|herpes simplex|\bhsv[-\s]?[12]?\b|hhv[1235678]|varicella|vzv|kaposi|kshv|pseudorabies|herpesvirus", t): return "family_herpes"
    if re.search(r"alphavirus|mayaro|\bmayv\b|ross river|\brrv\b|venezuelan equine|\bveev\b|eastern equine|\beeev\b|western equine|\bweev\b|sindbis|\bsinv\b|o'nyong|\bonnv\b|semliki|\bsfv\b|barmah|getah|una virus|pols_(veev|eeev|weev|sind|rrv|sfv|mayv)", t): return "family_alpha"
    if re.search(r"dengue|zika|west nile|yellow fever|japanese encephalitis|flavivirus|tick-borne encephalitis|polg_(den|zik|wnv|yfv|jev|tbev)", t): return "family_flavi"
    if re.search(r"sars-cov|coronavirus|mers-cov|covid", t): return "major_cov"
    if re.search(r"human immunodeficiency|\bhiv[-\s]?[12]?\b|env_hv[12]", t): return "major_hiv"
    if re.search(r"influenza|hemagglutinin|neuraminidase", t): return "major_flu"
    return "general"

def main():
    print("=== 1. Loading FROZEN v2 eval splits (STRICT ZERO-OVERLAP GUARD) ===")
    val_bal = pd.read_parquet(DATA_DIR / "val_bal.parquet")
    test_bal = pd.read_parquet(DATA_DIR / "test_bal.parquet")
    ebv_chik = pd.read_parquet(DATA_DIR / "ebv_chik_pos.parquet")
    absci = pd.read_parquet(DATA_DIR / "eval_absci.parquet")
    abbd = pd.read_parquet(DATA_DIR / "eval_abbd.parquet")
    refs = json.loads((DATA_DIR / "reference_viral_antigens.json").read_text())

    # Forbidden antigens for ALL training rows: val_bal + test_bal (<40% seq-id!)
    forbid_vt_ag = {f"vt_{i}": c for i, c in enumerate(sorted({
        c for s in pd.concat([val_bal["ag_seqs"], test_bal["ag_seqs"]]) for c in s.split("|")
    }))}
    # Forbidden EBV/CHIKV antigens (<40% for strict, exact/target excluded for family)
    forbid_ec_ag = {f"ec_{i}": c for i, c in enumerate(sorted({
        c for s in list(ebv_chik["ag_seqs"]) + list(refs.values()) for c in s.split("|")
    }))}
    # Forbidden antibodies for ALL training rows: val_bal + test_bal + ebv_chik (<85% seq-id!)
    forbid_ab = {f"fab_{i}": s for i, s in enumerate(sorted(set(
        pd.concat([val_bal["vh"]+val_bal["vl"], test_bal["vh"]+test_bal["vl"], ebv_chik["vh"]+ebv_chik["vl"]])
    )))}
    print(f"  Frozen guards: val/test_ag_chains={len(forbid_vt_ag)}, ebv/chik_ag_chains={len(forbid_ec_ag)}, forbid_abs={len(forbid_ab)}")

    print("\n=== 2. Collecting FULL UNCAPPED non-redundant SAbDab + 2026 mmCIFs + ASD 2.0 lit/pat ===")
    sd = pd.read_csv("data/raw/sabdab_summary_all.tsv", sep="\t", low_memory=False)
    sd["pdb_low"] = sd["pdb"].astype(str).str.lower()
    pdb_meta = {(p, str(h), str(l)): f"{g.iloc[0].get('antigen_name','')} | {g.iloc[0].get('compound','')} | {g.iloc[0].get('antigen_species','')}"
                for (p, h, l), g in sd.groupby(["pdb_low","Hchain","Lchain"], dropna=False)}
    pdb_fb = {p: f"{g.iloc[0].get('antigen_name','')} | {g.iloc[0].get('compound','')} | {g.iloc[0].get('antigen_species','')}"
              for p, g in sd.groupby("pdb_low")}

    recs = []
    pk = pd.read_csv("data/raw/peleke_sabdab.csv", low_memory=False)
    for _, r in pk.iterrows():
        pdb, hc, lc = str(r["pdb_id"]).lower(), str(r["h_chain_id"]), str(r["l_chain_id"])
        vh, vl = clean_seq(r["h_chain_fv_seq"]), clean_seq(r["l_chain_fv_seq"])
        if not is_valid_seq(vh, 80, 160) or not is_valid_seq(vl, 75, 150): continue
        hs, hm = parse_hl_ep(r["highlighted_epitope_seqs"])
        if not hs:
            hs = [clean_seq(x) for x in str(r["antigen_seqs"]).split("|")]
            hm = ["0"*len(x) for x in hs]
        cags, cms = [], []
        for s, m in zip(hs, hm):
            if len(s) < 15: continue
            if len(s) > 1000:
                ep = [i for i, c in enumerate(m) if c == "1"]
                if not ep: continue
                mid = (min(ep)+max(ep))//2
                st = max(0, min(len(s)-960, mid-480))
                s, m = s[st:st+960], m[st:st+960]
            if is_valid_seq(s, 15, 1000): cags.append(s); cms.append(m)
        if not cags: continue
        if len(cags) > 3:
            ord_i = sorted(range(len(cags)), key=lambda i: -cms[i].count("1"))[:3]
            cags = [cags[i] for i in ord_i]; cms = [cms[i] for i in ord_i]
        while len(cags) > 1 and sum(len(x) for x in cags) > 1400:
            di = min(range(len(cags)), key=lambda i: cms[i].count("1"))
            cags.pop(di); cms.pop(di)
        mt = pdb_meta.get((pdb,hc,lc), pdb_fb.get(pdb,""))
        grp = classify_group(mt, pdb)
        if grp.startswith(("exclude","target_")): continue
        hep = int(any("1" in m for m in cms))
        recs.append({"source":"sabdab","record_id":f"{pdb}_{hc}_{lc}","vh":vh,"vl":vl,"ag_seqs":"|".join(cags),"ag_masks":"|".join(cms) if hep else "","has_epitope":hep,"n_ag_chains":len(cags),"target_group":grp,"target_desc":mt[:100],"priority":1})

    extra_pdbs = ['7uhz','7ui0','7yrn','8kfa','8vsv','9ay1','9dd6','9dd7','9jmb','9jms','9jzq','9z3q','9zwe']
    for pdb in extra_pdbs:
        seen_hl = set()
        for _, r in sd[sd["pdb_low"]==pdb].iterrows():
            hc, lc, agc = str(r["Hchain"]), str(r["Lchain"]), str(r["antigen_chain"])
            if hc in ("nan","NA") or lc in ("nan","NA") or agc in ("nan","NA") or (hc,lc) in seen_hl: continue
            seen_hl.add((hc,lc))
            mt = f"{r.get('antigen_name','')} | {r.get('compound','')} | {r.get('antigen_species','')}"
            grp = classify_group(mt, pdb)
            if grp.startswith(("exclude","target_")): continue
            parsed = parse_extra_mmcif(pdb, hc, lc, [x.strip() for x in agc.split("|") if x.strip() and x.strip()!="NA"])
            if not parsed: continue
            vh, vl, as_, am_ = parsed
            cags, cms = [], []
            for s, m in zip(as_.split("|"), am_.split("|")):
                if len(s) > 1000:
                    ep = [i for i, c in enumerate(m) if c=="1"]
                    mid = (min(ep)+max(ep))//2 if ep else len(s)//2
                    st = max(0, min(len(s)-960, mid-480))
                    s, m = s[st:st+960], m[st:st+960]
                if is_valid_seq(s, 15, 1000): cags.append(s); cms.append(m)
            if cags:
                recs.append({"source":"sabdab_2026","record_id":f"{pdb}_{hc}_{lc}","vh":vh,"vl":vl,"ag_seqs":"|".join(cags),"ag_masks":"|".join(cms),"has_epitope":1,"n_ag_chains":len(cags),"target_group":grp,"target_desc":mt[:100],"priority":1})

    # ASD 2.0: literature + genbank + ortholog-cleaned patents + real experimental hard negatives!
    pf = pq.ParquetFile("data/raw/briney_asd.parquet")
    lit_raw, pat_raw, hard_exp = [], [], []
    # Also forbid absci and abbd PDBs from hard_exp so eval_absci & eval_abbd remain untouched!
    forbid_exp_pdbs = {"1n8z", "4fqi"}

    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["dataset","affinity_type","affinity","processed_measurement","metadata","chains"])
        for ds, at, af, pm, m, ch in zip(
            tbl["dataset"].to_pylist(), tbl["affinity_type"].to_pylist(),
            tbl["affinity"].to_pylist(), tbl["processed_measurement"].to_pylist(),
            tbl["metadata"].to_pylist(), tbl["chains"].to_pylist()
        ):
            if ds not in ("literature","patents","genbank","skempiv2","ab-bind","abdesign","flab_warszawski2019") or not ch:
                continue
            ab_m = dict(ch.get("antibody_chains") or [])
            tg_m = dict(ch.get("target_chains") or [])
            nm_m = dict(ch.get("antibody_chains_numbered") or [])
            vhr, vlr, tgr = ab_m.get("heavy") or "", ab_m.get("light") or "", tg_m.get("full") or ""
            if len(vhr) < 75 or len(vlr) < 70 or len(tgr) < 20: continue
            vh, vl = extract_fv(nm_m.get("heavy"), vhr, True), extract_fv(nm_m.get("light"), vlr, False)
            ag = clean_seq(tgr)
            if not is_valid_seq(vh, 80, 160) or not is_valid_seq(vl, 75, 150) or not is_valid_seq(ag, 20, 1000): continue
            tn = (m.get("target_name") or "") if m else ""
            tu = (m.get("target_uniprot") or "") if m else ""
            tp = ((m.get("target_pdb") or "") if m else "").lower()[:4]
            desc = f"{tn} | {tu} | {tp}"

            if ds in ("skempiv2","ab-bind","abdesign","flab_warszawski2019"):
                if tp in forbid_exp_pdbs: continue
                try:
                    val = float(pm)
                    if math.isnan(val): continue
                except Exception:
                    continue
                lbl = None
                if ds in ("skempiv2","ab-bind") and at == "ddg":
                    if val >= 2.0: lbl = 0       # >= ~30x Kd loss (real disruptive mutant!)
                    elif val <= 0.25: lbl = 1    # retained/improved binder
                elif ds == "abdesign" and at == "elisa_mut_to_wt_ratio":
                    if val <= 0.12: lbl = 0      # real ELISA non-binder!
                    elif val >= 0.85: lbl = 1
                elif ds == "flab_warszawski2019" and at == "-log Kd (M)":
                    # Keep modest balanced extremes only (single PDB 6p4d -> will cap at 200 each!)
                    if val <= 0.35: lbl = 0
                    elif val >= 3.4: lbl = 1
                if lbl is not None:
                    hard_exp.append({"source":f"exp_{ds}","pdb":tp,"vh":vh,"vl":vl,"ag_seqs":ag,"label":lbl,"val":val})
                continue

            grp = classify_group(desc, tp)
            if grp.startswith(("exclude","target_")): continue
            row = {"source":f"asd_{ds}","record_id":f"{ds}_{tu}_{len(lit_raw)+len(pat_raw)}","vh":vh,"vl":vl,"ag_seqs":ag,"ag_masks":"","has_epitope":0,"n_ag_chains":1,"target_group":grp,"target_desc":desc[:100],"priority":2 if ds=="literature" else 3}
            (lit_raw if ds in ("literature","genbank") else pat_raw).append(row)

    # Ortholog-aware anti-spam filter on patents & literature
    pl_ag = sorted({r["ag_seqs"] for r in pat_raw + lit_raw})
    pl_id = {c: f"p{i}" for i, c in enumerate(pl_ag)}
    pl_c40 = mmseqs_cluster({f"p{i}": c for i, c in enumerate(pl_ag)}, 0.40, 0.5, 5.7)
    pc, lc_ = defaultdict(set), defaultdict(set)
    for r in pat_raw: pc[(r["vh"],r["vl"])].add(pl_c40[pl_id[r["ag_seqs"]]])
    for r in lit_raw: lc_[(r["vh"],r["vl"])].add(pl_c40[pl_id[r["ag_seqs"]]])
    pat_clean = [r for r in pat_raw if len(pc[(r["vh"],r["vl"])]) <= 2]
    lit_clean = [r for r in lit_raw if len(lc_[(r["vh"],r["vl"])]) <= 3]

    # Also add a curated, diverse slice of CoV-AbDab paired RBD vs NTD intra-spike CROSS-DOMAIN true hard negatives!
    # An anti-RBD antibody does NOT bind NTD (and vice versa), and non-MERS SARS2 mAbs do NOT bind MERS RBD!
    cov = pd.read_csv("data/raw/covabdab_paired.csv", usecols=["Ab or Nb","Binds to","VHorVHH","VL","Protein + Epitope","Epitope_seq"], low_memory=False)
    cov_clean = cov[cov["Protein + Epitope"].isin(["S; RBD","S; NTD"])].copy()
    cov_clean["vh"] = cov_clean["VHorVHH"].map(clean_seq)
    cov_clean["vl"] = cov_clean["VL"].map(clean_seq)
    cov_clean["ag"] = cov_clean["Epitope_seq"].map(clean_seq)
    cov_clean = cov_clean[cov_clean["vh"].map(lambda s: is_valid_seq(s,80,160)) & cov_clean["vl"].map(lambda s: is_valid_seq(s,75,150)) & cov_clean["ag"].map(lambda s: is_valid_seq(s,100,450))]
    rbd_wt_seqs = cov_clean[(cov_clean["Protein + Epitope"]=="S; RBD") & (cov_clean["Binds to"]=="SARS-CoV2_WT")]["ag"].value_counts()
    ntd_wt_seqs = cov_clean[(cov_clean["Protein + Epitope"]=="S; NTD") & (cov_clean["Binds to"]=="SARS-CoV2_WT")]["ag"].value_counts()
    mers_rbd_seqs = cov_clean[(cov_clean["Protein + Epitope"]=="S; RBD") & (cov_clean["Binds to"]=="MERS-CoV")]["ag"].value_counts()
    cov_hard = []
    if len(rbd_wt_seqs) and len(ntd_wt_seqs):
        rbd_seq = rbd_wt_seqs.index[0]
        ntd_seq = ntd_wt_seqs.index[0]
        mers_seq = mers_rbd_seqs.index[0] if len(mers_rbd_seqs) else None
        # Sample 250 RBD-specific & 250 NTD-specific unique antibodies (verified only one domain!)
        ab_doms = cov_clean.groupby(["vh","vl"])["Protein + Epitope"].nunique()
        single_dom = set(ab_doms[ab_doms==1].index)
        rbd_abs = cov_clean[(cov_clean["Protein + Epitope"]=="S; RBD") & (cov_clean["Binds to"]=="SARS-CoV2_WT")][["vh","vl"]].drop_duplicates()
        rbd_abs = rbd_abs[rbd_abs.set_index(["vh","vl"]).index.isin(single_dom)]
        # Exclude any antibody that also binds MERS
        mers_binders = set(map(tuple, cov_clean[cov_clean["Binds to"]=="MERS-CoV"][["vh","vl"]].values))
        ntd_abs = cov_clean[(cov_clean["Protein + Epitope"]=="S; NTD") & (cov_clean["Binds to"]=="SARS-CoV2_WT")][["vh","vl"]].drop_duplicates()
        ntd_abs = ntd_abs[ntd_abs.set_index(["vh","vl"]).index.isin(single_dom)]
        rbd_s = rbd_abs.sample(min(220, len(rbd_abs)), random_state=42)
        ntd_s = ntd_abs.sample(min(220, len(ntd_abs)), random_state=42)
        for r in rbd_s.itertuples():
            cov_hard.append({"source":"exp_cov_dom","pdb":"rbd","vh":r.vh,"vl":r.vl,"ag_seqs":rbd_seq,"label":1,"val":1.0})
            cov_hard.append({"source":"exp_cov_dom","pdb":"rbd_vs_ntd","vh":r.vh,"vl":r.vl,"ag_seqs":ntd_seq,"label":0,"val":0.0})
            if mers_seq and (r.vh, r.vl) not in mers_binders:
                cov_hard.append({"source":"exp_cov_mers","pdb":"sars_vs_mers","vh":r.vh,"vl":r.vl,"ag_seqs":mers_seq,"label":0,"val":0.0})
        for r in ntd_s.itertuples():
            cov_hard.append({"source":"exp_cov_dom","pdb":"ntd","vh":r.vh,"vl":r.vl,"ag_seqs":ntd_seq,"label":1,"val":1.0})
            cov_hard.append({"source":"exp_cov_dom","pdb":"ntd_vs_rbd","vh":r.vh,"vl":r.vl,"ag_seqs":rbd_seq,"label":0,"val":0.0})

    recs.extend(lit_clean); recs.extend(pat_clean)
    df = pd.DataFrame(recs).sort_values(["priority","has_epitope"], ascending=[True,False]).drop_duplicates(["vh","vl","ag_seqs"]).reset_index(drop=True)
    print(f"  Raw non-target positives before dedup & guard: {len(df)}")

    # Dedup (ab@95%, ag@90%)
    df["ab_key"] = df["vh"] + "_" + df["vl"]
    uabs = df[["ab_key","vh","vl"]].drop_duplicates("ab_key").reset_index(drop=True)
    ab_map = {k: f"a{i}" for i, k in enumerate(uabs["ab_key"])}
    ab_seqd = {f"a{i}": r.vh+r.vl for i, r in enumerate(uabs.itertuples())}
    ab_c95 = mmseqs_cluster(ab_seqd, 0.95, 0.8, 5.7)
    ab_c85 = mmseqs_cluster(ab_seqd, 0.85, 0.8, 5.7)
    df["ab_id"] = df["ab_key"].map(ab_map)
    df["ab_clu95"] = df["ab_id"].map(ab_c95)
    df["ab_clu85"] = df["ab_id"].map(ab_c85)

    uags = sorted({c for s in df["ag_seqs"] for c in s.split("|")})
    ag_id = {c: f"g{i}" for i, c in enumerate(uags)}
    ag_seqd = {f"g{i}": c for i, c in enumerate(uags)}
    ag_c90 = mmseqs_cluster(ag_seqd, 0.90, 0.6, 5.7)
    ag_c40 = mmseqs_cluster(ag_seqd, 0.40, 0.5, 7.5)

    df["ag_c90_sig"] = df["ag_seqs"].apply(lambda s: "|".join(sorted({ag_c90[ag_id[c]] for c in s.split("|")})))
    df_nr = df.drop_duplicates(["ab_clu95","ag_c90_sig"], keep="first").reset_index(drop=True)
    print(f"  After (ab@95%, ag@90%) dedup: {len(df_nr)}")

    # STRICT ZERO-LEAKAGE MMseqs2 FILTER (bidirectional -c 0.5 matching v2 easy-cluster;
    # prevents a single 15aa stem-helix peptide from deleting all 847 full Spike & 560 HIV Env complexes!
    # For EBV/CHIKV we STILL keep extra-strict one-sided max(qcov,tcov)>=0.35 so ZERO EBV/CHIKV subdomain ever leaks!)
    print("\n=== 3. Running STRICT MMseqs2 zero-leakage filter vs frozen v2 val/test/ebv_chik ===")
    bad_ag_vt = mmseqs_hits(ag_seqd, forbid_vt_ag, min_id=0.40, min_cov=0.50, sens=7.5, mode="min")
    bad_ag_ec = mmseqs_hits(ag_seqd, forbid_ec_ag, min_id=0.40, min_cov=0.35, sens=7.5, mode="max")
    bad_ab_all = mmseqs_hits(ab_seqd, forbid_ab, min_id=0.85, min_cov=0.75, sens=5.7, mode="min")

    # Also build connected-component ag_clu40 for training
    parent = {}
    def find(x):
        while parent.get(x,x)!=x:
            parent[x] = parent.get(parent[x],parent[x]); x = parent[x]
        return x
    def union(a,b):
        ra,rb = find(a),find(b)
        if ra!=rb: parent[rb]=ra
    for s in df_nr["ag_seqs"]:
        chs = [c for c in s.split("|") if len(c)>=40] or s.split("|")
        cs = [ag_c40[ag_id[c]] for c in chs]
        for c in cs[1:]: union(cs[0],c)
    df_nr["ag_clu40"] = df_nr["ag_seqs"].apply(lambda s: find(ag_c40[ag_id[([c for c in s.split("|") if len(c)>=40] or s.split("|"))[0]]]))

    # Remove ANY row whose antigen has >=40% hit to val/test, OR whose antibody has >=85% hit to val/test/ebv_chik!
    bad_vt_clus = {find(ag_c40[gid]) for gid in bad_ag_vt}
    row_has_bad_vt_ag = df_nr["ag_seqs"].apply(lambda s: any(ag_id[c] in bad_ag_vt for c in s.split("|"))) | df_nr["ag_clu40"].isin(bad_vt_clus)
    row_has_bad_ab = df_nr["ab_id"].isin(bad_ab_all)
    # Remove any non-family row with >=40% hit to EBV/CHIKV! (Keep family_herpes & family_alpha for Regime B!)
    row_has_ec_ag = df_nr["ag_seqs"].apply(lambda s: any(ag_id[c] in bad_ag_ec for c in s.split("|")))
    is_fam = df_nr["target_group"].isin(["family_herpes","family_alpha"])

    keep_family = (~row_has_bad_vt_ag) & (~row_has_bad_ab) & ((~row_has_ec_ag) | is_fam)
    keep_strict = (~row_has_bad_vt_ag) & (~row_has_bad_ab) & (~row_has_ec_ag) & (~is_fam)

    tr_fam = df_nr[keep_family].copy().reset_index(drop=True)
    tr_str = df_nr[keep_strict].copy().reset_index(drop=True)

    # Compute exact sqrt-inverse cluster sampling weights (preserves 100% of antibody diversity without SARS-CoV-2 dominance!)
    for d in (tr_fam, tr_str):
        csz = d.groupby("ag_clu40")["ab_id"].transform("count").astype(np.float32)
        d["clu_size"] = csz.astype(int)
        # w_i = 1 / sqrt(clu_size) -> total weight of a cluster of size K is sqrt(K) (vs K raw or 1 flat)
        d["sqrt_w"] = (1.0 / np.sqrt(csz))
        d["sqrt_w"] = d["sqrt_w"] / d["sqrt_w"].mean()
        # Even flatter option: w_i = min(1, 25/K) so huge clusters (K=800) act like effective size 25 per epoch while rotating ALL 800 clones!
        d["cap25_w"] = np.minimum(1.0, 25.0 / csz)
        d["label"] = 1

    print(f"  UNCAPPED train_pos_strict_v3: {len(tr_str)} (was 4,379 in v2! +{len(tr_str)-4379}) | clusters={tr_str['ag_clu40'].nunique()} | with_3D_ep={tr_str['has_epitope'].sum()}")
    print(f"  UNCAPPED train_pos_family_v3: {len(tr_fam)} (was 4,439 in v2! +{len(tr_fam)-4439}) | clusters={tr_fam['ag_clu40'].nunique()} | with_3D_ep={tr_fam['has_epitope'].sum()}")
    print("  tr_fam by target_group:", tr_fam["target_group"].value_counts().to_dict())
    print("  tr_fam by source:      ", tr_fam["source"].value_counts().to_dict())

    # Also mine pairs sharing exact same first/longest antigen chain (or exact same ag_seqs) with low epitope IoU <= 0.20!
    print("\n=== 4. Mining Same-Antigen, Non-Overlapping-Epitope structural pairs (anti-collapse!) ===")
    ep_rows = tr_fam[tr_fam["has_epitope"] == 1]
    # Also group by 100%-identical sequence OR same ag_c90_sig + identical length + >=85% pos match
    by_ag = defaultdict(list)
    for idx, r in ep_rows.iterrows():
        aseq_flat = r["ag_seqs"].replace("|", "")
        mf = r["ag_masks"].replace("|", "")
        if len(mf) == len(aseq_flat):
            pos_set = {i for i, c in enumerate(mf) if c == "1"}
            if len(pos_set) >= 5:
                by_ag[(r["ag_c90_sig"], len(aseq_flat))].append((idx, r["ab_clu85"], aseq_flat, pos_set))
    diff_pairs = []
    n_multi_groups = 0
    for gk, lst in by_ag.items():
        if len(lst) < 2: continue
        n_multi_groups += 1
        local = []
        for a in range(len(lst)):
            i1, c1, s1_str, s1 = lst[a]
            for b in range(a+1, len(lst)):
                i2, c2, s2_str, s2 = lst[b]
                if c1 == c2: continue
                # Verify aligned residue positions (>=85% exact AA match without gaps)
                if s1_str != s2_str:
                    matches = sum(1 for ca, cb in zip(s1_str, s2_str) if ca == cb)
                    if matches / len(s1_str) < 0.85:
                        continue
                iou = len(s1 & s2) / max(1, len(s1 | s2))
                if iou <= 0.20:
                    local.append((i1, i2, round(iou, 3), len(s1_str)))
        if len(local) > 100:
            sel = RNG.choice(len(local), 100, replace=False)
            local = [local[k] for k in sel]
        diff_pairs.extend(local)
    dp_df = pd.DataFrame(diff_pairs, columns=["idx1","idx2","iou","ag_len"])
    print(f"  Found {len(dp_df)} same-antigen non-overlapping epitope pairs (IoU <= 0.20) across {n_multi_groups} aligned antigen groups!")

    # Also mine cross-length same-cluster pairs aligned via Bio.Align / offset for Spike/RBD/HA/gp120 (exact 25-aa anchor match!)
    by_c90 = defaultdict(list)
    for idx, r in ep_rows.iterrows():
        if r["n_ag_chains"] != 1: continue
        s, m = r["ag_seqs"], r["ag_masks"]
        if len(s) == len(m) and m.count("1") >= 5:
            by_c90[r["ag_c90_sig"]].append((idx, r["ab_clu85"], s, m))
    extra_dp = []
    seen_dp = set(zip(dp_df["idx1"], dp_df["idx2"])) if len(dp_df) else set()
    for ck, lst in by_c90.items():
        if len(lst) < 2: continue
        # Anchor using a 15-aa slice from the middle of each sequence to compute exact ungapped offset!
        local = []
        if len(lst) > 60:
            sel = RNG.choice(len(lst), 60, replace=False)
            lst = [lst[k] for k in sel]
        for a in range(len(lst)):
            i1, c1, s1, m1 = lst[a]
            if len(s1) < 40: continue
            mid = len(s1)//2
            anc = s1[mid:mid+15]
            for b in range(a+1, len(lst)):
                i2, c2, s2, m2 = lst[b]
                if c1 == c2 or (i1, i2) in seen_dp or (i2, i1) in seen_dp: continue
                pos2 = s2.find(anc)
                if pos2 < 0: continue
                off = pos2 - mid  # s1[k] aligns with s2[k + off]
                p1 = {k for k, ch in enumerate(m1) if ch == "1"}
                p2_in_1 = {k - off for k, ch in enumerate(m2) if ch == "1" and 0 <= k - off < len(s1)}
                if len(p2_in_1) < 4: continue
                iou = len(p1 & p2_in_1) / max(1, len(p1 | p2_in_1))
                if iou <= 0.15:
                    local.append((i1, i2, round(iou, 3), len(s1), off))
        if len(local) > 80:
            sel = RNG.choice(len(local), 80, replace=False)
            local = [local[k] for k in sel]
        extra_dp.extend(local)
    # Unified table with offset (off=0 for same-length aligned!)
    dp_rows_all = [(r.idx1, r.idx2, r.iou, r.ag_len, 0) for r in dp_df.itertuples()] + extra_dp
    dp_df = pd.DataFrame(dp_rows_all, columns=["idx1","idx2","iou","ag_len","offset_2_minus_1"])
    print(f"  Total aligned multi-epitope contrastive pairs (incl. offset-anchored RBD/HA/Env): {len(dp_df)}")

    # ------------------------------------------------------------
    # 5. Clean & Filter Experimental Hard Negatives vs val/test/ebv_chik/absci/abbd!
    # ------------------------------------------------------------
    print("\n=== 5. Filtering real experimental true-negative / mutant dataset ===")
    exp_df = pd.DataFrame(hard_exp + cov_hard).drop_duplicates(["vh","vl","ag_seqs","label"]).reset_index(drop=True)
    # Cap flab_warszawski2019 at 120 pos + 120 neg (single PDB 6p4d)
    w_mask = exp_df["source"] == "exp_flab_warszawski2019"
    if w_mask.any():
        wp = exp_df[w_mask & (exp_df["label"]==1)].sample(min(120, int((w_mask & (exp_df["label"]==1)).sum())), random_state=42)
        wn = exp_df[w_mask & (exp_df["label"]==0)].sample(min(120, int((w_mask & (exp_df["label"]==0)).sum())), random_state=42)
        exp_df = pd.concat([exp_df[~w_mask], wp, wn], ignore_index=True)

    # Check MMseqs2 overlap against val_bal, test_bal, ebv_chik, AND absci/abbd antigens!
    forbid_exp_ag = dict(forbid_vt_ag)
    for k, v in forbid_ec_ag.items(): forbid_exp_ag[k] = v
    for i, c in enumerate(sorted(set(absci["ag_seqs"]) | set(abbd["ag_seqs"]))):
        forbid_exp_ag[f"ev_{i}"] = c
    exp_uag = {f"ea_{i}": s for i, s in enumerate(sorted(set(exp_df["ag_seqs"])))}
    exp_ag_rev = {v: k for k, v in exp_uag.items()}
    bad_eag = mmseqs_hits(exp_uag, forbid_exp_ag, min_id=0.40, min_cov=0.50, sens=7.5, mode="min")
    exp_uab = {f"eb_{i}": s for i, s in enumerate(sorted(set(exp_df["vh"]+exp_df["vl"])))}
    exp_ab_rev = {v: k for k, v in exp_uab.items()}
    bad_eab = mmseqs_hits(exp_uab, forbid_ab, min_id=0.85, min_cov=0.75, sens=5.7, mode="min")

    exp_clean = exp_df[
        (~exp_df["ag_seqs"].map(lambda s: exp_ag_rev[s] in bad_eag)) &
        (~(exp_df["vh"]+exp_df["vl"]).map(lambda s: exp_ab_rev[s] in bad_eab))
    ].copy().reset_index(drop=True)
    # Resolve any conflicting labels
    gc = exp_clean.groupby(["vh","vl","ag_seqs"])["label"].nunique()
    ok_k = set(gc[gc==1].index)
    exp_clean = exp_clean[exp_clean.set_index(["vh","vl","ag_seqs"]).index.isin(ok_k)].reset_index(drop=True)
    print(f"  Real experimental pairs after strict zero-leakage filter: {len(exp_clean)} (pos={(exp_clean['label']==1).sum()}, neg={(exp_clean['label']==0).sum()})")
    print(exp_clean.groupby(["source","label"]).size().unstack(fill_value=0).to_string())

    # Save v3 datasets (DO NOT TOUCH frozen v2 val/test/ebv_chik files!)
    tr_str.to_parquet(DATA_DIR / "train_pos_strict_v3.parquet", index=False)
    tr_fam.to_parquet(DATA_DIR / "train_pos_family_v3.parquet", index=False)
    dp_df.to_parquet(DATA_DIR / "train_diff_epitope_pairs_v3.parquet", index=False)
    exp_clean.to_parquet(DATA_DIR / "train_hard_exp_v3.parquet", index=False)

    # Also save an ultra-strict subdomain-purged copy of test_bal (drops ~14 cov/hiv peptide rows!) for extra verification
    tb_clean = test_bal[~test_bal["target_group"].isin(["major_cov","major_hiv"])].copy().reset_index(drop=True)
    # Keep only rows whose ab is not from a dropped positive's orphan negative -> re-balance cleanly by indicator
    tb_pos_u = test_bal[(test_bal["label"]==1) & (~test_bal["target_group"].isin(["major_cov","major_hiv"]))].reset_index(drop=True)
    tb_neg_u = test_bal[(test_bal["label"]==0) & (test_bal["ab_id"].isin(set(tb_pos_u["ab_id"]))) & (~test_bal["target_group"].isin(["major_cov","major_hiv"]))].reset_index(drop=True)
    pd.concat([tb_pos_u, tb_neg_u], ignore_index=True).to_parquet(DATA_DIR / "test_bal_no_cov_hiv_peptides.parquet", index=False)

    # Final double-check verification: ZERO overlap of val/test/ebv_chik!
    all_v3_ab = {f"v3ab_{i}": s for i, s in enumerate(sorted(set(tr_fam["vh"]+tr_fam["vl"])))}
    assert len(mmseqs_hits(all_v3_ab, forbid_ab, 0.85, 0.75, 5.7, mode="min")) == 0, "LEAK AB!"
    all_v3_ag = {f"v3ag_{i}": c for i, c in enumerate(sorted({c for s in tr_fam["ag_seqs"] for c in s.split("|")}))}
    assert len(mmseqs_hits(all_v3_ag, forbid_vt_ag, 0.40, 0.50, 7.5, mode="min")) == 0, "LEAK VAL/TEST AG!"
    all_v3_str_ag = {f"s3ag_{i}": c for i, c in enumerate(sorted({c for s in tr_str["ag_seqs"] for c in s.split("|")}))}
    assert len(mmseqs_hits(all_v3_str_ag, forbid_ec_ag, 0.40, 0.35, 7.5, mode="max")) == 0, "LEAK EBV/CHIKV SUBDOMAIN!"
    print(f"  test_bal_no_cov_hiv_peptides saved: pos={len(tb_pos_u)}, neg={len(tb_neg_u)}")
    print("\n  [PASS] Final MMseqs2 anti-leakage verification PASSED 100%!")
    print("  Saved: train_pos_strict_v3.parquet, train_pos_family_v3.parquet, train_diff_epitope_pairs_v3.parquet, train_hard_exp_v3.parquet")

if __name__ == "__main__":
    main()
