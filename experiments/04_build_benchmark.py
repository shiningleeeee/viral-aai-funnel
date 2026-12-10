import os
import re
import json
import math
import tempfile
import subprocess
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import gemmi

RNG = np.random.default_rng(42)
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    if not isinstance(s, str):
        return ""
    s = re.sub(r"[^A-Za-z]", "", s).upper()
    return "".join(c if c in AA_ALLOWED else "X" for c in s)

def is_valid_seq(s, min_len, max_len=2000, max_x_frac=0.05):
    if not s or len(s) < min_len or len(s) > max_len:
        return False
    return (s.count("X") / len(s)) <= max_x_frac

def extract_fv_from_numbered(num_map, fallback_seq, is_heavy=True):
    """Extract clean variable domain (IMGT 1..128) from ASD 2.0 antibody_chains_numbered."""
    if num_map:
        try:
            items = num_map if isinstance(num_map, list) else list(num_map.items())
            chars = []
            for k, v in items:
                if not v or v in ("-", ".", "None", "nan"):
                    continue
                m = re.match(r"^(\d+)([A-Za-z]*)$", str(k).strip())
                if not m:
                    continue
                pos = int(m.group(1))
                if 1 <= pos <= 129:
                    aa = clean_seq(str(v))
                    if aa:
                        chars.append(aa)
            seq = "".join(chars)
            if 80 <= len(seq) <= 155:
                return seq
        except Exception:
            pass
    s = clean_seq(fallback_seq)
    if len(s) <= 145:
        return s
    if is_heavy:
        m = re.search(r"(WG.GT[LMQIV]VTVS[SA]?|WG.GT.VTVS[SA]?)", s[85:155])
        if m:
            return s[:85 + m.end()]
        m2 = re.search(r"(ASTKGPS|AKTTPPS|AKTTAPS|AKTTKPS|ASPKAP)", s[95:160])
        if m2:
            return s[:95 + m2.start()]
    else:
        m = re.search(r"(FG.GT[KR][LV]E[IL]K?R?|FG.GT[KQ][LV]TVL?G?)", s[80:145])
        if m:
            return s[:80 + m.end()]
        m2 = re.search(r"(RTVAAP|RADAAP|GQPKAA|GQPKAN|QPKAAP|QPKSSP)", s[85:145])
        if m2:
            return s[:85 + m2.start()]
    return s[:130] if len(s) > 155 else s

def parse_highlighted_epitope(hl_str):
    if not isinstance(hl_str, str) or not hl_str.strip():
        return None, None
    seqs, masks = [], []
    for ch in hl_str.split("|"):
        seq_chars, mask_chars = [], []
        i, n = 0, len(ch)
        while i < n:
            if ch[i] == "[" and i + 2 < n and ch[i + 2] == "]":
                aa = ch[i + 1].upper()
                if aa in AA_ALLOWED:
                    seq_chars.append(aa)
                    mask_chars.append("1")
                i += 3
            else:
                aa = ch[i].upper()
                if aa in AA_ALLOWED:
                    seq_chars.append(aa)
                    mask_chars.append("0")
                i += 1
        seqs.append("".join(seq_chars))
        masks.append("".join(mask_chars))
    return seqs, masks

def parse_extra_mmcif(pdb_id, h_ch, l_ch, ag_chains, cutoff=5.0):
    path = f"data/raw/extra_cifs/{pdb_id.lower()}.cif.gz"
    if not os.path.exists(path):
        return None
    try:
        st = gemmi.read_structure(path)
        st.setup_entities()
        model = st[0]
    except Exception as e:
        print(f"  WARN gemmi fail {pdb_id}: {e}")
        return None

    def get_chain_poly(cid):
        ch = model.find_chain(cid)
        if ch is None:
            return [], ""
        poly = ch.get_polymer()
        if not poly:
            return [], ""
        res_list, seq = [], []
        for res in poly:
            rn = res.name.upper()
            if rn in AA3_TO_1:
                res_list.append(res)
                seq.append(AA3_TO_1[rn])
        return res_list, "".join(seq)

    h_res, h_seq_full = get_chain_poly(h_ch)
    l_res, l_seq_full = get_chain_poly(l_ch)
    if len(h_seq_full) < 80 or len(l_seq_full) < 75:
        return None
    vh = extract_fv_from_numbered(None, h_seq_full, is_heavy=True)
    vl = extract_fv_from_numbered(None, l_seq_full, is_heavy=False)
    if not is_valid_seq(vh, 80, 160) or not is_valid_seq(vl, 75, 150):
        return None

    ab_pts = []
    for r in h_res[:len(vh)] + l_res[:len(vl)]:
        for atom in r:
            if atom.element.name != "H":
                ab_pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
    if not ab_pts:
        return None
    ab_arr = np.array(ab_pts, dtype=np.float32)

    kept_ag_seqs, kept_ag_masks, kept_ag_ids = [], [], []
    c2 = cutoff * cutoff
    for cid in ag_chains:
        a_res, a_seq = get_chain_poly(cid)
        if len(a_seq) < 15:
            continue
        mask = []
        n_contact = 0
        for r in a_res:
            hit = False
            for atom in r:
                if atom.element.name == "H":
                    continue
                p = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float32)
                if np.sum((ab_arr - p) ** 2, axis=1).min() <= c2:
                    hit = True
                    break
            mask.append("1" if hit else "0")
            if hit:
                n_contact += 1
        if n_contact >= 2:
            kept_ag_seqs.append(a_seq)
            kept_ag_masks.append("".join(mask))
            kept_ag_ids.append(cid)

    if not kept_ag_seqs:
        return None
    return {
        "vh": vh,
        "vl": vl,
        "ag_ids": "|".join(kept_ag_ids),
        "ag_seqs": "|".join(kept_ag_seqs),
        "ag_masks": "|".join(kept_ag_masks),
    }

def run_mmseqs_cluster(seqs_dict, min_seq_id=0.4, cov=0.5, cov_mode=0, sensitivity=7.5):
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "in.fa")
        pref = os.path.join(td, "clu")
        tmp = os.path.join(td, "tmp")
        os.makedirs(tmp, exist_ok=True)
        with open(fa, "w") as f:
            for k, s in seqs_dict.items():
                f.write(f">{k}\n{s}\n")
        cmd = [
            "mmseqs", "easy-cluster", fa, pref, tmp,
            "--min-seq-id", str(min_seq_id),
            "-c", str(cov),
            "--cov-mode", str(cov_mode),
            "-s", str(sensitivity),
            "--threads", "12",
            "-v", "0",
        ]
        subprocess.run(cmd, check=True)
        mapping = {}
        with open(pref + "_cluster.tsv") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) == 2:
                    rep, mem = parts
                    mapping[mem] = rep
        return mapping

with open("data/raw/uniprot_targets.json") as f:
    uni = json.load(f)

EBV_GB_ECTO   = uni["EBV_gB"]["seq"][21:732]        # 22-732 (711 aa)
EBV_GH_ECTO   = uni["EBV_gH"]["seq"][18:682]        # 19-682 (664 aa)
EBV_GL_MAT    = uni["EBV_gL"]["seq"][22:137]        # 23-137 (115 aa)
EBV_GP42_SOL  = uni["EBV_gp42"]["seq"][33:223]      # 34-223 (190 aa)
EBV_GP350_BD  = uni["EBV_gp350"]["seq"][0:425]      # 1-425 folded RBD
EBV_EBNA1_N   = uni["EBV_EBNA1"]["seq"][0:89]       # 1-89 (drop 90-325 Gly-Ala repeat!)
EBV_EBNA1_C   = uni["EBV_EBNA1"]["seq"][325:641]    # 326-641 (GR2 + NLS + USP7 + DBD/DD)
EBV_EBNA1_DBD = uni["EBV_EBNA1"]["seq"][451:607]    # 452-607 DBD/DD

CHIKV_E3      = uni["CHIKV_pols_S27"]["seq"][261:325]   # 262-325 (64 aa)
CHIKV_E2_ECTO = uni["CHIKV_pols_S27"]["seq"][325:692]   # 326-692 (367 aa)
CHIKV_E1_ECTO = uni["CHIKV_pols_S27"]["seq"][809:1224]  # 810-1224 (415 aa)

ref_antigens = {
    "EBV_gB": EBV_GB_ECTO,
    "EBV_gH_gL": f"{EBV_GH_ECTO}|{EBV_GL_MAT}",
    "EBV_gH_gL_gp42": f"{EBV_GH_ECTO}|{EBV_GL_MAT}|{EBV_GP42_SOL}",
    "EBV_gp42": EBV_GP42_SOL,
    "EBV_gp350": EBV_GP350_BD,
    "EBV_EBNA1_noGAr": f"{EBV_EBNA1_N}|{EBV_EBNA1_C}",
    "EBV_EBNA1_DBD": EBV_EBNA1_DBD,
    "CHIKV_E3_E2_E1": f"{CHIKV_E3}|{CHIKV_E2_ECTO}|{CHIKV_E1_ECTO}",
    "CHIKV_E2_E1": f"{CHIKV_E2_ECTO}|{CHIKV_E1_ECTO}",
    "CHIKV_E2": CHIKV_E2_ECTO,
}
with open(OUT_DIR / "reference_viral_antigens.json", "w") as f:
    json.dump(ref_antigens, f, indent=2)

def classify_target_group(meta_text, pdb_id=""):
    t = (meta_text or "").lower()
    p = (pdb_id or "").lower()
    if p in ("7jhj", "9ejc") or ("scfv16" in t and "guanine nucleotide" in t):
        return "exclude_chaperone"
    if "macacine gammaherpesvirus" in t or p == "9uy9":
        return "herpes_rlcv_close"
    if re.search(r"epstein[-\s]?barr|herpesvirus 4|hhv-?4|\bebv\b|ebvb9|ebva8|ebvg|balf4|bxlf2|bkrf2|bllf1|bzlf2|ebna[-\s]?1|p03188|p03231|p03212|p03211|p03200|p03205", t):
        if "complement receptor" in t or "cd21" in t or "p20023" in t:
            return "general"
        if re.search(r"ebna[-\s]?1|nuclear antigen 1|p03211|q1hvf7|q3kss4", t):
            return "target_EBV_EBNA1"
        if re.search(r"glycoprotein b|\bgb\b|balf4|p03188|gb_ebv", t):
            return "target_EBV_gB"
        # Distinguish pure gp42-only single-chain entries from multi-chain gH/gL/gp42 complexes
        if p in ("7yoy", "8tnn", "8too") or (t.startswith(("glycoprotein 42 |", "soluble gp42 |", "gp42_ebv")) and "envelope glycoprotein h" not in t.split("cryo-em")[0].split("crystal")[0]):
            return "target_EBV_gp42"
        if re.search(r"glycoprotein h|glycoprotein l|\bgh\b|\bgl\b|gh/gl|ghgl|bxlf2|bkrf2|p03231|p03212|k9us75|q1hvf6", t):
            return "target_EBV_gHgL"
        if re.search(r"gp42|glycoprotein 42|bzlf2|p03205", t):
            return "target_EBV_gp42"
        if re.search(r"gp350|gp220|bllf1|p03200|q3kst4", t):
            return "target_EBV_gp350"
        return "target_EBV_other"
    if re.search(r"chikungunya|\bchikv\b|pols_chik|q8jux5|q5xxp3|q5wqy5", t):
        if "poln_" in t or "non-structural" in t or "q8jux6" in t or "q5xxp4" in t:
            return "exclude_noise"
        return "target_CHIKV_E3E2E1"
    if re.search(r"cytomegalovirus|hcmv|herpes simplex|\bhsv[-\s]?[12]?\b|hhv[1235678]|varicella|vzv|kaposi|kshv|pseudorabies|herpesvirus", t):
        return "family_herpes"
    if re.search(r"alphavirus|mayaro|\bmayv\b|ross river|\brrv\b|venezuelan equine|\bveev\b|eastern equine|\beeev\b|western equine|\bweev\b|sindbis|\bsinv\b|o'nyong|\bonnv\b|semliki|\bsfv\b|barmah|getah|una virus|pols_(veev|eeev|weev|sind|rrv|sfv|mayv)", t):
        return "family_alpha"
    if re.search(r"dengue|zika|west nile|yellow fever|japanese encephalitis|flavivirus|tick-borne encephalitis|polg_(den|zik|wnv|yfv|jev|tbev)", t):
        return "family_flavi"
    if re.search(r"sars-cov|coronavirus|mers-cov|covid", t):
        return "major_cov"
    if re.search(r"human immunodeficiency|\bhiv[-\s]?[12]?\b|env_hv[12]", t):
        return "major_hiv"
    if re.search(r"influenza|hemagglutinin|neuraminidase", t):
        return "major_flu"
    return "general"

print("=== Step 1: Loading SAbDab metadata & peleke_sabdab ===")
sd = pd.read_csv("data/raw/sabdab_summary_all.tsv", sep="\t", low_memory=False)
sd["pdb_low"] = sd["pdb"].astype(str).str.lower()
pdb_meta_map = {}
for (p, h, l), g in sd.groupby(["pdb_low", "Hchain", "Lchain"], dropna=False):
    r = g.iloc[0]
    pdb_meta_map[(p, str(h), str(l))] = f"{r.get('antigen_name','')} | {r.get('compound','')} | {r.get('antigen_species','')}"
pdb_fallback_meta = {
    p: f"{g.iloc[0].get('antigen_name','')} | {g.iloc[0].get('compound','')} | {g.iloc[0].get('antigen_species','')}"
    for p, g in sd.groupby("pdb_low")
}

records = []
pk = pd.read_csv("data/raw/peleke_sabdab.csv", low_memory=False)
for _, r in pk.iterrows():
    pdb = str(r["pdb_id"]).lower()
    hc, lc = str(r["h_chain_id"]), str(r["l_chain_id"])
    vh = clean_seq(r["h_chain_fv_seq"])
    vl = clean_seq(r["l_chain_fv_seq"])
    if not is_valid_seq(vh, 80, 160) or not is_valid_seq(vl, 75, 150):
        continue
    hl_seqs, hl_masks = parse_highlighted_epitope(r["highlighted_epitope_seqs"])
    if not hl_seqs:
        raw_ags = [clean_seq(x) for x in str(r["antigen_seqs"]).split("|")]
        hl_seqs = [x for x in raw_ags if is_valid_seq(x, 15, 1000)]
        hl_masks = ["0" * len(x) for x in hl_seqs]
    clean_ags, clean_ms = [], []
    for aseq, amsk in zip(hl_seqs, hl_masks):
        if len(aseq) < 15:
            continue
        if len(aseq) > 1000:
            ep_idx = [i for i, c in enumerate(amsk) if c == "1"]
            if ep_idx:
                mid = (min(ep_idx) + max(ep_idx)) // 2
                st = max(0, min(len(aseq) - 960, mid - 480))
                aseq = aseq[st:st+960]
                amsk = amsk[st:st+960]
            else:
                continue
        if is_valid_seq(aseq, 15, 1000):
            clean_ags.append(aseq)
            clean_ms.append(amsk)
    if not clean_ags:
        continue
    if len(clean_ags) > 3:
        order = sorted(range(len(clean_ags)), key=lambda i: -clean_ms[i].count("1"))[:3]
        clean_ags = [clean_ags[i] for i in order]
        clean_ms = [clean_ms[i] for i in order]
    while len(clean_ags) > 1 and sum(len(x) for x in clean_ags) > 1400:
        drop_i = min(range(len(clean_ags)), key=lambda i: clean_ms[i].count("1"))
        clean_ags.pop(drop_i)
        clean_ms.pop(drop_i)

    meta_t = pdb_meta_map.get((pdb, hc, lc), pdb_fallback_meta.get(pdb, ""))
    grp = classify_target_group(meta_t, pdb)
    if grp.startswith("exclude"):
        continue
    has_ep = any("1" in m for m in clean_ms)
    records.append({
        "source": "sabdab",
        "record_id": f"{pdb}_{hc}_{lc}",
        "pdb_id": pdb,
        "vh": vh,
        "vl": vl,
        "ag_seqs": "|".join(clean_ags),
        "ag_masks": "|".join(clean_ms) if has_ep else "",
        "has_epitope": int(has_ep),
        "n_ag_chains": len(clean_ags),
        "target_group": grp,
        "target_desc": meta_t[:120],
        "priority": 1,
    })
print(f"  Loaded {len(records)} clean paired structural complexes from peleke_sabdab.")

print("\n=== Step 1B: Parsing 2024-2026 extra mmCIFs ===")
extra_pdbs = ['7uhz','7ui0','7yrn','8kfa','8vsv','8yy6','9ay1','9bbn','9bhh','9dd6','9dd7','9ivj','9iw2','9jmb','9jms','9jzq','9pf9','9uy9','9yka','9z3q','9zwe']
n_ext_ok = 0
for pdb in extra_pdbs:
    sub = sd[sd["pdb_low"] == pdb]
    seen_hl = set()
    for _, r in sub.iterrows():
        hc, lc, agc = str(r["Hchain"]), str(r["Lchain"]), str(r["antigen_chain"])
        if hc in ("nan","NA") or lc in ("nan","NA") or agc in ("nan","NA") or (hc,lc) in seen_hl:
            continue
        seen_hl.add((hc, lc))
        ag_list = [x.strip() for x in agc.split("|") if x.strip() and x.strip() != "NA"]
        parsed = parse_extra_mmcif(pdb, hc, lc, ag_list, cutoff=5.0)
        if not parsed:
            continue
        meta_t = f"{r.get('antigen_name','')} | {r.get('compound','')} | {r.get('antigen_species','')}"
        grp = classify_target_group(meta_t, pdb)
        if grp.startswith("exclude"):
            continue
        c_ags, c_ms = [], []
        for s, m in zip(parsed["ag_seqs"].split("|"), parsed["ag_masks"].split("|")):
            if len(s) > 1000:
                ep = [i for i, c in enumerate(m) if c == "1"]
                mid = (min(ep)+max(ep))//2 if ep else len(s)//2
                st = max(0, min(len(s)-960, mid-480))
                s, m = s[st:st+960], m[st:st+960]
            if is_valid_seq(s, 15, 1000):
                c_ags.append(s); c_ms.append(m)
        if not c_ags:
            continue
        records.append({
            "source": "sabdab_2026",
            "record_id": f"{pdb}_{hc}_{lc}",
            "pdb_id": pdb,
            "vh": parsed["vh"],
            "vl": parsed["vl"],
            "ag_seqs": "|".join(c_ags),
            "ag_masks": "|".join(c_ms),
            "has_epitope": 1,
            "n_ag_chains": len(c_ags),
            "target_group": grp,
            "target_desc": meta_t[:120],
            "priority": 1,
        })
        n_ext_ok += 1
        print(f"  + {pdb} ({hc}/{lc} -> {parsed['ag_ids']}) [{grp}] ag_lens={[len(x) for x in c_ags]} ep={[m.count('1') for m in c_ms]}")
print(f"  Extra 2024-2026 complexes parsed: {n_ext_ok}")

print("\n=== Step 2: Parsing ASD 2.0 (literature, filtered patents, absci, abbd) ===")
pf = pq.ParquetFile("data/raw/briney_asd.parquet")
lit_raw, pat_raw, absci_rows, abbd_rows = [], [], [], []

for rg in range(pf.num_row_groups):
    tbl = pf.read_row_group(rg, columns=["dataset","affinity_type","affinity","processed_measurement","metadata","chains"])
    for ds, at, af, pm, m, ch in zip(
        tbl["dataset"].to_pylist(), tbl["affinity_type"].to_pylist(),
        tbl["affinity"].to_pylist(), tbl["processed_measurement"].to_pylist(),
        tbl["metadata"].to_pylist(), tbl["chains"].to_pylist()
    ):
        if ds not in ("literature","patents","absci","abbd","genbank") or not ch:
            continue
        ab_map = dict(ch.get("antibody_chains") or [])
        tg_map = dict(ch.get("target_chains") or [])
        num_all = dict(ch.get("antibody_chains_numbered") or [])
        vh_raw, vl_raw, tg_raw = ab_map.get("heavy") or "", ab_map.get("light") or "", tg_map.get("full") or ""
        if len(vh_raw) < 75 or len(vl_raw) < 70 or len(tg_raw) < 15:
            continue
        vh = extract_fv_from_numbered(num_all.get("heavy"), vh_raw, is_heavy=True)
        vl = extract_fv_from_numbered(num_all.get("light"), vl_raw, is_heavy=False)
        if not is_valid_seq(vh, 80, 160) or not is_valid_seq(vl, 75, 150):
            continue
        tname = (m.get("target_name") or "") if m else ""
        tuni = (m.get("target_uniprot") or "") if m else ""
        tpdb = (m.get("target_pdb") or "") if m else ""
        desc = f"{tname} | {tuni} | {tpdb}"

        if ds == "absci":
            # Use unambiguous experimental bool SPR/FACS labels only (exclude weak Kd rows that duplicate bool=True!)
            if at != "bool":
                continue
            ag = clean_seq(tg_raw)
            if not is_valid_seq(ag, 15, 1000):
                continue
            af_low = str(af).lower().strip()
            if af_low == "true":
                label = 1
            elif af_low == "false":
                label = 0
            else:
                continue
            absci_rows.append({"dataset":"absci","target_name":tname,"vh":vh,"vl":vl,"ag_seqs":ag,"label":label,"raw_af":f"{at}:{af}"})
            continue

        if ds == "abbd":
            if at != "-log Kd (M)":
                continue
            ag = clean_seq(tg_raw)
            if not is_valid_seq(ag, 15, 1000):
                continue
            try:
                pkd = float(pm)
            except Exception:
                continue
            if not math.isnan(pkd) and (pkd >= 8.5 or pkd <= 6.01):
                abbd_rows.append({"dataset":"abbd","target_pdb":tpdb or "unk","vh":vh,"vl":vl,"ag_seqs":ag,"pkd":pkd,"label":1 if pkd >= 8.5 else 0})
            continue

        grp = classify_target_group(desc)
        if grp.startswith("exclude"):
            continue
        if grp == "target_EBV_EBNA1":
            ag_clean = f"{EBV_EBNA1_N}|{EBV_EBNA1_C}"
        elif grp == "target_EBV_gB":
            ag_clean = EBV_GB_ECTO
        elif grp == "target_EBV_gHgL":
            ag_clean = f"{EBV_GH_ECTO}|{EBV_GL_MAT}"
        elif grp == "target_EBV_gp42":
            ag_clean = EBV_GP42_SOL
        elif grp == "target_EBV_gp350":
            ag_clean = EBV_GP350_BD
        elif grp == "target_CHIKV_E3E2E1":
            ag_clean = f"{CHIKV_E3}|{CHIKV_E2_ECTO}|{CHIKV_E1_ECTO}"
        else:
            ag_clean = clean_seq(tg_raw)
            if not is_valid_seq(ag_clean, 25, 1000):
                continue

        row = {
            "source": f"asd_{ds}",
            "record_id": f"{ds}_{tuni}_{len(lit_raw)+len(pat_raw)}",
            "pdb_id": tpdb[:8] if tpdb else "",
            "vh": vh, "vl": vl,
            "ag_seqs": ag_clean, "ag_masks": "", "has_epitope": 0,
            "n_ag_chains": len(ag_clean.split("|")),
            "target_group": grp, "target_desc": desc[:120],
            "priority": 2 if ds == "literature" else 3,
        }
        (lit_raw if ds in ("literature","genbank") else pat_raw).append(row)

# Ortholog-aware anti-spam filter for patents & literature:
# Cluster unique patent/literature antigen chains at 40% seq-id FIRST so human/cyno/mouse orthologs
# (or multiple EBV/CHIKV strains of the SAME protein!) count as ONE antigen cluster!
pl_ag = sorted({c for r in (pat_raw + lit_raw) for c in r["ag_seqs"].split("|")})
pl_ag_id = {c: f"pl{i}" for i, c in enumerate(pl_ag)}
pl_clu40 = run_mmseqs_cluster({f"pl{i}": c for i, c in enumerate(pl_ag)}, 0.40, 0.5, 0, 5.7)

pat_ab_c = defaultdict(set)
for r in pat_raw:
    for c in r["ag_seqs"].split("|"):
        if len(c) >= 40:
            pat_ab_c[(r["vh"], r["vl"])].add(pl_clu40[pl_ag_id[c]])
# Allow <= 2 distinct 40%-identity antigen clusters (permits bispecifics & all orthologs, kills multi-gene patent BLAST spam!)
pat_clean = [r for r in pat_raw if len(pat_ab_c[(r["vh"], r["vl"])]) <= 2]

lit_ab_c = defaultdict(set)
for r in lit_raw:
    for c in r["ag_seqs"].split("|"):
        if len(c) >= 40:
            lit_ab_c[(r["vh"], r["vl"])].add(pl_clu40[pl_ag_id[c]])
lit_clean = [r for r in lit_raw if len(lit_ab_c[(r["vh"], r["vl"])]) <= 3]

print(f"  ASD literature/genbank: {len(lit_raw)} -> {len(lit_clean)} (ortholog-aware <=3 clu40)")
print(f"  ASD patents:            {len(pat_raw)} -> {len(pat_clean)} (ortholog-aware <=2 clu40)")
print(f"  ASD absci bool: {len(absci_rows)} | abbd: {len(abbd_rows)}")

records.extend(lit_clean)
records.extend(pat_clean)
df_all = pd.DataFrame(records).sort_values(["priority","has_epitope"], ascending=[True,False]).reset_index(drop=True)
df_all = df_all.drop_duplicates(subset=["vh","vl","ag_seqs"], keep="first").reset_index(drop=True)
print(f"Combined unique (vh,vl,ag_seqs) positives: {len(df_all)}")

print("\n=== Step 3: MMseqs2 clustering ===")
df_all["ab_key"] = df_all["vh"] + "_" + df_all["vl"]
uniq_abs = df_all[["ab_key","vh","vl"]].drop_duplicates("ab_key").reset_index(drop=True)
ab_id_map = {k: f"ab{i}" for i, k in enumerate(uniq_abs["ab_key"])}
ab_seqs_clu = {f"ab{i}": r.vh + r.vl for i, r in enumerate(uniq_abs.itertuples())}
ab_clu95 = run_mmseqs_cluster(ab_seqs_clu, 0.95, 0.8, 0, 5.7)
ab_clu85 = run_mmseqs_cluster(ab_seqs_clu, 0.85, 0.8, 0, 5.7)
df_all["ab_id"] = df_all["ab_key"].map(ab_id_map)
df_all["ab_clu95"] = df_all["ab_id"].map(ab_clu95)
df_all["ab_clu85"] = df_all["ab_id"].map(ab_clu85)

uniq_ag = sorted({c for s in df_all["ag_seqs"] for c in s.split("|")})
ag_ch_id = {c: f"ag{i}" for i, c in enumerate(uniq_ag)}
ag_ch_seqs = {f"ag{i}": c for i, c in enumerate(uniq_ag)}
ag_clu90 = run_mmseqs_cluster(ag_ch_seqs, 0.90, 0.6, 0, 5.7)
ag_clu40 = run_mmseqs_cluster(ag_ch_seqs, 0.40, 0.5, 0, 7.5)

df_all["ag_clu90_sig"] = df_all["ag_seqs"].apply(lambda s: "|".join(sorted({ag_clu90[ag_ch_id[c]] for c in s.split("|")})))
df_nr = df_all.drop_duplicates(subset=["ab_clu95","ag_clu90_sig"], keep="first").reset_index(drop=True)

# Deduplicate EBV/CHIKV same ab_clu95 appearing as both single-chain & multi-chain (keep highest priority / structural)
ebv_chik_mask = df_nr["target_group"].isin(["target_EBV_gB","target_EBV_gHgL","target_EBV_gp42","target_EBV_gp350","target_EBV_EBNA1","target_CHIKV_E3E2E1"])
df_nr_tgt = df_nr[ebv_chik_mask].drop_duplicates(subset=["ab_clu95","target_group"], keep="first")
df_nr = pd.concat([df_nr_tgt, df_nr[~ebv_chik_mask]], ignore_index=True)
print(f"Non-redundant (ab@95%, ag@90%) positive pairs: {len(df_nr)}")

# Connected-component 40%-identity antigen complex clusters
parent = {}
def find(x):
    while parent.get(x, x) != x:
        parent[x] = parent.get(parent[x], parent[x])
        x = parent[x]
    return x
def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb: parent[rb] = ra

for s in df_nr["ag_seqs"]:
    chs = [c for c in s.split("|") if len(c) >= 40] or s.split("|")
    cids = [ag_clu40[ag_ch_id[c]] for c in chs]
    for c in cids[1:]: union(cids[0], c)

df_nr["ag_clu40"] = df_nr["ag_seqs"].apply(lambda s: find(ag_clu40[ag_ch_id[([c for c in s.split('|') if len(c)>=40] or s.split('|'))[0]]]))
print(f"Unique 40%-identity connected-component antigen clusters: {df_nr['ag_clu40'].nunique()}")
print("\n=== Target Group x Source (Non-Redundant) ===")
print(df_nr.groupby(["target_group","source"]).size().unstack(fill_value=0).to_string())

ebv_chik = df_nr[df_nr["target_group"].isin([
    "target_EBV_gB","target_EBV_gHgL","target_EBV_gp42","target_EBV_gp350",
    "target_EBV_EBNA1","target_CHIKV_E3E2E1"
])].copy().reset_index(drop=True)
print(f"\n=== Held-Out EBV & CHIKV Non-Redundant Pairs: {len(ebv_chik)} ===")
print(ebv_chik["target_group"].value_counts().to_string())
for _, r in ebv_chik.iterrows():
    lens = [len(x) for x in r["ag_seqs"].split("|")]
    print(f"  {r['target_group']:20s} | {r['source']:11s} | {r['record_id']:18s} | ch={r['n_ag_chains']} lens={lens} ep={r['has_epitope']} clu={r['ag_clu40']} | {r['target_desc'][:48]}")

target_ag_clus = set(ebv_chik["ag_clu40"])
target_ab_clus85 = set(ebv_chik["ab_clu85"])

pool = df_nr[(~df_nr["target_group"].str.startswith("target_")) & (~df_nr["ab_clu85"].isin(target_ab_clus85))].copy().reset_index(drop=True)
# Explicit separation:
# - pool_close: Rhesus LCV gB (9uy9, ~85% id to EBV gB) ONLY
# - pool_family: ALL Herpesviridae (HCMV/HSV/VZV/KSHV) + ALL Alphavirus (EEEV/VEEV/WEEV/MAYV/RRV/SINV — note E1 ~45% id to CHIKV!)
# - pool_base: strictly disjoint (<40% id!) from EBV, CHIKV, Herpesviridae, and Alphavirus!
is_rlcv = (pool["target_group"] == "herpes_rlcv_close")
is_fam = pool["target_group"].isin(["family_herpes", "family_alpha"])
is_other_close = pool["ag_clu40"].isin(target_ag_clus) & (~is_fam) & (~is_rlcv)

pool_close = pool[is_rlcv | is_other_close].copy().reset_index(drop=True)
pool_family = pool[is_fam].copy().reset_index(drop=True)
pool_base = pool[~(is_rlcv | is_fam | is_other_close)].copy().reset_index(drop=True)

print(f"\nClose homologs (Rhesus LCV / other >=40% id): {len(pool_close)}")
if len(pool_close):
    print(pool_close[["record_id","source","target_group","ag_clu40","target_desc"]].head(20).to_string())
print(f"Virus-family relatives (Herpesviridae + Alphavirus, 0% EBV/CHIKV): {len(pool_family)}")
print(f"  breakdown: {pool_family['target_group'].value_counts().to_dict()}")
print(f"Base general pool (<40% id to EBV/CHIKV, no Herpes/Alpha):         {len(pool_base)}")

def cap_per_cluster(d, max_per_clu, rng):
    parts = []
    for cid, g in d.groupby("ag_clu40"):
        if len(g) > max_per_clu:
            sab = g[g["has_epitope"] == 1]
            rest = g[g["has_epitope"] == 0]
            if len(sab) >= max_per_clu:
                parts.append(sab.iloc[rng.choice(len(sab), max_per_clu, replace=False)])
            else:
                need = max_per_clu - len(sab)
                parts.append(pd.concat([sab, rest.iloc[rng.choice(len(rest), min(need, len(rest)), replace=False)]]))
        else:
            parts.append(g)
    return pd.concat(parts, ignore_index=True)

clu_sizes = pool_base.groupby("ag_clu40").size().to_dict()
all_clus = list(clu_sizes.keys())
RNG.shuffle(all_clus)
val_clus, test_clus, train_clus = set(), set(), set()
vn, tn = 0, 0
for cid in all_clus:
    sz = min(clu_sizes[cid], 30)
    if clu_sizes[cid] <= 120 and vn < 1100:
        val_clus.add(cid); vn += sz
    elif clu_sizes[cid] <= 120 and tn < 1100:
        test_clus.add(cid); tn += sz
    else:
        train_clus.add(cid)

train_base_pos = cap_per_cluster(pool_base[pool_base["ag_clu40"].isin(train_clus)], 80, RNG)
val_pos_all = cap_per_cluster(pool_base[pool_base["ag_clu40"].isin(val_clus)], 30, RNG)
test_pos_all = cap_per_cluster(pool_base[pool_base["ag_clu40"].isin(test_clus)], 30, RNG)

train_ab85 = set(train_base_pos["ab_clu85"]) | set(pool_family["ab_clu85"]) | set(pool_close["ab_clu85"])
val_pos_c3 = val_pos_all[~val_pos_all["ab_clu85"].isin(train_ab85)].copy().reset_index(drop=True)
test_pos_c3 = test_pos_all[~test_pos_all["ab_clu85"].isin(train_ab85)].copy().reset_index(drop=True)
test_sab_c3 = test_pos_c3[test_pos_c3["source"] == "sabdab"].copy().reset_index(drop=True)

# Assert zero leakage
assert not (set(train_base_pos["ag_clu40"]) & set(val_pos_c3["ag_clu40"]))
assert not (set(train_base_pos["ag_clu40"]) & set(test_pos_c3["ag_clu40"]))
assert not (set(val_pos_c3["ag_clu40"]) & set(test_pos_c3["ag_clu40"]))
assert not (set(train_base_pos["ag_clu40"]) & set(ebv_chik["ag_clu40"]))
assert not (set(train_base_pos["ab_clu85"]) & set(test_pos_c3["ab_clu85"]))
assert not (set(train_base_pos["ab_clu85"]) & set(ebv_chik["ab_clu85"]))
assert not (set(pool_family["ab_clu85"]) & set(ebv_chik["ab_clu85"]))

def add_pos_cols(d):
    d = d.copy()
    d["ab_orig_group"] = d["target_group"]
    d["label"] = 1
    keep = ["source","record_id","vh","vl","ab_id","ab_clu95","ab_clu85","ag_seqs","ag_masks","has_epitope","n_ag_chains","ag_clu40","target_group","ab_orig_group","target_desc","label"]
    return d[keep].reset_index(drop=True)

def sample_degree_balanced_negatives(pos_df, rng, n_ratio=1, max_tries=60):
    n = len(pos_df)
    pos_set = set(zip(pos_df["ab_clu85"], pos_df["ag_clu40"]))
    ab_c = pos_df["ab_clu85"].values
    ag_c = pos_df["ag_clu40"].values
    out = []
    for rep in range(n_ratio):
        perm = np.arange(n)
        rng.shuffle(perm)
        for _ in range(max_tries):
            bad = [i for i in range(n) if ag_c[perm[i]] == ag_c[i] or (ab_c[i], ag_c[perm[i]]) in pos_set]
            if not bad:
                break
            for i in bad:
                for _t in range(30):
                    j = int(rng.integers(0, n))
                    if i != j and ag_c[perm[j]] != ag_c[i] and ag_c[perm[i]] != ag_c[j]:
                        if (ab_c[i], ag_c[perm[j]]) not in pos_set and (ab_c[j], ag_c[perm[i]]) not in pos_set:
                            perm[i], perm[j] = perm[j], perm[i]
                            break
        v = [i for i in range(n) if ag_c[perm[i]] != ag_c[i] and (ab_c[i], ag_c[perm[i]]) not in pos_set]
        nd = pd.DataFrame({
            "source": pos_df.loc[v,"source"].values,
            "record_id": [f"neg_r{rep}_{i}" for i in v],
            "vh": pos_df.loc[v,"vh"].values,
            "vl": pos_df.loc[v,"vl"].values,
            "ab_id": pos_df.loc[v,"ab_id"].values,
            "ab_clu95": pos_df.loc[v,"ab_clu95"].values,
            "ab_clu85": pos_df.loc[v,"ab_clu85"].values,
            "ag_seqs": pos_df.loc[perm[v],"ag_seqs"].values,
            "ag_masks": [""]*len(v),
            "has_epitope": [0]*len(v),
            "n_ag_chains": pos_df.loc[perm[v],"n_ag_chains"].values,
            "ag_clu40": pos_df.loc[perm[v],"ag_clu40"].values,
            "target_group": pos_df.loc[perm[v],"target_group"].values,
            "ab_orig_group": pos_df.loc[v,"target_group"].values,
            "target_desc": pos_df.loc[perm[v],"target_desc"].values,
            "label": 0,
        })
        out.append(nd)
    return pd.concat(out, ignore_index=True)

train_pos_A = add_pos_cols(train_base_pos)
train_pos_B = add_pos_cols(pd.concat([train_base_pos, pool_family], ignore_index=True))
train_pos_C = add_pos_cols(pd.concat([train_base_pos, pool_family, pool_close], ignore_index=True))
train_pos_sab = train_pos_A[train_pos_A["source"].isin(["sabdab","sabdab_2026"])].reset_index(drop=True)

val_pos_df = add_pos_cols(val_pos_c3)
test_pos_df = add_pos_cols(test_pos_c3)
test_sab_pos_df = add_pos_cols(test_sab_c3)
ebv_chik_pos_df = add_pos_cols(ebv_chik)

val_bal = pd.concat([val_pos_df, sample_degree_balanced_negatives(val_pos_df, RNG, 1)], ignore_index=True)
test_bal = pd.concat([test_pos_df, sample_degree_balanced_negatives(test_pos_df, RNG, 1)], ignore_index=True)
test_sab_bal = pd.concat([test_sab_pos_df, sample_degree_balanced_negatives(test_sab_pos_df, RNG, 1)], ignore_index=True)
ebv_chik_bal = pd.concat([ebv_chik_pos_df, sample_degree_balanced_negatives(ebv_chik_pos_df, RNG, 1)], ignore_index=True)

train_pos_A.to_parquet(OUT_DIR / "train_pos_strict.parquet", index=False)
train_pos_B.to_parquet(OUT_DIR / "train_pos_family.parquet", index=False)
train_pos_C.to_parquet(OUT_DIR / "train_pos_family_plus_close.parquet", index=False)
train_pos_sab.to_parquet(OUT_DIR / "train_pos_sabdab_only.parquet", index=False)
val_bal.to_parquet(OUT_DIR / "val_bal.parquet", index=False)
test_bal.to_parquet(OUT_DIR / "test_bal.parquet", index=False)
test_sab_bal.to_parquet(OUT_DIR / "test_sabdab_bal.parquet", index=False)
ebv_chik_pos_df.to_parquet(OUT_DIR / "ebv_chik_pos.parquet", index=False)
ebv_chik_bal.to_parquet(OUT_DIR / "ebv_chik_bal.parquet", index=False)

# Save true-negative experimental benchmarks
if absci_rows:
    df_absci = pd.DataFrame(absci_rows)
    # Keep distinct single-target screens (chi3l2, col6a3, il36ra, azgp1-a) without isoform collision on azgp1
    df_absci = df_absci[df_absci["target_name"].isin(["chi3l2", "col6a3", "il36ra", "azgp1-a"])].copy()
    df_absci = df_absci.drop_duplicates(subset=["vh","vl","target_name","label"])
    gcnt = df_absci.groupby(["vh","vl","target_name"])["label"].nunique()
    valid_k = set(gcnt[gcnt == 1].index)
    df_absci = df_absci[df_absci.set_index(["vh","vl","target_name"]).index.isin(valid_k)].reset_index(drop=True)
    df_absci.to_parquet(OUT_DIR / "eval_absci.parquet", index=False)
    print(f"\neval_absci: {len(df_absci)} (pos={(df_absci['label']==1).sum()}, neg={(df_absci['label']==0).sum()}) | by_target={df_absci.groupby(['target_name','label']).size().to_dict()}")

if abbd_rows:
    df_abbd = pd.DataFrame(abbd_rows).drop_duplicates(subset=["vh","vl","ag_seqs"])
    parts = []
    for pdb, g in df_abbd.groupby("target_pdb"):
        gp, gn = g[g["label"]==1], g[g["label"]==0]
        k = min(len(gp), len(gn), 250)
        if k >= 10:
            parts.extend([gp.sample(k, random_state=42), gn.sample(k, random_state=42)])
    if parts:
        df_abbd_e = pd.concat(parts, ignore_index=True)
        df_abbd_e.to_parquet(OUT_DIR / "eval_abbd.parquet", index=False)
        print(f"eval_abbd:  {len(df_abbd_e)} (pos={(df_abbd_e['label']==1).sum()}, neg={(df_abbd_e['label']==0).sum()}) | {df_abbd_e['target_pdb'].value_counts().to_dict()}")

# Check CoV-AbDab paired structure
if os.path.exists("data/raw/covabdab_paired.csv"):
    cov = pd.read_csv("data/raw/covabdab_paired.csv", nrows=5)
    print("covabdab_paired cols:", list(cov.columns))

# Degree balance check
p_ab = test_bal[test_bal["label"]==1]["ab_id"].value_counts()
n_ab = test_bal[test_bal["label"]==0]["ab_id"].value_counts()
p_ag = test_bal[test_bal["label"]==1]["ag_seqs"].value_counts()
n_ag = test_bal[test_bal["label"]==0]["ag_seqs"].value_counts()

summary = {
    "train_pos_sabdab_only": int(len(train_pos_sab)),
    "train_pos_strict": int(len(train_pos_A)),
    "train_pos_strict_with_epitope": int(train_pos_A["has_epitope"].sum()),
    "train_pos_family": int(len(train_pos_B)),
    "train_pos_family_plus_close": int(len(train_pos_C)),
    "pool_family_herpes_alpha": int(len(pool_family)),
    "pool_close_homolog": int(len(pool_close)),
    "val_bal_total": int(len(val_bal)),
    "test_bal_total": int(len(test_bal)),
    "test_sabdab_bal_total": int(len(test_sab_bal)),
    "test_ab_deg_exact_match_pct": round(float((p_ab.reindex(n_ab.index, fill_value=0)==n_ab).mean()*100), 2),
    "test_ag_deg_exact_match_pct": round(float((p_ag.reindex(n_ag.index, fill_value=0)==n_ag).mean()*100), 2),
    "ebv_chik_pos_total": int(len(ebv_chik_pos_df)),
    "ebv_chik_breakdown": ebv_chik_pos_df["target_group"].value_counts().to_dict(),
    "unique_vh_all": int(pd.concat([train_pos_C["vh"], val_bal["vh"], test_bal["vh"], ebv_chik_pos_df["vh"]]).nunique()),
    "unique_vl_all": int(pd.concat([train_pos_C["vl"], val_bal["vl"], test_bal["vl"], ebv_chik_pos_df["vl"]]).nunique()),
    "unique_ag_chains_all": int(len({c for s in pd.concat([train_pos_C["ag_seqs"], val_bal["ag_seqs"], test_bal["ag_seqs"], ebv_chik_pos_df["ag_seqs"]]) for c in s.split("|")})),
}
with open(OUT_DIR / "benchmark_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n=== DONE! Benchmark Summary ===")
print(json.dumps(summary, indent=2))
