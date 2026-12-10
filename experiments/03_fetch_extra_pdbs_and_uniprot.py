import os, json, gzip, requests, concurrent.futures
import pandas as pd
import pyarrow.parquet as pq
import gemmi
from huggingface_hub import hf_hub_download
import shutil

# 1. Fetch UniProt domain annotations for EBV & CHIKV core targets
uniprot_ids = {
    "EBV_gB": "P03188",
    "EBV_gH": "P03231",
    "EBV_gL": "P03212",
    "EBV_gp42": "P03205",
    "EBV_gp350": "P03200",
    "EBV_EBNA1": "P03211",
    "CHIKV_pols_S27": "Q8JUX5",
    "CHIKV_pols_LR2006": "F2YI10",
}
print("=== 1. UniProt Domain / Chain Boundaries ===")
uni_info = {}
for name, acc in uniprot_ids.items():
    try:
        r = requests.get(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=20)
        if r.status_code != 200:
            print(f"  {name} ({acc}): HTTP {r.status_code}")
            continue
        d = r.json()
        seq = d["sequence"]["value"]
        feats = []
        for f in d.get("features", []):
            ft = f.get("type", "")
            if ft in ("Signal", "Chain", "Peptide", "Topological domain", "Transmembrane", "Repeat", "Region", "Domain", "DNA binding"):
                loc = f.get("location", {})
                st = loc.get("start", {}).get("value")
                en = loc.get("end", {}).get("value")
                desc = f.get("description", "")
                if ft == "Repeat" and len(feats) > 40:
                    continue
                feats.append({"type": ft, "start": st, "end": en, "desc": desc})
        uni_info[name] = {"acc": acc, "len": len(seq), "seq": seq, "features": feats}
        print(f"  {name:18s} ({acc}, len={len(seq)}):")
        for ft in feats:
            if ft["type"] in ("Signal", "Chain", "Topological domain", "Transmembrane", "Region", "Domain", "DNA binding"):
                if ft["type"] == "Region" and len(str(ft["desc"])) > 60:
                    continue
                print(f"     [{ft['type']:18s}] {ft['start']}-{ft['end']}  {ft['desc']}")
    except Exception as e:
        print(f"  {name} err: {e}")

with open("data/raw/uniprot_targets.json", "w") as f:
    json.dump(uni_info, f, indent=2)

# 2. Download missing 2024-2026 EBV/CHIKV/Herpes/Alphavirus PDB mmCIFs from RCSB
missing_pdbs = ['7uhz', '7ui0', '7yrn', '8kfa', '8vsv', '8yy6', '9ay1', '9bbn', '9bhh', '9dd6', '9dd7', '9ejc', '9ivj', '9iw2', '9jmb', '9jms', '9jzq', '9pf9', '9uy9', '9yka', '9z3q', '9zwe', '26pf']

def fetch_cif(pdb):
    dst = f"data/raw/extra_cifs/{pdb}.cif.gz"
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        return (pdb, "cached", os.path.getsize(dst))
    url = f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz"
    r = requests.get(url, timeout=45)
    if r.status_code == 200:
        with open(dst, "wb") as f:
            f.write(r.content)
        return (pdb, "ok", len(r.content))
    return (pdb, f"HTTP_{r.status_code}", 0)

print("\n=== 2. Downloading 23 extra EBV/CHIKV/Herpes/Alphavirus mmCIFs ===")
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for res in ex.map(fetch_cif, missing_pdbs):
        print(" ", res)

# Print SAbDab descriptions for those missing PDBs
sd = pd.read_csv("data/raw/sabdab_summary_all.tsv", sep="\t", low_memory=False)
print("\n=== SAbDab rows for extra PDBs ===")
for p in missing_pdbs:
    sub = sd[sd["pdb"].astype(str).str.lower() == p]
    if len(sub) == 0:
        print(f"  {p}: not in sabdab_summary (new RCSB 2026)")
    else:
        r = sub.iloc[0]
        print(f"  {p} ({r['date']}) | n={len(sub)} | H:{r['Hchain']} L:{r['Lchain']} Ag:{r['antigen_chain']} | {str(r['antigen_name'])[:45]} | {str(r['compound'])[:55]}")

# 3. Inspect ASD 2.0 EBV EBNA1 / gB / gH / gL and CHIKV actual unique paired antibody sequences
print("\n=== 3. Detailed check of ASD 2.0 paired EBV & CHIKV antibodies ===")
pf = pq.ParquetFile("data/raw/briney_asd.parquet")
import re
re_ebv = re.compile(r"ebna1|gb_ebv|gh_ebv|gl_ebv|gp42_ebv|gp350_ebv|envelope glycoprotein [bhl]|balf4|bxlf2|bkrf2|P03188|P03231|P03212|P03211", re.I)
re_chik = re.compile(r"pols_chik|chikungunya|Q8JUX5|Q5XXP3|F2YI10", re.I)
ebv_abs = []
chik_abs = []
for rg in range(pf.num_row_groups):
    tbl = pf.read_row_group(rg, columns=["dataset", "affinity", "metadata", "chains"])
    for ds, af, m, ch in zip(tbl["dataset"].to_pylist(), tbl["affinity"].to_pylist(), tbl["metadata"].to_pylist(), tbl["chains"].to_pylist()):
        if ds == "buzz" or not ch or not m:
            continue
        ab = dict(ch.get("antibody_chains") or [])
        vh, vl = (ab.get("heavy") or "").strip(), (ab.get("light") or "").strip()
        if len(vh) < 70 or len(vl) < 70:
            continue
        tn = m.get("target_name") or ""
        tu = m.get("target_uniprot") or ""
        su = m.get("source_url") or ""
        au = m.get("article_url") or ""
        s = f"{tn} | {tu}"
        if re_ebv.search(s) and ("ebv" in s.lower() or "epstein" in s.lower() or tu.upper() in {"P03188","P03231","P03212","P03211","Q1HVF7","Q3KSS4","K9US75","Q1HVF6","P03200","P03205"}):
            ebv_abs.append({"ds": ds, "tn": tn[:50], "tu": tu, "vh_len": len(vh), "vl_len": len(vl), "vh_vl": (vh, vl), "url": su[:45] or au[:45]})
        if re_chik.search(s):
            chik_abs.append({"ds": ds, "tn": tn[:50], "tu": tu, "vh_len": len(vh), "vl_len": len(vl), "vh_vl": (vh, vl), "url": su[:45] or au[:45]})

print(f"EBV rows: {len(ebv_abs)}, unique (VH,VL): {len(set(x['vh_vl'] for x in ebv_abs))}")
if ebv_abs:
    edf = pd.DataFrame(ebv_abs)
    for (ds, tn, tu), g in edf.groupby(["ds", "tn", "tu"]):
        print(f"  [{ds:10s}] uniq_ab={g['vh_vl'].nunique():3d} rows={len(g):3d} | {tu:8s} | {tn} | {g['url'].iloc[0]}")
print(f"CHIKV structural rows: {len(chik_abs)}, unique (VH,VL): {len(set(x['vh_vl'] for x in chik_abs))}")
if chik_abs:
    cdf = pd.DataFrame(chik_abs)
    for (ds, tn, tu), g in cdf.groupby(["ds", "tn", "tu"]):
        print(f"  [{ds:10s}] uniq_ab={g['vh_vl'].nunique():3d} rows={len(g):3d} | {tu:8s} | {tn} | {g['url'].iloc[0]}")

# 4. Also check CoV-AbDab HF csv (87MB) header
print("\n=== 4. Download w139700701/CoV-AbDab-260722 (paired COVID true negatives) ===")
try:
    p = hf_hub_download("w139700701/CoV-AbDab-260722", "CoV-AbDab_260722_original_bind_postprocess_addPyProteinRegionindex_Dropduplicates.csv", repo_type="dataset")
    shutil.copy2(p, "data/raw/covabdab_paired.csv")
    cov = pd.read_csv("data/raw/covabdab_paired.csv", nrows=5)
    print("  CoV-AbDab paired cols:", list(cov.columns)[:20])
    cov_cnt = sum(1 for _ in open("data/raw/covabdab_paired.csv", encoding="utf-8", errors="ignore")) - 1
    print(f"  Total lines: {cov_cnt}")
except Exception as e:
    print("  cov err:", e)
