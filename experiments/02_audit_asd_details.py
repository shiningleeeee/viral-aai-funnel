import re
import pandas as pd
import pyarrow.parquet as pq
from collections import Counter

print("=== 1. Inspecting ASD 2.0 by dataset (non-buzz) ===")
pf = pq.ParquetFile("data/raw/briney_asd.parquet")

stats = {}
ebv_rows = []
chik_rows = []
herpes_names = Counter()
alpha_names = Counter()
flavi_names = Counter()

re_ebv = re.compile(r"ebvb9|ebva8|ebvg|epstein|herpesvirus 4|hhv-?4|\bebv\b|ebna|balf4|bxlf2|bkrf2|bllf1|bzlf2|P03188|P03231|P03212|P03211|P03200|P03205", re.I)
re_chik = re.compile(r"chik|Q8JUX5|Q5XXP3|F2YI10", re.I)
re_herpes = re.compile(r"hcmv|hhv[1-8]|vzvd|hv1|hv2|cytomegalovirus|herpes|ebvb9|ebva8|ebvg|varicella|kaposi|kshv|pseudorabies|suhv|bohv|eqhv|mcmv|rhcmv|_(hsv|cmv)", re.I)
re_alpha = re.compile(r"chik|pols_(veev|eeev|weev|sind|rrv|rrvn|sfv|mayv|onnv|bfv|getv|midv|nduv|unav|aurv|sylv)|alphavirus|mayaro|ross river|equine encephalitis|sindbis|semliki|o'nyong|barmah|togavir", re.I)
re_flavi = re.compile(r"polg_(den|zik|wnv|yfv|jev|tbev)|dengue|zika|west nile|yellow fever|japanese encephalitis|flavivirus|tick-borne", re.I)

for rg_idx in range(pf.num_row_groups):
    tbl = pf.read_row_group(rg_idx, columns=["dataset", "confidence", "affinity_type", "affinity", "processed_measurement", "nanobody", "scfv", "metadata", "chains"])
    ds_col = tbl["dataset"].to_pylist()
    at_col = tbl["affinity_type"].to_pylist()
    af_col = tbl["affinity"].to_pylist()
    pm_col = tbl["processed_measurement"].to_pylist()
    meta_col = tbl["metadata"].to_pylist()
    ch_col = tbl["chains"].to_pylist()

    for ds, at, af, pm, m, ch in zip(ds_col, at_col, af_col, pm_col, meta_col, ch_col):
        if ds == "buzz":
            continue
        ab_map = dict(ch["antibody_chains"]) if (ch and ch.get("antibody_chains")) else {}
        tg_map = dict(ch["target_chains"]) if (ch and ch.get("target_chains")) else {}
        vh = (ab_map.get("heavy") or "").strip()
        vl = (ab_map.get("light") or "").strip()
        tg = (tg_map.get("full") or "").strip()
        if vh.lower() == "nan": vh = ""
        if vl.lower() == "nan": vl = ""
        if tg.lower() == "nan": tg = ""

        st = stats.setdefault(ds, {"total": 0, "has_hl": 0, "has_hlt": 0, "af_samples": Counter(), "uniq_targets": set()})
        st["total"] += 1
        if len(vh) >= 70 and len(vl) >= 70:
            st["has_hl"] += 1
            if len(tg) >= 15:
                st["has_hlt"] += 1
                st["uniq_targets"].add(tg[:60] + f"_{len(tg)}")
        if len(st["af_samples"]) < 8:
            st["af_samples"][f"{at}={str(af)[:15]}(pm:{str(pm)[:12]})"] += 1

        tname = (m.get("target_name") or "") if m else ""
        tuni = (m.get("target_uniprot") or "") if m else ""
        tpdb = (m.get("target_pdb") or "") if m else ""
        s = f"{tname} | {tuni} | {tpdb}"

        if len(vh) >= 70 and len(vl) >= 70:
            if re_ebv.search(s):
                ebv_rows.append((ds, tname, tuni, len(vh), len(vl), len(tg), at, str(af), str(pm), vh[:20], vl[:20], tg[:25], m.get("source_url","") if m else ""))
            if re_chik.search(s):
                chik_rows.append((ds, tname, tuni, len(vh), len(vl), len(tg), at, str(af), str(pm), vh[:20], vl[:20], tg[:25], m.get("source_url","") if m else ""))
            if re_herpes.search(s):
                herpes_names[(ds, tname[:45])] += 1
            if re_alpha.search(s):
                alpha_names[(ds, tname[:45])] += 1
            if re_flavi.search(s):
                flavi_names[(ds, tname[:45])] += 1

print(f"{'Dataset':25s} {'Total':>8s} {'HasHL':>8s} {'HasHLT':>8s} {'UniqTg':>7s}  Sample affinity")
for ds, st in sorted(stats.items(), key=lambda x: -x[1]["has_hlt"]):
    samp = ", ".join(list(st["af_samples"].keys())[:3])
    print(f"{ds:25s} {st['total']:8d} {st['has_hl']:8d} {st['has_hlt']:8d} {len(st['uniq_targets']):7d}  {samp[:75]}")

print("\n=== Check bool/negative values in covid-19, hiv, patents, literature, abbd, alphaseq ===")
t_small = pq.read_table("data/raw/briney_asd.parquet", columns=["dataset", "affinity_type", "affinity", "processed_measurement"]).to_pandas()
for ds in ["hiv", "covid-19", "patents", "literature", "structures-antibodies", "genbank", "biomap", "skempiv2", "ab-bind", "absci", "abbd", "alphaseq"]:
    sub = t_small[t_small["dataset"] == ds]
    print(f"  [{ds}] n={len(sub)}, types={sub['affinity_type'].value_counts().to_dict()}")
    if "bool" in sub["affinity_type"].values:
        print("     bool affinity:", sub[sub["affinity_type"]=="bool"]["affinity"].value_counts(dropna=False).head(8).to_dict())
    else:
        vals = pd.to_numeric(sub["processed_measurement"], errors="coerce")
        print(f"     numeric processed_measurement: non-null={vals.notna().sum()}, min={vals.min()}, q25={vals.quantile(0.25)}, med={vals.median()}, q75={vals.quantile(0.75)}, max={vals.max()}")
        print("     raw affinity top5:", sub["affinity"].value_counts(dropna=False).head(5).to_dict())

print(f"\n=== Paired H+L EBV rows in ASD 2.0: {len(ebv_rows)} ===")
edf = pd.DataFrame(ebv_rows, columns=["ds","tname","tuni","lvh","lvl","ltg","at","af","pm","vh20","vl20","tg25","url"])
if len(edf):
    print(edf.groupby(["ds","tname","tuni","ltg","af"]).size().reset_index(name="n").sort_values("n", ascending=False).to_string(index=False))

print(f"\n=== Paired H+L CHIKV rows in ASD 2.0: {len(chik_rows)} ===")
cdf = pd.DataFrame(chik_rows, columns=["ds","tname","tuni","lvh","lvl","ltg","at","af","pm","vh20","vl20","tg25","url"])
if len(cdf):
    print(cdf.groupby(["ds","tname","tuni","ltg","af"]).size().reset_index(name="n").sort_values("n", ascending=False).to_string(index=False))

print(f"\n=== Paired H+L Herpesviridae in ASD 2.0: total={sum(herpes_names.values())} ===")
for (ds, tn), cnt in herpes_names.most_common(25):
    print(f"  {cnt:4d}  [{ds}] {tn}")

print(f"\n=== Paired H+L Alphavirus in ASD 2.0: total={sum(alpha_names.values())} ===")
for (ds, tn), cnt in alpha_names.most_common(25):
    print(f"  {cnt:4d}  [{ds}] {tn}")

print(f"\n=== Paired H+L Flavivirus in ASD 2.0: total={sum(flavi_names.values())} ===")
for (ds, tn), cnt in flavi_names.most_common(20):
    print(f"  {cnt:4d}  [{ds}] {tn}")

print("\n=== Check peleke_sabdab coverage of EBV & CHIKV PDBs from SAbDab 2026 ===")
pk = pd.read_csv("data/raw/peleke_sabdab.csv", usecols=["pdb_id","h_chain_id","l_chain_id","antigen_ids"])
pk_pdbs = set(pk["pdb_id"].astype(str).str.lower())
ebv_pdbs = ['5t1d','5w0k','6c5v','7d5z','7fbi','7s07','7s1b','7yoy','7yp1','7yp2','8khr','8sgn','8sic','8sm1','8tnn','8tnt','8too','8yy6','9ivj','9pf9','9yka']
chik_pdbs = ['5any','6w09','7cvy','7cvz','7cw0','7cw2','7cw3','8dww','8dwx','8dwy','9bbn','9bhh','9iw2']
print("  EBV in peleke:", [p for p in ebv_pdbs if p in pk_pdbs])
print("  EBV MISSING from peleke:", [p for p in ebv_pdbs if p not in pk_pdbs])
print("  CHIKV in peleke:", [p for p in chik_pdbs if p in pk_pdbs])
print("  CHIKV MISSING from peleke:", [p for p in chik_pdbs if p not in pk_pdbs])
