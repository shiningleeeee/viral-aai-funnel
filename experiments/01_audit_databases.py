import re
import json
import pandas as pd
import pyarrow.parquet as pq
import requests

print("============================================================")
print("1. Inspecting NaturalAntibody ASD 2.0 (briney_asd.parquet)")
print("============================================================")
pf = pq.ParquetFile("data/raw/briney_asd.parquet")
print("Total rows:", pf.metadata.num_rows)
print("Schema:")
print(pf.schema_arrow)

# Read non-numbering columns first so memory stays small and super fast
cols = [c for c in pf.schema_arrow.names if c != "chains"]
print("\nReading metadata & affinity columns...")
t_meta = pq.read_table("data/raw/briney_asd.parquet", columns=["dataset", "confidence", "affinity_type", "affinity", "processed_measurement", "nanobody", "scfv", "metadata"])
df = t_meta.to_pandas()

print("\n--- Rows by upstream source (dataset) ---")
print(df["dataset"].value_counts(dropna=False).to_string())

print("\n--- Rows by confidence ---")
print(df["confidence"].value_counts(dropna=False).to_string())

print("\n--- Top 30 affinity_type ---")
print(df["affinity_type"].value_counts(dropna=False).head(30).to_string())

# Flatten metadata.target_name / target_uniprot / target_pdb
meta = df["metadata"]
t_name = meta.apply(lambda x: x.get("target_name") if isinstance(x, dict) else None).fillna("").astype(str)
t_uniprot = meta.apply(lambda x: x.get("target_uniprot") if isinstance(x, dict) else None).fillna("").astype(str)
t_pdb = meta.apply(lambda x: x.get("target_pdb") if isinstance(x, dict) else None).fillna("").astype(str)
df["target_name"] = t_name
df["target_uniprot"] = t_uniprot
df["target_pdb"] = t_pdb

# Now inspect sample of chains column
print("\n--- Sample chains entries (first 3 rows) ---")
t_ch_sample = pq.read_row_group_sample if False else pf.read_row_group(0, columns=["chains"]).slice(0, 3).to_pydict()["chains"]
for i, ch in enumerate(t_ch_sample):
    ab = ch.get("antibody_chains") if isinstance(ch, dict) else None
    tg = ch.get("target_chains") if isinstance(ch, dict) else None
    print(f"  Row {i}: ab_keys={ab if ab is None else [(k, len(v) if v else 0) for k,v in (ab.items() if isinstance(ab, dict) else ab)]} | tg_keys={tg if tg is None else [(k, len(v) if v else 0) for k,v in (tg.items() if isinstance(tg, dict) else tg)]}")

# Search targets in ASD 2.0
search_txt = t_name + " | " + t_uniprot + " | " + t_pdb
patterns = {
    "EBV (all)": r"epstein|herpesvirus 4|hhv-?4|\bebv\b|ebna|balf4|bxlf2|bkrf2|bllf1|bzlf2|P03188|P03231|P03212|P03211|P03200|P03205",
    "EBV gB (BALF4 / P03188)": r"(epstein|\bebv\b|hhv-?4).*(\bgb\b|glycoprotein b)|balf4|P03188",
    "EBV gH/gL (P03231/P03212)": r"(epstein|\bebv\b|hhv-?4).*(\bgh\b|\bgl\b|glycoprotein h|glycoprotein l)|bxlf2|bkrf2|P03231|P03212",
    "EBV EBNA1 (P03211)": r"ebna[-\s]?1|epstein.*nuclear antigen|P03211",
    "EBV gp350/gp42": r"gp350|gp42|bllf1|bzlf2|P03200|P03205",
    "Herpesviridae (HCMV/HSV/VZV/KSHV/PRV)": r"cytomegalovirus|hcmv|herpes simplex|\bhsv\b|varicella|vzv|kaposi|kshv|herpesvirus|pseudorabies",
    "CHIKV (all / Q8JUX5/F2YI10)": r"chikungunya|\bchikv\b|Q8JUX5|Q5XXP3|F2YI10",
    "Alphavirus (MAYV/RRV/VEEV/EEEV/WEEV/SINV)": r"alphavirus|chikungunya|mayaro|ross river|venezuelan equine|eastern equine|western equine|sindbis|o'nyong|semliki|barmah|getah|\bveev\b|\beeev\b|\bweev\b|\bmayv\b|\brrv\b|\bsinv\b",
    "Flavivirus (Dengue/Zika/WNV/YFV)": r"dengue|zika|west nile|yellow fever|japanese encephalitis|flavivirus|tick-borne encephalitis",
}

print("\n--- Target & Virus Family Hits in ASD 2.0 (all rows before seq filter) ---")
for lbl, pat in patterns.items():
    m = search_txt.str.contains(pat, case=False, regex=True)
    sub = df[m]
    ds_top = sub["dataset"].value_counts().head(5).to_dict()
    print(f"  {lbl:42s}: {len(sub):6d} rows | sources: {ds_top}")

print("\n--- Top EBV target_names in ASD 2.0 ---")
ebv_m = search_txt.str.contains(patterns["EBV (all)"], case=False, regex=True)
print(df.loc[ebv_m, "target_name"].value_counts().head(25).to_string())
print("\n--- EBV affinity samples ---")
print(df.loc[ebv_m, ["dataset", "target_name", "affinity_type", "affinity", "processed_measurement"]].drop_duplicates().head(20).to_string())

print("\n--- Top CHIKV target_names in ASD 2.0 ---")
chik_m = search_txt.str.contains(patterns["CHIKV (all / Q8JUX5/F2YI10)"], case=False, regex=True)
print(df.loc[chik_m, "target_name"].value_counts().head(25).to_string())
print("\n--- CHIKV affinity samples ---")
print(df.loc[chik_m, ["dataset", "target_name", "affinity_type", "affinity", "processed_measurement"]].drop_duplicates().head(20).to_string())

print("\n============================================================")
print("2. Inspecting peleke_sabdab.csv")
print("============================================================")
pk = pd.read_csv("data/raw/peleke_sabdab.csv", nrows=3)
print("Columns:", list(pk.columns))
pk_full = pd.read_csv("data/raw/peleke_sabdab.csv", low_memory=False)
print("Shape:", pk_full.shape)
print(pk_full.head(2).T.to_string())

print("\n============================================================")
print("3. Inspecting RosettaCommons/AbAgym")
print("============================================================")
agm = pd.read_parquet("data/raw/abagym_meta.parquet")
agn = pd.read_parquet("data/raw/abagym_nr.parquet")
print("AbAgym meta shape:", agm.shape, "cols:", list(agm.columns))
print(agm.head(10).to_string())
print("AbAgym nr shape:", agn.shape, "cols:", list(agn.columns))

print("\n============================================================")
print("4. Checking RCSB PDB Search API for EBV / CHIKV Ab entries (2025-2026)")
print("============================================================")
for label, term in [("EBV", "Epstein-Barr"), ("CHIKV", "Chikungunya")]:
    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "full_text", "parameters": {"value": f"{term} antibody Fab"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater", "value": "2026-01-01"}}
            ]
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 25}}
    }
    try:
        r = requests.post("https://search.rcsb.org/rcsbsearch/v2/query", json=q, timeout=15)
        if r.status_code == 200:
            hits = [x["identifier"] for x in r.json().get("result_set", [])]
            print(f"  {label} PDBs released >2026-01-01: {len(hits)} -> {hits}")
        else:
            print(f"  {label} status {r.status_code}")
    except Exception as e:
        print(f"  {label} err: {e}")
