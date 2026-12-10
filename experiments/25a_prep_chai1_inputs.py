"""
Convert 100% cached Boltz-2 .csv MSAs for ALL GRAND_52 complexes (C1_24 + NEW_28)
into Chai-1 .aligned.pqt files + FASTA files, preserving strict intra-Ab (VH<->VL)
and intra-Ag (gH<->gL, E2<->E1) pairing keys with zero cross-group collision!
"""
import json, sys, time
from pathlib import Path
import pandas as pd

from chai_lab.data.parsing.msas.aligned_pqt import expected_basename, parse_aligned_pqt_to_msa_context

BASE = Path("chai1_bench")
MDIR = BASE / "msas"
FDIR = BASE / "fastas"
MDIR.mkdir(parents=True, exist_ok=True)
FDIR.mkdir(parents=True, exist_ok=True)

def read_query_seq(csv_path: Path) -> str:
    with open(csv_path) as f:
        f.readline()
        return f.readline().strip().split(",")[1].strip().upper()

def convert_csv_to_pqt(csv_path: Path, pair_prefix: str | None, max_unpaired: int = 8192) -> Path:
    df = pd.read_csv(csv_path)
    qseq = str(df.iloc[0]["sequence"]).strip().upper()
    out_p = MDIR / expected_basename(qseq)
    if out_p.exists():
        return out_p
    # Row 0 is query
    seqs = [qseq]
    srcs = ["query"]
    pkeys = [""]
    comms = ["query"]
    # Keep all paired rows (key > 0), cap unpaired (key <= 0) to keep parquet fast & clean
    n_unp = 0
    for row in df.iloc[1:].itertuples(index=False):
        k = int(row.key)
        s = str(row.sequence).strip()
        if not s:
            continue
        if k > 0 and pair_prefix is not None:
            seqs.append(s)
            srcs.append("uniprot")
            pkeys.append(f"{pair_prefix}_{k}")
            comms.append("")
        else:
            if n_unp >= max_unpaired:
                continue
            n_unp += 1
            seqs.append(s)
            srcs.append("uniref90" if n_unp <= 4096 else "bfd_uniclust")
            pkeys.append("")
            comms.append("")
    out_df = pd.DataFrame({
        "sequence": pd.Series(seqs, dtype="string"),
        "source_database": pd.Series(srcs, dtype="string"),
        "pairing_key": pd.Series(pkeys, dtype="string"),
        "comment": pd.Series(comms, dtype="string"),
    })
    out_df.to_parquet(out_p, index=False)
    return out_p

def main():
    t0 = time.time()
    g52 = pd.read_csv("results/boltz2_grand52.csv")
    ec = pd.read_parquet("data/processed/ebv_chik_pos.parquet")
    refs = json.loads(Path("data/processed/reference_viral_antigens.json").read_text())

    # Index C1/C2 and C3c MSA CSVs
    c2_msa = Path("boltz_c2/reused_msa").resolve()
    c3c_msa = Path("boltz_c3c_expand/msa").resolve()
    ab_msa = {}
    for hp in sorted(c2_msa.glob("ab_*_vh_*.csv")):
        pr = hp.name.split("_vh_")[0]
        lp = list(c2_msa.glob(f"{pr}_vl_*.csv"))[0]
        ab_msa[(read_query_seq(hp), read_query_seq(lp))] = (hp, lp)
    for hp in sorted(c3c_msa.glob("*_vh.csv")):
        lp = Path(str(hp).replace("_vh.csv", "_vl.csv"))
        if lp.exists():
            ab_msa[(read_query_seq(hp), read_query_seq(lp))] = (hp, lp)

    ag_msa = {}
    for ap in list(c2_msa.glob("ag_*.csv")) + list(c2_msa.glob("new_*.csv")) + list(c3c_msa.glob("gp350_*.csv")):
        ag_msa[read_query_seq(ap)] = ap

    # Also check original C1 YAMLs or manifest for exact ab_key -> (vh, vl) mapping
    ab_key_to_rec = {}
    for mf in ["boltz_bench/manifest.csv", "boltz_c3c_expand/manifest.csv"]:
        mp = Path(mf)
        if mp.exists():
            mdf = pd.read_csv(mp, dtype=str)
            print(f"Loaded {mf}: {len(mdf)} rows, cols={list(mdf.columns)[:8]}")

    # Inspect exact sequences from existing Boltz-2 YAMLs/CIFs using grand52_dsasa_tap_glycan.csv job_id!
    phy = pd.read_csv("results/grand52_dsasa_tap_glycan.csv")
    c1_y = Path("boltz_bench/yamls")
    c3c_y = Path("boltz_c3c_expand/yamls")
    import yaml

    def find_yaml(cohort, job_id):
        if cohort == "C1_24":
            cands = list(c1_y.glob(f"{job_id}.yaml"))
        else:
            cands = list(c3c_y.glob(f"{job_id}.yaml"))
        if not cands:
            cands = list(Path("boltz_bench").rglob(f"{job_id}.yaml")) + list(Path("boltz_c3c_expand").rglob(f"{job_id}.yaml"))
        assert len(cands) >= 1, f"Missing YAML for {cohort} {job_id}"
        return cands[0]

    # Map unique Ab pairs and Ag groups to distinct pairing prefixes
    ab_prefix_map = {}
    ag_prefix_map = {
        "EBV_gHgL": "ag_ghgl",
        "CHIKV_E2E1": "ag_chike2e1",
        "CHIKV_E2E1_lit": "ag_chike2e1",
    }
    converted = set()
    rows = []
    for r in phy.itertuples(index=False):
        yp = find_yaml(r.cohort, r.job_id)
        yd = yaml.safe_load(yp.read_text())
        prots = [item["protein"] for item in yd["sequences"] if "protein" in item]
        vh = prots[0]["sequence"].strip().upper()
        vl = prots[1]["sequence"].strip().upper()
        ags = [p["sequence"].strip().upper() for p in prots[2:]]

        # Convert Ab VH/VL MSA with shared antibody-specific prefix
        assert (vh, vl) in ab_msa, f"Missing Ab MSA for {r.ab_key} ({len(vh)},{len(vl)})"
        if (vh, vl) not in ab_prefix_map:
            ab_prefix_map[(vh, vl)] = f"ab{len(ab_prefix_map):02d}"
        apref = ab_prefix_map[(vh, vl)]
        hp, lp = ab_msa[(vh, vl)]
        converted.add(convert_csv_to_pqt(hp, apref))
        converted.add(convert_csv_to_pqt(lp, apref))

        # Convert Ag MSA(s)
        gpref = ag_prefix_map.get(r.panel, None)
        for aseq in ags:
            if aseq not in ag_msa:
                # fallback: check YAML's own msa path
                raise KeyError(f"Missing Ag MSA for {r.panel} len={len(aseq)}")
            converted.add(convert_csv_to_pqt(ag_msa[aseq], gpref))

        # Write Chai-1 FASTA
        fp = FDIR / f"{r.job_id}.fasta"
        flines = [
            f">protein|name=VH", vh,
            f">protein|name=VL", vl,
        ]
        for gi, aseq in enumerate(ags):
            flines += [f">protein|name=Ag{gi}", aseq]
        fp.write_text("\n".join(flines) + "\n")
        tot_len = len(vh) + len(vl) + sum(len(x) for x in ags)
        rows.append({
            "cohort": r.cohort, "panel": r.panel, "ab_key": r.ab_key, "job_id": r.job_id,
            "cutoff_status": r.cutoff_status, "label": int(r.label),
            "n_ag": len(ags), "vh_len": len(vh), "vl_len": len(vl),
            "ag_lens": "|".join(str(len(x)) for x in ags), "tot_len": tot_len,
            "fasta": str(fp.resolve()),
        })

    mdf = pd.DataFrame(rows)
    mdf.to_csv(BASE / "manifest.csv", index=False)
    print(f"Wrote {len(mdf)} FASTAs and {len(converted)} unique .aligned.pqt files in {time.time()-t0:.1f}s")
    print(f"tot_len min={mdf['tot_len'].min()} max={mdf['tot_len'].max()} median={mdf['tot_len'].median():.0f}")

    # Validate ALL .aligned.pqt files using Chai-1's strict Pandera validator!
    t1 = time.time()
    n_tok_ok = 0
    for pp in sorted(converted):
        ctx = parse_aligned_pqt_to_msa_context(pp)
        assert ctx.tokens.shape[0] >= 1 and ctx.tokens.shape[1] >= 50
        n_tok_ok += 1
    print(f"STRICT VALIDATION PASSED on ALL {n_tok_ok}/{len(converted)} .aligned.pqt files in {time.time()-t1:.1f}s!")
    # Sample verification
    p0 = sorted(converted)[0]
    ctx0 = parse_aligned_pqt_to_msa_context(p0)
    print(f"Sample {p0.name}: tokens={tuple(ctx0.tokens.shape)}, paired_rows={(ctx0.pairing_key_hash[:,0] != -1).sum().item()}")

if __name__ == "__main__":
    main()
