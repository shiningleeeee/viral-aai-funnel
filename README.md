# viral-aai-funnel

**100% Open-Source, Pure-Script Two-Stage Viral Antibody–Antigen Screening Funnel**
*(Paired IgBert + ESM-2 650M → Boltz-2.2.1 & optional Chai-1 v2 3D Co-Folding)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)
[![Zero LLM API](https://img.shields.io/badge/LLM%20API-None%20(100%25%20Local)-2E7D32.svg)](#quick-start)
[![Figures: Pure SVG](https://img.shields.io/badge/Figures-Pure%20Vector%20SVG-orange.svg)](#figures-pure-vector-svg)
[![CI](https://github.com/shiningleeeee/viral-aai-funnel/actions/workflows/ci.yml/badge.svg)](.github/workflows/ci.yml)

> **中文速览**：本项目是一套**完全本地运行、零大模型/API 依赖**的病毒抗体–抗原两阶段筛选与 3D 表位定位流程，面向 **EBV**（`gB`、`gH/gL[/gp42]`、`gp42`、`gp350`、`EBNA1`）与 **CHIKV**（`E3-E2-E1`），也支持任意 `--custom_ag` 多链抗原。
> 1. **Stage-1（秒级序列初筛）**：真实配对 `IgBert` + `ESM-2 650M` 混合集成（`MultiSAAI-MC v3` + `CDR-DualEncoder v3`），自动输出跨靶点相对边际（`rel_margin_<target>`）以识别长芳香 CDR-H3 全局虚高抗体。
> 2. **Stage-2（3D 共折叠精排与表位定位）**：`Boltz-2.2.1`（支持同源三聚体共享实体、无抗体 apo 模板双模式、GFP 黏性哨兵、可选表位定位专用 `--add_nglycans` 共价糖基屏蔽）+ 可选 **`Chai-1 v2` 异构双模型**（自动复用 Boltz-2 配对 MSA，零调参 50/50 秩融合）。
> 3. **严格去泄露与科学诚实**：全流程在严格 C3 划分（`<40%` 抗原 / `<85%` 抗体）、100% 度平衡独立队列（`GRAND_52`）及 10,000× 配对 Bootstrap 下评测，**完整保留全部阴性结果与小样本 `p` 值**。全部 12 张基准图均为 `svg.fonttype="path"` **纯矢量 `.svg`**（零 `.png`）。

---

## Architecture

```mermaid
flowchart LR
    A["Input CSV<br/>(name, vh, vl)"] --> B["Stage 1: Sequence Filter<br/>Paired IgBert + ESM-2 650M<br/>+ rel_margin cross-target check"]
    B -->|"Top-K YAML<br/>(homooligomer [C,D,E],<br/>dual apo templates, GFP decoy)"| C["Stage 2a: Boltz-2.2.1<br/>4 samples x 75 steps<br/>24 GB VRAM safe"]
    B -->|"Optional FASTA"| D["Stage 2b: Chai-1 v2<br/>Reuses Boltz-2 paired MSAs<br/>(.csv -> .aligned.pqt)"]
    C -->|"Cached MSAs"| D
    C --> E["Protein-only Parser<br/>cross-chain ipTM, sym PAE,<br/>salt bridges, N-X-S/T hits, GFP flag"]
    D --> F["Chai-1 cross-chain ipTM<br/>& symmetric PAE/PDE"]
    E --> G["Ranked Output CSV<br/>(default: ab_ag_iptm_best<br/>or 50/50 dual panel-rank)"]
    F --> G
```

---

## Key Benchmark Findings (Honest Summary)

All `Stage-2` panels use **exact `1+ / 1−` degree balance** per antibody and **strict cross-interface `Ab (0,1) ↔ Ag (2..)` `ipTM`** (never naive global `ipTM`, which is inflated by `VH↔VL`). Full experimental provenance is archived in [docs/EXPERIMENT_LOGBOOK.md](docs/EXPERIMENT_LOGBOOK.md).

### Stage-1 Sequence Models (Leakage Audit & Strict C3)
- **Split-inflation trap**: Naive random split AUROC = `0.7929` vs strict C3 (`<40%` Ag / `<85%` Ab, degree-balanced) = `0.5767` (monomer controls `ab_only = ag_only = 0.5000`).
- **v3 Ensemble**: `MultiSAAI-MC v3` (`TestC3 = 0.6202`, `SAbC3 = 0.6505`) + `CDR-DualEncoder v3` (`TestC3 = 0.5920`, `SAbC3 = 0.6568`, `Core4 = 0.6258`, `AbSci chi3l2 [0% train id] = 0.9308`); `v3_hybrid (0.45 / 0.55)` achieves `TestC3 = 0.6035`, `SAbC3 = 0.6568`.
- **Sequence-only epitope specificity ceiling**: `Δ ≈ 0.000` on 230 unseen structures → 3D co-folding (Stage 2) is required for epitope localization and hard-negative ranking.

### Stage-2 3D Co-Folding: `Boltz-2.2.1` vs `Chai-1 v2` (`GRAND_52`, 10,000× Paired Bootstrap)
Identical cached paired MSAs, `3` recycles, `75` diffusion steps, `4` samples, `seed = 42`, `0 / 52` failures (peak `16.35 GB` VRAM at `1,024 aa`; `Chai-1` pure-MSA mode `use_esm_embeddings=False`).

| Benchmark Subset | `n` (`pos/neg`) | `Boltz-2 ipTM` | `Chai-1 ipTM` | `50/50 Dual Panel-Rank` `[95% CI]` | Two-sided `p` vs B2 |
|---|---:|---:|---:|---:|---:|
| `C1_24` (discovery cohort) | 24 (12/12) | `0.5556` | `0.5972` | **`0.6701`** `[0.430, 0.871]` | `0.299` |
| `NEW_28` (independent, 0 Ab overlap) | 28 (14/14) | **`0.7449`** | `0.5510` | `0.6964` `[0.462, 0.900]` | `0.658` |
| `GRAND_52` (pooled all 7 panels) | 52 (26/26) | `0.6509` | `0.5680` | **`0.6812`** `[0.522, 0.824]`* | `0.690` |
| `GRAND_POST_45` (post-cutoff + non-PDB) | 45 (19/26) | `0.6842` | `0.6518` | **`0.7206`** `[0.549, 0.875]` (`mean 0.7237`) | `0.577` |
| `NEW_POST_23` (indep. post + non-PDB) | 23 (9/14) | `0.7460` | `0.6587` | **`0.7738`** (pooled rank **`0.8095`**) | `0.597` |

*\*With exact-tie float rounding in CLI: `0.6820`. All pooled dual-model AUROC deltas are **not statistically significant** at `n = 23–52` (`p ≥ 0.30`).*

- **Uncorrelated negative hallucinations**: `Boltz-2 ↔ Chai-1` correlation is **`r = 0.421`** on true binders vs **`r = 0.137`** on hard negatives (`3.1×` gap). Calibration scales differ (`Boltz-2` mean `0.670 / 0.577` vs `Chai-1` `0.231 / 0.204`) — always compare via ranks.
- **Virus asymmetry**: `Chai-1` beat `Boltz-2` on **4/5 EBV panels** (`gB 0.750 vs 0.500`, `gH/gL* 1.000 vs 0.889`, `EBNA1 0.750 vs 0.500`, `gp350 0.760 vs 0.680`; EBV `n=38` dual panel-rank `0.7410`), while `Boltz-2` clearly led on **`CHIKV` E2\|E1 monomers** (`0.444/0.812 vs 0.333/0.375`) and `EBV_gp42` (`0.720 vs 0.480`).
- **Oligomer & apo-template rescues (`Boltz-2`)**:
  - `CHIKV (E2[0:265])₃` homotrimer (`C3b`, 100% post-cutoff): AUROC **`0.444/0.333 → 0.7778`**, rescuing symmetric `C/D/E` contacts for `9bhh` (`8/10`) and `9iw2` (`7/11`).
  - `EBV_gH|gL|gp42 + 5T1D` apo template (`C2`): rescued 2026 post-cutoff `9ivj` **`0/9 → 13/23 (F1 = 0.634, 4/4 models)`** (`gp42` + `5T1D` both required).
  - `EBV_gB + 3FVC` apo template (`C2`): AUROC **`0.500 → 0.688` (`post 0.875`)**; crown trimer `(D-III/IV)₃` rescued `7fbi_3A3` (`F1 = 0.476`) & `7fbi_3A5` (`0.522`); fusion trimer `(D-I)₃` nailed `8yy6_Fab5` (`F1 = 0.842`, 4/4 models).
- **3D `<5 Å` Epitope Complementarity (`19` PDB positives, exact same heavy-atom scorer, protein-only)**:
  - **`oracle-4 F1 ≥ 0.40`**: `Boltz-2` **`6/19 (31.6%)`** | `Chai-1` **`8/19 (42.1%)`** | **Dual Union `12/19 (63.2%)`** (**2×** `Boltz-2` alone; post-cutoff `2024–2026`: **`8/11 = 72.7%`**). `Chai-1` rescued **`4/4` `EBV_gp350` without explicit glycans** (incl. 2025 `9pf9 F1 = 0.531`) + `2/3` 2025 `CHIKV` monomers; `Boltz-2` rescued `gH/gL 8tnt` (`0.778`), `gp42_8tnn` (`0.432`), `gp42_8too` (`0.636`), `gp42_7yoyE` (`0.421`). With apo-template/trimer rescues: **`15/19 (78.9%)`** (`9/11 = 81.8%` post-cutoff).

### Honest Negative & Trade-Off Results (Do Not Ignore!)
1. **Default `1.0× GFP` subtraction HURT normal antibodies**: On independent `NEW_28` (`r = -0.160`), naive `ΔGFP_best` dropped `NEW_POST_23` from `0.746 → 0.627` (`p = 0.042`). Keep GFP strictly as a **multi-sample extreme-outlier flag** (`HIGH_STICKY` when `gfp_mean ≥ 0.55` or `gfp_frac_ge_060 ≥ 0.50`, ~7% of antibodies).
2. **`BSA (3V03)` large decoy failed**: `r = -0.147` vs GFP; degraded both `C1` (`0.556→0.472`) and `C2` (`0.540→0.420`). Abandoned.
3. **Explicit covalent `NAG` N-glycan shielding (`--add_nglycans`)**: Rescued **`3/4` `EBV_gp350` `<5 Å` epitopes** (`8sgn 0.00→0.56`, `8sic 0.14→0.52`, **2025 `9pf9` `0.00→0.39`**), **BUT dropped binary ranking AUROC** (`gp350: 0.680→0.480`, `gH/gL*: 0.889→0.667`). Use **protein-only** for ranking, `--add_nglycans` for 3D epitope mapping on hyper-glycosylated antigens.
4. **Biophysical interface features (`+salt_bridges`, `-gly_hit_85A`)**: Replicated across un-templated `C1_24` & `NEW_28` (`7/7` panels lifted/tied, macro `0.649→0.752`), **BUT** degraded on `CHIKV` trimer (`0.778→0.444`) & `gB_D34_tri` (`0.467→0.267`), and **did NOT replicate on `Chai-1` 3D coordinates** (`macro 0.491 / 0.479`). `dSASA` (`0.435`), `-clashes_26A`, and `apolar_frac` failed on `NEW_28`. Exposed strictly as auxiliary columns (`ab_ag_iptm_best` remains default sort).
5. **Intrinsically disordered segments (IDRs) & naked 20-mers**: Boltz-2 `ipTM` fails on disordered regions (e.g., `EBV_EBNA1_1_120`) and saturates on naked 20-mers (`0.89–0.97`). Match the exact recombinant construct length and rely on Stage-1 sequence scoring + `n_polar_35_mean` for IDRs.
6. **Naive few-shot fine-tuning causes catastrophic forgetting**: Target-only FT dropped `TestC3` by `-0.0341`. Use `src/finetune_fewshot.py` (`ab_clu85` grouped CV, L2-SP anti-forgetting) and wait until **`n_pos ≥ 5` per target**.

---

## Quick Start

### 1. Clone & Download Stage-1 Checkpoints
```bash
git clone https://github.com/shiningleeeee/viral-aai-funnel.git
cd viral-aai-funnel
# Download Stage-1 checkpoints (13 files, 152 MB tar.gz) from GitHub Releases:
gh release download weights -p viral-aai-funnel-checkpoints-v3.tar.gz
tar -xzf viral-aai-funnel-checkpoints-v3.tar.gz && rm viral-aai-funnel-checkpoints-v3.tar.gz
cd checkpoints && sha256sum -c SHA256SUMS.txt && cd ..
```
*(Or use Docker: `docker build -t viral-aai-funnel .`, pass `--build-arg INSTALL_CHAI1=1` for Chai-1.)*

### 2. Install Isolated Environments
```bash
bash scripts/setup_envs.sh              # Stage-1 (py312) + Boltz-2.2.1 (py311)
WITH_CHAI1=1 bash scripts/setup_envs.sh # + optional isolated Chai-1 v2 venv
```
*(Upstream public weights — `facebook/esm2_t33_650M_UR50D`, `Exscientia/IgBert`, `Boltz-2`, `Chai-1 v2` (~1.3 GB pure-MSA) — download automatically on first inference.)*

### 3. Inspect Built-In Reference Viral Targets (CPU, `<1s`, no `torch` needed)
```bash
python src/predict_v3.py --list_targets
```

### 4. Run End-to-End One-Click Screening
Prepare a CSV with columns `name,vh,vl` (see [examples/sample_antibodies.csv](examples/sample_antibodies.csv) containing 4 public RCSB PDB antibodies):
```bash
export STAGE1_PY=/path/to/envs/viral_aai_s1/bin/python
export BOLTZ_BIN=/path/to/envs/viral_aai_boltz/bin/boltz
export CHAI1_PY=/path/to/.venv_chai1/bin/python   # only needed with --with_chai1

bash scripts/run_pipeline.sh \
  --input examples/sample_antibodies.csv \
  --targets "EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer" \
  --out_dir runs/demo --top_k 10 --gfp_decoy --with_chai1
```
Pass `--dry_run` to preview every command without executing. See [examples/expected_workflow.md](examples/expected_workflow.md) for manual step-by-step commands, or `--custom_ag "CHAIN1|CHAIN2"` for arbitrary user antigens.

### 5. Safe Few-Shot Calibration (Once You Have Wet-Lab Data)
```bash
python src/finetune_fewshot.py --help
```

---

## Operational Decision Rules

| Scenario | Recommended Mode | Primary Metric |
|---|---|---|
| Binary binder screening (folded viral domains) | Protein-only `Boltz-2.2.1` (default) + optional `GFP` decoy | `ab_ag_iptm_best`, `ab_ag_iptm_mean`, `n_ge_060`, `min_sym_pae_best` |
| Dual-model hallucination filtering / EBV panels | Add `--with_chai1` (reuses Boltz-2 MSAs) | `dual_panel_rank_50_50` + `agreement_flag` |
| Quaternary flexible-loop epitopes (`gH/gL/gp42`) | `--dual_template` (un-templated + apo `5T1D`) | Inspect both poses (`8tnt` vs `9ivj`) |
| Hyper-glycosylated 3D epitope mapping (`gp350`) | `--add_nglycans` **and/or** `Chai-1 v2` | 3D contacts (do **not** rank binders with `+NAG` `ipTM`!) |
| Oligomeric crown / inter-protomer epitopes | `CHIKV_E2_AB_trimer`, `EBV_gB_D34_trimer`, `EBV_gB_D1_trimer` | Check all symmetric chains `C/D/E` |
| Disordered segments (`EBV_EBNA1_1_120`) | Exact truncated construct in Stage 1 | `hybrid_*`, `rel_margin_*`, `n_polar_35_mean` |

---

## Figures (Pure Vector `.svg`)

All 12 publication figures use `matplotlib` `svg.fonttype = "path"` (zero `.png` files, crisp at any zoom level):

![Biophysical Audit and Covalent N-Glycan Shielding](results/figures/fig11_glycan_and_physics.svg)

![Boltz-2 vs Chai-1 Heterogeneous Dual-Model Benchmark](results/figures/fig12_boltz2_vs_chai1_ensemble.svg)

<details>
<summary>All 12 pure-vector SVG figures in <code>results/figures/</code></summary>

1. [fig1_benchmark_ablation.svg](results/figures/fig1_benchmark_ablation.svg) — Split-inflation audit & strict C3 baselines
2. [fig2_ebv_chik_targets_and_epitopes.svg](results/figures/fig2_ebv_chik_targets_and_epitopes.svg) — EBV & CHIKV target coverage & native epitopes
3. [fig3_epitope_hotspot_profiles.svg](results/figures/fig3_epitope_hotspot_profiles.svg) — Residue-level epitope hotspot profiles
4. [fig4_v2_vs_v3_progression.svg](results/figures/fig4_v2_vs_v3_progression.svg) — Stage-1 v2 → v3 (true paired IgBert) progression
5. [fig5_stage1_vs_stage2_boltz2.svg](results/figures/fig5_stage1_vs_stage2_boltz2.svg) — Stage-1 sequence vs Stage-2 Boltz-2 3D co-folding
6. [fig6_loco_fewshot_overfitting.svg](results/figures/fig6_loco_fewshot_overfitting.svg) — 5-fold `ab_clu85` LOCO few-shot & forgetting audit
7. [fig7_boltz2_c1_vs_c2_templates.svg](results/figures/fig7_boltz2_c1_vs_c2_templates.svg) — Un-templated (C1) vs apo-templated (C2) + GFP decoys
8. [fig8_c3_ablation_and_trimer.svg](results/figures/fig8_c3_ablation_and_trimer.svg) — `gH/gL/gp42` decoupling, BSA negative result & CHIKV trimer
9. [fig9_grand52_bootstrap_audit.svg](results/figures/fig9_grand52_bootstrap_audit.svg) — Independent `NEW_28` & `GRAND_52` 10,000× paired bootstrap
10. [fig10_ebv_gb_domain_trimers.svg](results/figures/fig10_ebv_gb_domain_trimers.svg) — `EBV_gB` `(D-III/IV)₃` & `(D-I)₃` homotrimer scan
11. [fig11_glycan_and_physics.svg](results/figures/fig11_glycan_and_physics.svg) — Interface physics replication & covalent `+NAG` shielding
12. [fig12_boltz2_vs_chai1_ensemble.svg](results/figures/fig12_boltz2_vs_chai1_ensemble.svg) — `Boltz-2.2.1` vs `Chai-1 v2` dual-model benchmark & epitope union

</details>

---

## Repository Structure

```text
├── src/
│   ├── viral_aai/               # Production Python package
│   │   ├── predict_v3.py        # Unified CLI: Stage-1, Boltz-2 emit/parse, Chai-1 emit, dual fusion
│   │   ├── run_chai1.py         # Chai-1 v2 runner (Boltz MSA reuse, pandas 3.x patch, OOM fallback)
│   │   ├── finetune_fewshot.py  # Clonotype-grouped (ab_clu85) safe few-shot CLI
│   │   ├── features.py          # CDR annotation & biophysical descriptors
│   │   └── models_v3.py         # MultiSAAI-MC v3 & CDR-DualEncoder v3
│   └── {predict_v3,run_chai1,finetune_fewshot}.py  # Backward-compatible CLI shims
├── experiments/                 # 29 reproducible numbered benchmark & plotting scripts (01..26b)
├── scripts/                     # setup_envs.sh, run_pipeline.sh, check_release.py
├── templates/                   # 4 clean antibody-free apo mmCIF templates (3FVC, 5T1D, 3N42, 1EMA)
├── data/processed/              # Frozen leakage-free benchmark parquets & reference_viral_antigens.json
├── checkpoints/                 # 13 active v3 .pt weights (<=14 MB each) + SHA256SUMS.txt
├── results/
│   ├── figures/                 # 12 pure-vector .svg figures (0 PNGs)
│   └── tables/                  # Verified benchmark CSV & JSON outputs
├── examples/                    # Public RCSB PDB example CSV & walkthrough
├── requirements/                # Portable specs + verbatim RTX 4090 pip freeze snapshots
├── tests/                       # 14 automated unit & regression tests (unittest / pytest)
├── docs/EXPERIMENT_LOGBOOK.md   # Full archival technical logbook
├── Dockerfile                   # Dual-env CUDA container (optional Chai-1 build arg)
└── .github/workflows/ci.yml     # Automated syntax, test, SVG-only & hygiene CI
```

---

## Development & Pre-Push Verification
```bash
python -m unittest discover -s tests -v    # or: pytest -v
python scripts/check_release.py            # SVG XML, 0 PNGs, <95 MB, zero hardcoded paths/secrets
```

## License & Upstream Models
Repository code is released under the [MIT License](LICENSE). Please also respect the upstream licenses and citations of:
- **ESM-2** (`facebook/esm2_t33_650M_UR50D`) — MIT License
- **IgBert** (`Exscientia/IgBert`) — Apache-2.0 License
- **Boltz-2** (`boltz==2.2.1`) — MIT License
- **Chai-1** (`chai_lab==0.6.1`, optional) — Apache-2.0 License
- **Public datasets**: SAbDab, AbSci, AbBD, UniProt, RCSB PDB.

> **Disclaimer**: Research software for antibody candidate prioritization and structural hypothesis generation. Binary probability thresholds / PPV must be calibrated against your own experimental assay (ELISA / SPR / BLI) before wet-lab decision-making.
