# Two-Stage Antibody–Antigen Interaction (AAI) Screening Pipeline (EBV & CHIKV)

Strict leakage-free benchmark and production screening funnel combining:
- **Stage 1 (Sequence, fast high-throughput)**: TRUE paired `Exscientia/IgBert` (`[CLS] VH [SEP] VL [SEP]`, `token_type_ids=True`) + `facebook/esm2_t33_650M_UR50D` hybrid ensemble (`0.45 * MultiSAAI-MC v3` + `0.55 * CDR-DualEncoder v3`).
- **Stage 2 (3D Co-Folding Verification)**: `Boltz-2.2.1` multi-subunit co-folding with **strict cross-interface `Ab<->Ag pair_chains_iptm`** (excluding intra-Fab `VH-VL` & intra-antigen `Ag-Ag` blocks), **antibody-free apo PDB templates**, and **universal GFP (`1EMA`, 221 aa) decoy `ΔipTM` anti-hallucination calibration**.

## Target Reference Antigens (`data/processed/reference_viral_antigens.json`)
| Key | UniProt | Ectodomain / Chains | Length |
|---|---|---|---|
| `EBV_gB` | `P03188` | 22–732 | 711 aa |
| `EBV_gH_gL` | `P03231` \| `P03212` | 19–682 \| 23–137 | 664 \| 115 aa |
| `EBV_gH_gL_gp42` | `P03231` \| `P03212` \| `P03205` | 19–682 \| 23–137 \| 34–223 | 664 \| 115 \| 190 aa |
| `EBV_gp350` | `P03200` | 1–425 (folded RBD) | 425 aa |
| `EBV_EBNA1_noGAr` | `P03211` | 1–89 \| 326–641 (GAr 90–325 removed) | 405 aa |
| `EBV_EBNA1_DBD` | `P03211` | 452–607 | 156 aa |
| `CHIKV_E3_E2_E1` | `Q8JUX5` | 262–325 \| 326–692 \| 810–1224 | 64 \| 367 \| 415 aa |
| `CHIKV_E2_E1` | `Q8JUX5` | 326–692 \| 810–1224 | 367 \| 415 aa |

## Key Verified Results (Zero-Leakage Benchmarks)

### 1. Stage-1 Sequence Models (Frozen Strict C3 `<40%` Ag & `<85%` Ab, 100% Degree-Balanced)
- Split-inflation audit: naive random split `0.7929` vs strict C3 `0.5767` (`+0.216` leakage inflation). Monomer controls `ab_only = 0.5000`, `ag_only = 0.5000`.
- `v3_dual_paired_igb_cdr_exp` (5-seed, `checkpoints/v3_dual_cdr_exp_seed*.pt`): `TestC3 = 0.5920` (`no_pept 0.5916`), `SAbC3 = 0.6568`, `Core4 = 0.6258`, **`AbSci chi3l2 (0% train id) = 0.9308`**.
- `v3_msmc_fam_full_3seed` (`checkpoints/v3_msmc_fam_full_seed*.pt`): **`TestC3 = 0.6202` (`no_pept 0.6233`)**, `SAbC3 = 0.6505`, `ECEp = 0.6269`.
- `v3_hybrid_ensemble` (`0.45 msmc + 0.55 dual`, tuned strictly on `val_bal = 0.6158`): `TestC3 = 0.6035`, `SAbC3 = 0.6568`, `Core4 = 0.6293`, `chi3l2 = 0.8489`.
- **Sequence-only epitope specificity ceiling**: on 230 unseen structures (even with 1,828 same-Ag non-overlapping epitope pairs), matched vs wrong-Ab epitope AUROC `Δ ≈ 0.000` (`0.6650 vs 0.6662` SAbDab C3; `0.6269 vs 0.6267` EBV/CHIKV) — hence **Stage-2 3D co-folding is required** for antibody-specific epitope mapping.

### 2. Strict 5-Fold Clonotype-Grouped (`ab_clu85`) Few-Shot Overfitting Audit (`results/loco_fewshot_results.json`)
| Strategy | `TestC3` (`ΔC3`) | `Core4 BG200` | `All6 BG200` | `XVir Spec.` | `EBV_gB (n=4)` | `EBV_gH/gL (n=13)` |
|---|---:|---:|---:|---:|---:|---:|
| `zero_shot_dual` | `0.5920` (`+0.0000`) | `0.6258` | `0.5814` | `0.5610` | `0.4750` | `0.5477` |
| `proto_max_cos` (0-param) | — | `0.6195` | `0.6248` | `0.6038` | `0.5237` | `0.4846` |
| `l2_linear_probe` (`C=0.02`) | — | `0.6349` | **`0.6521`** | **`0.6545`** | `0.4937` | `0.4623` |
| `naive_target_only` | `0.5578` (**`-0.0341`**) | `0.6361` | `0.6332` | `0.6217` | `0.5837` | `0.4727` |
| `replay_dual_w5` | **`0.5877`** (`-0.0043`) | `0.6252` | `0.6119` | `0.6023` | `0.5200` | `0.4542` |
| `replay_dual_head_only` | `0.5853` (`-0.0067`) | **`0.6392`** | `0.6230` | `0.6065` | `0.5513` | `0.5119` |

- Production replay checkpoints (`checkpoints/v3_prod_dual_seed{42..402}.pt`, trained with all 46 public EBV/CHIKV antibodies via `replay_dual_head_only`): retain general **`TestC3 = 0.5890`** (`Δ = -0.0030`).
- **Caveat**: `EBV_gH/gL` drops slightly across all few-shot strategies (`0.5477 → 0.45–0.51`) because its 12 clonotypes target diverse non-overlapping epitopes.

### 3. Stage-2 Boltz-2.2.1 Co-Folding: C1 (Un-templated, 24/24) vs C2 (Apo Templates + Complete 3-Chain + 4 Samples, 32/32) + Universal GFP (`1EMA`) Decoy `ΔipTM`
Clean antibody-free apo templates (`boltz_c2/templates/`): `ebv_gb_3fvc_apo.cif` (`3FVC` A), `ebv_ghglgp42_5t1d_apo.cif` (`5T1D` A/B/C with H/L deleted), `chikv_e3e2e1_3n42_apo.cif` (`3N42` A/B/F→A/B/C), `decoy_gfp_1ema_apo.cif` (`1EMA` A, 221 aa).

- **Sticky-Ab exposure by GFP decoy (~23s/Ab)**: `8yy6_Fab5` (`0.8792`, #1) and `9iw2_C37` (`0.7667`, #2) vs normal Abs (`0.227–0.441`).
- **Zero-parameter `ΔipTM = ipTM(target) - ipTM(GFP)` AUROC gains** (note: small pilot panel `n=4..8` per target):
  - `EBV_gB` (`n=8`): C1 raw `0.500 → ΔGFP 0.625` (post `0.625 → 0.750`); C2 (+`3FVC`) raw **`0.688` (post `0.875`)**, `ΔGFP 0.562` (rigid template scale compression).
  - `EBV_gH/gL(/gp42)` (`n=6`, 100% post-cutoff): C1 `0.889 →` **`ΔGFP 1.000`**; C2 (+`gp42` + `5T1D`) `0.667 →` **`ΔGFP 1.000`** (both best & mean), and **`9ivj_2026` `<5 Å` epitope jumped `0/9 (F1=0.000) → 13/23 (F1=0.634)`** across 4/4 models!
  - `CHIKV_E2E1(/E3)` (`n=6`, 100% post-cutoff): C1 `0.444 → 0.444`; C2 `0.333 → ΔGFP_mean 0.556` (still limited by missing homotrimer `(E3-E2-E1)_3`).
  - `EBV_EBNA1` (`n=4`, C1): `0.500 →` **`ΔGFP 1.000`**.
  - **Overall C1 (n=24)**: raw `0.5556 →` **`ΔGFP 0.6944`** (`POST_22: 0.6333 → 0.7500`; macro-4 `0.5833 → 0.7673`).
  - **Overall C2 + EBNA1_C1 (n=24)**: raw `0.5139 →` **`ΔGFP_mean 0.6875`** (`POST_22: 0.5833 → 0.7667`; macro-4 `0.5469 → 0.7795`).
  - **Two-Stage 50/50 rank blend (`v3_hybrid + C1 ΔGFP`, 0 tuned weights)**: `ALL_24 = 0.6979`, **`POST_22 = 0.7958`**.
  - *Note on VRAM*: 6× `EBV_gH|gL|gp42` (`1,187–1,205 aa`) + `CHIKV pos_9bhh` (`1,088 aa`) ran 100% untrimmed on 24 GB RTX 4090 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --num_subsampled_msa 256 --max_parallel_samples 1`.

## Quick-Start CLI Commands
```bash
# Activate Stage-1 env
PY=${STAGE1_PY:-python}
BOLTZ=${BOLTZ_BIN:-boltz}

# 1) Stage-1 scoring (production weights) + emit Top-20 Boltz-2 YAMLs (soft apo templates + GFP decoys)
$PY src/predict_v3.py \
  --input candidates.csv --use_prod \
  --targets EBV_gB EBV_gH_gL_gp42 EBV_EBNA1_DBD CHIKV_E3_E2_E1 \
  --out results/stage1_scores.csv \
  --emit_boltz_dir boltz_top20 --top_k 20 --emit_decoy_gfp
# Tip: pass --no_templates for un-templated C1 mode, or --template_force for rigid 2.5A template (e.g., EBV_gB).

# 2) Stage-2 Boltz-2.2.1 co-folding (RTX 4090 24 GB safe up to ~1,205 aa)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $BOLTZ predict boltz_top20 --out_dir boltz_top20_out \
  --use_msa_server --model boltz2 --no_kernels \
  --recycling_steps 3 --sampling_steps 75 --diffusion_samples 4 \
  --max_parallel_samples 1 --num_subsampled_msa 256 --seed 42

# 3) Parse strict Ab<->Ag ipTM + GFP decoy ΔipTM + HIGH_STICKY warning flags
$PY src/predict_v3.py --parse_boltz_dir boltz_top20_out --out results/stage2_ranked.csv
```

## Directory Layout
- `src/` — numbered pipeline scripts (`04`–`15`) + production CLI `predict_v3.py`
- `checkpoints/` — v2/v3 zero-shot weights + `v3_prod_dual_seed{42..402}.pt`
- `data/processed/` — frozen leakage-free evaluation splits & reference antigen JSON
- `boltz_c2/templates/` — verified antibody-free apo mmCIF templates (`3FVC`, `5T1D`, `3N42`, `1EMA`)
- `results/` — JSON/CSV audit tables + publication figures `fig1`–`fig7`
- `ab_ag_release.tar.gz` — lightweight portable archive of all items above (excludes multi-GB raw downloads, FP16 caches, & Boltz `.cif` outputs)

---

### 4. Addendum: Mechanistic Ablations (`C3a`/`C3b`) & Grand `n = 52` Independent Bootstrap Audit (`C3c`)

- **CPU 3D Physics Audit (`src/16_audit_3d_physics.py`, `results/boltz_3d_physics_audit.csv`)**:
  - Cross-interface symmetric `min_sym_pae` / `top10_pae` matched or beat raw `ipTM` on C1 (`0.583 / 0.576` vs `0.556`).
  - Raw `<3.5 Å` N/O polar contact counts gave an **anti-signal** (`AUROC ≈ 0.28–0.29`), indicating hallucinated interfaces over-pack non-specific polar contacts.
- **Decoupling `gp42` Subunit vs `5T1D` Template (`C3a`, `src/17_run_c3_decouple_and_bsa.py`, `fig8`)**:
  - `EBV_gH|gL` no tpl (C1): `8tnt` `14/14 (F1=0.778)`, `9ivj` `0/9 (0.000)`, `ipDE=1.72`.
  - `EBV_gH|gL|gp42` no tpl (C3a): `8tnt` **`14/14 (F1=0.757, 3/4 models)`**, `9ivj` `0/23` (`m3: 3/23, 0.12`), `ipDE=2.00`.
  - `EBV_gH|gL|gp42` + `5T1D` apo tpl (C2): `8tnt` `m3 11/14 (0.595)`, `9ivj` **`13/23 (F1=0.634, 4/4 models)`**, `ipDE=3.60`.
  - **Takeaway**: Both `gp42` AND the antibody-free `5T1D` template were required for `9ivj`'s flexible-loop quaternary bridge; running **dual-mode (un-templated + apo-templated)** captures both `8tnt` and `9ivj`.
- **Large Decoy `BSA (3V03, 581 aa)` Negative Result (`C3a`, `fig8`)**:
  - `BSA` stickiness had **zero correlation with `GFP (1EMA)`** (`r = -0.147`, `rho = -0.147`) and **degraded** AUROC (`C1: 0.556 → 0.472`, `C2: 0.540 → 0.420`).
- **CHIKV Truncated `(E2[0:265])_3` Homotrimer (`C3b`, `src/18_run_c3b_chikv_trimer.py`, `fig8`)**:
  - 100% post-cutoff `CHIKV` AUROC jumped from `0.444` (C1) / `0.333` (C2) → **`0.7778`** (`9bbn = 0.713`, `9iw2 = 0.630`, `neg_8yy6` dropped to `0.438`).
  - Intra-trimer `C/D/E` confidence (`trimer_cde_iptm`) cleanly separated 3/3 positives (`0.291–0.523`) from 3/3 negatives (`0.191–0.215`).
  - Symmetric `C/D/E` `<5 Å` epitope recovery rescued **`9bhh` (`m2: 8/10`, bridging D=8 & E=4!)** and **`9iw2` (`m1: 7/11`, `F1=0.32` on D!)**.
- **Independent `NEW_28` Exact Degree-Balanced Panel & 10,000× Paired Bootstrap (`C3c`, `src/19_run_c3c_expanded_bootstrap.py`, `fig9`)**:
  - 14 brand-new antibodies (0 overlap with C1, NO `8yy6`/`9iw2` reuse, exact `1+ / 1−` per Ab):
    - **`EBV_gp350` (`n=10`)**: `raw = 0.680` (`-pAE = 0.720`)
    - **`EBV_gp42` (`n=10`)**: `raw = 0.720` (**`mean = 0.800`**; 3/3 2024 post-cutoff Abs recovered `<5 Å` epitopes, oracle `F1 = 0.43–0.64`!)
    - **`CHIKV_E2E1_lit` (`n=8`, 100% non-PDB)**: **`raw = 0.8125`**
    - **`NEW_28` pooled**: **`raw = 0.7449` [0.537, 0.918]**; **`NEW_POST_NONPDB` (`n=23`) = `0.7460` [0.509, 0.941]**.
    - **`GRAND_52` pooled**: `raw = 0.6509` [0.493, 0.799]; **`GRAND_POST_NONPDB` (`n=45`) = `0.6842` [0.510, 0.843]**.
  - **Honest Debunking of Default `1.0×GFP` Subtraction**: On `NEW_28` (where all 14 Abs lie in the normal `GFP 0.30–0.57` band), GFP showed zero correlation with false-positive target `ipTM` (`r = -0.160`), and naive `ΔGFP_best` **hurt** (`NEW_28: 0.745 → 0.699, p=0.460`; `NEW_POST: 0.746 → 0.627, p=0.042`). On `GRAND_52`, `ΔGFP` gains were **not statistically significant** (`Δ = +0.046, p = 0.450`; `ΔGFP_mean: +0.047, p = 0.432`).
  - **Updated Production Rule in `src/predict_v3.py`**: Default ranking is **`ab_ag_iptm_best`** (with `ab_ag_iptm_mean`, `min_sym_pae_best`, and `top10_pae_best` reported alongside). Use `--emit_decoy_gfp` purely as an **extreme-outlier warning flag (`HIGH_STICKY` when `GFP >= 0.75`, ~7% of antibodies such as `8yy6_Fab5 = 0.879`)**.
- **Safe Few-Shot Adaptation CLI**: `src/finetune_fewshot.py` (strict `ab_clu85` `StratifiedGroupKFold` CV comparing `zero_shot_dual`, `proto_max_cos`, `L2 linear probe`, and `L2-SP head-only FT`, with `n_pos < 5` bias warning & zero-shot guard). Also added optional construct key **`EBV_EBNA1_380_641` (262 aa)** to `data/processed/reference_viral_antigens.json` (always match exact recombinant ELISA construct & oligomeric state!).

---

### 5. Addendum: `EBV_gB` Domain Homotrimers (`C3d`, `fig10`) & Production CLI Upgrades
- **`EBV_gB` Two-Domain Truncated Homotrimer Scan (`src/21_run_c3d_ebv_gb_trimers.py`, `14/14` succeeded)**:
  - **Crown `(D-III/IV: P03188 452–647)₃`** (`mean trimer_cde_iptm = 0.912`): rescued `<5 Å` cryo-EM epitopes that were `0/9` on both C1 & C2 monomers — **`7fbi_3A3`: `ipTM 0.776` (#1, `5/9, oracle F1=0.476`)**, **`7fbi_3A5`: `ipTM 0.535` (`6/9, oracle F1=0.522`)**, while internal D-I binder `8yy6_Fab5` stayed low (`0.456`). `9yka_nAb` (2025 post-cutoff) still missed (`0.320, 0/16`) because our contiguous crop excluded its N-terminal clasp contacts (`P03188 52–55`). Panel AUROC = `0.467` (use **full-length `EBV_gB + 3FVC`** [`0.688 / post 0.875`] for ranking, and `D34_tri` for 3D crown epitope localization!).
  - **Fusion `(D-I: P03188 90–305)₃`**: 2025 post-cutoff **`8yy6_Fab5`** nailed **`15–16/17` `<5 Å` contacts on 4/4 models (`oracle F1 = 0.842`, `mean ipTM = 0.710` vs all 5 negatives `0.169–0.249`, incl. D-IV `9yka = 0.249`)** (`AUROC = 1.000`, note `n = 1` positive).
- **`reference_viral_antigens.json` new optional construct keys**: `EBV_EBNA1_1_120`, `EBV_EBNA1_380_641`, `EBV_gB_D34_trimer`, `EBV_gB_D1_trimer`, `CHIKV_E2_AB_trimer`.
- **`src/predict_v3.py` upgrades** (solidifying prospective validation lessons):
  - Stage 1 emits `ab_global_mean_prob`, `rel_margin_<target>` (and batch `rel_z_<target>` for `N ≥ 5`) to expose globally inflated long/aromatic CDR-H3 baselines; deduplicates identical homooligomer sequences automatically.
  - Stage 2 YAML emitter auto-collapses identical homooligomer chains into `id: [C, D, E]` shared-entity syntax and supports `--dual_template_mode` (both un-templated + `force:true` apo-templated).
  - Stage 2 parser outputs `ab_ag_iptm_top2`, `n_ge_060`, `min_sym_pae_best`, `top10_pae_best`, `cdr_frac_best`, `n_polar_35_mean`, `pose_jaccard`, with multi-sample `HIGH_STICKY` (`gfp_mean ≥ 0.55` or `gfp_frac_ge_060 ≥ 0.50`) vs `OUTLIER_1SAMPLE` (`gfp_best ≥ 0.75` only).
- **Target-region division of labor**: use Boltz-2 (`mean` / `best` / `n_ge_060` / `min_pAE`) for **folded domains** (`EBNA1 DBD`, `gH/gL/gp42`, `gp42`, `gp350`, `CHIKV`, `gB`); for **intrinsically disordered low-complexity segments** (e.g., `EBNA1 1–120` `RG1+GAr`), Boltz-2 `ipTM` fails — rely on **exact-segment Stage-1 sequence scoring + polar/salt-bridge complementarity** (`n_polar_35_mean`).

---

### 6. Addendum: Biophysical Interface Audit, Covalent N-Glycan Shielding & `Chai-1 v2` Dual-Model Ensemble (`fig11`, `fig12`)
- **100% Pure-Script / Open-Source & Pure-Vector SVG Policy**:
  - Zero LLM / Gemini API dependency — every stage runs locally via open-source Python scripts and public weights (`ESM-2 650M`, `IgBert`, `Boltz-2.2.1`, optional `Chai-1 v2`).
  - All 12 benchmark figures (`results/figures/fig1_*.svg` – `results/figures/fig12_*.svg`) are exported strictly as **pure-vector `.svg`** with `svg.fonttype = "path"` (no `.png` files) for crisp cross-device publication/reposting.
- **Reproducible Environment Exports**:
  - `requirements_stage1.txt` (Python 3.12, Stage-1 sequence models + analysis/plotting)
  - `requirements_boltz.txt` (Python 3.11, `boltz==2.2.1` + RDKit)
  - `requirements_chai1.txt` (Python 3.11, `chai_lab==0.6.1`, `pandera==0.20.4`, `pydantic==2.10.6`, `pydantic-core==2.27.2`, `multimethod==1.10`, `pyarrow==18.1.0`; note: if using `pandas >= 3.0`, keep the `source_database` column inside `chai_lab/data/parsing/msas/aligned_pqt.py` `groupby`, or pin `pandas < 3`).
- **Biophysical Interface & TAP Developability Audit (`src/23_audit_dsasa_tap_glycans.py`, `results/grand52_dsasa_tap_glycan.csv`, `fig11A–B`)**:
  - Cross-cohort replication on un-templated `GRAND_52` (`C1_24 [n=24]` vs independent `NEW_28 [n=28]`):
    - **`+salt_bridges` (`Asp/Glu ↔ Lys/Arg ≤ 4.0 Å`)**: `GRAND_52 = 0.6368` (`C1_24 = 0.6389`, `NEW_28 = 0.6148`).
    - **`-gly_hit_85A` (`N-X-S/T` sequon avoidance `≤ 8.5 Å` of Asn `ND2`)**: `GRAND_52 = 0.6213` (`C1_24 = 0.6285`, `NEW_28 = 0.6148`; `≤ 5.5 Å`: `0.6109`). On all `5/5` glycosylated panels with non-zero sequon hits, `-gly_hit_85A = 0.620–0.833`.
    - **Honest negatives**: `dSASA_tot = 0.4349` (`apolar 0.468`, `polar 0.411`); `-clashes_26A` flipped (`0.719 → 0.378`); `apolar_frac` flipped (`0.677 → 0.367`); TAP sequence descriptors correlated weakly with GFP stickiness (`|rho| ≤ 0.312`, `n=26`).
  - **Strict Out-of-Condition Replication Audit**:
    - On un-templated `GRAND_52`, zero-tuning within-panel equal-weight rank blend `phys_rank_eq3 = mean(rank(ipTM), rank(+salt_bridges), rank(-gly_hit_85A))` lifted or tied **7/7 panels** (`0/7` degraded; 7-panel macro AUROC **`0.6494 → 0.7515`**; pooled **`0.6509 → 0.7478`**, `p = 0.186`; `GRAND_POST_45`: **`0.6842 → 0.8300`**, `p = 0.082`; pooled global rank `0.8330, p = 0.026`; `EBV_gB_tpl +3FVC`: **`0.688 → 0.781`**).
    - **HOWEVER**, `phys_rank_eq3` **degraded** on `CHIKV_E3E2E1_tpl` (`0.333 → 0.111`), `CHIKV_E2AB_trimer` (`0.778 → 0.444`), and `EBV_gB_D34_tri` (`0.467 → 0.267`), and **`+salt_bridges` / `-gly_hit_85A` did NOT replicate on `Chai-1 v2` 3D coordinates** (`MACRO-7: 0.4906 / 0.4787`). Therefore, **`ab_ag_iptm_best` remains the default primary ranker**, and physics metrics are exposed strictly as auxiliary diagnostic columns (`--sort_by phys_rank_eq3` opt-in).
- **Explicit Covalent `NAG` N-Glycan Shielding (`src/24_run_boltz2_nglycans.py`, `16/16`, `0` failures, `results/boltz2_nglycan_results.csv`, `fig11C`)**:
  - Bonded `CCD: NAG` (`Asn ND2 → NAG C1`) at every `N-X-S/T` sequon (`15` on `EBV_gp350`, `8` on `EBV_gH/gL`), extracting `pair_chains_iptm` & `pAE` strictly over protein antigen chains.
  - **Dramatic 3D Epitope Rescue on `EBV_gp350`** (`3/4` rescued from protein-only `0/16–0/29` glycan-face hallucinations!):
    - `gp350_8sgn` (`pre_2023`): `0.000 (0/29)` → **`0.448 (13/29)` best | `0.556 (15/29)` oracle-4** (3/4 models `≥ 0.41`)
    - `gp350_8sic` (`pre_2023`): `0.000 (0/16)` (oracle `0.136`) → **`0.167 (4/16)` best | `0.524 (11/16)` oracle-4** (2/4 models `≥ 0.48`)
    - `gp350_9pf9` (**`post_cutoff_2025`**): `0.000 (0/19, ipTM=0.894 hallucination!)` → **`0.333 (8/19)` best | `0.393 (11/19)` oracle-4** (`ipTM=0.628`)
    - `gp350_8sm1` (`pre_2023`): `0.000 (0/28)` → `0.000` best | `0.083 (2/28)` oracle-4
  - **Honest Ranking Trade-Off (Negative for Binary AUROC)**: Adding covalent `NAG`s dropped `ipTM` AUROC on **both** `EBV_gp350` (`0.6800 → 0.4800`, `mean 0.4200`) and `EBV_gH/gL` (`0.8889 → 0.6667`, hard negatives inflated to `0.685–0.951`; `8tnt_2024` still preserved `13/14, F1=0.743` on 4/4 models).
  - **Operational Rule**: Use **protein-only Boltz-2** (+ post-hoc `-gly_hit_85A` audit) for **binary binder ranking**; enable **`--add_nglycans`** for **3D epitope localization on hyper-glycosylated antigens** (`gp350`).
- **Heterogeneous Dual-Model Benchmark: `Boltz-2.2.1` vs `Chai-1 v2` (`src/25a_prep_chai1_inputs.py`, `src/25_run_chai1_benchmark.py`, `src/25b_dual_model_bootstrap.py`, `52/52`, `0` OOM, `fig12`)**:
  - Apples-to-apples pure-MSA setup: reused exact same paired Boltz-2 MSAs converted to `.aligned.pqt` (`use_esm_embeddings=False`, `3` recycles, `75` steps, `4` samples, `seed=42`, peak VRAM `16.35 GB` at `1,024 aa`). Extracted strict cross-interface `per_chain_pair_iptm` (`Ab [0,1] ↔ Ag [2..]`; global `ipTM` is contaminated by `VH↔VL`).
  - **Uncorrelated Negative Hallucinations**: `Boltz-2 ↔ Chai-1` correlation on **true positives `r = 0.421`** vs **hard negatives `r = 0.137`** (`3.1×` gap; all `n=52: r = 0.326, rho = 0.310`). Note different `ipTM` calibration scales (`Boltz-2` mean `0.670 / 0.577` vs `Chai-1` `0.231 / 0.204`) — always use **rank / z-score** rather than naive raw thresholds.
  - **Binary Ranking (10,000× paired bootstrap vs `Boltz-2 iptm_best`)**:
    - `C1_24 (n=24)`: `B2 0.5556` | `C1 0.5972` | `50/50 panel-rank 0.6701 [0.430, 0.871]` (`Δ=+0.1146, p=0.299`)
    - `NEW_28 (n=28)`: `B2 0.7449` | `C1 0.5510` | `50/50 panel-rank 0.6964 [0.462, 0.900]` (`Δ=-0.0485, p=0.658`)
    - `GRAND_52 (n=52)`: `B2 0.6509` | `C1 0.5680` | `50/50 panel-rank 0.6812 [0.522, 0.824]` (`Δ=+0.0303, p=0.690`)
    - `GRAND_POST_45 (n=45, post-cutoff + non-PDB)`: `B2 0.6842` | `C1 0.6518` | `50/50 pooled-rank 0.7045` (`p=0.706`) | `50/50 panel-rank 0.7206 [0.549, 0.875]` (`Δ=+0.0364, p=0.577`; `mean 0.7237, p=0.554`)
    - `NEW_POST_23 (n=23, indep. post + non-PDB)`: `B2 0.7460` | `C1 0.6587` | `50/50 pooled-rank 0.8095 [0.554, 1.000]` (`Δ=+0.0635, p=0.597`) | `50/50 panel-rank mean 0.8016` (`p=0.652`)
    - **Virus asymmetry**: `Chai-1` beat `Boltz-2` on **4/5 EBV panels** (`gB 0.750 vs 0.500`, `gH/gL* 1.000 vs 0.889`, `EBNA1 0.750 vs 0.500`, `gp350 0.760 vs 0.680`; `EBV` 5-panel macro `0.748 vs 0.658`; `EBV` pooled `n=38` `50/50 panel-rank = 0.7410 vs B2 0.6676`), while `Boltz-2` clearly led on **`CHIKV` E2|E1 monomers** (`0.444/0.812 vs 0.333/0.375`; pooled `n=14: 0.571 vs 0.347`) and `EBV_gp42` (`0.720 vs 0.480`). **All pooled AUROC deltas are not statistically significant at `n=23–52` (`p ≥ 0.30`).**
  - **Dramatic 3D Epitope Complementarity (`results/grand52_epitope_head_to_head.csv`, exact same `<5 Å` scorer on all `19` PDB positives, protein-only)**:
    - **`oracle-4 F1 ≥ 0.40`**: `Boltz-2` **`6/19` (`31.6%`)** | `Chai-1` **`8/19` (`42.1%`)** | **`Dual Union (Boltz-2 ∪ Chai-1)` = `12/19` (`63.2%`, 2× Boltz-2 alone!)** (strictly post-cutoff `2024–2026`: `5/11` / `5/11` → **`8/11` [`72.7%`]**; top-1 `F1 ≥ 0.30`: `B2 4/19` vs `C1 8/19`).
    - `Chai-1` uniquely rescued **`4/4` `EBV_gp350` WITHOUT any explicit glycans** (`8sm1 0.456`, `8sgn 0.520`, `8sic 0.473`, **2025 `9pf9` `0.531`**) plus **`2/3` 2025 `CHIKV` monomers** (`9bhh 0.491`, `9iw2 0.468`); `Boltz-2` uniquely rescued `gH/gL 8tnt_2024` (`0.778`), `gp42_8tnn` (`0.432`), `gp42_8too` (`0.636`, `C1 0.327`), and `gp42_7yoyE` (`0.421`). Combining with `Boltz-2` apo-template/trimer rescues (`9ivj +5T1D = 0.634`, `7fbi_3A3/3A5 D34_tri = 0.476/0.522`) recovers **`15/19` (`78.9%`)** total (`9/11` = `81.8%` post-cutoff!).
- **`src/predict_v3.py` glycan & physics support**:
  - Parser strictly slices `pair_chains_iptm` and `pae` over **protein polymer antigen chains** (verified `0.000000` diff on 16 covalent `+NAG` complexes).
  - Adds `salt_bridges_best/mean`, `gly_hit_55A_best`, `gly_hit_85A_best/mean` (auto-skipping nuclear `EBNA1` & `DECOY_GFP`), and auxiliary within-panel `phys_rank_eq3` (default sort remains `ab_ag_iptm_best`).
  - Adds opt-in `--add_nglycans` YAML emitter flag (epitope localization only; verified against `boltz.data.parse.yaml.parse_yaml`).
