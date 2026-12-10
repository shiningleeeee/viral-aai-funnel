# Stage-1 v3 Checkpoints (`13` files, `165 MB` total)

Every individual `.pt` file is **`9.2–14 MB`** (well below GitHub's `100 MB` file limit).

| File pattern | Count | Role | Default in `predict_v3.py` |
|---|---:|---|---|
| `v3_msmc_fam_full_seed{42,102,202}.pt` | 3 | `MultiSAAI-MC v3` residue cross-attention (`TestC3 = 0.6202`, `SAbC3 = 0.6505`) | Yes (`w_msmc = 0.45`) |
| `v3_dual_cdr_exp_seed{42..402}.pt` | 5 | `CDR-DualEncoder v3` zero-shot paired IgBert + ESM-2 (`SAbC3 = 0.6568`, `Core4 = 0.6258`) | Yes (default `w = 0.55`) |
| `v3_prod_dual_seed{42..402}.pt` | 5 | Replay-adapted head-only (`TestC3 = 0.5890`; prefer zero-shot for tiny-N targets `EBNA1`/`gB`) | Opt-in (`--use_prod`) |

## Verify Checksums
```bash
cd checkpoints && sha256sum -c SHA256SUMS.txt
```

## GitHub Storage Choice
- **Recommended (default `.gitignore`)**: Keep Git lightweight (`~15 MB`) and upload `viral-aai-funnel-checkpoints-v3.tar.gz` (`152 MB`) as a **GitHub Release Asset**.
- **Alternative (direct commit)**: Comment out `checkpoints/*.pt` in `.gitignore` and push directly (every file is `<= 14 MB`, total `+165 MB`).
