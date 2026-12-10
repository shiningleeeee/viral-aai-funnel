# Example End-to-End Walkthrough

`examples/sample_antibodies.csv` contains **4 publicly available RCSB PDB antibodies** (`8TNT`, `8YY6`, `9BBN`, `9PF9`).

1. **Inspect built-in viral targets** (CPU, `<1s`, no GPU needed):
   ```bash
   python src/predict_v3.py --list_targets
   ```
2. **Stage-1 sequence screening + emit Stage-2 inputs**:
   ```bash
   python src/predict_v3.py \
     --input examples/sample_antibodies.csv \
     --targets EBV_gB EBV_gH_gL_gp42 EBV_gp350 CHIKV_E2_AB_trimer \
     --out runs/demo/stage1_scores.csv \
     --emit_boltz_dir runs/demo/boltz_yamls \
     --emit_chai1_dir runs/demo/chai1_fastas \
     --top_k 4 --emit_decoy_gfp
   ```
3. **Run Boltz-2.2.1** (24 GB VRAM safe flags):
   ```bash
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   boltz predict runs/demo/boltz_yamls --out_dir runs/demo/boltz_out \
     --model boltz2 --use_msa_server --no_kernels \
     --recycling_steps 3 --sampling_steps 75 --diffusion_samples 4 \
     --max_parallel_samples 1 --num_subsampled_msa 256 --seed 42
   ```
4. **Parse Boltz-2 outputs** (CPU, `<5s`):
   ```bash
   python src/predict_v3.py --parse_boltz_dir runs/demo/boltz_out --out runs/demo/boltz2_scores.csv
   ```
5. **(Optional) Run Chai-1 v2 reusing Boltz-2 MSAs + fuse 50/50 ranks**:
   ```bash
   python src/run_chai1.py \
     --fasta_dir runs/demo/chai1_fastas \
     --boltz_msa_dir runs/demo/boltz_out \
     --out_dir runs/demo/chai1_out --out_csv runs/demo/chai1_scores.csv
   python src/predict_v3.py \
     --fuse_boltz_csv runs/demo/boltz2_scores.csv \
     --fuse_chai1_csv runs/demo/chai1_scores.csv \
     --out runs/demo/dual_model_fused.csv
   ```
   Or replace steps 2–5 with `bash scripts/run_pipeline.sh --input examples/sample_antibodies.csv --targets "EBV_gB EBV_gp350" --out_dir runs/demo --top_k 4 --gfp_decoy --with_chai1`.
