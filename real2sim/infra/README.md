# infra: training, hosting and compute outside the simulator

| folder | what |
|---|---|
| `lerobot-cyclo/` | ROBOTIS's LeRobot fork (git clone of ROBOTIS-GIT/lerobot-cyclo @ 240b4a0) with our changes as uncommitted edits; `lerobot-cyclo-fork.patch` is exactly those edits (`git -C real2sim/infra/lerobot-cyclo diff`): joint-state noise / dropout for the diffusion policy (`state_noise_std`) and the sim + real co-training sampler (`cotrain_alpha`, `cotrain_split_episode`). Apply it to a fresh clone with `git apply`. The LeRobot env `/mount/scratch4/prabhath/envs/lerobot-cyclo` is an editable install of this clone. |
| `hf/` | Hugging Face: dataset uploads with sha/size verification (`upload_datasets.py`, `upload_raw.py`), deleting local copies only after verification, and `hf_collections.py` (one public collection per Arizona date; `--watch` keeps it in sync). Policies: `real2sim/tools/upload_policy.py`. |
| `sol/dp/` | diffusion-policy training on ASU Sol (Slurm sbatch files, env build, config conversion, uploading finished runs) |
| `sol/newton/` | Isaac Lab 3.0 (Newton, kit-less) in an Ubuntu 24.04 container on Sol, for data collection (smoke test only) |
| `groot/` | NVIDIA GR00T N1.7 fine-tuning for the block pick (modality config, training on Sol / locally, policy server for evals) |

Remote machines: lab225 (`ssh lab225`, RTX 4090, training only) and ASU Sol (`ssh sol`, log in from a real terminal
for Duo). Their copies of this repo are updated by hand (rsync `real2sim/`).
