# Sol + Isaac Lab 3.0 (Newton) for data collection

Goal: run sim data collection on ASU Sol GPU nodes using **Isaac Lab 3.0 kit-less mode**:
Newton physics (MuJoCo-Warp solver) + the **Newton Warp renderer** for cameras. No Isaac Sim / Kit / RTX.

## Why this route
- Sol's A100/H100 have no RT cores, so Isaac Sim RTX rendering is not an option there. The Newton Warp
  renderer is a CUDA ray tracer and runs on any CUDA GPU (RGB, depth, normals, segmentation, textures,
  direct lighting only, optional shadows).
- Isaac Lab 3.0.0 (`release/3.0.0`, Isaac Lab installs Newton by default) runs without Isaac Sim.
- Sol is Rocky 8 = glibc 2.28. `usd-exchange` (OpenUSD/`pxr`) needs glibc >= 2.34 and `omniverseclient`
  >= 2.35, so a native `uv sync` fails. Fix: a thin Ubuntu 24.04 Apptainer image (`container/Dockerfile`)
  that only provides glibc 2.39 + system libs; the uv venv, caches and code stay on `/scratch`.
- A camera with the *default* renderer makes Isaac Lab start Kit, so every camera must use
  `renderer=newton_renderer` (preset) / `NewtonWarpRendererCfg`.

## Layout on Sol (`/scratch/padiredd/isaaclab3`)
| path | what |
|---|---|
| `IsaacLab/` | shallow clone of `release/3.0.0` (+ `.venv` from `uv sync`, Python 3.12) |
| `runtime.sif` | Ubuntu 24.04 runtime image (built from `container/Dockerfile`, docker save -> apptainer build) |
| `sol_newton/` | copies of this folder's scripts |
| `uv_cache/ uv_python/ warp_cache/` | caches (kept on scratch so jobs reuse them) |
| `logs/`, `smoke_out/` | Slurm logs, smoke-test frames + `report.json` |

## Files here
- `container/Dockerfile` - runtime image.
- `il3.sh` - `apptainer exec --nv` wrapper; cwd = `IsaacLab/`, e.g. `il3.sh uv sync`, `il3.sh .venv/bin/python x.py`.
- `smoke_newton.py` - builds a camera task on Newton + Newton Warp renderer, zero actions, saves RGB PNGs,
  writes throughput / memory to `report.json`.
- `smoke_newton.sbatch` - Slurm wrapper (`grp_hbenamor`, `htc`), `sbatch --gres=gpu:a100:1 smoke_newton.sbatch [task] [num_envs]`.

## Facts measured
- 2026-11-06: A100 node sg006 driver **615.71.09** (>= 580.65 needed by the default torch 2.11 + CUDA 13).
- 2026-11-07 smoke (A100 80 GB, 16 envs, 200 zero-action steps, cold Warp kernel cache):
  - `Isaac-RenderBenchmark-Franka-Cabinet presets=newton_renderer,rgb` (Newton MJWarp default): build 72 s,
    loop 92 s = 35 env-steps/s, 256x256 RGB with shadows, frames OK. Job 653353.
  - `Isaac-Cartpole-Camera physics=newton_mjwarp renderer=newton_renderer presets=rgb`: build 66 s,
    133 env-steps/s, 96x96 RGB OK. Job 653354.
  - Throughput is unoptimised (cold kernel cache, 16 envs, PNG saves); not a collection-speed estimate yet.
  - A task without a declared `newton_renderer` preset (Franka stack visuomotor) fails at config time
    ("Typed preset selector(s) renderer=newton_renderer did not match") - job 653288.
- Wheels: warp-lang 1.17 manylinux_2_28, mujoco 3.12 2_28, newton 1.6.1 / mujoco-warp pure Python;
  usd-exchange 3.0.1 manylinux_2_34, omniverseclient 2.74 manylinux_2_35 (the two blockers).

## Change log
- 2026-11-06: folder created. Cloned Isaac Lab release/3.0.0 on Sol; native `uv sync` failed (glibc);
  built the runtime image; smoke script + sbatch written.
- 2026-11-07: `uv sync` inside the container OK (venv 7.9 GB; torch 2.11+cu130, warp 1.17, newton 1.6.1,
  usd-exchange 3.0.1). Smoke tests pass on A100 (Franka cabinet + cartpole camera). sbatch now takes
  task / num_envs / preset args.

## Next (not started)
Porting our block-pick collector (Isaac Lab 2.3, PhysX, RTX, OmniPBR/MDL DR materials) to 3.0 + Newton is a
real migration: gripper contact/grasp under MuJoCo-Warp, our USD assets (SG2 + CAD gripper, hole block),
materials/textures + lights on the Warp renderer, 2.3 -> 3.0 API changes. Plan to be written and agreed first.
