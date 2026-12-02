"""Debug for fit_head_cam.py: the head camera's world pose as Isaac reports it vs as fit_head_cam.camera_world computes
it, and the robot segmentation coverage before/after set_world_poses. Writes data_local/replay_test/debug_head_*.png."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.headless = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2
import gymnasium as gym
import torch
from isaaclab.utils.math import combine_frame_transforms

from sim_scene import REPO, build_scene, load_params


def main():
    p = load_params(None, head_lens_real=True, robot_semantic=True)
    cfg = build_scene(p, args_cli.device, num_envs=2, camera_types=("rgb", "semantic_segmentation"))
    off = cfg.scene.head_cam.offset
    print("[DBG] head cam prim", cfg.scene.head_cam.prim_path, "offset", off.pos, off.rot, off.convention, flush=True)
    env = gym.make("Cyclo-Reach-FFW-BG2-v0", cfg=cfg)
    uw = env.unwrapped
    env.reset()
    sim, scene, robot, cam = uw.sim, uw.scene, uw.scene["robot"], uw.scene["head_cam"]

    def render(tag):
        scene.write_data_to_sim()
        sim.step(render=False)
        scene.update(dt=uw.physics_dt)
        sim.render()
        cam.update(dt=0.0, force_recompute=True)
        info = cam.data.info[0]["semantic_segmentation"]["idToLabels"]
        seg = cam.data.output["semantic_segmentation"][0, ..., 0]
        cover = {v.get("class", str(v)): round(float((seg == int(k)).float().mean()), 3) for k, v in info.items()}
        print(f"[DBG] {tag}: pos_w {cam.data.pos_w[0].tolist()} quat_opengl {cam.data.quat_w_opengl[0].tolist()} seg {cover}",
              flush=True)
        cv2.imwrite(str(REPO / f"data_local/replay_test/debug_head_{tag}.png"),
                    cam.data.output["rgb"][0, ..., :3].cpu().numpy()[..., ::-1])

    with torch.inference_mode():
        for _ in range(3):
            render("native")
        hb = robot.find_bodies("head_link2")[0][0]
        ppos, pq = robot.data.body_pos_w[:, hb], robot.data.body_quat_w[:, hb]
        print(f"[DBG] head_link2 pos {ppos[0].tolist()} quat {pq[0].tolist()}", flush=True)
        pos, rot = combine_frame_transforms(ppos, pq, torch.tensor(off.pos, device=uw.device).expand(2, -1),
                                            torch.tensor(off.rot, device=uw.device).expand(2, -1))
        print(f"[DBG] computed camera world pos {pos[0].tolist()} quat {rot[0].tolist()}", flush=True)
        cam.set_world_poses(pos, rot, convention="opengl")
        render("after_set")
    print("[DBG] done", flush=True)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
