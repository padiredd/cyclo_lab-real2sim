"""Current world poses of cameras mounted on robot links.

Isaac Lab's camera sensors report the pose they had at start-up (the USD transforms of prims under an articulation are
not updated while the physics runs; `update_latest_camera_pose` reads the same stale USD). The images are right, the
reported pose is not. Here the pose is rebuilt from what does move:

    camera pose = pose of the robot body the camera hangs under (physics) x the camera's fixed mount on that body

The mount is read from the USD stage as the transform between the camera prim and that body's prim. Both are read at
the same moment from the same stage, so their ratio is right even though each of them alone is stale. refresh() reads
it again (call it after every scene.reset: the camera randomizer moves the mounts).

Axes: ROS camera frame (x right, y down, z forward into the scene), the frame pinhole projection uses.
Import only after the Isaac Sim app is launched.
"""
import numpy as np
import torch

import isaaclab.sim as sim_utils
import isaaclab.utils.math as mu
from pxr import UsdGeom

GL_TO_ROS = np.diag([1.0, -1.0, -1.0])      # USD camera prims look along -z with +y up


class CameraPoses:
    def __init__(self, scene, sensors):
        """scene: PickCubeScene (or a subclass); sensors: {output name: sensor name in the Isaac Lab scene}."""
        self.scene, self.robot, self.device = scene, scene.robot, scene.device
        self.cams = {}
        for out, sensor in sensors.items():
            if sensor not in scene.unwrapped.scene.keys():
                continue
            cam = scene.unwrapped.scene[sensor]
            prims = sim_utils.find_matching_prims(cam.cfg.prim_path)
            assert len(prims) == scene.num_envs, f"{sensor}: {len(prims)} camera prims for {scene.num_envs} envs"
            prims = sorted(prims, key=lambda p: int(str(p.GetPath()).split("/env_")[1].split("/")[0]))
            body = prims[0].GetParent()
            while body.IsValid() and body.GetName() not in self.robot.body_names:
                body = body.GetParent()
            assert body.IsValid(), f"{sensor}: no robot body above {prims[0].GetPath()}"
            depth = len(str(prims[0].GetPath()).split("/")) - len(str(body.GetPath()).split("/"))
            self.cams[out] = {"sensor": cam, "prims": prims, "depth": depth, "body": body.GetName(),
                              "bid": self.robot.body_names.index(body.GetName())}
        self.refresh()

    def refresh(self):
        """Read every camera's mount on its body from the USD stage (per env)."""
        cache = UsdGeom.XformCache()
        for c in self.cams.values():
            pos, rot = [], []
            for prim in c["prims"]:
                body = prim
                for _ in range(c["depth"]):
                    body = body.GetParent()
                # Gf matrices act on row vectors: p_world = p_local * M, so the numpy column-vector matrix is M^T
                t_cam = np.array(cache.GetLocalToWorldTransform(prim)).T
                t_body = np.array(cache.GetLocalToWorldTransform(body)).T
                rel = np.linalg.inv(t_body) @ t_cam
                r = rel[:3, :3]
                u, _, vt = np.linalg.svd(r)                    # drop any scale on the prims
                pos.append(rel[:3, 3] * np.linalg.norm(t_body[:3, 0]))   # the body prim's scale (1 for the robot links)
                rot.append((u @ vt) @ GL_TO_ROS)
            c["pos"] = torch.tensor(np.stack(pos), dtype=torch.float32, device=self.device)
            c["quat"] = mu.quat_from_matrix(torch.tensor(np.stack(rot), dtype=torch.float32, device=self.device))

    def poses(self):
        """{output name: (N, 7) camera pose in the env frame, position + wxyz quaternion, ROS camera axes}."""
        out = {}
        for name, c in self.cams.items():
            bp, bq = self.robot.data.body_pos_w[:, c["bid"]], self.robot.data.body_quat_w[:, c["bid"]]
            out[name] = torch.cat([bp + mu.quat_apply(bq, c["pos"]) - self.scene.origins, mu.quat_mul(bq, c["quat"])], -1)
        return out

    def intrinsics(self, name, i):
        cam = self.cams[name]["sensor"]
        return {"K": [round(float(v), 4) for v in cam.data.intrinsic_matrices[i].flatten()],
                "width": int(cam.data.image_shape[1]), "height": int(cam.data.image_shape[0])}
