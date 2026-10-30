"""Block placement shared by the collector and the policy rollout: the fixed centre plus uniform jitter, or uniform
over a rectangle (SamplingConfig.area)."""
import torch


def sample_cube_poses(n, scene, cfg, side, gen, device):
    """(N, 3) block x, y (m) and yaw (deg): the fixed centre plus uniform jitter, or uniform over SamplingConfig.area,
    resampling any position whose block centre is further than max_shoulder_dist from the shoulder (the arm cannot get
    the hand there)."""
    s = cfg.sampling
    shoulder = scene.shoulder_pos_env(side)
    cube_z = cfg.cube.spawn_z + cfg.scene.table_raise - 0.01  # resting height, close enough for a reach check
    out = torch.zeros(n, 3, device=device)
    todo = torch.ones(n, dtype=torch.bool, device=device)
    for _ in range(100):
        u = 2 * torch.rand(n, 3, device=device, generator=gen) - 1  # uniform in [-1, 1]
        if s.area is not None:
            x0, x1, y0, y1 = s.area
            xy = [x0 + (u[:, 0] + 1) / 2 * (x1 - x0), y0 + (u[:, 1] + 1) / 2 * (y1 - y0)]
        else:
            xy = [s.centre[0] + u[:, 0] * s.jitter, s.centre[1] + u[:, 1] * s.jitter]
        cand = torch.stack([*xy, u[:, 2] * s.yaw_jitter_deg], -1)
        out[todo] = cand[todo]
        centre = torch.cat([out[:, :2], torch.full((n, 1), cube_z, device=device)], -1)
        todo = (centre - shoulder).norm(dim=-1) > s.max_shoulder_dist
        if not todo.any():
            break
    return out
