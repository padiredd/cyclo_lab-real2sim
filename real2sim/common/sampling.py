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
    for _ in range(1000):
        u = 2 * torch.rand(n, 3, device=device, generator=gen) - 1  # uniform in [-1, 1]
        if s.area is not None:
            x0, x1, y0, y1 = s.area
            xy = [x0 + (u[:, 0] + 1) / 2 * (x1 - x0), y0 + (u[:, 1] + 1) / 2 * (y1 - y0)]
        else:
            xy = [s.centre[0] + u[:, 0] * s.jitter, s.centre[1] + u[:, 1] * s.jitter]
        yaw = u[:, 2] * s.yaw_jitter_deg
        yr = getattr(s, "yaw_abs_range", None)
        if yr is not None:                                    # |yaw| uniform in [lo, hi], either sign (2026-11-03 reorientation demos)
            yaw = torch.where(u[:, 2] < 0, -1.0, 1.0) * (yr[0] + u[:, 2].abs() * (yr[1] - yr[0]))
        cand = torch.stack([*xy, yaw], -1)
        out[todo] = cand[todo]
        centre = torch.cat([out[:, :2], torch.full((n, 1), cube_z, device=device)], -1)
        todo = (centre - shoulder).norm(dim=-1) > s.max_shoulder_dist
        if getattr(s, "ring", None) is not None:          # reach tests: keep only the band around the shoulder
            rmin, rmax, amin, amax = s.ring
            d = out[:, :2] - shoulder[:, :2]
            r = d.norm(dim=-1)
            bearing = torch.rad2deg(torch.atan2(d[:, 1], d[:, 0]))
            todo |= (r < rmin) | (r > rmax) | (bearing < amin) | (bearing > amax)
        prof = getattr(s, "reach_profile", None)
        if prof is not None:                                  # measured pickable region (bearing-dependent reach)
            centre_xy = shoulder[:, :2] if getattr(s, "reach_centre", None) is None else \
                torch.tensor(s.reach_centre, device=device).expand(n, 2)
            todo |= ~_inside_profile(out[:, :2], centre_xy, prof, device)
            if getattr(s, "exclude_live_profile", False):     # top-up: skip what the live-shoulder region already covered
                todo |= _inside_profile(out[:, :2], shoulder[:, :2], prof, device)
        if not todo.any():
            break
    return out


def _inside_profile(xy, centre_xy, prof, device):
    """True where xy is inside the reach profile ((bearing_deg, max_r), ...) measured from centre_xy."""
    d = xy - centre_xy
    r = d.norm(dim=-1)
    bearing = torch.rad2deg(torch.atan2(d[:, 1], d[:, 0]))
    pa = torch.tensor([float(q[0]) for q in prof], device=device)
    pr = torch.tensor([float(q[1]) for q in prof], device=device)
    k = torch.searchsorted(pa, bearing.clamp(pa[0], pa[-1]).contiguous()).clamp(1, len(pa) - 1)
    t = ((bearing - pa[k - 1]) / (pa[k] - pa[k - 1])).clamp(0, 1)
    rlim = pr[k - 1] + t * (pr[k] - pr[k - 1])
    return (bearing >= pa[0]) & (r <= rlim)
