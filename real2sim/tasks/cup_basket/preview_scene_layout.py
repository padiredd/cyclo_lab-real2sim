"""Layout sampling shared by preview_scene.py and collect_cup_basket.py (torch only)."""
import torch


def sample_layout(n, cfg, gen, device):
    """(cup_xy_yaw, tray_xy_yaw) (N, 3) each from LayoutConfig, resampling pairs closer than min_gap (rim to tray edge)."""
    L = cfg.layout
    u = lambda lo, hi: lo + (hi - lo) * torch.rand(n, device=device, generator=gen)
    cup = torch.stack([u(*L.cup_x), u(*L.cup_y), u(*L.cup_yaw)], -1)
    tray = torch.stack([u(*L.tray_x), u(*L.tray_y), u(*L.tray_yaw)], -1)
    for _ in range(100):
        d = (cup[:, :2] - tray[:, :2]).abs().amax(-1) - 0.140 - 0.045    # half tray top + cup rim radius
        bad = d < L.min_gap
        if not bad.any():
            break
        cup[bad] = torch.stack([u(*L.cup_x), u(*L.cup_y), u(*L.cup_yaw)], -1)[bad]
    return cup, tray
