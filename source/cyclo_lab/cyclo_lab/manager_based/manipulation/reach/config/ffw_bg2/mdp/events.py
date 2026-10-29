from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def set_joint_default_beyond_usd_limit(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    default_pos: float,
    upper_limit: float,
):
    """Raise a joint's upper position limit and then set its default position (use as a startup event).

    Isaac Lab rejects a default joint position outside the USD limits when the asset is created, so the
    config uses an in-limit value and this event moves the limit and default afterwards.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    limits = asset.data.joint_pos_limits[:, joint_ids].clone()
    limits[..., 1] = upper_limit
    asset.write_joint_position_limit_to_sim(limits, joint_ids=joint_ids)
    asset.data.default_joint_pos[:, joint_ids] = default_pos


def reset_joint_targets_to_default(
    env: ManagerBasedEnv, env_ids: torch.Tensor, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
):
    """Set the joint position targets to the default joint positions.

    Joints without an action term (e.g. head, grippers) otherwise keep a target of zero and drift away
    from the default pose. Joints with an action term get their target overwritten on the next step.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids
    if joint_ids == slice(None):
        targets = asset.data.default_joint_pos[env_ids]
    else:
        targets = asset.data.default_joint_pos[env_ids][:, joint_ids]
    asset.set_joint_position_target(targets, joint_ids=joint_ids, env_ids=env_ids)
