# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Taehyeong Kim

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

import cyclo_lab.manager_based.manipulation.reach.config.ffw_bg2.mdp as mdp
from cyclo_lab.assets.object import CYCLO_LAB_OBJECT_ASSETS_DATA_DIR
from cyclo_lab.assets.object.cylinder_rod import CYLINDER_ROD_CFG
import math


@configclass
class ReachSceneCfg(InteractiveSceneCfg):
    """Scene configuration for the FFW_BG2 reach environment."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )

    # AI Worker table (1.52 m wide, 0.80 m deep before scaling), kinematic so it stays put.
    # The USD is Y-up; the rotation maps it to Z-up with the long side along world Y.
    # Height: the unscaled USD spans y = -0.0122..0.7399 m, so a height scale of 0.9794 puts the top at
    # 29 in (0.7366 m) and z = 0.0122 * 0.9794 keeps the legs on the floor.
    # Depth: scaled 1.626 so the near edge comes ~10 cm closer to the robot (x ~0.03 instead of ~0.131) and the wrist
    # cameras see grey table, not the floor, near the robot; the far edge stays at x ~1.336. The unscaled depth spans
    # -0.446..0.357 m, so x = 0.03 + 1.626 * 0.446.
    table = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{CYCLO_LAB_OBJECT_ASSETS_DATA_DIR}/object/robotis_aiworker_table.usd",
            scale=(1.5, 0.9794, 1.626), #(width, height, depth)
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            # grey and slightly glossy like the real table: its grey comes mostly from reflected light, and the
            # ceiling lights below show up as soft glare spots in the wrist cameras, as in the real wrist videos
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.05, 0.05), roughness=0.15),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.755, 0.0, 0.012), rot=(0.5, 0.5, 0.5, 0.5)),
    )

    # 95 cm x 9 cm cylinder lying along world Y on the table top, at the typical placement in the training data
    # (omkarpatil/pick-blue-cylinder-left-armx2): estimated from the first head-camera frame of 14 clean episodes by
    # back-projecting the rod's silhouette onto the table (validated on sim images, < 1 cm after bias correction),
    # the rod center is at median x = 0.535 (0.42-0.60), y = +0.058 (-0.10-+0.19), yaw +1.4 deg (-9-+16).
    # Table top spans x ~0.03-1.34, y ~-1.15-1.14.
    # z = resting height: the table's collision box top (0.7256 m, ~1 cm under the cloth's visual top) + the
    # 32-sided rod's face distance (radius * cos(pi/32) = 0.0448 m).
    # rot = 90 deg about X, so the cylinder's long axis lies along world Y, then 5.625 deg (half a facet of the
    # 32-sided rod) about world Y so a flat face, not an edge, rests on the table.
    rod = CYLINDER_ROD_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Rod",
        init_state=RigidObjectCfg.InitialStateCfg(
            pos=(0.535, 0.058, 0.770), rot=(0.706256, 0.706256, 0.034696, -0.034696)
        ),
    )

    robot: ArticulationCfg = MISSING

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )
    # Two ceiling lights whose reflections on the glossy table make the glare spots the real left wrist camera sees
    # (a large one ahead of the gripper, a smaller one lower left); large radii keep their shadows soft.
    ceiling_light_0 = AssetBaseCfg(
        prim_path="/World/ceiling_light_0",
        spawn=sim_utils.SphereLightCfg(radius=0.4, intensity=60000.0),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(2.8, -1.1, 2.8)),
    )
    ceiling_light_1 = AssetBaseCfg(
        prim_path="/World/ceiling_light_1",
        spawn=sim_utils.SphereLightCfg(radius=0.35, intensity=50000.0),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.95, 1.0, 2.8)),
    )


@configclass
class CommandsCfg:
    ee_pose_l = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(2.0, 4.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.45, 0.65),
            pos_y=(0.1, 0.3),
            pos_z=(0.8, 1.6),
            roll=(- math.pi / 8, math.pi / 8),
            pitch=(math.pi / 2 - math.pi / 8, math.pi / 2 + math.pi / 8),
            yaw=(- math.pi / 8, math.pi / 8),
        ),
    )
    ee_pose_r = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(2.0, 4.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.5, 0.7),
            pos_y=(- 0.3, - 0.1),
            pos_z=(0.8, 1.6),
            roll=(- math.pi / 8, math.pi / 8),
            pitch=(math.pi / 2 - math.pi / 8, math.pi / 2 + math.pi / 8),
            yaw=(- math.pi / 8, math.pi / 8),
        ),
    )


@configclass
class ActionsCfg:
    """Action configuration with base velocity and joint position actions."""

    lift_action: mdp.JointPositionActionCfg = MISSING
    arm_l_action: mdp.JointPositionActionCfg = MISSING
    arm_r_action: mdp.JointPositionActionCfg = MISSING


@configclass
class ObservationsCfg:
    """Observation configuration."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        pose_command_l = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_pose_l"})
        pose_command_r = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_pose_r"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset event configuration."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    # Hold joints that have no action term (head, grippers) at their default pose instead of a zero target.
    reset_robot_joint_targets = EventTerm(
        func=mdp.reset_joint_targets_to_default,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class RewardsCfg:
    """Reward configuration."""

    # Reward left end-effector tracking
    end_effector_position_tracking_left = RewTerm(
        func=mdp.position_command_error,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING), "command_name": "ee_pose_l"},
    )
    end_effector_position_tracking_fine_grained_left = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.12,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING), "std": 0.1, "command_name": "ee_pose_l"},
    )
    end_effector_orientation_tracking_left = RewTerm(
        func=mdp.orientation_command_error,
        weight=-0.12,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING), "command_name": "ee_pose_r"},
    )

    # Reward right end-effector tracking
    end_effector_position_tracking_right = RewTerm(
        func=mdp.position_command_error,
        weight=-0.25,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING), "command_name": "ee_pose_r"},
    )
    end_effector_position_tracking_fine_grained_right = RewTerm(
        func=mdp.position_command_error_tanh,
        weight=0.12,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING), "std": 0.1, "command_name": "ee_pose_r"},
    )
    end_effector_orientation_tracking_right = RewTerm(
        func=mdp.orientation_command_error,
        weight=-0.12,
        params={"asset_cfg": SceneEntityCfg("robot", body_names=MISSING), "command_name": "ee_pose_r"},
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.0001)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Episode termination conditions."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Curriculum learning configuration."""

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -0.005, "num_steps": 1000}
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -0.001, "num_steps": 1000}
    )


@configclass
class ReachEnvCfg(ManagerBasedRLEnvCfg):
    """FFW_BG2 reach environment configuration."""

    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 12.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 60.0
