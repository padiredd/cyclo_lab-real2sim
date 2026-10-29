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

import os

from isaaclab.utils import configclass

import cyclo_lab.manager_based.manipulation.reach.config.ffw_bg2.mdp as mdp
from cyclo_lab.manager_based.manipulation.reach.config.ffw_bg2.reach_env_cfg import ReachEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

from cyclo_lab.assets.robots.FFW_BG2 import FFW_BG2_CFG  # isort: skip


@configclass
class FFWBG2ReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # Assign robot asset: the gripper is modeled like the real RH-P12-RN, one motor and a linkage. Only finger
        # joint1 has a drive; joints 2-4 follow it through rigid mimic joints (FFW_BG2_rigid_mimic.usda: FFW_BG2.usd's
        # mimic joints with naturalFrequency 0), so both fingers, base and tip, always close by the same angle and an
        # object ends up centered between them. With a drive on joints 2-4 too (FFW_BG2.py's gripper_slave), the
        # drives fight the mimic constraints and contact pushes the fingers out of sync (lopsided grip, one finger
        # shoving the rod against the other). The actuators dict is rebuilt so the shared FFW_BG2_CFG is untouched.
        usd = os.path.join(os.path.dirname(FFW_BG2_CFG.spawn.usd_path), "FFW_BG2_rigid_mimic.usda")
        self.scene.robot = FFW_BG2_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot", spawn=FFW_BG2_CFG.spawn.replace(usd_path=usd))
        self.scene.robot.actuators = {**self.scene.robot.actuators,
                                      "gripper_slave": self.scene.robot.actuators["gripper_slave"].replace(
                                          stiffness=0.0, damping=0.0)}

        # Table-top manipulation start pose (captured on the real FFW SG2, 2026-08-27; tabletop_manip_position.yaml).
        # The arms/lift/head share joint names and limits with BG2. Wheel steering joints are SG2-only and omitted.
        # init_state is rebuilt (not mutated) so the shared FFW_BG2_CFG used by other tasks is untouched.
        init_state = self.scene.robot.init_state
        self.scene.robot.init_state = init_state.replace(joint_pos={
            **init_state.joint_pos,
            "lift_joint": -0.0852,
            "arm_l_joint1": -1.5994, "arm_l_joint2": 0.4105, "arm_l_joint3": -2.3000, "arm_l_joint4": -1.0982,
            "arm_l_joint5": 2.0193, "arm_l_joint6": 0.7225, "arm_l_joint7": 0.1107,
            "arm_r_joint1": -1.5994, "arm_r_joint2": -0.4105, "arm_r_joint3": 2.3000, "arm_r_joint4": -1.0982,
            "arm_r_joint5": -2.0193, "arm_r_joint6": 0.7225, "arm_r_joint7": -0.1107,
            # The real gripper value is applied to all four finger joints (they mimic joint1 on the real robot).
            **{f"gripper_l_joint{i + 1}": 0.2577 for i in range(4)},
            **{f"gripper_r_joint{i + 1}": 0.2577 for i in range(4)},
            # In-limit placeholder: the USD limit is ~0.695, so the real 0.7563 is applied by the startup event below.
            "head_joint1": 0.69,
            "head_joint2": 0.0077,
        })
        # Raise head_joint1's sim limit (USD: 0.6951) and set its default to the real 0.7563.
        self.events.head_tilt_from_yaml = EventTerm(
            func=mdp.set_joint_default_beyond_usd_limit,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["head_joint1"]),
                "default_pos": 0.7563,
                "upper_limit": 0.80,
            },
        )

        # Joint reset configuration
        # Scale of 1.0 resets to the default pose above (0.0 would zero every joint)
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)

        # Reward configuration: set correct end-effector body
        ee_link_l = "gripper_l_rh_p12_rn_l2"
        self.rewards.end_effector_position_tracking_left.params["asset_cfg"].body_names = [ee_link_l]
        self.rewards.end_effector_position_tracking_fine_grained_left.params["asset_cfg"].body_names = [ee_link_l]
        self.rewards.end_effector_orientation_tracking_left.params["asset_cfg"].body_names = [ee_link_l]

        ee_link_r = "gripper_r_rh_p12_rn_r2"
        self.rewards.end_effector_position_tracking_right.params["asset_cfg"].body_names = [ee_link_r]
        self.rewards.end_effector_position_tracking_fine_grained_right.params["asset_cfg"].body_names = [ee_link_r]
        self.rewards.end_effector_orientation_tracking_right.params["asset_cfg"].body_names = [ee_link_r]

        # Action configuration (position: lift, arm_l, arm_r)
        self.actions.lift_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["lift_joint"],
            scale=0.5,
        )
        self.actions.arm_l_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["arm_l_joint[1-7]"],
            scale=0.5,
        )
        self.actions.arm_r_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["arm_r_joint[1-7]"],
            scale=0.5,
        )
        # Observation policy configuration
        self.observations.policy.joint_pos.params["asset_cfg"] = SceneEntityCfg(
            name="robot", joint_names=["arm_l_joint[1-7]", "arm_r_joint[1-7]", "lift_joint"]
        )
        self.observations.policy.joint_vel.params["asset_cfg"] = SceneEntityCfg(
            name="robot", joint_names=["arm_l_joint[1-7]", "arm_r_joint[1-7]", "lift_joint"]
        )

        self.commands.ee_pose_l.body_name = ee_link_l
        self.commands.ee_pose_r.body_name = ee_link_r


@configclass
class FFWBG2ReachEnvCfg_PLAY(FFWBG2ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
