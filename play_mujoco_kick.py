import os
import sys
import glob
import yaml
import select
import argparse
import numpy as np
import torch
import mujoco, mujoco.viewer
from utils.model import *


def quat_rotate_inverse(q, v):
    q_w = q[-1]
    q_vec = q[:3]
    a = v * (2.0 * q_w**2 - 1.0)
    b = np.cross(q_vec, v) * (q_w * 2.0)
    c = q_vec * (np.dot(q_vec, v) * 2.0)
    return a - b + c


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, type=str, help="Name of the task to run (e.g., HumanoidKickWithBall).")
    parser.add_argument("--checkpoint", type=str, help="Path of model checkpoint to load. Overrides config file if provided.")
    args = parser.parse_args()
    cfg_file = os.path.join("envs", "{}.yaml".format(args.task))
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    if args.checkpoint is not None:
        cfg["basic"]["checkpoint"] = args.checkpoint

    model = ActorCritic(cfg["env"]["num_actions"], cfg["env"]["num_observations"], cfg["env"]["num_privileged_obs"])
    if not cfg["basic"]["checkpoint"] or (cfg["basic"]["checkpoint"] == "-1") or (cfg["basic"]["checkpoint"] == -1):
        cfg["basic"]["checkpoint"] = sorted(glob.glob(os.path.join("logs", "**/*.pth"), recursive=True), key=os.path.getmtime)[-1]
    print("Loading model from {}".format(cfg["basic"]["checkpoint"]))
    model_dict = torch.load(cfg["basic"]["checkpoint"], map_location="cpu", weights_only=True)
    model.load_state_dict(model_dict["model"])

    # Load MuJoCo model with ball
    mj_model = mujoco.MjModel.from_xml_path(cfg["asset"]["mujoco_file"])
    mj_model.opt.timestep = cfg["sim"]["dt"]
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_resetData(mj_model, mj_data)
    
    # Set up PD gains
    default_dof_pos = np.zeros(mj_model.nu, dtype=np.float32)
    dof_stiffness = np.zeros(mj_model.nu, dtype=np.float32)
    dof_damping = np.zeros(mj_model.nu, dtype=np.float32)
    for i in range(mj_model.nu):
        found = False
        for name in cfg["init_state"]["default_joint_angles"].keys():
            if name in mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i):
                default_dof_pos[i] = cfg["init_state"]["default_joint_angles"][name]
                found = True
        if not found:
            default_dof_pos[i] = cfg["init_state"]["default_joint_angles"]["default"]

        found = False
        for name in cfg["control"]["stiffness"].keys():
            if name in mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i):
                dof_stiffness[i] = cfg["control"]["stiffness"][name]
                dof_damping[i] = cfg["control"]["damping"][name]
                found = True
        if not found:
            raise ValueError(f"PD gain of joint {mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)} were not defined")

    # Initialize robot position
    mj_data.qpos = np.concatenate([
        np.array(cfg["init_state"]["pos"], dtype=np.float32),  # robot base pos
        np.array(cfg["init_state"]["rot"][3:4] + cfg["init_state"]["rot"][0:3], dtype=np.float32),  # robot quat
        default_dof_pos,  # robot joints
        np.array([0.8, 0.0, 0.11], dtype=np.float32),  # ball pos
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),  # ball quat (w,x,y,z)
    ])
    mujoco.mj_forward(mj_model, mj_data)

    # Find ball body ID
    ball_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "ball")

    actions = np.zeros(cfg["env"]["num_actions"], dtype=np.float32)
    dof_targets = np.zeros(default_dof_pos.shape, dtype=np.float32)
    gait_frequency = np.average(cfg["commands"]["gait_frequency"])
    gait_process = 0.0
    goal_yaw = 0.0
    it = 0

    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.elevation = -20
        viewer.cam.distance = 3.0
        print("MuJoCo Kicking Policy Tester")
        print("===========================")
        print("Enter: ball_x ball_y goal_yaw")
        print("Example: 0.8 0.1 0.2")
        print("Press 'r' to reset ball position")
        print("> ", end="", flush=True)
        
        while viewer.is_running():
            # Handle user input for ball placement
            if select.select([sys.stdin], [], [], 0)[0]:
                try:
                    user_input = sys.stdin.readline().strip()
                    if user_input.lower() == 'r':
                        # Reset ball to default
                        ball_qpos_idx = 7 + mj_model.nu
                        mj_data.qpos[ball_qpos_idx:ball_qpos_idx+3] = [0.8, 0.0, 0.11]
                        mj_data.qpos[ball_qpos_idx+3:ball_qpos_idx+7] = [1, 0, 0, 0]
                        mj_data.qvel[ball_qpos_idx-1:ball_qpos_idx+5] = 0.0
                        goal_yaw = 0.0
                        print("Ball reset to default position")
                        print("> ", end="", flush=True)
                    else:
                        parts = user_input.split()
                        if len(parts) == 3:
                            ball_x, ball_y, goal_yaw = map(float, parts)
                            # Update ball position in MuJoCo
                            ball_qpos_idx = 7 + mj_model.nu
                            mj_data.qpos[ball_qpos_idx:ball_qpos_idx+3] = [ball_x, ball_y, 0.11]
                            mj_data.qpos[ball_qpos_idx+3:ball_qpos_idx+7] = [1, 0, 0, 0]
                            mj_data.qvel[ball_qpos_idx-1:ball_qpos_idx+5] = 0.0
                            print(f"Ball: ({ball_x:.2f}, {ball_y:.2f}), Goal: {goal_yaw:.2f} rad")
                            print("> ", end="", flush=True)
                        else:
                            print("Invalid input. Enter: ball_x ball_y goal_yaw")
                            print("> ", end="", flush=True)
                except ValueError:
                    print("Invalid input. Enter three numbers.")
                    print("> ", end="", flush=True)

            # Read robot state
            dof_pos = mj_data.qpos[7:7+mj_model.nu].astype(np.float32)
            dof_vel = mj_data.qvel[6:6+mj_model.nu].astype(np.float32)
            quat = mj_data.sensor("orientation").data[[1, 2, 3, 0]].astype(np.float32)
            base_ang_vel = mj_data.sensor("angular-velocity").data.astype(np.float32)
            base_pos = mj_data.qpos[0:3].astype(np.float32)
            projected_gravity = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))

            # Read ball state
            ball_pos = mj_data.xpos[ball_body_id].astype(np.float32)
            ball_vel = mj_data.cvel[ball_body_id, 3:6].astype(np.float32)  # Linear velocity

            # Compute ball relative to base
            ball_rel_world = ball_pos - base_pos
            ball_rel_base = quat_rotate_inverse(quat, ball_rel_world)

            # Goal direction
            goal_dir = np.array([np.cos(goal_yaw), np.sin(goal_yaw)], dtype=np.float32)

            if it % cfg["control"]["decimation"] == 0:
                # Build HumanoidKickWithBall observation (52 dims)
                obs = np.zeros(cfg["env"]["num_observations"], dtype=np.float32)
                idx = 0
                obs[idx:idx+3] = projected_gravity * cfg["normalization"]["gravity"]; idx += 3
                obs[idx:idx+3] = base_ang_vel * cfg["normalization"]["ang_vel"]; idx += 3
                obs[idx:idx+3] = ball_rel_base; idx += 3
                obs[idx:idx+3] = ball_vel; idx += 3  # Ball velocity (NEW!)
                obs[idx:idx+2] = goal_dir; idx += 2
                obs[idx] = np.cos(2 * np.pi * gait_process) * (gait_frequency > 1.0e-8); idx += 1
                obs[idx] = np.sin(2 * np.pi * gait_process) * (gait_frequency > 1.0e-8); idx += 1
                obs[idx:idx+12] = (dof_pos - default_dof_pos) * cfg["normalization"]["dof_pos"]; idx += 12
                obs[idx:idx+12] = dof_vel * cfg["normalization"]["dof_vel"]; idx += 12
                obs[idx:idx+12] = actions

                # Policy inference
                dist = model.act(torch.tensor(obs).unsqueeze(0))
                actions[:] = dist.loc.detach().numpy()
                actions[:] = np.clip(actions, -cfg["normalization"]["clip_actions"], cfg["normalization"]["clip_actions"])
                dof_targets[:] = default_dof_pos + cfg["control"]["action_scale"] * actions

            # Apply PD control
            mj_data.ctrl = np.clip(
                dof_stiffness * (dof_targets - dof_pos) - dof_damping * dof_vel,
                mj_model.actuator_ctrlrange[:, 0],
                mj_model.actuator_ctrlrange[:, 1],
            )

            # Step physics
            mujoco.mj_step(mj_model, mj_data)
            
            # Camera follows robot
            viewer.cam.lookat[:] = mj_data.qpos[0:3]
            viewer.sync()
            
            it += 1
            gait_process = np.fmod(gait_process + cfg["sim"]["dt"] * gait_frequency, 1.0)

