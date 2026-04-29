import mujoco
import numpy as np

from kinematics_2d import get_foot_jacobian_in_world
from state_2d import get_stance_frame_in_world, get_torso_and_feet_position, get_torso_and_feet_velocity


def get_swing_foot_tracking_velocity(
    model,
    data,
    stance_side: str,
    swing_side: str,
    swing_target: np.ndarray,
    Kp_x: float = 5.0,
    Kp_z: float = 5.0,
):
    positions = get_torso_and_feet_position(model, data)
    velocities = get_torso_and_feet_velocity(model, data)
    stance_frame = get_stance_frame_in_world(model, data, stance_side)
    w_p_stance = stance_frame["w_p_stance"]
    w_R_stance = stance_frame["w_R_stance"]

    swing = swing_side.lower()
    if swing == "right":
        w_p_swing = positions["w_p_rf"]
        w_v_swing = velocities["w_v_rf"]
    elif swing == "left":
        w_p_swing = positions["w_p_lf"]
        w_v_swing = velocities["w_v_lf"]
    else:
        raise ValueError("swing_side must be 'right' or 'left'.")

    delta = w_R_stance.T @ (w_p_swing - w_p_stance)
    position_error = swing_target - delta
    stance_v_des = np.zeros(3)
    stance_v_des[0] = Kp_x * position_error[0]
    stance_v_des[2] = Kp_z * position_error[2]

    w_v_des = np.zeros(3)
    w_v_des = w_R_stance @ stance_v_des

    return {
        "w_v_des": w_v_des,
        "stance_v_des": stance_v_des,
        "position_error": position_error,
        "w_p_swing": w_p_swing,
        "w_v_swing": w_v_swing,
        "delta": delta,
    }


def get_swing_joint_velocity_command(
    model,
    data,
    stance_side: str,
    swing_side: str,
    swing_target: np.ndarray,
    Kp_x: float = 5.0,
    Kp_z: float = 5.0,
    damping: float = 1e-4,
):
    tracking = get_swing_foot_tracking_velocity(
        model,
        data,
        stance_side,
        swing_side,
        swing_target,
        Kp_x=Kp_x,
        Kp_z=Kp_z,
    )
    jacp, _ = get_foot_jacobian_in_world(model, data, swing_side)

    hip_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{swing_side}_hip")
    knee_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{swing_side}_knee")
    if hip_joint_id < 0 or knee_joint_id < 0:
        raise RuntimeError(f"Swing leg joints for side '{swing_side}' not found.")

    swing_dof_ids = np.array(
        [
            model.jnt_dofadr[hip_joint_id],
            model.jnt_dofadr[knee_joint_id],
        ]
    )

    Jxz = jacp[[0, 2], :][:, swing_dof_ids]
    vxz_des = tracking["w_v_des"][[0, 2]]

    JT = Jxz.T
    dq_swing = JT @ np.linalg.solve(Jxz @ JT + damping * np.eye(2), vxz_des)
    dq_des = np.zeros(model.nv)
    dq_des[swing_dof_ids] = dq_swing

    return {
        "dq_des": dq_des,
        "dq_swing": dq_swing,
        "swing_dof_ids": swing_dof_ids,
        "w_v_des": tracking["w_v_des"],
        "position_error": tracking["position_error"],
    }
