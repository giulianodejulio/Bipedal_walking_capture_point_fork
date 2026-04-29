import mujoco
import numpy as np

from kinematics_2d import get_foot_position_in_world, get_foot_velocity_in_world


def get_robot_state(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    return np.concatenate((data.qpos.copy(), data.qvel.copy()))


def get_torso_and_feet_position(model: mujoco.MjModel, data: mujoco.MjData):
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    if torso_id < 0:
        raise RuntimeError("Body 'torso' not found.")

    w_p_torso = data.xpos[torso_id].copy()
    w_p_rf = get_foot_position_in_world(model, data, "right")
    w_p_lf = get_foot_position_in_world(model, data, "left")

    return {
        "w_p_torso": w_p_torso,
        "w_p_rf": w_p_rf,
        "w_p_lf": w_p_lf,
    }


def get_torso_and_feet_velocity(model: mujoco.MjModel, data: mujoco.MjData):
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    if torso_id < 0:
        raise RuntimeError("Body 'torso' not found.")

    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, data.xpos[torso_id], torso_id)
    w_v_torso = jacp @ data.qvel
    w_v_rf = get_foot_velocity_in_world(model, data, "right")
    w_v_lf = get_foot_velocity_in_world(model, data, "left")

    return {
        "w_v_torso": w_v_torso,
        "w_v_rf": w_v_rf,
        "w_v_lf": w_v_lf,
    }


def get_stance_frame_in_world(model: mujoco.MjModel, data: mujoco.MjData, stance_side: str):
    positions = get_torso_and_feet_position(model, data)
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    if torso_id < 0:
        raise RuntimeError("Body 'torso' not found.")

    stance = stance_side.lower()
    if stance == "right":
        w_p_stance = positions["w_p_rf"]
    elif stance == "left":
        w_p_stance = positions["w_p_lf"]
    else:
        raise ValueError("stance_side must be 'right' or 'left'.")

    w_R_torso = data.xmat[torso_id].reshape(3, 3)
    x_torso = w_R_torso[:, 0]
    z_stance = np.array([0.0, 0.0, 1.0])
    x_stance = x_torso - np.dot(x_torso, z_stance) * z_stance
    x_norm = np.linalg.norm(x_stance)
    if x_norm <= 1e-8:
        x_stance = np.array([1.0, 0.0, 0.0])
    else:
        x_stance /= x_norm
    y_stance = np.cross(z_stance, x_stance)
    w_R_stance = np.column_stack((x_stance, y_stance, z_stance))

    return {
        "w_p_stance": w_p_stance,
        "w_R_stance": w_R_stance,
    }


def get_walking_observables_2d(model: mujoco.MjModel, data: mujoco.MjData, stance_side: str):
    positions = get_torso_and_feet_position(model, data)
    velocities = get_torso_and_feet_velocity(model, data)
    stance_frame = get_stance_frame_in_world(model, data, stance_side)

    stance = stance_side.lower()
    if stance == "right":
        w_p_swing = positions["w_p_lf"]
        w_v_swing = velocities["w_v_lf"]
    elif stance == "left":
        w_p_swing = positions["w_p_rf"]
        w_v_swing = velocities["w_v_rf"]
    else:
        raise ValueError("stance_side must be 'right' or 'left'.")

    w_p_stance = stance_frame["w_p_stance"]
    w_R_stance = stance_frame["w_R_stance"]
    w_v_stance = np.zeros(3)
    w_p_torso = positions["w_p_torso"]
    w_v_torso = velocities["w_v_torso"]

    gamma = w_R_stance.T @ (w_p_torso - w_p_stance)
    rho = w_R_stance.T @ (w_p_swing - w_p_stance)
    gamma_dot = w_R_stance.T @ (w_v_torso - w_v_stance)
    rho_dot = w_R_stance.T @ (w_v_swing - w_v_stance)

    return {
        "gamma_x": gamma[0],
        "gamma_z": gamma[2],
        "rho_x": rho[0],
        "rho_z": rho[2],
        "gamma_dot_x": gamma_dot[0],
        "gamma_dot_z": gamma_dot[2],
        "rho_dot_x": rho_dot[0],
        "rho_dot_z": rho_dot[2],
    }


def get_capture_point_2d(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stance_side: str,
    gravity: float = 9.81,
):
    observables = get_walking_observables_2d(model, data, stance_side)
    gamma_z = float(observables["gamma_z"])
    if gamma_z <= 0.0:
        raise ValueError("gamma_z must be positive to compute omega.")

    omega = np.sqrt(gravity / gamma_z)
    xi = observables["gamma_x"] + observables["gamma_dot_x"] / omega

    return {
        "omega": omega,
        "xi": xi,
        "gamma_x": observables["gamma_x"],
        "gamma_z": observables["gamma_z"],
        "gamma_dot_x": observables["gamma_dot_x"],
    }


def get_foot_placement_x(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stance_side: str,
    v_des: float,
    dot_xi_des: float = 0.0,
    K_xi: float = 1.0,
    gravity: float = 9.81,
):
    capture_point = get_capture_point_2d(model, data, stance_side, gravity)
    omega = float(capture_point["omega"])
    xi = float(capture_point["xi"])
    gamma_x = float(capture_point["gamma_x"])

    xi_des = gamma_x + v_des / omega
    p_x = xi - dot_xi_des / omega + K_xi * (xi - xi_des)

    return {
        "p_x": p_x,
        "xi": xi,
        "xi_des": xi_des,
        "omega": omega,
        "dot_xi_des": dot_xi_des,
    }
