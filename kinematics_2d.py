import mujoco
import numpy as np


def _rotation_y(theta: float) -> np.ndarray:
    c = np.cos(theta)
    s = np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _joint_position(model: mujoco.MjModel, data: mujoco.MjData, joint_name: str) -> float:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise RuntimeError(f"Joint '{joint_name}' not found.")
    qpos_adr = model.jnt_qposadr[joint_id]
    return float(data.qpos[qpos_adr])


def get_foot_position_in_world(model: mujoco.MjModel, data: mujoco.MjData, side: str):
    side = side.lower()
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'.")

    shin_body = f"{side}_shin"
    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    thigh_body = shin_body.replace("shin", "thigh")
    thigh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, thigh_body)
    shin_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, shin_body)
    if torso_id < 0:
        raise RuntimeError("Body 'torso' not found.")
    if thigh_id < 0:
        raise RuntimeError(f"Body '{thigh_body}' not found.")
    if shin_id < 0:
        raise RuntimeError(f"Body '{shin_body}' not found.")

    rootx = _joint_position(model, data, "rootx")
    rootz = _joint_position(model, data, "rootz")
    rooty = _joint_position(model, data, "rooty")
    hip = _joint_position(model, data, f"{side}_hip")
    knee = _joint_position(model, data, f"{side}_knee")

    w_p_torso = model.body_pos[torso_id].copy() + np.array([rootx, 0.0, rootz])
    w_R_torso = _rotation_y(rooty)

    torso_p_thigh = model.body_pos[thigh_id].copy()
    thigh_p_shin = model.body_pos[shin_id].copy()

    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{shin_body}_geom")
    if geom_id < 0:
        raise RuntimeError(f"Geom '{shin_body}_geom' not found.")
    shin_p_geom = model.geom_pos[geom_id].copy()
    half_length = model.geom_size[geom_id, 1]
    shin_p_footshin = shin_p_geom + np.array([0.0, 0.0, -half_length])

    w_p_hip = w_p_torso + w_R_torso @ torso_p_thigh
    w_R_thigh = w_R_torso @ _rotation_y(hip)

    w_p_shin = w_p_hip + w_R_thigh @ thigh_p_shin
    w_R_shin = w_R_thigh @ _rotation_y(knee)

    w_p_foot = w_p_shin + w_R_shin @ shin_p_footshin
    return w_p_foot


def get_foot_velocity_in_world(model: mujoco.MjModel, data: mujoco.MjData, side: str):
    side = side.lower()
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'.")

    shin_body = f"{side}_shin"
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, shin_body)
    if body_id < 0:
        raise RuntimeError(f"Body '{shin_body}' not found.")
    jacp, _ = get_foot_jacobian_in_world(model, data, side)
    return jacp @ data.qvel


def get_foot_jacobian_in_world(model: mujoco.MjModel, data: mujoco.MjData, side: str):
    side = side.lower()
    if side not in ("right", "left"):
        raise ValueError("side must be 'right' or 'left'.")

    shin_body = f"{side}_shin"
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, shin_body)
    if body_id < 0:
        raise RuntimeError(f"Body '{shin_body}' not found.")

    w_p_foot = get_foot_position_in_world(model, data, side)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jac(model, data, jacp, jacr, w_p_foot, body_id)
    return jacp, jacr
