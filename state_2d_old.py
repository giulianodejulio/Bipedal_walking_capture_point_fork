from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class BodyState2D:
    name: str
    position_world: np.ndarray
    velocity_world: np.ndarray
    pitch: float
    angular_velocity_y: float


@dataclass
class RobotState2D:
    torso: BodyState2D
    right_foot_world: np.ndarray
    left_foot_world: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray


def _body_id(model: mujoco.MjModel, body_name: str) -> int:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body_id < 0:
        raise RuntimeError(f"Body '{body_name}' not found in model.")
    return body_id


def _rotation_matrix_y(pitch: float) -> np.ndarray:
    c = np.cos(pitch)
    s = np.sin(pitch)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _pitch_from_body_xmat(xmat: np.ndarray) -> float:
    rotation = xmat.reshape(3, 3)
    return float(np.arctan2(rotation[0, 2], rotation[0, 0]))


def _body_state_2d(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> BodyState2D:
    body_id = _body_id(model, body_name)
    pitch = _pitch_from_body_xmat(data.xmat[body_id])
    return BodyState2D(
        name=body_name,
        position_world=data.xpos[body_id].copy(),
        velocity_world=data.cvel[body_id, 3:].copy(),
        pitch=pitch,
        angular_velocity_y=float(data.cvel[body_id, 1]),
    )


def get_robot_state_2d(model: mujoco.MjModel, data: mujoco.MjData) -> RobotState2D:
    """
    Read the main world-frame state variables for the 2D biped model.
    """
    torso = _body_state_2d(model, data, "torso")
    right_foot_world = data.xpos[_body_id(model, "right_shin")].copy()
    left_foot_world = data.xpos[_body_id(model, "left_shin")].copy()
    return RobotState2D(
        torso=torso,
        right_foot_world=right_foot_world,
        left_foot_world=left_foot_world,
        qpos=data.qpos.copy(),
        qvel=data.qvel.copy(),
    )


def foot_in_stance_frame(foot_world: np.ndarray, stance_world: np.ndarray, stance_pitch: float) -> np.ndarray:
    """
    Express a world-frame point in the local frame of the stance foot.
    """
    rotation_world_from_stance = _rotation_matrix_y(stance_pitch)
    return rotation_world_from_stance.T @ (foot_world - stance_world)


def swing_foot_in_stance_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    stance_side: str,
) -> np.ndarray:
    """
    Return the swing-foot position expressed in the frame of the stance foot.

    stance_side must be either "right" or "left".
    """
    stance = stance_side.lower()
    if stance == "right":
        stance_name = "right_shin"
        swing_name = "left_shin"
    elif stance == "left":
        stance_name = "left_shin"
        swing_name = "right_shin"
    else:
        raise ValueError("stance_side must be 'right' or 'left'.")

    stance_id = _body_id(model, stance_name)
    swing_id = _body_id(model, swing_name)
    stance_pitch = _pitch_from_body_xmat(data.xmat[stance_id])
    return foot_in_stance_frame(data.xpos[swing_id], data.xpos[stance_id], stance_pitch)
