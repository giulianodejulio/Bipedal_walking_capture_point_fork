import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TESTS_ROOT = Path(__file__).resolve().parent
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

from controller_2d import get_swing_joint_velocity_command
from controller_2d_plot_utils import plot_swing_tracking
from planner_2d import get_walking_reference_2d
from state_2d import get_stance_frame_in_world, get_torso_and_feet_position

IDENTITY_MAT = np.eye(3).reshape(-1)


def get_velocity_actuator_id_for_joint(model: mujoco.MjModel, joint_name: str) -> int:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    if joint_id < 0:
        raise RuntimeError(f"Joint '{joint_name}' not found.")

    for actuator_id in range(model.nu):
        if model.actuator_trnid[actuator_id, 0] == joint_id:
            return actuator_id
    raise RuntimeError(f"No actuator found for joint '{joint_name}'.")


def lock_torso(data: mujoco.MjData, torso_qpos: np.ndarray) -> None:
    data.qpos[:3] = torso_qpos
    data.qvel[:3] = 0.0
    data.qacc[:3] = 0.0


def add_visual_sphere(
    viewer: mujoco.viewer.Handle,
    position: np.ndarray,
    radius: float,
    rgba: np.ndarray,
) -> None:
    geom_id = viewer.user_scn.ngeom
    if geom_id >= viewer.user_scn.maxgeom:
        return

    mujoco.mjv_initGeom(
        viewer.user_scn.geoms[geom_id],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=np.array([radius, 0.0, 0.0]),
        pos=position,
        mat=IDENTITY_MAT,
        rgba=rgba,
    )
    viewer.user_scn.ngeom += 1


def add_visual_frame(
    viewer: mujoco.viewer.Handle,
    position: np.ndarray,
    rotation: np.ndarray,
    size: float = 0.15,
    alpha: float = 1.0,
) -> None:
    rotation = np.asarray(rotation).reshape(3, 3)
    colors = [
        np.array([1.0, 0.0, 0.0, alpha]),
        np.array([0.0, 1.0, 0.0, alpha]),
        np.array([0.0, 0.0, 1.0, alpha]),
    ]

    for i in range(3):
        if viewer.user_scn.ngeom >= viewer.user_scn.maxgeom:
            return
        axis_dir = rotation[:, i]
        start = position
        end = position + axis_dir * size
        mujoco.mjv_connector(
            viewer.user_scn.geoms[viewer.user_scn.ngeom],
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            width=size * 0.05,
            from_=start,
            to=end,
        )
        viewer.user_scn.geoms[viewer.user_scn.ngeom].rgba = colors[i]
        viewer.user_scn.ngeom += 1


def geoms_contacting_geoms(model: mujoco.MjModel, data: mujoco.MjData, source_geoms: List[str], target_geoms: List[str]) -> Dict[str, bool]:
    source_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        for geom_name in source_geoms
    }
    target_ids = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)
        for geom_name in target_geoms
    }
    contact = {geom_name: False for geom_name in source_geoms}

    for i in range(data.ncon):
        c = data.contact[i]
        if c.geom1 in source_ids and c.geom2 in target_ids:
            contact[model.geom(c.geom1).name] = True
        elif c.geom2 in source_ids and c.geom1 in target_ids:
            contact[model.geom(c.geom2).name] = True
    return contact


def get_swing_height_offset(model: mujoco.MjModel, data: mujoco.MjData, stance_side: str) -> float:
    positions = get_torso_and_feet_position(model, data)
    if stance_side == "right":
        return positions["w_p_lf"][2] - positions["w_p_rf"][2]
    return positions["w_p_rf"][2] - positions["w_p_lf"][2]


def get_swing_actuators(model: mujoco.MjModel, swing_side: str) -> Dict[str, int]:
    return {
        "hip": get_velocity_actuator_id_for_joint(model, f"{swing_side}_hip"),
        "knee": get_velocity_actuator_id_for_joint(model, f"{swing_side}_knee"),
    }


def swap_leg_roles(stance_side: str, swing_side: str) -> Tuple[str, str]:
    return swing_side, stance_side


def main() -> None:
    model_path = PROJECT_ROOT / "xml_files" / "biped.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    model.opt.gravity[:] = np.array([0.0, 0.0, -9.81])

    data.qpos[:] = 0.0
    data.qvel[:] = 0.0
    data.ctrl[:] = 0.0
    mujoco.mj_forward(model, data)

    torso_qpos = data.qpos[:3].copy()
    stance_side = "right"
    swing_side = "left"
    swing_actuators = get_swing_actuators(model, swing_side)

    T_swing = 1.5
    T_settle = 2.0
    min_step_time = 0.1
    v_des = 0.0
    h_target = 0.25
    touchdown_tau_start = 0.75
    touchdown_bias = 0.10
    h0 = get_swing_height_offset(model, data, stance_side)

    sim_running = {"value": False}
    start_time = time.time()
    pause_started = start_time
    paused_time = 0.0
    phase_started = start_time + T_settle
    contact_lifted = False
    swing_trail: List[np.ndarray] = []
    time_history: List[float] = []
    target_history: List[np.ndarray] = []
    actual_history: List[np.ndarray] = []
    z_swing_history: List[float] = []
    torque_history: List[np.ndarray] = []
    contact_history: List[float] = []
    foot_geoms = ["left_shin_geom", "right_shin_geom"]
    ground_geoms = ["ground"]
    last_swing_contact = None

    def key_callback(keycode: int) -> None:
        nonlocal pause_started, paused_time, phase_started
        if keycode == 32:  # space
            if sim_running["value"]:
                sim_running["value"] = False
                pause_started = time.time()
            else:
                now = time.time()
                sim_running["value"] = True
                pause_duration = now - pause_started
                paused_time += pause_duration
                phase_started += pause_duration

    try:
        with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
            viewer.opt.frame = mujoco.mjtFrame.mjFRAME_NONE

            while viewer.is_running():
                data.ctrl[:] = 0.0
                global_time = max(time.time() - start_time - paused_time, 0.0)
                tracking_active = global_time >= T_settle
                tracking_time = max(time.time() - phase_started, 0.0) if tracking_active else 0.0 # il max non è strettamente necessario.
                tau = min(tracking_time / T_swing, 1.0)
                reference = get_walking_reference_2d(
                    model,
                    data,
                    stance_side=stance_side,
                    v_des=v_des,
                    tau=tau,
                    h0=h0,
                    h_target=h_target,
                )
                reference["swing_target"] = reference["swing_target"].copy()
                if tracking_active and tau > touchdown_tau_start:
                    touchdown_alpha = min((tau - touchdown_tau_start) / (1.0 - touchdown_tau_start), 1.0)
                    reference["swing_target"][2] -= touchdown_bias * touchdown_alpha
                    reference["z_swing"] = float(reference["swing_target"][2])

                positions = get_torso_and_feet_position(model, data)
                w_p_stance = positions["w_p_rf"] if stance_side == "right" else positions["w_p_lf"]
                w_p_swing = positions["w_p_lf"] if swing_side == "left" else positions["w_p_rf"]
                stance_frame = get_stance_frame_in_world(model, data, stance_side)
                p_x_marker = w_p_stance + stance_frame["w_R_stance"] @ np.array([reference["p_x"], 0.0, 0.0])
                if stance_side == "left":
                    p_x_marker[1] -= 0.2
                else:
                    p_x_marker[1] += 0.2

                if sim_running["value"]:
                    if tracking_active:
                        command = get_swing_joint_velocity_command(
                            model,
                            data,
                            stance_side=stance_side,
                            swing_side=swing_side,
                            swing_target=reference["swing_target"],
                            Kp_x=5.0,
                            Kp_z=30,
                        )

                        data.ctrl[swing_actuators["hip"]] = command["dq_swing"][0]
                        data.ctrl[swing_actuators["knee"]] = command["dq_swing"][1]

                    lock_torso(data, torso_qpos)
                    mujoco.mj_step(model, data)
                    lock_torso(data, torso_qpos)
                    mujoco.mj_forward(model, data)

                    positions = get_torso_and_feet_position(model, data)
                    stance_frame = get_stance_frame_in_world(model, data, stance_side)
                    w_p_stance = positions["w_p_rf"] if stance_side == "right" else positions["w_p_lf"]
                    w_p_swing = positions["w_p_lf"] if swing_side == "left" else positions["w_p_rf"]

                    if tracking_active:
                        rho_actual = stance_frame["w_R_stance"].T @ (w_p_swing - w_p_stance)
                        contact = geoms_contacting_geoms(model, data, foot_geoms, ground_geoms)
                        swing_geom = f"{swing_side}_shin_geom"
                        swing_contact = contact[swing_geom]

                        if last_swing_contact is None or swing_contact != last_swing_contact:
                            print(
                                f"[contact] t={tracking_time:.3f}s swing={swing_side} geom={swing_geom} contact={int(swing_contact)}"
                            )
                            last_swing_contact = swing_contact

                        if not swing_contact:
                            contact_lifted = True

                        swing_trail.append(w_p_swing.copy())
                        time_history.append(tracking_time)
                        target_history.append(reference["swing_target"].copy())
                        actual_history.append(rho_actual.copy())
                        z_swing_history.append(float(reference["z_swing"]))
                        torque_history.append(
                            np.array(
                                [
                                    float(data.actuator_force[swing_actuators["hip"]]),
                                    float(data.actuator_force[swing_actuators["knee"]]),
                                ]
                            )
                        )
                        contact_history.append(1.0 if swing_contact else 0.0)

                        if contact_lifted and swing_contact:
                        # if contact_lifted and swing_contact and tracking_time >= min_step_time:
                            print(
                                f"[switch] t={tracking_time:.3f}s new_stance={swing_side} old_stance={stance_side}"
                            )
                            stance_side, swing_side = swap_leg_roles(stance_side, swing_side)
                            swing_actuators = get_swing_actuators(model, swing_side)
                            h0 = get_swing_height_offset(model, data, stance_side)
                            phase_started = time.time()
                            contact_lifted = False
                            last_swing_contact = None
                            swing_trail.clear()
                else:
                    lock_torso(data, torso_qpos)
                    mujoco.mj_forward(model, data)

                with viewer.lock():
                    viewer.user_scn.ngeom = 0
                    add_visual_frame(viewer, np.zeros(3), np.eye(3), size=0.25, alpha=0.9)
                    add_visual_frame(viewer, stance_frame["w_p_stance"], stance_frame["w_R_stance"], size=0.18, alpha=0.9)
                    add_visual_sphere(viewer, p_x_marker, 0.06, np.array([1.0, 0.8, 0.1, 0.95]))
                    add_visual_sphere(viewer, w_p_swing, 0.05, np.array([0.0, 1.0, 0.3, 0.95]))
                    for i, point in enumerate(swing_trail):
                        alpha = 0.15 + 0.75 * (i + 1) / max(len(swing_trail), 1)
                        add_visual_sphere(viewer, point, 0.015, np.array([0.2, 0.9, 1.0, alpha]))

                viewer.sync()
                time.sleep(model.opt.timestep)
    except KeyboardInterrupt:
        plot_swing_tracking(
            output_dir=TESTS_ROOT,
            run_name="test_controller_2d_2",
            time_history=time_history,
            target_history=target_history,
            actual_history=actual_history,
            z_swing_history=z_swing_history,
            torque_history=torque_history,
            contact_history=contact_history,
        )


if __name__ == "__main__":
    main()
