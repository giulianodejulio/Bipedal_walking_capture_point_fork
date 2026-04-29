import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from state_2d import get_torso_and_feet_position


IDENTITY_MAT = np.eye(3).reshape(-1)


def lock_torso(data: mujoco.MjData, torso_qpos: np.ndarray) -> None:
    data.qpos[:3] = torso_qpos
    data.qvel[:3] = 0.0
    data.qacc[:3] = 0.0


def add_visual_sphere(viewer: mujoco.viewer.Handle, position: np.ndarray, radius: float, rgba: np.ndarray) -> None:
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


def main(fixed_torso: bool) -> None:
    model_path = PROJECT_ROOT / "xml_files" / "biped.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    model.opt.gravity[:] = 0.0

    data.qpos[:] = 0.0
    data.qpos[1] = 1.5
    data.ctrl[:] = 0.0
    torso_qpos = data.qpos[:3].copy()
    mujoco.mj_forward(model, data)

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "right_hip")
    if joint_id < 0:
        raise RuntimeError("Joint 'right_hip' not found in model.")

    ctrl_id = None
    for actuator_id in range(model.nu):
        transmitted_joint_id = model.actuator_trnid[actuator_id, 0]
        if transmitted_joint_id == joint_id:
            ctrl_id = actuator_id
            break

    if ctrl_id is None:
        raise RuntimeError("No actuator associated with joint 'right_hip' was found.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        start_time = time.time()

        while viewer.is_running():
            sim_time = time.time() - start_time

            data.ctrl[:] = 0.0
            data.ctrl[ctrl_id] = -0.1 # 0.5 * np.cos(2.0 * sim_time)

            if fixed_torso:
                lock_torso(data, torso_qpos)

            mujoco.mj_step(model, data)

            if fixed_torso:
                lock_torso(data, torso_qpos)
                mujoco.mj_forward(model, data)

            positions = get_torso_and_feet_position(model, data)

            with viewer.lock():
                viewer.user_scn.ngeom = 0
                add_visual_sphere(viewer, positions["w_p_torso"], 0.12, np.array([1.0, 0.0, 0.0, 0.95]))
                add_visual_sphere(viewer, positions["w_p_rf"], 0.10, np.array([0.1, 0.4, 1.0, 0.95]))
                add_visual_sphere(viewer, positions["w_p_lf"], 0.10, np.array([0.0, 1.0, 0.3, 0.95]))

            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fixed-torso",
        action="store_true",
        help="Keep rootx, rootz, and rooty fixed during the simulation.",
    )
    args = parser.parse_args()
    main(fixed_torso=args.fixed_torso)
