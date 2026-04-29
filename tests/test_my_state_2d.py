from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from state_2d import (
    get_foot_position_in_world,
    get_robot_state,
    get_torso_and_feet_position,
)


def main() -> None:
    model_path = Path(__file__).resolve().parent / "xml_files" / "biped.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    data.qpos[:] = 0.0
    data.qpos[1] = 0.0 # vedi pos del body torso
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    w_p_right_foot = get_foot_position_in_world(model, data, "right")
    w_p_left_foot = get_foot_position_in_world(model, data, "left")
    x_robot = get_robot_state(model, data)
    torso_and_feet = get_torso_and_feet_position(model, data)

    np.set_printoptions(precision=4, suppress=True)

    print("right foot world position:")
    print(w_p_right_foot)
    print()

    print("left foot world position:")
    print(w_p_left_foot)
    print()

    print("generalized robot state [q; qdot]:")
    print(x_robot)
    print()

    print("torso and feet position:")
    for key, value in torso_and_feet.items():
        print(f"{key}: {value}")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_WORLD
        while viewer.is_running():
            viewer.sync()


if __name__ == "__main__":
    main()
