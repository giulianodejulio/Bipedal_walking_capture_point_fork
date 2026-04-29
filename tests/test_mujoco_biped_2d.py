import time
from pathlib import Path

import mujoco
import mujoco.viewer


def main() -> None:
    model_path = Path(__file__).resolve().parent / "xml_files" / "biped.xml"
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)

    print("Bodies in model:")
    for body_id in range(model.nbody):
        print(f"  {body_id}: {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)}")

    # Keep the robot suspended above the ground with its default initial pose.
    data.qpos[:] = 0.0
    data.qpos[1] = 1.5
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        while viewer.is_running():
            viewer.sync()
            time.sleep(model.opt.timestep)


if __name__ == "__main__":
    main()
