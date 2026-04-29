import numpy as np

from state_2d import get_foot_placement_x


def get_swing_height(tau: float, h0: float, h_target: float) -> float:
    
    # if tau < 0.5:
    #     return h0 + (h_target - h0) * np.sin(np.pi * tau)
    # else:
    #     return h_target * np.sin(np.pi * tau)
    tau_clamped = max(tau, 0.0)
    h_mid = max(1.1 * h0, h_target)

    if tau_clamped < 0.5:
        return h0 + (h_mid - h0) * np.sin(np.pi * tau_clamped)
    else:
        return h_mid * np.sin(np.pi * tau_clamped)
        # return h_mid * np.sin(np.pi * (0.5 + 1.2 * (tau_clamped - 0.5)))


def get_swing_foot_target_2d(
    p_x: float,
    tau: float,
    h0: float,
    h_target: float,
) -> np.ndarray:
    z_swing = get_swing_height(tau, h0, h_target)
    return np.array([p_x, 0.0, z_swing])


def get_walking_reference_2d(model, data, stance_side: str, v_des: float, tau: float, h0: float, h_target: float, dot_xi_des: float = 0.0, K_xi: float = 1.0, gravity: float = 9.81):
    foothold = get_foot_placement_x(model, data, stance_side, v_des, dot_xi_des=dot_xi_des, K_xi=K_xi, gravity=gravity)
    swing_target = get_swing_foot_target_2d(foothold["p_x"], tau, h0, h_target)

    return {
        "p_x": foothold["p_x"],
        "xi": foothold["xi"],
        "xi_des": foothold["xi_des"],
        "omega": foothold["omega"],
        "swing_target": swing_target,
        "z_swing": swing_target[2],
    }
