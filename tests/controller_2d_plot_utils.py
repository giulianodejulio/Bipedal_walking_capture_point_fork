from pathlib import Path
from typing import List

import matplotlib
import numpy as np

matplotlib.use("Agg")

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


def _render_plot(
    time_array: np.ndarray,
    target_array: np.ndarray,
    actual_array: np.ndarray,
    z_swing_array: np.ndarray,
    torque_array: np.ndarray,
    contact_array: np.ndarray,
    png_path: Path,
    use_tex: bool,
) -> None:
    with matplotlib.rc_context(
        {
            "text.usetex": use_tex,
            "font.family": "serif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
        }
    ):
        fig, axes = plt.subplots(2, 2, sharex=True, figsize=(6.8, 4.6))
        axes = axes.reshape(2, 2)

        axes[0, 0].plot(time_array, target_array[:, 0], label=r"${}^{st\:foot}\rho^{des}[0]$", linewidth=2.0, linestyle="--", color="tab:blue")
        axes[0, 0].plot(time_array, actual_array[:, 0], label=r"${}^{st\:foot}\rho[0]$", linewidth=1.5, color="tab:blue")
        axes[0, 0].set_ylabel(r"$x\ [m]$")
        axes[0, 0].grid(True)
        axes[0, 0].legend()

        axes[0, 1].plot(time_array, target_array[:, 2], label=r"${}^{st\:foot}\rho^{des}[2]$", linewidth=2.0, linestyle="--", color="tab:orange")
        axes[0, 1].plot(time_array, actual_array[:, 2], label=r"${}^{st\:foot}\rho[2]$", linewidth=1.5, color="tab:orange")
        final_target_z = float(target_array[-1, 2])
        y_ticks = list(axes[0, 1].get_yticks())
        if not any(abs(tick - final_target_z) < 1e-9 for tick in y_ticks):
            y_ticks.append(final_target_z)
            y_ticks.sort()
            axes[0, 1].set_yticks(y_ticks)
        axes[0, 1].set_ylabel(r"$z\ [m]$")
        axes[0, 1].grid(True)
        axes[0, 1].legend()

        axes[1, 0].plot(time_array, torque_array[:, 0], label=r"$\tau_{hip}$", linewidth=1.6, color="tab:green")
        axes[1, 0].plot(time_array, torque_array[:, 1], label=r"$\tau_{knee}$", linewidth=1.6, color="tab:red")
        axes[1, 0].set_ylabel(r"$\tau\ [Nm]$")
        axes[1, 0].set_xlabel(r"$time\ [s]$")
        axes[1, 0].grid(True)
        axes[1, 0].legend()

        axes[1, 1].step(time_array, contact_array, where="post", linewidth=1.6, color="tab:purple", label=r"$contact$")
        axes[1, 1].set_ylabel(r"$c\in\{0,1\}$")
        axes[1, 1].set_xlabel(r"$time\ [s]$")
        axes[1, 1].set_ylim(-0.1, 1.1)
        axes[1, 1].set_yticks([0.0, 1.0])
        axes[1, 1].grid(True)
        axes[1, 1].legend()

        plt.tight_layout(pad=0.35, h_pad=0.45, w_pad=0.45)
        fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def plot_swing_tracking(
    output_dir: Path,
    run_name: str,
    time_history: List[float],
    target_history: List[np.ndarray],
    actual_history: List[np.ndarray],
    z_swing_history: List[float],
    torque_history: List[np.ndarray],
    contact_history: List[float],
) -> None:
    if not time_history:
        print("No swing tracking samples collected.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    time_array = np.array(time_history)
    target_array = np.vstack(target_history)
    actual_array = np.vstack(actual_history)
    z_swing_array = np.array(z_swing_history)
    torque_array = np.vstack(torque_history)
    contact_array = np.array(contact_history)
    npz_path = output_dir / f"{run_name}_tracking.npz"
    png_path = output_dir / f"{run_name}_tracking.png"

    np.savez(
        npz_path,
        time=time_array,
        target=target_array,
        actual=actual_array,
        z_swing=z_swing_array,
        torque=torque_array,
        contact=contact_array,
    )
    print(f"Saved swing tracking data to {npz_path}")

    if plt is None:
        print("matplotlib is not installed; skipping plot generation.")
        return

    try:
        _render_plot(time_array, target_array, actual_array, z_swing_array, torque_array, contact_array, png_path, use_tex=True)
    except RuntimeError as exc:
        print(f"LaTeX rendering failed ({exc}); falling back to Matplotlib mathtext.")
        _render_plot(time_array, target_array, actual_array, z_swing_array, torque_array, contact_array, png_path, use_tex=False)
    print(f"Saved swing tracking plot to {png_path}")
