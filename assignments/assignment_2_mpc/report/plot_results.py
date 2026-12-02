"""Validate saved walking results and draw the report's speed-tracking figure.

Run with the Assignment 2 Python environment from any directory:
    python assignments/assignment_2_mpc/report/plot_results.py

The plotted planned speed uses exactly the trailing 28-sample (0.56 s)
average used by _save_results(). The figure retains transient samples;
RMSE verification applies the separate 1 s / 2 s settling masks.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import numpy as np


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent / "outputs"
DT = 0.02
CYCLE_TICKS = 28
RUNS = (
    ("mpc", "(a) Constant target: 0.05 m/s"),
    ("speed_schedule", "(b) Scheduled target: 0.03 / 0.08 / 0.04 m/s"),
)


def load_and_verify(name):
    folder = OUTPUTS / name
    data = np.genfromtxt(folder / "trajectory.csv", delimiter=",", names=True)
    summary = json.loads((folder / "result.json").read_text())
    t, target = data["time"], data["target_speed"]
    np.testing.assert_allclose(np.diff(t), DT, atol=1e-12)
    assert round(float(t[-1]), 2) == summary["seconds"]

    changed = np.diff(target, prepend=np.nan) != 0
    last_change = np.maximum.accumulate(np.where(changed, t, -np.inf))
    average = np.convolve(data["plan_speed"], np.ones(CYCLE_TICKS) / CYCLE_TICKS)[:len(t)]
    planned_mask = ((t - last_change >= 1.0 - 1e-9)
                    & (np.arange(len(t)) >= CYCLE_TICKS - 1))
    measured_mask = np.isfinite(data["real_cycle_speed"]) & (t >= last_change + 2.0)
    plan_rmse = float(np.sqrt(np.mean((average[planned_mask] - target[planned_mask])**2)))
    real_rmse = float(np.sqrt(np.mean((data["real_cycle_speed"][measured_mask]
                                     - target[measured_mask])**2)))
    np.testing.assert_allclose(plan_rmse, summary["plan_speed_rmse_m_s"], rtol=1e-12)
    np.testing.assert_allclose(real_rmse, summary["real_speed_rmse_m_s"], rtol=1e-12)
    for columns, key in (
        (("plan_speed", "plan_speed_y"), "plan_peak_velocity_m_s"),
        (("plan_acc_x", "plan_acc_y"), "plan_peak_acceleration_m_s2"),
    ):
        np.testing.assert_allclose([np.max(np.abs(data[c])) for c in columns], summary[key])
    assert max(summary["plan_peak_velocity_m_s"]) <= 0.33 + 1e-8
    assert max(summary["plan_peak_acceleration_m_s2"]) <= 2.70 + 1e-8
    assert np.min(data["foot_lift"]) >= 0.030 - 1e-8
    assert np.max(data["foot_lift"]) <= 0.042 + 1e-8
    assert summary["passed"] and not summary["robot_fallen"]
    assert plan_rmse < 0.005 and real_rmse < 0.015
    assert summary["plan_zmp_outside_sole_mm"] < 5
    print(json.dumps({"run": name, "samples": len(t),
                      "scored_plan_samples": int(planned_mask.sum()),
                      "scored_measured_cycles": int(measured_mask.sum()),
                      "plan_rmse": plan_rmse, "real_rmse": real_rmse,
                      "lift_min_m": float(np.min(data["foot_lift"])),
                      "lift_max_m": float(np.max(data["foot_lift"]))}))
    return data, average


def main():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 8.7,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.6,
    })
    figure, axes = plt.subplots(1, 2, figsize=(6.30, 2.75), sharey=True)
    for ax, (name, title) in zip(axes, RUNS):
        data, average = load_and_verify(name)
        t = data["time"]
        ax.axvspan(0, 1, color="0.94", zorder=0)
        ax.step(t, data["target_speed"], where="post", color="0.15",
                linewidth=1.2, linestyle="--", label="Target")
        ax.plot(t, average, color="#25638e", linewidth=1.35,
                label="Planned, 0.56 s average")
        valid = np.isfinite(data["real_cycle_speed"])
        ax.plot(t[valid], data["real_cycle_speed"][valid], color="#b45e27",
                linewidth=0.85, marker="o", markersize=3, markeredgewidth=0.5,
                markeredgecolor="white", label="Measured cycle speed")
        ax.set(title=title, xlabel="Simulation time (s)", xlim=(0, t[-1]), ylim=(-0.004, 0.115))
        ax.xaxis.set_major_locator(MultipleLocator(2))
        ax.yaxis.set_major_locator(MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.grid(axis="y", color="0.88", linewidth=0.45)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(direction="out", width=0.6, length=3)
    axes[0].set_ylabel("Forward speed (m/s)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
                  bbox_to_anchor=(0.52, 0.005), handlelength=2, columnspacing=1.5)
    figure.subplots_adjust(left=0.09, right=0.975, bottom=0.255, top=0.87, wspace=0.16)
    assets = HERE / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    figure.savefig(assets / "speed_tracking.pdf", metadata={"Title": "Assignment 2 speed tracking"})
    figure.savefig(assets / "speed_tracking.png", dpi=250)
    plt.close(figure)


if __name__ == "__main__":
    main()
