#!/usr/bin/env python3
# Copyright (c) 2025, Kousheek Chakraborty
# SPDX-License-Identifier: BSD-3-Clause

"""Subscribe to ROS2 body-rate topics and compute Bode response with model comparison."""

from __future__ import annotations

import argparse
import math
import pathlib
import time

import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("matplotlib is required for plotting") from exc

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from std_msgs.msg import Float64MultiArray
except ImportError as exc:
    raise SystemExit("rclpy is required for ROS2 subscriptions") from exc


class AngularBodeCollector(Node):
    def __init__(self, cmd_topic: str, actual_topic: str, duration_s: float) -> None:
        super().__init__("angular_bode_collector")
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        self._cmd_times: list[float] = []
        self._cmd_rates: list[list[float]] = []
        self._act_times: list[float] = []
        self._act_rates: list[list[float]] = []
        self._duration_s = duration_s

        self.create_subscription(Float64MultiArray, cmd_topic, self._cmd_cb, qos_profile)
        self.create_subscription(Float64MultiArray, actual_topic, self._act_cb, qos_profile)

    def _cmd_cb(self, msg: Float64MultiArray) -> None:
        if len(msg.data) < 4:
            return
        self._cmd_times.append(float(msg.data[0]))
        self._cmd_rates.append([float(x) for x in msg.data[1:4]])

    def _act_cb(self, msg: Float64MultiArray) -> None:
        if len(msg.data) < 4:
            return
        self._act_times.append(float(msg.data[0]))
        self._act_rates.append([float(x) for x in msg.data[1:4]])

    def has_enough_data(self) -> bool:
        if not self._cmd_times or not self._act_times:
            return False
        start = max(self._cmd_times[0], self._act_times[0])
        end = min(self._cmd_times[-1], self._act_times[-1])
        return (end - start) >= self._duration_s

    def get_data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.asarray(self._cmd_times, dtype=float),
            np.asarray(self._cmd_rates, dtype=float),
            np.asarray(self._act_times, dtype=float),
            np.asarray(self._act_rates, dtype=float),
        )


def _resample_uniform(
    cmd_t: np.ndarray,
    cmd_u: np.ndarray,
    act_t: np.ndarray,
    act_y: np.ndarray,
    duration_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    start = max(cmd_t[0], act_t[0])
    end = min(cmd_t[-1], act_t[-1])
    end = min(end, start + duration_s)

    cmd_mask = (cmd_t >= start) & (cmd_t <= end)
    act_mask = (act_t >= start) & (act_t <= end)
    cmd_t = cmd_t[cmd_mask]
    cmd_u = cmd_u[cmd_mask]
    act_t = act_t[act_mask]
    act_y = act_y[act_mask]

    dt = np.median(np.diff(cmd_t))
    if not np.isfinite(dt) or dt <= 0.0:
        dt = (end - start) / max(len(cmd_t) - 1, 1)
    num = int(math.floor((end - start) / dt)) + 1
    t_uniform = start + np.arange(num) * dt

    u_uniform = np.zeros((num, 3), dtype=float)
    y_uniform = np.zeros((num, 3), dtype=float)
    for axis in range(3):
        u_uniform[:, axis] = np.interp(t_uniform, cmd_t, cmd_u[:, axis])
        y_uniform[:, axis] = np.interp(t_uniform, act_t, act_y[:, axis])

    return t_uniform, u_uniform, y_uniform, dt


def _compute_bode(u: np.ndarray, y: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window = np.hanning(u.shape[0])
    freq = np.fft.rfftfreq(u.shape[0], dt)
    mag_db = []
    phase_deg = []
    eps = 1e-12

    for axis in range(3):
        u_axis = (u[:, axis] - np.mean(u[:, axis])) * window
        y_axis = (y[:, axis] - np.mean(y[:, axis])) * window
        U = np.fft.rfft(u_axis)
        Y = np.fft.rfft(y_axis)
        Suu = U * np.conj(U)
        Syu = Y * np.conj(U)
        H = Syu / (Suu + eps)
        mag_db.append(20.0 * np.log10(np.maximum(np.abs(H), 1e-12)))
        phase_deg.append(np.unwrap(np.angle(H)) * 180.0 / math.pi)

    return freq, np.asarray(mag_db), np.asarray(phase_deg)


def _load_model_defaults() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    try:
        from tasks.drone_racer.mdp.actions import ControlActionCfg

        cfg = ControlActionCfg()
        return tuple(cfg.omega_n), tuple(cfg.zeta)
    except Exception:
        return (40.0, 40.0, 10.0), (0.7, 0.7, 2.0)


def _compute_model_bode(
    omega_n: np.ndarray,
    zeta: np.ndarray,
    freq_hz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    w = 2.0 * math.pi * freq_hz
    s = 1j * w
    mag_db = []
    phase_deg = []
    for idx in range(3):
        wn = omega_n[idx]
        zt = zeta[idx]
        h = wn**2 / (s**2 + 2.0 * zt * wn * s + wn**2)
        mag_db.append(20.0 * np.log10(np.maximum(np.abs(h), 1e-12)))
        phase_deg.append(np.unwrap(np.angle(h)) * 180.0 / math.pi)
    return np.asarray(mag_db), np.asarray(phase_deg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute Bode from ROS2 body-rate topics.")
    parser.add_argument("--cmd-topic", type=str, default="/drone/body_rate_cmd")
    parser.add_argument("--actual-topic", type=str, default="/drone/body_rate_actual")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--fmin", type=float, default=0.1)
    parser.add_argument("--fmax", type=float, default=100.0)
    parser.add_argument("--save", type=str, default="ang_vel_bode_ros2.png")
    parser.add_argument("--npz", type=str, default="ang_vel_bode_ros2.npz")
    parser.add_argument("--no-show", action="store_true", help="Disable interactive display.")
    args = parser.parse_args()

    rclpy.init()
    node = AngularBodeCollector(args.cmd_topic, args.actual_topic, args.duration)

    try:
        start_wall = time.time()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.has_enough_data():
                break
            if time.time() - start_wall > args.duration * 3.0:
                print("[WARNING] Timeout waiting for data; proceeding with what is available.")
                break
    finally:
        cmd_t, cmd_u, act_t, act_y = node.get_data()
        node.destroy_node()
        rclpy.shutdown()

    if cmd_t.size == 0 or act_t.size == 0:
        raise SystemExit("No data received on ROS2 topics.")

    t_uniform, u_uniform, y_uniform, dt = _resample_uniform(
        cmd_t, cmd_u, act_t, act_y, args.duration
    )
    freq, mag_db, phase_deg = _compute_bode(u_uniform, y_uniform, dt)

    freq_mask = (freq >= args.fmin) & (freq <= args.fmax)
    freq_plot = freq[freq_mask]
    mag_plot = mag_db[:, freq_mask]
    phase_plot = phase_deg[:, freq_mask]

    omega_n_default, zeta_default = _load_model_defaults()
    omega_n = np.asarray(omega_n_default, dtype=float)
    zeta = np.asarray(zeta_default, dtype=float)
    model_mag_db, model_phase_deg = _compute_model_bode(omega_n, zeta, freq_plot)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
        sharex="col",
        sharey="row",
    )
    ax_mag_meas, ax_mag_model = axes[0]
    ax_phase_meas, ax_phase_model = axes[1]
    labels = ["roll", "pitch", "yaw"]
    for idx, label in enumerate(labels):
        ax_mag_meas.semilogx(freq_plot, mag_plot[idx], label=label)
        ax_phase_meas.semilogx(freq_plot, phase_plot[idx], label=label)
        ax_mag_model.semilogx(freq_plot, model_mag_db[idx], label=label)
        ax_phase_model.semilogx(freq_plot, model_phase_deg[idx], label=label)

    ax_mag_meas.set_ylabel("Magnitude (dB)")
    ax_mag_meas.set_ylim(bottom=-20.0)
    ax_mag_meas.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax_mag_meas.legend(loc="best")
    ax_mag_meas.set_title("Measured (ROS2)")

    ax_phase_meas.set_xlabel("Frequency (Hz)")
    ax_phase_meas.set_ylabel("Phase (deg)")
    ax_phase_meas.grid(True, which="both", linestyle="--", linewidth=0.5)

    ax_mag_model.set_ylabel("Magnitude (dB)")
    ax_mag_model.set_ylim(bottom=-20.0)
    ax_mag_model.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax_mag_model.legend(loc="best")
    ax_mag_model.set_title("Model (actions.py)")

    ax_phase_model.set_xlabel("Frequency (Hz)")
    ax_phase_model.set_ylabel("Phase (deg)")
    ax_phase_model.grid(True, which="both", linestyle="--", linewidth=0.5)

    fig.suptitle("Angular Velocity Bode (ROS2 vs Model)")
    fig.tight_layout()

    save_path = pathlib.Path(args.save)
    fig.savefig(save_path, dpi=150)
    print(f"[INFO] Saved plot: {save_path}")

    npz_path = pathlib.Path(args.npz)
    np.savez(
        npz_path,
        time=t_uniform,
        cmd_rates=u_uniform,
        actual_rates=y_uniform,
        freq=freq_plot,
        mag_db=mag_plot,
        phase_deg=phase_plot,
        model_mag_db=model_mag_db,
        model_phase_deg=model_phase_deg,
        model_omega_n=omega_n,
        model_zeta=zeta,
        dt=dt,
    )
    print(f"[INFO] Saved data: {npz_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
