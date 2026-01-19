#!/usr/bin/env python3
# Copyright (c) 2025, Kousheek Chakraborty
# SPDX-License-Identifier: BSD-3-Clause

"""Plot Bode magnitude/phase for the angular-velocity second-order model."""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import subprocess
import sys

import numpy as np


def _load_defaults() -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    try:
        from tasks.drone_racer.mdp.actions import ControlActionCfg

        cfg = ControlActionCfg()
        return tuple(cfg.omega_n), tuple(cfg.zeta)
    except Exception:
        return (40.0, 40.0, 10.0), (0.7, 0.7, 2.0)


def _compute_bode(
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


def _has_display() -> bool:
    if os.name == "nt" or sys.platform == "darwin":
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_image(path: pathlib.Path) -> bool:
    if not _has_display():
        return False
    if os.name == "nt":
        cmd = ["cmd", "/c", "start", "", str(path)]
    elif sys.platform == "darwin":
        cmd = ["open", str(path)]
    else:
        cmd = ["xdg-open", str(path)]
    try:
        subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except FileNotFoundError:
        return False
    return True


def _interactive_backends(matplotlib) -> set[str]:
    try:
        from matplotlib.backends import BackendFilter, backend_registry

        backends = backend_registry.list_builtin(BackendFilter.INTERACTIVE)
    except Exception:
        import matplotlib.rcsetup as rcsetup

        backends = rcsetup.interactive_bk
    return {bk.lower() for bk in backends}


def _try_import_pyplot(matplotlib, backend: str | None):
    if backend:
        try:
            matplotlib.use(backend, force=True)
        except Exception as exc:
            return None, exc
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        sys.modules.pop("matplotlib.pyplot", None)
        return None, exc
    return plt, None


def _setup_matplotlib(backend: str | None, want_show: bool):
    try:
        import matplotlib
    except ImportError as exc:
        raise SystemExit("matplotlib is required for plotting") from exc

    interactive_backends = _interactive_backends(matplotlib)
    if backend:
        plt, err = _try_import_pyplot(matplotlib, backend)
        if err:
            raise SystemExit(f"Failed to initialize backend '{backend}': {err}") from err
        return matplotlib, plt, matplotlib.get_backend().lower() in interactive_backends

    default_backend = matplotlib.get_backend()
    if want_show and _has_display():
        if default_backend.lower() not in interactive_backends:
            preferred = ["tkagg", "qtagg", "qt5agg", "macosx", "wxagg", "gtk3agg", "gtk4agg"]
            for candidate in preferred:
                if candidate not in interactive_backends:
                    continue
                plt, err = _try_import_pyplot(matplotlib, candidate)
                if err is None:
                    return matplotlib, plt, True
            try:
                matplotlib.use(default_backend, force=True)
            except Exception:
                pass

    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise SystemExit(f"Failed to initialize matplotlib backend '{matplotlib.get_backend()}': {exc}") from exc
    return matplotlib, plt, matplotlib.get_backend().lower() in interactive_backends


def main() -> None:
    omega_n_default, zeta_default = _load_defaults()

    parser = argparse.ArgumentParser(description="Plot Bode for angular velocity model.")
    parser.add_argument("--omega-n", nargs=3, type=float, default=omega_n_default)
    parser.add_argument("--zeta", nargs=3, type=float, default=zeta_default)
    parser.add_argument("--fmin", type=float, default=0.1)
    parser.add_argument("--fmax", type=float, default=100.0)
    parser.add_argument("--points", type=int, default=500)
    parser.add_argument("--save", type=str, default="ang_vel_model_bode.png")
    parser.add_argument("--backend", type=str, default=None, help="Matplotlib backend to use.")
    parser.add_argument("--no-show", action="store_true", help="Disable interactive display.")
    args = parser.parse_args()

    matplotlib, plt, is_interactive = _setup_matplotlib(args.backend, not args.no_show)

    freq_hz = np.logspace(math.log10(args.fmin), math.log10(args.fmax), args.points)
    omega_n = np.asarray(args.omega_n, dtype=float)
    zeta = np.asarray(args.zeta, dtype=float)

    mag_db, phase_deg = _compute_bode(omega_n, zeta, freq_hz)

    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    labels = ["roll", "pitch", "yaw"]
    for idx, label in enumerate(labels):
        ax_mag.semilogx(freq_hz, mag_db[idx], label=label)
        ax_phase.semilogx(freq_hz, phase_deg[idx], label=label)

    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_ylim(bottom=-20.0)
    ax_mag.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax_mag.legend(loc="best")

    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.grid(True, which="both", linestyle="--", linewidth=0.5)

    title = "Angular Velocity Model Bode"
    fig.suptitle(title)
    fig.tight_layout()

    output_path = pathlib.Path(args.save)
    fig.savefig(output_path, dpi=150)
    print(f"[INFO] Saved: {output_path}")

    if not args.no_show:
        if is_interactive:
            plt.show()
        else:
            if _open_image(output_path):
                print(f"[INFO] Opened: {output_path}")
            else:
                print(
                    f"[INFO] Backend '{matplotlib.get_backend()}' is non-interactive; "
                    "run with --backend TkAgg (or QtAgg) in a GUI session to show the plot."
                )


if __name__ == "__main__":
    main()
