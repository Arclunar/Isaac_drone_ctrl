#!/usr/bin/env python3
# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to plot angular velocity response data."""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def plot_angular_response(data_file):
    """Plot angular velocity response curves."""
    
    # Load data
    data = np.load(data_file)
    time = data['time']
    commanded_rate = data['commanded_rate']
    actual_rate = data['actual_rate']
    actions = data['actions']
    
    # Create figure with subplots
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    fig.suptitle('Angular Velocity Response Analysis', fontsize=16, fontweight='bold')
    
    axis_names = ['Roll', 'Pitch', 'Yaw']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    
    # Plot each axis
    for i, (name, color) in enumerate(zip(axis_names, colors)):
        ax = axes[i]
        
        # Plot commanded and actual rates
        ax.plot(time, commanded_rate[:, i], '--', label=f'{name} Command', 
                color=color, linewidth=2, alpha=0.8)
        ax.plot(time, actual_rate[:, i], '-', label=f'{name} Actual', 
                color=color, linewidth=1.5)
        
        ax.set_ylabel(f'{name} Rate\n(rad/s)', fontsize=10)
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.3)
        
        # Calculate and display metrics
        error = np.abs(commanded_rate[:, i] - actual_rate[:, i])
        mean_error = np.mean(error)
        max_error = np.max(error)
        
        # Add text box with metrics
        textstr = f'Mean Error: {mean_error:.3f}\nMax Error: {max_error:.3f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)
    
    # Plot tracking error
    ax = axes[3]
    error_norm = np.linalg.norm(commanded_rate - actual_rate, axis=1)
    ax.plot(time, error_norm, 'r-', linewidth=1.5, label='Tracking Error')
    ax.set_ylabel('Total Error\n(rad/s)', fontsize=10)
    ax.set_xlabel('Time (s)', fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    
    # Add stats
    mean_total = np.mean(error_norm)
    max_total = np.max(error_norm)
    std_total = np.std(error_norm)
    textstr = f'Mean: {mean_total:.3f}\nMax: {max_total:.3f}\nStd: {std_total:.3f}'
    props = dict(boxstyle='round', facecolor='lightcoral', alpha=0.5)
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    # Save figure
    output_file = Path(data_file).parent / 'angular_response_plot.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"[INFO] Plot saved to: {output_file}")
    
    # Show plot
    plt.show()


def calculate_response_metrics(data_file):
    """Calculate step response metrics (rise time, overshoot, settling time)."""
    
    data = np.load(data_file)
    time = data['time']
    commanded_rate = data['commanded_rate']
    actual_rate = data['actual_rate']
    
    print("\n" + "="*80)
    print("  Response Metrics Analysis")
    print("="*80)
    
    axis_names = ['Roll', 'Pitch', 'Yaw']
    
    for i, name in enumerate(axis_names):
        print(f"\n{name} Axis:")
        print("-" * 40)
        
        cmd = commanded_rate[:, i]
        act = actual_rate[:, i]
        
        # Find step changes (where command changes significantly)
        cmd_diff = np.abs(np.diff(cmd))
        step_indices = np.where(cmd_diff > 0.5)[0]
        
        if len(step_indices) > 0:
            # Analyze first step response
            step_idx = step_indices[0]
            start_time = time[step_idx]
            final_value = cmd[step_idx + 1]
            
            # Find where response is within 2% of final value
            settling_threshold = 0.02 * abs(final_value)
            settled_indices = np.where(
                np.abs(act[step_idx:] - final_value) < settling_threshold
            )[0]
            
            if len(settled_indices) > 0:
                settling_time = time[step_idx + settled_indices[0]] - start_time
                print(f"  Settling Time (2%): {settling_time:.3f} s")
            
            # Find rise time (10% to 90%)
            if abs(final_value) > 0.1:
                rise_10 = 0.1 * abs(final_value)
                rise_90 = 0.9 * abs(final_value)
                
                idx_10 = np.where(np.abs(act[step_idx:]) >= rise_10)[0]
                idx_90 = np.where(np.abs(act[step_idx:]) >= rise_90)[0]
                
                if len(idx_10) > 0 and len(idx_90) > 0:
                    rise_time = time[step_idx + idx_90[0]] - time[step_idx + idx_10[0]]
                    print(f"  Rise Time (10-90%): {rise_time:.3f} s")
            
            # Calculate overshoot
            overshoot_indices = step_idx + np.arange(len(act[step_idx:]))
            overshoot = np.max(np.abs(act[overshoot_indices])) - abs(final_value)
            overshoot_pct = (overshoot / abs(final_value)) * 100 if abs(final_value) > 0 else 0
            print(f"  Overshoot: {overshoot_pct:.1f}%")
        
        # Overall tracking performance
        error = np.abs(cmd - act)
        print(f"  Mean Tracking Error: {np.mean(error):.4f} rad/s")
        print(f"  Max Tracking Error: {np.max(error):.4f} rad/s")
        print(f"  RMS Tracking Error: {np.sqrt(np.mean(error**2)):.4f} rad/s")
    
    print("\n" + "="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Plot angular velocity response data.")
    parser.add_argument("data_file", type=str, help="Path to .npz data file")
    parser.add_argument("--metrics", action="store_true", help="Calculate detailed response metrics")
    args = parser.parse_args()
    
    # Plot the data
    plot_angular_response(args.data_file)
    
    # Calculate metrics if requested
    if args.metrics:
        calculate_response_metrics(args.data_file)


if __name__ == "__main__":
    main()
