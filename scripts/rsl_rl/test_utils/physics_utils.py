"""Physics utilities for drone testing and domain randomization."""

import torch
import numpy as np


class PhysicsInspector:
    """Inspector for displaying and analyzing drone physical properties."""
    
    def __init__(self, robot, env_idx=0):
        """Initialize the physics inspector.
        
        Args:
            robot: The robot asset from the environment
            env_idx: Environment index to inspect (default: 0)
        """
        self.robot = robot
        self.env_idx = env_idx
        self.reset_count = 0
    
    def display_properties(self, reset_count=None):
        """Display current mass and inertia properties.
        
        Args:
            reset_count: Optional reset count for display (overrides internal counter)
        """
        if reset_count is not None:
            display_count = reset_count
        else:
            display_count = self.reset_count
        
        # Get masses
        masses = self.robot.root_physx_view.get_masses()
        mass_env = masses[self.env_idx].cpu().numpy()
        
        # Get inertias
        inertias = self.robot.root_physx_view.get_inertias()
        inertia_env = inertias[self.env_idx].cpu().numpy()
        
        # Get default masses and inertias for comparison
        default_mass = self.robot.data.default_mass[self.env_idx].cpu().numpy()
        default_inertia = self.robot.data.default_inertia[self.env_idx].cpu().numpy()
        
        print(f"\n{'='*80}")
        print(f"  Drone Physical Properties (Reset #{display_count}, Env {self.env_idx})")
        print(f"{'='*80}")
        
        # Display for each body
        body_names = self.robot.body_names if hasattr(self.robot, 'body_names') else [f"body_{i}" for i in range(self.robot.num_bodies)]
        for body_idx in range(self.robot.num_bodies):
            body_name = body_names[body_idx] if body_idx < len(body_names) else 'unknown'
            print(f"\nBody {body_idx} ({body_name}):")
            print(f"  Mass:")
            print(f"    Current:  {mass_env[body_idx]:.6f} kg")
            print(f"    Default:  {default_mass[body_idx]:.6f} kg")
            mass_ratio = mass_env[body_idx] / default_mass[body_idx] if default_mass[body_idx] != 0 else 0
            print(f"    Ratio:    {mass_ratio:.4f}x")
            
            # Inertia tensor: [Ixx, Iyy, Izz, Ixy, Ixz, Iyz, 0, 0, 0]
            inertia_current = inertia_env[body_idx]
            inertia_default = default_inertia[body_idx]
            print(f"  Inertia (diagonal elements, kg·m²):")
            print(f"    Current:  Ixx={inertia_current[0]:.8f}, Iyy={inertia_current[1]:.8f}, Izz={inertia_current[2]:.8f}")
            print(f"    Default:  Ixx={inertia_default[0]:.8f}, Iyy={inertia_default[1]:.8f}, Izz={inertia_default[2]:.8f}")
            ixx_ratio = inertia_current[0]/inertia_default[0] if inertia_default[0] != 0 else 0
            iyy_ratio = inertia_current[1]/inertia_default[1] if inertia_default[1] != 0 else 0
            izz_ratio = inertia_current[2]/inertia_default[2] if inertia_default[2] != 0 else 0
            print(f"    Ratio:    Ixx={ixx_ratio:.4f}x, Iyy={iyy_ratio:.4f}x, Izz={izz_ratio:.4f}x")
        
        # Total mass
        total_mass_current = mass_env.sum()
        total_mass_default = default_mass.sum()
        print(f"\nTotal Mass:")
        print(f"  Current:  {total_mass_current:.6f} kg")
        print(f"  Default:  {total_mass_default:.6f} kg")
        total_ratio = total_mass_current / total_mass_default if total_mass_default != 0 else 0
        print(f"  Ratio:    {total_ratio:.4f}x")
        print(f"{'='*80}\n")
    
    def get_mass_stats(self):
        """Get current mass statistics.
        
        Returns:
            dict: Dictionary containing mass information
                - total_mass: Total mass in kg
                - body_masses: List of individual body masses
                - default_total_mass: Default total mass
                - mass_ratio: Current/default mass ratio
        """
        masses = self.robot.root_physx_view.get_masses()
        mass_env = masses[self.env_idx].cpu().numpy()
        default_mass = self.robot.data.default_mass[self.env_idx].cpu().numpy()
        
        return {
            'total_mass': float(mass_env.sum()),
            'body_masses': mass_env.tolist(),
            'default_total_mass': float(default_mass.sum()),
            'mass_ratio': float(mass_env.sum() / default_mass.sum()) if default_mass.sum() != 0 else 0
        }
    
    def get_inertia_stats(self):
        """Get current inertia statistics.
        
        Returns:
            dict: Dictionary containing inertia information for each body
        """
        inertias = self.robot.root_physx_view.get_inertias()
        inertia_env = inertias[self.env_idx].cpu().numpy()
        default_inertia = self.robot.data.default_inertia[self.env_idx].cpu().numpy()
        
        stats = []
        for body_idx in range(self.robot.num_bodies):
            inertia_current = inertia_env[body_idx]
            inertia_default = default_inertia[body_idx]
            stats.append({
                'body_idx': body_idx,
                'current_ixx': float(inertia_current[0]),
                'current_iyy': float(inertia_current[1]),
                'current_izz': float(inertia_current[2]),
                'default_ixx': float(inertia_default[0]),
                'default_iyy': float(inertia_default[1]),
                'default_izz': float(inertia_default[2]),
            })
        
        return stats
    
    def increment_reset_count(self):
        """Increment the internal reset counter."""
        self.reset_count += 1
        return self.reset_count


class MassRandomizer:
    """Utility for randomizing robot mass with domain randomization."""
    
    def __init__(self, env, mass_min=0.4, mass_max=0.6, body_names="body"):
        """Initialize the mass randomizer.
        
        Args:
            env: The environment (will use env.unwrapped)
            mass_min: Minimum mass in kg
            mass_max: Maximum mass in kg
            body_names: Name pattern for bodies to randomize (default: "body")
                       Only bodies matching this pattern will be randomized.
                       This ensures other components like motors, propellers are not affected.
        """
        self.env = env
        self.mass_min = mass_min
        self.mass_max = mass_max
        self.body_names = body_names
        self.randomization_count = 0
        
        # Print which bodies will be randomized
        robot = env.unwrapped.scene["robot"]
        if hasattr(robot, 'body_names'):
            # Use exact matching for display
            matching_bodies = [name for name in robot.body_names if name == body_names]
            print(f"[INFO] MassRandomizer initialized:")
            print(f"[INFO]   - All bodies: {robot.body_names}")
            print(f"[INFO]   - Bodies to randomize (exact match '{body_names}'): {matching_bodies}")
            print(f"[INFO]   - Mass range: {mass_min:.3f} - {mass_max:.3f} kg")
            if not matching_bodies:
                print(f"[WARNING] No bodies match '{body_names}' exactly!")
                print(f"[WARNING] Available body names: {robot.body_names}")
    
    def randomize(self, env_ids=None, body_names=None):
        """Randomize the mass of the drone.
        
        Args:
            env_ids: Optional tensor of environment IDs to randomize.
                    If None, randomizes environment 0.
            body_names: Optional body name(s) to randomize. If None, uses self.body_names.
                       Specify exact body name (e.g., "body") to randomize only that component.
        """
        from isaaclab.envs.mdp.events import randomize_rigid_body_mass
        from isaaclab.managers import SceneEntityCfg
        
        if env_ids is None:
            env_ids = torch.tensor([0], device="cpu")
        
        if body_names is None:
            body_names = self.body_names
        
        # Create and resolve asset config
        # IMPORTANT: Must create as a variable and resolve, otherwise body_ids stays as slice(None)
        asset_cfg = SceneEntityCfg("robot", body_names=body_names)
        asset_cfg.resolve(self.env.unwrapped.scene) # 必须进行一步resolve把body_names转换为body_ids
        
        # Randomize mass using Isaac Lab's official API
        randomize_rigid_body_mass(
            env=self.env.unwrapped,
            env_ids=env_ids,
            asset_cfg=asset_cfg,
            mass_distribution_params=(self.mass_min, self.mass_max),
            operation="abs",
            distribution="uniform",
            recompute_inertia=True
        )
        
        self.randomization_count += 1
    
    def set_mass_range(self, mass_min, mass_max):
        """Update the mass range for randomization.
        
        Args:
            mass_min: New minimum mass in kg
            mass_max: New maximum mass in kg
        """
        self.mass_min = mass_min
        self.mass_max = mass_max
    
    def get_stats(self):
        """Get randomization statistics.
        
        Returns:
            dict: Statistics about the randomizer
        """
        return {
            'mass_min': self.mass_min,
            'mass_max': self.mass_max,
            'body_names': self.body_names,
            'randomization_count': self.randomization_count
        }
