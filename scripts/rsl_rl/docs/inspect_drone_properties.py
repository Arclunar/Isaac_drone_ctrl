# Copyright (c) 2025, Kousheek Chakraborty
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# This project uses the IsaacLab framework (https://github.com/isaac-sim/IsaacLab),
# which is licensed under the BSD-3-Clause License.

"""Script to inspect physical properties of the drone components."""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Inspect drone physical properties.")
# AppLauncher will add --headless and other args automatically
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import numpy as np
from pxr import Usd, UsdPhysics, PhysxSchema

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils import configclass

# Import the drone configuration
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from assets.five_in_drone import FIVE_IN_DRONE


@configclass
class DroneInspectionSceneCfg(InteractiveSceneCfg):
    """Configuration for drone inspection scene."""
    
    # Drone
    drone: RigidObject = FIVE_IN_DRONE.replace(prim_path="/World/Drone")


def print_separator(title=""):
    """Print a formatted separator."""
    if title:
        print("\n" + "="*80)
        print(f"  {title}")
        print("="*80)
    else:
        print("-"*80)


def inspect_rigid_body_properties(stage, prim_path):
    """Inspect rigid body properties using USD API."""
    print_separator(f"Inspecting: {prim_path}")
    
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"⚠️  Prim not found: {prim_path}")
        return None
    
    properties = {}
    
    # Check if it has RigidBodyAPI
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        rigid_body = UsdPhysics.RigidBodyAPI(prim)
        print("✓ Has PhysicsRigidBodyAPI")
        
        # Get rigid body enabled state
        if rigid_body.GetRigidBodyEnabledAttr():
            enabled = rigid_body.GetRigidBodyEnabledAttr().Get()
            print(f"  Rigid Body Enabled: {enabled}")
    else:
        print("✗ No PhysicsRigidBodyAPI")
    
    # Check if it has MassAPI
    if prim.HasAPI(UsdPhysics.MassAPI):
        mass_api = UsdPhysics.MassAPI(prim)
        print("✓ Has PhysicsMassAPI")
        
        # Get mass
        mass_attr = mass_api.GetMassAttr()
        if mass_attr:
            mass = mass_attr.Get()
            properties['mass'] = mass
            if mass is not None:
                print(f"  Mass: {mass} kg")
            else:
                print(f"  Mass: <not set, will be auto-calculated>")
        
        # Get center of mass
        com_attr = mass_api.GetCenterOfMassAttr()
        if com_attr:
            com = com_attr.Get()
            properties['center_of_mass'] = com
            if com is not None:
                print(f"  Center of Mass: {com}")
            else:
                print(f"  Center of Mass: <default (0,0,0)>")
        
        # Get diagonal inertia
        inertia_attr = mass_api.GetDiagonalInertiaAttr()
        if inertia_attr:
            inertia = inertia_attr.Get()
            properties['inertia'] = inertia
            if inertia is not None:
                print(f"  Diagonal Inertia: {inertia} kg·m²")
            else:
                print(f"  Diagonal Inertia: <not set, will be auto-calculated>")
    else:
        print("✗ No PhysicsMassAPI")
    
    # Check ArticulationAPI
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        print("✓ Has PhysicsArticulationRootAPI (Articulation Root)")
        
    # Check PhysX specific properties
    if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
        physx_articulation = PhysxSchema.PhysxArticulationAPI(prim)
        print("✓ Has PhysxArticulationAPI")
        
        # Get solver iteration counts
        pos_iter = physx_articulation.GetSolverPositionIterationCountAttr()
        vel_iter = physx_articulation.GetSolverVelocityIterationCountAttr()
        
        if pos_iter:
            print(f"  Solver Position Iterations: {pos_iter.Get()}")
        if vel_iter:
            print(f"  Solver Velocity Iterations: {vel_iter.Get()}")
    
    return properties


def inspect_collision_properties(stage, prim_path):
    """Inspect collision properties."""
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        return
    
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        collision_api = UsdPhysics.CollisionAPI(prim)
        print(f"\n  Collision at: {prim_path}")
        
        # Check collision enabled
        enabled_attr = collision_api.GetCollisionEnabledAttr()
        if enabled_attr:
            print(f"    Collision Enabled: {enabled_attr.Get()}")


def inspect_joint_properties(stage, prim_path):
    """Inspect joint properties."""
    print_separator(f"Joint: {prim_path}")
    
    prim = stage.GetPrimAtPath(prim_path)
    if not prim.IsValid():
        print(f"⚠️  Joint prim not found: {prim_path}")
        return
    
    # Check if it's a revolute joint
    if prim.IsA(UsdPhysics.RevoluteJoint):
        joint = UsdPhysics.RevoluteJoint(prim)
        print("✓ PhysicsRevoluteJoint")
        
        # Get body0 and body1
        body0 = joint.GetBody0Rel().GetTargets()
        body1 = joint.GetBody1Rel().GetTargets()
        
        if body0:
            print(f"  Body 0: {body0[0]}")
        if body1:
            print(f"  Body 1: {body1[0]}")
        
        # Get axis
        axis_attr = joint.GetAxisAttr()
        if axis_attr:
            print(f"  Axis: {axis_attr.Get()}")
        
        # Get limits
        lower_limit = joint.GetLowerLimitAttr()
        upper_limit = joint.GetUpperLimitAttr()
        
        if lower_limit:
            print(f"  Lower Limit: {lower_limit.Get()}")
        if upper_limit:
            print(f"  Upper Limit: {upper_limit.Get()}")
        
        # Check for drive API
        if prim.HasAPI(UsdPhysics.DriveAPI):
            print("  ✓ Has Drive API")


def main():
    """Main inspection function."""
    
    # Create simulation context
    sim_cfg = sim_utils.SimulationCfg(dt=0.01, device="cuda:0")
    sim = SimulationContext(sim_cfg)
    
    # Set camera view
    sim.set_camera_view([2.0, 2.0, 1.5], [0.0, 0.0, 0.5])
    
    # Add ground plane
    cfg_ground = sim_utils.GroundPlaneCfg()
    cfg_ground.func("/World/defaultGroundPlane", cfg_ground)
    
    # Add lighting
    cfg_light = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    cfg_light.func("/World/defaultDomeLight", cfg_light)
    
    # Create scene
    scene_cfg = DroneInspectionSceneCfg(num_envs=1, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    
    # Play simulation
    sim.reset()
    print("\n🚁 Isaac Sim started. Inspecting drone properties...\n")
    
    # Get the USD stage
    stage = sim.stage
    
    # Main drone body
    drone_path = "/World/Drone"
    body_path = f"{drone_path}/body"
    
    print_separator("DRONE BODY")
    body_props = inspect_rigid_body_properties(stage, body_path)
    
    # Inspect propellers
    print_separator("PROPELLERS")
    for i in range(1, 5):
        prop_path = f"{drone_path}/prop{i}"
        prop_props = inspect_rigid_body_properties(stage, prop_path)
    
    # Inspect joints
    print_separator("JOINTS")
    for i in range(1, 5):
        joint_path = f"{drone_path}/joints/m{i}_joint"
        inspect_joint_properties(stage, joint_path)
    
    # Inspect collision shapes
    print_separator("COLLISION SHAPES")
    collision_paths = [
        f"{body_path}/collisions",
        f"{drone_path}/prop1/collisions",
        f"{drone_path}/prop2/collisions",
        f"{drone_path}/prop3/collisions",
        f"{drone_path}/prop4/collisions",
    ]
    
    for col_path in collision_paths:
        inspect_collision_properties(stage, col_path)
    
    # Use Isaac Lab API to get runtime properties
    print_separator("RUNTIME PROPERTIES (Isaac Lab API)")
    
    drone: RigidObject = scene["drone"]
    
    print(f"Number of bodies: {drone.num_bodies}")
    print(f"Device: {drone.device}")
    
    # Get root state
    root_state = drone.data.root_state_w
    print(f"\nRoot State Shape: {root_state.shape}")
    print(f"Position: {root_state[0, :3].cpu().numpy()}")
    print(f"Orientation (quat): {root_state[0, 3:7].cpu().numpy()}")
    
    # Try to access PhysX view for detailed properties
    if hasattr(drone, 'root_physx_view'):
        print("\n✓ Has PhysX View - Can access runtime properties")
        
        # Get masses (runtime)
        try:
            masses = drone.root_physx_view.get_masses()
            print(f"Runtime Masses Shape: {masses.shape}")
            print(f"Body Mass: {masses[0].cpu().numpy()} kg")
        except Exception as e:
            print(f"Could not get masses: {e}")
        
        # Get inertias (runtime)
        try:
            inertias = drone.root_physx_view.get_inertias()
            print(f"Runtime Inertias Shape: {inertias.shape}")
            print(f"Body Inertia: {inertias[0].cpu().numpy()} kg·m²")
        except Exception as e:
            print(f"Could not get inertias: {e}")
    
    print_separator("SUMMARY")
    print("""
📝 Key Findings:
1. If 'mass' is <not set>, PhysX will auto-calculate from collision geometry and density
2. If 'inertia' is <not set>, PhysX will auto-calculate from mass distribution
3. Default density in PhysX is typically 1000 kg/m³ (water)
4. You can see runtime (auto-calculated) values using PhysX view APIs

💡 Recommendations:
- For sim2real: Always set explicit mass and inertia values
- For prototyping: Auto-calculation is fine but less predictable
- Measure real drone properties and update USD file accordingly
    """)
    
    # Keep simulation running
    print("\n🎮 Press Ctrl+C to exit or close the window...")
    while simulation_app.is_running():
        sim.step()
    
    # Close
    simulation_app.close()


if __name__ == "__main__":
    main()
