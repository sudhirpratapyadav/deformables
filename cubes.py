"""
Deformable and Rigid Cube Scene

This demonstrates:
1. A deformable cube falling onto a rigid cube
2. A rigid cube (10x10x10cm, density 2000 kg/m³) at ground level
3. The deformable cube positioned above to fall onto the rigid cube

Uses the experimental DeformablePrim API for the deformable cube and Cube + RigidPrim for rigid body.
"""

from isaacsim import SimulationApp

# IMPORTANT: Enable deformable beta feature BEFORE starting the app
# This must be passed to SimulationApp via extra_args
CONFIG = {
    "width": 1280,
    "height": 720,
    "window_width": 1920,
    "window_height": 1080,
    "headless": True,
    "hide_ui": False,
    "renderer": "RaytracedLighting",
    "display_options": 3286,
    "enable_scene_query_support": True,
    # Enable deformable beta feature (required for experimental materials)
    # Format: --/persistent/physics/enableDeformableBeta=true
    "extra_args": ["--/persistent/physics/enableDeformableBeta=true"],
}
simulation_app = SimulationApp(launch_config=CONFIG)
from isaacsim.core.utils.extensions import enable_extension
enable_extension("omni.services.livestream.nvcf")
enable_extension("omni.physx.bundle")
enable_extension("omni.usdphysics.ui")

import carb
import sys
import torch
import numpy as np
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils
from isaacsim.core.api import World
from isaacsim.core.experimental.materials import VolumeDeformableMaterial
from isaacsim.core.experimental.prims import DeformablePrim, RigidPrim
from isaacsim.core.experimental.objects import Cube
from omni.physx.scripts import physicsUtils
from pxr import UsdGeom, UsdLux, Sdf, Gf, UsdPhysics, PhysxSchema


class TwoCubesScene:
    """
    Scene with deformable cube falling onto a rigid cube.

    Components:
    1. Deformable cube - uses DeformablePrim
    2. Rigid cube (10x10x10cm, density 2000 kg/m³) - uses Cube + RigidPrim
    3. Deformable cube positioned above rigid cube to fall onto it
    """

    def __init__(self):
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_lighting()
        self.setup_rigid_cube()
        self.setup_deformable_cube()

    def setup_lighting(self):
        """
        Setup basic lighting: sun (distant light) and ambient (dome light).
        """

        # Add a distant light (sun-like directional lighting)
        distant_light = UsdLux.DistantLight.Define(self.stage, "/World/DistantLight")
        distant_light.CreateIntensityAttr(1000.0)  # Brightness
        distant_light.CreateAngleAttr(0.53)  # Angular diameter (sun-like)
        distant_light.CreateColorAttr((1.0, 1.0, 0.95))  # Slightly warm white

        # Set light direction (pointing down and slightly angled)
        xform_api = UsdGeom.Xformable(distant_light)
        xform_api.ClearXformOpOrder()
        xform_api.AddRotateXYZOp().Set((45.0, 45.0, 0.0))  # Angle from above

        print("✓ Added distant light (sun)")

        # Add a dome light (ambient environment lighting)
        dome_light = UsdLux.DomeLight.Define(self.stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(300.0)  # Ambient brightness
        dome_light.CreateColorAttr((0.8, 0.85, 1.0))  # Slightly cool ambient

        print("✓ Added dome light (ambient)")

    def setup_rigid_cube(self):
        """
        Setup rigid cube using experimental Cube + RigidPrim API.

        Size: 20x20x20cm (0.2x0.2x0.2m)
        Density: 2000 kg/m³
        Position: At ground level (z=0.1m, which is half the cube height)
        """

        # Create cube using simple Cube class
        # Size is 0.2m (20cm) per side
        self.cube = Cube(
            paths="/World/rigid_cube",
            sizes=np.array([[0.2]]),  # 20cm - note: uses 'sizes' (plural) with shape (N, 1)
            positions=np.array([[0.0, 0.0, 0.1]]),  # Position at ground level (half height above ground)
            reset_xform_op_properties=True  # Required to initialize transform properties
        )

        # Apply collision APIs to the cube (required for physics collisions)
        # Get the USD prim and apply collision APIs manually
        cube_prim = self.stage.GetPrimAtPath("/World/rigid_cube")
        UsdPhysics.CollisionAPI.Apply(cube_prim)
        UsdPhysics.MeshCollisionAPI.Apply(cube_prim)
        PhysxSchema.PhysxCollisionAPI.Apply(cube_prim)

        # Make it a rigid body with RigidPrim and set density
        self.rigid_cube = RigidPrim(
            paths="/World/rigid_cube",
            densities=np.array([2000.0])  # kg/m³ - array format
        )

        print("✓ Created rigid cube (20x20x20cm, density=2000 kg/m³) with collision")

    def setup_deformable_cube(self):
        """
        Setup deformable cube using experimental API.

        Size: 10x10x10cm (0.1x0.1x0.1m)

        DeformablePrim automatically creates:
        - /World/deformable_root (Xform with DeformableBodyAPI)
        - /World/deformable_root/visual_mesh (Mesh - cooking source)
        - /World/deformable_root/simulation_mesh (TetMesh - physics simulation)
        - /World/deformable_root/collision_mesh (TetMesh - collision detection)
        """

        root_path = "/World/deformable_root"
        visual_mesh_path = root_path + "/visual_mesh"

        # Step 1: Create root Xform
        root_xform = UsdGeom.Xform.Define(self.stage, root_path)
        # Position deformable cube above the rigid cube
        # Rigid cube (20cm) top is at 0.2m, add gap + half deformable cube height (5cm)
        # Position center at 0.2 + 0.05 (gap) + 0.05 (half height of 10cm) = 0.3m
        physicsUtils.set_or_add_translate_op(root_xform, (0.0, 0.0, 0.3))

        # Step 2: Create visual/cooking mesh as child - CUBE scaled to 10cm
        visual_mesh = UsdGeom.Mesh.Define(self.stage, visual_mesh_path)
        # Create a cube mesh using the same method as exp_cube_simple.py
        tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)
        visual_mesh.GetPointsAttr().Set(tri_points)
        visual_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        visual_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(visual_mesh)

        # Scale the mesh to 10cm (0.1m) - the default cube is ~1m
        # Get the existing scale op and set its value
        xform_api = UsdGeom.Xformable(visual_mesh)
        xform_ops = xform_api.GetOrderedXformOps()
        # Find the scale op (should be the third one: translate, orient, scale)
        for op in xform_ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                op.Set(Gf.Vec3f(0.1, 0.1, 0.1))
                break

        print("✓ Created deformable cube visual mesh (10x10x10cm, cooking source)")

        # Step 3: Create material using experimental API
        material_path = "/World/deformable_material"
        self.material = VolumeDeformableMaterial(
            paths=material_path,
            densities=[1000.0],  # kg/m³ - PLURAL parameter name!
            static_frictions=[0.5],
            dynamic_frictions=[0.25],
            youngs_moduli=[5e4],  # Pa
            poissons_ratios=[0.4],
        )

        print("✓ Created VolumeDeformableMaterial with array parameters")

        # Step 4: Let DeformablePrim do the magic!
        # It will automatically:
        # - Apply deformable schemas
        # - Create simulation & collision tetrahedral meshes
        # - Cook the meshes
        # - Set up all the physics properties
        self.deformable = DeformablePrim(
            paths=root_path,
            deformable_type="volume",  # REQUIRED for Xform hierarchy
        )

        print("✓ DeformablePrim created the full hierarchy:")
        print(f"  - Root: {root_path}")
        print(f"  - Visual mesh: {visual_mesh_path}")
        print(f"  - Simulation mesh: {root_path}/simulation_mesh (auto-created!)")
        print(f"  - Collision mesh: {root_path}/collision_mesh (auto-created!)")

        # Step 5: Apply material to deformable
        self.deformable.apply_physics_materials(self.material)

        print("✓ Material applied to deformable cube")

        # Step 6: Reset world to trigger physics cooking
        self.my_world.reset(soft=False)

        print("\n" + "="*60)
        print("DEFORMABLE CUBE (10x10x10cm) - THREE MESH ARCHITECTURE:")
        print("="*60)
        print(f"1. VISUAL MESH: {visual_mesh_path}")
        print("   - Triangle mesh (cube, scaled to 10cm)")
        print("   - What you see rendered")
        print("   - Acts as 'cooking source' for physics meshes")
        print()
        print(f"2. SIMULATION MESH: {root_path}/simulation_mesh")
        print("   - Tetrahedral mesh (auto-generated)")
        print("   - Used for physics computation (FEM)")
        print("   - Higher resolution = more accurate but slower")
        print()
        print(f"3. COLLISION MESH: {root_path}/collision_mesh")
        print("   - Tetrahedral mesh (auto-generated, simplified)")
        print("   - Used for collision detection")
        print("   - Simplified for performance")
        print("="*60)

    def play(self):
        """Run simulation loop."""
        print("\nStarting simulation...")
        print("The deformable cube should fall and deform when hitting the rigid cube")
        print("Press Ctrl+C to exit\n")

        step_count = 0
        while simulation_app.is_running():
            if self.my_world.is_playing():
                if self.my_world.current_time_step_index == 1:
                    self.my_world.reset(soft=False)

                # Print deformable info periodically
                if step_count % 500 == 0 and step_count > 0:
                    try:
                        # Access simulation mesh positions via experimental API
                        positions = self.deformable.get_nodal_positions()
                        if positions and len(positions) > 0:
                            sim_positions = positions[0]
                            if sim_positions is not None:
                                avg_height = float(sim_positions[:, 2].mean())
                                print(f"Step {step_count}: Deformable cube avg height = {avg_height:.3f}m")
                    except:
                        pass

                step_count += 1

            self.my_world.step(render=True)

        simulation_app.close()


if __name__ == "__main__":
    print("="*60)
    print("TWO CUBES SCENE - DEFORMABLE + RIGID")
    print("="*60)
    print("\nScene components:")
    print("1. ✓ Deformable cube (10x10x10cm, falling from above)")
    print("2. ✓ Rigid cube (20x20x20cm, density 2000 kg/m³)")
    print("3. ✓ Deformable cube positioned above rigid cube")
    print("\nUsing experimental APIs:")
    print("- DeformablePrim for deformable cube (auto-creates sim & collision meshes)")
    print("- Cube + RigidPrim for rigid body")
    print("- VolumeDeformableMaterial for deformable properties")
    print("="*60)
    print()

    TwoCubesScene().play()
