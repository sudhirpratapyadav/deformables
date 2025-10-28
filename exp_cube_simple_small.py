"""
Simplified Experimental Deformable API Example - Small Cube (10x10x10cm)

This demonstrates the PROPER way to use the experimental DeformablePrim API with a scaled cube.
The key insight: DeformablePrim can automatically create the entire hierarchy!

This version creates a 10x10x10cm deformable cube instead of the default ~1m cube.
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
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils
from isaacsim.core.api import World
from isaacsim.core.experimental.materials import VolumeDeformableMaterial
from isaacsim.core.experimental.prims import DeformablePrim
from omni.physx.scripts import physicsUtils
from pxr import UsdGeom, UsdLux, Sdf, Gf, PhysxSchema


class SimpleExperimentalDeformableSmall:
    """
    Simplified experimental deformable example with small cube (10x10x10cm).

    Key features:
    1. DeformablePrim automatically creates the hierarchy (visual, sim, collision meshes)
    2. VolumeDeformableMaterial with array-based parameters
    3. No manual hierarchy creation needed!
    4. Cube scaled to 10x10x10cm
    """

    def __init__(self):
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_lighting()
        self.setup_deformable()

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

    def setup_deformable(self):
        """
        Setup deformable using experimental API - THE SIMPLE WAY!
        With scaling to 10x10x10cm.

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
        # Position at 0.2m: gives small drop distance for 10cm cube (0.05m radius + 0.15m clearance)
        physicsUtils.set_or_add_translate_op(root_xform, (0.0, 0.0, 0.2))

        # Step 2: Create visual/cooking mesh as child
        visual_mesh = UsdGeom.Mesh.Define(self.stage, visual_mesh_path)
        tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)

        # IMPORTANT: Scale the actual vertex positions, not the transform!
        # The DeformablePrim cooking process uses the raw vertex positions,
        # so we need to scale them directly to 10cm (0.1m)
        import numpy as np
        tri_points_array = np.array(tri_points)
        tri_points_scaled = (tri_points_array * 0.1).tolist()

        visual_mesh.GetPointsAttr().Set(tri_points_scaled)
        visual_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        visual_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(visual_mesh)

        print("✓ Created visual mesh (10x10x10cm, cooking source - vertices scaled directly)")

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

        print("✓ Material applied to deformable body")

        # Step 6: CRITICAL FIX - Apply collision offsets to BOTH meshes BEFORE reset
        # This must be done BEFORE reset when using experimental DeformablePrim API!
        sim_mesh_path = root_path + "/simulation_mesh"
        collision_mesh_path = root_path + "/collision_mesh"

        restOffset = 0.0
        contactOffset = 0.001

        print(f"\n✓ CRITICAL FIX: Applying collision offsets to BOTH meshes (BEFORE reset):")
        print(f"  - restOffset: {restOffset}m")
        print(f"  - contactOffset: {contactOffset}m")

        # Apply to collision mesh (this is what matters for contact!)
        collision_mesh_prim = self.stage.GetPrimAtPath(collision_mesh_path)
        if collision_mesh_prim.IsValid():
            if not collision_mesh_prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
                collision_mesh_prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
            PhysxSchema.PhysxCollisionAPI(collision_mesh_prim).GetRestOffsetAttr().Set(restOffset)
            PhysxSchema.PhysxCollisionAPI(collision_mesh_prim).GetContactOffsetAttr().Set(contactOffset)
            print(f"  ✓ Applied to collision mesh: {collision_mesh_path}")

        # Also apply to simulation mesh
        sim_mesh_prim = self.stage.GetPrimAtPath(sim_mesh_path)
        if sim_mesh_prim.IsValid():
            if not sim_mesh_prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
                sim_mesh_prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
            PhysxSchema.PhysxCollisionAPI(sim_mesh_prim).GetRestOffsetAttr().Set(restOffset)
            PhysxSchema.PhysxCollisionAPI(sim_mesh_prim).GetContactOffsetAttr().Set(contactOffset)
            print(f"  ✓ Applied to simulation mesh: {sim_mesh_path}")

        # Step 7: Reset world to trigger physics cooking (AFTER applying offsets)
        self.my_world.reset(soft=False)

        print("\n" + "="*60)
        print("THREE MESH ARCHITECTURE (10x10x10cm CUBE):")
        print("="*60)
        print(f"1. VISUAL MESH: {visual_mesh_path}")
        print("   - Triangle mesh (scaled to 10cm)")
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
        print("The small cube (10x10x10cm) should fall and deform when hitting the ground")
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
                                print(f"Step {step_count}: Average height = {avg_height:.3f}m")
                    except:
                        pass

                step_count += 1

            self.my_world.step(render=True)

        simulation_app.close()


if __name__ == "__main__":
    print("="*60)
    print("EXPERIMENTAL DEFORMABLE API - SMALL CUBE (10x10x10cm)")
    print("="*60)
    print("\nKey differences from deprecated API:")
    print("1. ✓ DeformablePrim auto-creates sim & collision meshes")
    print("2. ✓ VolumeDeformableMaterial uses array parameters")
    print("3. ✓ Explicit three-mesh architecture visible in USD")
    print("4. ✓ Beta feature must be enabled via extra_args")
    print("5. ✓ Access to tensor-based physics data")
    print("6. ✓ Cube scaled to 10x10x10cm (0.1m)")
    print("="*60)
    print()

    SimpleExperimentalDeformableSmall().play()
