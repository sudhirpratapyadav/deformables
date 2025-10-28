"""
Standalone Volume Deformable Demo - Based on Official deformableUtils Approach

This creates a volume deformable cube using the official deformableUtils approach.
Key focus: Testing collision offset application to prevent floating.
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

from omni.physx.scripts import deformableUtils, physicsUtils
from isaacsim.core.api import World
from pxr import UsdGeom, UsdLux, Gf, UsdPhysics, PhysxSchema
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils


class StandaloneVolumeDeformable:
    """
    Standalone volume deformable demo using official deformableUtils approach.

    This creates a simple cube that falls and deforms on the ground.
    Uses the same approach as the working surface demo, adapted for volumes.
    """

    def __init__(self):
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_lighting()
        self.setup_volume_deformable()

    def setup_lighting(self):
        """Setup basic lighting."""
        # Distant light (sun)
        distant_light = UsdLux.DistantLight.Define(self.stage, "/World/DistantLight")
        distant_light.CreateIntensityAttr(1000.0)
        distant_light.CreateAngleAttr(0.53)
        distant_light.CreateColorAttr((1.0, 1.0, 0.95))

        xform_api = UsdGeom.Xformable(distant_light)
        xform_api.ClearXformOpOrder()
        xform_api.AddRotateXYZOp().Set((45.0, 45.0, 0.0))

        print("✓ Added distant light")

        # Dome light (ambient)
        dome_light = UsdLux.DomeLight.Define(self.stage, "/World/DomeLight")
        dome_light.CreateIntensityAttr(300.0)
        dome_light.CreateColorAttr((0.8, 0.85, 1.0))

        print("✓ Added dome light")

    def setup_volume_deformable(self):
        """
        Setup volume deformable using official deformableUtils approach.

        This follows the same pattern as the working surface demo,
        adapted for volume deformables.
        """

        root_path = "/World/deformableBody"
        visual_mesh_path = root_path + "/visualMesh"
        sim_mesh_path = root_path + "/simulation_mesh"
        collision_mesh_path = root_path + "/collision_mesh"

        # Physics parameters (same as official demo approach)
        restOffset = 0.0      # No minimum separation
        contactOffset = 0.001 # 1mm contact generation distance

        print("\n" + "="*60)
        print("VOLUME DEFORMABLE - OFFICIAL APPROACH TEST")
        print("="*60)

        # Step 1: Create root Xform
        deformable_body = UsdGeom.Xform.Define(self.stage, root_path)
        physicsUtils.set_or_add_translate_op(deformable_body, Gf.Vec3f(0.0, 0.0, 0.2))
        physicsUtils.set_or_add_orient_op(deformable_body, Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        physicsUtils.set_or_add_scale_op(deformable_body, Gf.Vec3f(1.0))

        print(f"✓ Created root Xform at {root_path}")

        # Step 2: Create visual mesh (cooking source) - 10cm cube
        visual_mesh = UsdGeom.Mesh.Define(self.stage, visual_mesh_path)
        tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)

        # Scale vertex positions directly to 10cm (0.1m)
        import numpy as np
        tri_points_array = np.array(tri_points)
        tri_points_scaled = (tri_points_array * 0.1).tolist()

        visual_mesh.GetPointsAttr().Set(tri_points_scaled)
        visual_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        visual_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(visual_mesh)

        print(f"✓ Created visual mesh (10cm cube) at {visual_mesh_path}")

        # Step 3: Use deformableUtils to create hierarchy (OFFICIAL APPROACH FOR VOLUMES)
        # This is the key function that creates the physics structure
        deformableUtils.create_auto_volume_deformable_hierarchy(
            self.stage,
            root_prim_path=deformable_body.GetPath(),
            simulation_tetmesh_path=sim_mesh_path,
            collision_tetmesh_path=collision_mesh_path,
            cooking_src_mesh_path=visual_mesh.GetPath(),
            simulation_hex_mesh_enabled=True,
            cooking_src_simplification_enabled=False,
        )

        print(f"✓ Created volume deformable hierarchy with deformableUtils")
        print(f"  - Simulation mesh: {sim_mesh_path}")
        print(f"  - Collision mesh: {collision_mesh_path}")

        # Step 4: Set PhysX-specific volume deformable body attributes
        # Note: The APIs are already applied by create_auto_volume_deformable_hierarchy
        # We just need to set the attribute values
        deformable_prim = deformable_body.GetPrim()

        # Check what APIs were applied
        print(f"  - Applied schemas: {deformable_prim.GetAppliedSchemas()}")

        # Set solver parameters (if attributes exist)
        if deformable_prim.HasAttribute("physxDeformableBody:selfCollision"):
            deformable_prim.GetAttribute("physxDeformableBody:selfCollision").Set(False)
        if deformable_prim.HasAttribute("physxDeformableBody:solverPositionIterationCount"):
            deformable_prim.GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(16)

        print(f"✓ Set PhysX volume deformable attributes")

        # Step 5: THE CRITICAL PART - Apply collision offsets to BOTH meshes
        # For volume deformables, we need to set offsets on collision mesh, not sim mesh
        print(f"\n✓ CRITICAL: Applying collision offsets:")
        print(f"  - restOffset: {restOffset}m")
        print(f"  - contactOffset: {contactOffset}m")

        # Try applying to collision mesh (this is what matters for contact!)
        collision_mesh_prim = self.stage.GetPrimAtPath(collision_mesh_path)
        if collision_mesh_prim.IsValid():
            collision_mesh_prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
            PhysxSchema.PhysxCollisionAPI(collision_mesh_prim).GetRestOffsetAttr().Set(restOffset)
            PhysxSchema.PhysxCollisionAPI(collision_mesh_prim).GetContactOffsetAttr().Set(contactOffset)
            print(f"  ✓ Applied to collision mesh: {collision_mesh_path}")
        else:
            print(f"  ⚠ WARNING: Collision mesh not found at {collision_mesh_path}")

        # Also try simulation mesh
        sim_mesh_prim = self.stage.GetPrimAtPath(sim_mesh_path)
        if sim_mesh_prim.IsValid():
            sim_mesh_prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
            PhysxSchema.PhysxCollisionAPI(sim_mesh_prim).GetRestOffsetAttr().Set(restOffset)
            PhysxSchema.PhysxCollisionAPI(sim_mesh_prim).GetContactOffsetAttr().Set(contactOffset)
            print(f"  ✓ Applied to simulation mesh: {sim_mesh_path}")
        else:
            print(f"  ⚠ WARNING: Simulation mesh not found at {sim_mesh_path}")

        # Step 6: Add deformable material (for volume deformables)
        material_path = "/World/deformableMaterial"
        deformableUtils.add_deformable_material(
            self.stage,
            material_path,
            youngs_modulus=5e4,    # Pa
            poissons_ratio=0.4,
            dynamic_friction=0.25
        )
        physicsUtils.add_physics_material_to_prim(self.stage, deformable_body.GetPrim(), material_path)

        print(f"✓ Added deformable material")

        # Step 7: Reset world to trigger physics cooking
        self.my_world.reset(soft=False)

        print("="*60)
        print("VOLUME DEFORMABLE SETUP COMPLETE")
        print("10cm cube should fall and touch ground without floating")
        print("="*60 + "\n")

    def play(self):
        """Run simulation loop."""
        print("\nStarting simulation...")
        print("Watch the cube (10cm) fall and deform on the ground")
        print("Press Ctrl+C to exit\n")

        step_count = 0
        while simulation_app.is_running():
            if self.my_world.is_playing():
                if self.my_world.current_time_step_index == 1:
                    self.my_world.reset(soft=False)

                # Print status periodically
                if step_count % 500 == 0 and step_count > 0:
                    print(f"Step {step_count}: Simulation running...")

                step_count += 1

            self.my_world.step(render=True)

        simulation_app.close()


if __name__ == "__main__":
    print("="*60)
    print("STANDALONE VOLUME DEFORMABLE TEST - 10cm CUBE")
    print("Based on Official deformableUtils Approach")
    print("="*60)
    print("\nThis tests volume deformables with collision offsets")
    print("to fix the floating issue.")
    print("="*60)
    print()

    StandaloneVolumeDeformable().play()
