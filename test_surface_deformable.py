"""
Standalone Surface Deformable Demo - Based on Official SurfaceDeformableDemo

This verifies that the official deformableUtils approach works in standalone mode.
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


class StandaloneSurfaceDeformable:
    """
    Standalone surface deformable demo using official deformableUtils approach.

    This creates a simple cloth-like plane that falls and deforms on the ground.
    Uses the EXACT same approach as SurfaceDeformableDemo to verify it works.
    """

    def __init__(self):
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_lighting()
        self.setup_surface_deformable()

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

    def create_plane_mesh(self, target_path, resolution=20, width=1.0):
        """
        Create a simple plane mesh manually.
        Simplified version without omni.kit.commands.
        """
        plane_mesh = UsdGeom.Mesh.Define(self.stage, target_path)

        # Create grid of vertices
        points = []
        for i in range(resolution + 1):
            for j in range(resolution + 1):
                x = (i / resolution - 0.5) * width
                y = (j / resolution - 0.5) * width
                z = 0.0
                points.append(Gf.Vec3f(x, y, z))

        # Create face indices (triangles)
        indices = []
        for i in range(resolution):
            for j in range(resolution):
                # Two triangles per quad
                v0 = i * (resolution + 1) + j
                v1 = v0 + 1
                v2 = v0 + (resolution + 1)
                v3 = v2 + 1

                # First triangle
                indices.extend([v0, v2, v1])
                # Second triangle
                indices.extend([v1, v2, v3])

        plane_mesh.GetPointsAttr().Set(points)
        plane_mesh.GetFaceVertexIndicesAttr().Set(indices)
        plane_mesh.GetFaceVertexCountsAttr().Set([3] * (len(indices) // 3))

        return plane_mesh

    def setup_surface_deformable(self):
        """
        Setup surface deformable using official deformableUtils approach.

        This is the EXACT pattern from SurfaceDeformableDemo.py.
        """

        root_path = "/World/deformableBody"
        skin_mesh_path = root_path + "/skinMesh"
        sim_mesh_path = root_path + "/simMesh"

        # Physics parameters (same as official demo)
        restOffset = 0.01  # 1cm
        contactOffset = 3 * restOffset  # 3cm (3x rule from demo)

        print("\n" + "="*60)
        print("OFFICIAL DEFORMABLE APPROACH TEST")
        print("="*60)

        # Step 1: Create root Xform
        deformable_body = UsdGeom.Xform.Define(self.stage, root_path)
        physicsUtils.set_or_add_translate_op(deformable_body, Gf.Vec3f(0.0, 0.0, 1.5))
        physicsUtils.set_or_add_orient_op(deformable_body, Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        physicsUtils.set_or_add_scale_op(deformable_body, Gf.Vec3f(1.0))

        print(f"✓ Created root Xform at {root_path}")

        # Step 2: Create skin mesh (visual/cooking mesh)
        skin_mesh = self.create_plane_mesh(skin_mesh_path, resolution=20, width=1.0)
        physicsUtils.setup_transform_as_scale_orient_translate(skin_mesh)

        print(f"✓ Created skin mesh at {skin_mesh_path}")

        # Step 3: Use deformableUtils to create hierarchy (OFFICIAL APPROACH)
        # This is the key function that creates the physics structure
        deformableUtils.create_auto_surface_deformable_hierarchy(
            self.stage,
            root_prim_path=deformable_body.GetPath(),
            simulation_mesh_path=sim_mesh_path,
            cooking_src_mesh_path=skin_mesh.GetPath(),
            cooking_src_simplification_enabled=False,
            set_visibility_with_guide_purpose=True
        )

        print(f"✓ Created deformable hierarchy with deformableUtils")

        # Step 4: Apply PhysX-specific deformable body attributes
        deformable_body.GetPrim().ApplyAPI("PhysxSurfaceDeformableBodyAPI")
        deformable_body.GetPrim().GetAttribute("physxDeformableBody:selfCollision").Set(True)
        deformable_body.GetPrim().GetAttribute("physxDeformableBody:enableSpeculativeCCD").Set(True)
        deformable_body.GetPrim().GetAttribute("physxDeformableBody:solverPositionIterationCount").Set(16)

        print(f"✓ Applied PhysX deformable attributes")

        # Step 5: THE CRITICAL PART - Apply collision offsets to simulation mesh
        # This prevents floating!
        sim_mesh_prim = self.stage.GetPrimAtPath(sim_mesh_path)
        if sim_mesh_prim.IsValid():
            sim_mesh_prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)
            PhysxSchema.PhysxCollisionAPI(sim_mesh_prim).GetRestOffsetAttr().Set(restOffset)
            PhysxSchema.PhysxCollisionAPI(sim_mesh_prim).GetContactOffsetAttr().Set(contactOffset)

            print(f"\n✓ CRITICAL: Applied collision offsets to simulation mesh:")
            print(f"  - restOffset: {restOffset}m")
            print(f"  - contactOffset: {contactOffset}m")
            print(f"  - Applied to: {sim_mesh_path}")
        else:
            print(f"⚠ WARNING: Simulation mesh not found at {sim_mesh_path}")

        # Step 6: Add deformable material
        material_path = "/World/deformableMaterial"
        deformableUtils.add_surface_deformable_material(
            self.stage,
            material_path,
            dynamic_friction=0.2,
            surface_thickness=0.2,
            surface_stretch_stiffness=1000.0,
            surface_shear_stiffness=0.1,
            surface_bend_stiffness=0.2
        )
        physicsUtils.add_physics_material_to_prim(self.stage, deformable_body.GetPrim(), material_path)

        print(f"✓ Added surface deformable material")

        # Step 7: Reset world to trigger physics cooking
        self.my_world.reset(soft=False)

        print("="*60)
        print("SURFACE DEFORMABLE SETUP COMPLETE")
        print("Mesh should fall and drape over ground without floating")
        print("="*60 + "\n")

    def play(self):
        """Run simulation loop."""
        print("\nStarting simulation...")
        print("Watch the plane fall and deform on the ground")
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
    print("STANDALONE SURFACE DEFORMABLE TEST")
    print("Based on Official SurfaceDeformableDemo")
    print("="*60)
    print("\nThis tests the official deformableUtils approach")
    print("to verify collision offset application works correctly.")
    print("="*60)
    print()

    StandaloneSurfaceDeformable().play()
