"""
Stem Deformable - Thin Cylindrical Shape

This demonstrates a thin cylindrical deformable object (stem) using the experimental DeformablePrim API.
Dimensions: 10cm height, 3mm diameter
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
import trimesh
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils
from isaacsim.core.api import World
from isaacsim.core.experimental.materials import VolumeDeformableMaterial
from isaacsim.core.experimental.prims import DeformablePrim
from omni.physx.scripts import physicsUtils
from pxr import UsdGeom, UsdLux, Sdf, Gf, PhysxSchema


def create_cylinder_mesh(radius=0.5, height=1.0, num_segments=16):
    """
    Create a cylindrical triangle mesh using trimesh.

    Args:
        radius: Radius of the cylinder
        height: Height of the cylinder
        num_segments: Number of segments around the circumference

    Returns:
        tuple: (points, indices) where points is a list of Gf.Vec3f and indices is a flat list of ints
    """
    # Create cylinder using trimesh
    cylinder = trimesh.primitives.Cylinder(radius=radius, height=height, sections=num_segments)

    # Extract vertices and faces
    vertices = cylinder.vertices
    faces = cylinder.faces

    # Convert vertices to Gf.Vec3f format (USD format)
    points = [Gf.Vec3f(float(v[0]), float(v[1]), float(v[2])) for v in vertices]

    # Flatten face indices to a single list
    indices = faces.flatten().tolist()

    return points, indices


class StemDeformable:
    """
    Thin cylindrical deformable object (stem) using experimental API.

    Dimensions:
    - Height: 10cm (0.1m)
    - Diameter: 3mm (0.003m, radius: 0.0015m)

    Key features:
    1. DeformablePrim automatically creates the hierarchy (visual, sim, collision meshes)
    2. VolumeDeformableMaterial with array-based parameters
    3. Thin cylindrical shape for stem-like object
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
        Setup thin cylindrical stem deformable using experimental API.

        DeformablePrim automatically creates:
        - /World/stem_root (Xform with DeformableBodyAPI)
        - /World/stem_root/visual_mesh (Mesh - cooking source)
        - /World/stem_root/simulation_mesh (TetMesh - physics simulation)
        - /World/stem_root/collision_mesh (TetMesh - collision detection)
        """

        root_path = "/World/stem_root"
        visual_mesh_path = root_path + "/visual_mesh"

        # Step 1: Create root Xform
        root_xform = UsdGeom.Xform.Define(self.stage, root_path)
        # Position stem higher to see it fall
        physicsUtils.set_or_add_translate_op(root_xform, (0.0, 0.0, 1.0))

        # Step 2: Create visual/cooking mesh as child - THIN CYLINDER for stem
        visual_mesh = UsdGeom.Mesh.Define(self.stage, visual_mesh_path)
        # Create a thin cylindrical mesh
        # Height: 10cm = 0.1m
        # Diameter: 3mm = 0.003m, so radius = 0.0015m
        # Using more segments (24) for smoother thin cylinder
        tri_points, tri_indices = create_cylinder_mesh(
            radius=0.0015,  # 1.5mm radius (3mm diameter)
            height=0.1,     # 10cm height
            num_segments=24  # More segments for smoother appearance
        )
        visual_mesh.GetPointsAttr().Set(tri_points)
        visual_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        visual_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(visual_mesh)

        print("✓ Created thin cylindrical stem visual mesh (10cm height, 3mm diameter)")

        # Step 3: Create material using experimental API
        # Stem should be relatively stiff but still flexible
        material_path = "/World/stem_material"
        self.material = VolumeDeformableMaterial(
            paths=material_path,
            densities=[800.0],  # kg/m³ - slightly less dense than water (plant material)
            static_frictions=[0.6],
            dynamic_frictions=[0.3],
            youngs_moduli=[1e5],  # Pa - stiffer than strawberry for stem-like behavior
            poissons_ratios=[0.35],
        )

        print("✓ Created VolumeDeformableMaterial for stem (stiffer properties)")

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

        print("✓ Material applied to deformable stem")

        # Step 6: Reset world to trigger physics cooking
        self.my_world.reset(soft=False)

        print("\n" + "="*60)
        print("STEM DEFORMABLE - THREE MESH ARCHITECTURE:")
        print("="*60)
        print(f"1. VISUAL MESH: {visual_mesh_path}")
        print("   - Triangle mesh (thin cylinder: 10cm height, 3mm diameter)")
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
        print("The thin stem should fall and bend when hitting the ground")
        print("Press Ctrl+C to exit\n")

        # FIX THE FLOATING ISSUE - Apply contact/rest offsets to simulation mesh
        # This must be done AFTER world.reset() when meshes are fully created
        # Based on official SurfaceDeformableDemo.py approach
        restOffset = 0.0
        contactOffset = 0.001

        print("Applying collision offsets to fix floating issue...")
        if len(self.deformable.simulation_mesh_paths) > 0:
            sim_mesh_path = self.deformable.simulation_mesh_paths[0]
            sim_mesh_prim = self.stage.GetPrimAtPath(sim_mesh_path)

            if sim_mesh_prim.IsValid():
                if not sim_mesh_prim.HasAPI(PhysxSchema.PhysxCollisionAPI):
                    sim_mesh_prim.ApplyAPI(PhysxSchema.PhysxCollisionAPI)

                collision_api = PhysxSchema.PhysxCollisionAPI(sim_mesh_prim)
                collision_api.GetRestOffsetAttr().Set(restOffset)
                collision_api.GetContactOffsetAttr().Set(contactOffset)
                print(f"✓ Applied collision offsets: restOffset={restOffset}m, contactOffset={contactOffset}m")
            else:
                print("⚠ Warning: Could not find simulation mesh to apply collision offsets")
        else:
            print("⚠ Warning: No simulation mesh paths found")
        print()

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
                                print(f"Step {step_count}: Average height = {avg_height:.4f}m")
                    except:
                        pass

                step_count += 1

            self.my_world.step(render=True)

        simulation_app.close()


if __name__ == "__main__":
    print("="*60)
    print("STEM DEFORMABLE - THIN CYLINDRICAL SHAPE")
    print("="*60)
    print("\nDimensions:")
    print("  - Height: 10cm (0.1m)")
    print("  - Diameter: 3mm (0.003m)")
    print("  - Radius: 1.5mm (0.0015m)")
    print("\nUsing experimental DeformablePrim API:")
    print("1. ✓ Thin cylindrical mesh geometry")
    print("2. ✓ DeformablePrim auto-creates sim & collision meshes")
    print("3. ✓ VolumeDeformableMaterial with stem-like properties")
    print("4. ✓ Explicit three-mesh architecture visible in USD")
    print("5. ✓ Beta feature enabled via extra_args")
    print("="*60)
    print()

    StemDeformable().play()
