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

import sys
import carb
import torch
import numpy as np
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils
from isaacsim.core.api import World
from isaacsim.core.experimental.materials import VolumeDeformableMaterial
from isaacsim.core.experimental.prims import DeformablePrim
from isaacsim.storage.native import get_assets_root_path
from omni.physx.scripts import deformableUtils, physicsUtils
from pxr import Gf, UsdGeom, Sdf, UsdShade

assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()


class ExperimentalDeformableExample:
    """
    Experimental API example for deformable bodies.

    Uses:
    - isaacsim.core.experimental.prims.DeformablePrim (instead of SingleDeformablePrim)
    - isaacsim.core.experimental.materials.VolumeDeformableMaterial (instead of DeformableMaterial)
    """

    def __init__(self):
        self._array_container = torch.Tensor
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_deformable()

    def setup_deformable(self):
        """
        Setup deformable body using experimental API.

        Approach: Create auto-hierarchy with cooking source mesh
        - Root prim with DeformableBodyAPI
        - Simulation tetrahedral mesh (auto-generated)
        - Collision tetrahedral mesh (auto-generated)
        - Visual mesh (cooking source)
        """

        # Define paths for auto-hierarchy
        root_path = "/World/deformable_root"
        visual_mesh_path = root_path + "/visual_mesh"
        sim_mesh_path = root_path + "/simulation_mesh"
        coll_mesh_path = root_path + "/collision_mesh"

        # 1. Create root Xform for deformable hierarchy
        root_xform = UsdGeom.Xform.Define(self.stage, root_path)
        physicsUtils.set_or_add_translate_op(root_xform, (0.0, 0.0, 2.0))

        # 2. Create visual mesh (cooking source)
        visual_mesh = UsdGeom.Mesh.Define(self.stage, visual_mesh_path)
        tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)
        visual_mesh.GetPointsAttr().Set(tri_points)
        visual_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        visual_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(visual_mesh)

        # 3. Create material using experimental API
        material_path = "/World/deformable_material"
        self.deformable_material = VolumeDeformableMaterial(
            paths=material_path,
            densities=[1000.0],  # kg/m³ (note: plural parameter name)
            static_frictions=[0.5],
            dynamic_frictions=[0.25],
            youngs_moduli=[5e4],  # Pa
            poissons_ratios=[0.4],
        )

        # 4. Create auto-hierarchy for volume deformable
        # This creates simulation and collision tetrahedral meshes automatically
        success = deformableUtils.create_auto_volume_deformable_hierarchy(
            stage=self.stage,
            root_prim_path=root_path,
            simulation_tetmesh_path=sim_mesh_path,
            collision_tetmesh_path=coll_mesh_path,
            cooking_src_mesh_path=visual_mesh_path,
            simulation_hex_mesh_enabled=True,  # Use hexahedral voxelization
            cooking_src_simplification_enabled=True,  # Simplify collision mesh
            set_visibility_with_guide_purpose=True,  # Hide sim meshes, show visual
        )

        if not success:
            carb.log_error("Failed to create auto volume deformable hierarchy")
            return

        # 5. Set deformable properties on simulation mesh
        sim_prim = self.stage.GetPrimAtPath(sim_mesh_path)
        if sim_prim:
            # Set simulation properties via omniphysics attributes
            if not sim_prim.GetAttribute("omniphysics:solverPositionIterations"):
                sim_prim.CreateAttribute("omniphysics:solverPositionIterations", Sdf.ValueTypeNames.Int).Set(20)
            if not sim_prim.GetAttribute("omniphysics:vertexVelocityDamping"):
                sim_prim.CreateAttribute("omniphysics:vertexVelocityDamping", Sdf.ValueTypeNames.Float).Set(0.0)
            if not sim_prim.GetAttribute("omniphysics:sleepDamping"):
                sim_prim.CreateAttribute("omniphysics:sleepDamping", Sdf.ValueTypeNames.Float).Set(1.0)
            if not sim_prim.GetAttribute("omniphysics:sleepThreshold"):
                sim_prim.CreateAttribute("omniphysics:sleepThreshold", Sdf.ValueTypeNames.Float).Set(0.05)
            if not sim_prim.GetAttribute("omniphysics:settlingThreshold"):
                sim_prim.CreateAttribute("omniphysics:settlingThreshold", Sdf.ValueTypeNames.Float).Set(0.1)
            if not sim_prim.GetAttribute("omniphysics:selfCollision"):
                sim_prim.CreateAttribute("omniphysics:selfCollision", Sdf.ValueTypeNames.Bool).Set(True)
            if not sim_prim.GetAttribute("omniphysics:selfCollisionFilterDistance"):
                sim_prim.CreateAttribute("omniphysics:selfCollisionFilterDistance", Sdf.ValueTypeNames.Float).Set(0.05)

        # 6. Set hexahedral resolution on root prim
        root_prim = self.stage.GetPrimAtPath(root_path)
        if root_prim:
            if not root_prim.GetAttribute("physxAutoDeformableHexahedralMesh:resolution"):
                root_prim.CreateAttribute("physxAutoDeformableHexahedralMesh:resolution", Sdf.ValueTypeNames.Int).Set(10)

        # 7. Apply material to root deformable body
        # Note: Material binding in USD
        material_prim = self.stage.GetPrimAtPath(material_path)
        if material_prim and material_prim.IsA(UsdShade.Material):
            material_shader = UsdShade.Material(material_prim)
            # Bind material to root
            UsdShade.MaterialBindingAPI(root_prim).Bind(material_shader)

        # 8. Store reference to hierarchy (don't use experimental wrapper with World.scene)
        # The experimental DeformablePrim is not compatible with the deprecated World.scene API
        # Instead, we work directly with the USD hierarchy we created
        self.deformable_root_path = root_path
        self.visual_mesh_path = visual_mesh_path
        self.sim_mesh_path = sim_mesh_path
        self.coll_mesh_path = coll_mesh_path

        print(f"✓ Created experimental deformable hierarchy at: {root_path}")
        print(f"  - Visual mesh: {visual_mesh_path}")
        print(f"  - Simulation mesh: {sim_mesh_path}")
        print(f"  - Collision mesh: {coll_mesh_path}")
        print(f"  - Material: {material_path}")
        print(f"  - Beta feature: ENABLED")

        # Reset world to cook meshes
        self.my_world.reset(soft=False)

        # After reset, we can optionally create the experimental wrapper for data access
        # (but don't add it to world.scene as it's not compatible)
        try:
            self.deformable = DeformablePrim(
                paths=root_path,
                deformable_type="volume",
            )
            print(f"✓ Experimental DeformablePrim wrapper created successfully")
        except Exception as e:
            carb.log_warn(f"Could not create experimental DeformablePrim wrapper: {e}")
            self.deformable = None
            print(f"  Note: Hierarchy works without wrapper, continuing...")

    def play(self):
        """Run simulation loop."""
        print("\nStarting experimental deformable simulation...")
        print("Press Ctrl+C to exit")

        while simulation_app.is_running():
            if self.my_world.is_playing():
                # Handle sim re-initialization after restarting
                if self.my_world.current_time_step_index == 1:
                    self.my_world.reset(soft=False)

                # Optional: Print deformable info at certain intervals
                if self.my_world.current_time_step_index % 500 == 0 and self.my_world.current_time_step_index > 0:
                    print(f"Simulation step: {self.my_world.current_time_step_index}")

                    # Access experimental API features
                    if hasattr(self, 'deformable') and self.deformable is not None:
                        try:
                            # Get nodal positions (returns tuple: sim, coll, rest)
                            positions = self.deformable.get_nodal_positions()
                            if positions is not None and len(positions) > 0:
                                sim_positions = positions[0]
                                if sim_positions is not None:
                                    avg_height = float(sim_positions[:, 2].mean())
                                    print(f"  Average deformable height: {avg_height:.3f}m")
                        except Exception as e:
                            pass  # API may not be fully implemented

            self.my_world.step(render=True)

        simulation_app.close()


if __name__ == "__main__":
    print("=" * 60)
    print("Experimental Deformable API Example")
    print("=" * 60)
    print("\nUsing:")
    print("  - isaacsim.core.experimental.prims.DeformablePrim")
    print("  - isaacsim.core.experimental.materials.VolumeDeformableMaterial")
    print("  - deformableUtils.create_auto_volume_deformable_hierarchy")
    print("\nFeatures:")
    print("  ✓ Beta deformable feature enabled")
    print("  ✓ Auto-generated simulation mesh (tetrahedral)")
    print("  ✓ Auto-generated collision mesh (simplified)")
    print("  ✓ Visual mesh for rendering")
    print("  ✓ Material with tensor API support")
    print("=" * 60)
    print()

    ExperimentalDeformableExample().play()
