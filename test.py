from isaacsim import SimulationApp

# This sample enables a livestream server to connect to when running headless
CONFIG = {
    "width": 1280,
    "height": 720,
    "window_width": 1920,
    "window_height": 1080,
    "headless": True,
    "hide_ui": False,  # Show the GUI
    "renderer": "RaytracedLighting",
    "display_options": 3286,  # Set display options to show default grid
    "enable_scene_query_support":True,
}
simulation_app = SimulationApp(launch_config=CONFIG)
from isaacsim.core.utils.extensions import enable_extension
# simulation_app.set_setting("/app/window/drawMouse", True)
enable_extension("omni.services.livestream.nvcf")



import argparse
import sys

import carb
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils
import numpy as np
import torch
from isaacsim.core.api import World
from isaacsim.core.api.materials.deformable_material import DeformableMaterial
from isaacsim.core.prims import DeformablePrim, SingleDeformablePrim
from isaacsim.storage.native import get_assets_root_path
from omni.physx.scripts import deformableUtils, physicsUtils
from pxr import Gf, UsdGeom, UsdLux

assets_root_path = get_assets_root_path()
if assets_root_path is None:
    carb.log_error("Could not find Isaac Sim assets folder")
    simulation_app.close()
    sys.exit()


class DeformableExample:
    def __init__(self):
        self._array_container = torch.Tensor
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_deformable()

    def setup_deformable(self):
        # Create deformable mesh directly in World
        mesh_path = "/World/deformable"
        skin_mesh = UsdGeom.Mesh.Define(self.stage, mesh_path)
        tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)
        skin_mesh.GetPointsAttr().Set(tri_points)
        skin_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        skin_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(skin_mesh)
        physicsUtils.set_or_add_translate_op(skin_mesh, (0.0, 0.0, 2.0))

        # Create deformable material
        deformable_material_path = "/World/deformableMaterial"
        self.deformable_material = DeformableMaterial(
            prim_path=deformable_material_path,
            dynamic_friction=0.5,
            youngs_modulus=5e4,
            poissons_ratio=0.4,
            damping_scale=0.1,
            elasticity_damping=0.1,
        )

        # Create deformable prim
        self.deformable = SingleDeformablePrim(
            name="deformablePrim",
            prim_path=str(mesh_path),
            deformable_material=self.deformable_material,
            vertex_velocity_damping=0.0,
            sleep_damping=1.0,
            sleep_threshold=0.05,
            settling_threshold=0.1,
            self_collision=True,
            self_collision_filter_distance=0.05,
            solver_position_iteration_count=20,
            kinematic_enabled=False,
            simulation_hexahedral_resolution=2,
            collision_simplification=True,
        )
        self.my_world.scene.add(self.deformable)
        self.my_world.reset(soft=False)

    def play(self):
        while simulation_app.is_running():
            if self.my_world.is_playing():
                # deal with sim re-initialization after restarting sim
                if self.my_world.current_time_step_index == 1:
                    self.my_world.reset(soft=False)

            self.my_world.step(render=True)

        simulation_app.close()


DeformableExample().play()
















