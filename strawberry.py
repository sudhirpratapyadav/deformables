"""
Strawberry - Deformable Attachment Scene

This demonstrates:
1. A thin cylindrical deformable stem (20cm height, 3mm diameter)
2. A rigid cube (10x10x10cm, density 2000 kg/m³)
3. A deformable attachment connecting the stem to the cube (5mm insertion)

Uses the experimental DeformablePrim API for the stem, Cube class for rigid body,
and deformableUtils.create_auto_deformable_attachment for the attachment.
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
import os
import matplotlib.pyplot as plt
import isaacsim.core.utils.deformable_mesh_utils as deformableMeshUtils
import isaacsim.core.utils.numpy.rotations as rot_utils
from isaacsim.core.api import World
from isaacsim.core.experimental.materials import VolumeDeformableMaterial
from isaacsim.core.experimental.prims import DeformablePrim, RigidPrim
from isaacsim.core.experimental.objects import Cube
from isaacsim.sensors.camera import Camera
from omni.physx.scripts import physicsUtils, deformableUtils
from pxr import UsdGeom, UsdLux, Sdf, Gf, UsdPhysics, PhysxSchema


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


class Strawberry:
    """
    Scene with deformable stem attached to a rigid cube.

    Components:
    1. Deformable stem (20cm height, 3mm diameter) - uses DeformablePrim
    2. Rigid cube (10x10x10cm, density 2000 kg/m³) - uses Cube + RigidPrim
    3. Stem attached to the cube (5mm insertion) via deformable attachment
    """

    def __init__(self):
        self.my_world = World(stage_units_in_meters=1.0, backend="torch", device="cuda")
        self.stage = simulation_app.context.get_stage()
        self.my_world.scene.add_default_ground_plane()
        self.setup_lighting()
        self.setup_rigid_cube()
        self.setup_deformable_stem()
        self.setup_camera()

        # Video recording settings
        self.output_dir = "/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/deformables/results"
        self.record_duration = 3.0  # seconds
        self.frames = []  # Store captured frames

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

        Size: 10x10x10cm (0.1x0.1x0.1m)
        Density: 2000 kg/m³
        Position: At ground level (z=0.05m, which is half the cube height)
        """

        # Create cube using simple Cube class
        # Size is 0.1m (10cm) per side
        self.cube = Cube(
            paths="/World/rigid_cube",
            sizes=np.array([[0.1]]),  # 10cm - note: uses 'sizes' (plural) with shape (N, 1)
            positions=np.array([[0.0, 0.0, 0.05]]),  # Position at ground level (half height above ground)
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

        print("✓ Created rigid cube (10x10x10cm, density=2000 kg/m³) with collision")

    def setup_deformable_stem(self):
        """
        Setup thin cylindrical stem deformable using experimental API.

        DeformablePrim automatically creates:
        - /World/stem_root (Xform with DeformableBodyAPI)
        - /World/stem_root/visual_mesh (Mesh - cooking source)
        - /World/stem_root/simulation_mesh (TetMesh - physics simulation)
        - /World/stem_root/collision_mesh (TetMesh - collision detection)

        Dimensions:
        - Height: 20cm (0.2m)
        - Diameter: 3mm (0.003m, radius: 0.0015m)
        - Position: Bottom 5mm inside cube (z=0.195m center, bottom at 0.095m)
        """

        root_path = "/World/stem_root"
        visual_mesh_path = root_path + "/visual_mesh"

        # Step 1: Create root Xform
        root_xform = UsdGeom.Xform.Define(self.stage, root_path)
        # Position stem so its bottom is 5mm inside the cube
        # Cube top is at 0.1m, stem height is 0.2m (half = 0.1m)
        # Bottom at 0.095m (5mm inside), so center at 0.095 + 0.1 = 0.195m
        physicsUtils.set_or_add_translate_op(root_xform, (0.0, 0.0, 0.195))

        # Step 2: Create visual/cooking mesh as child - THIN CYLINDER for stem
        visual_mesh = UsdGeom.Mesh.Define(self.stage, visual_mesh_path)
        # Create a thin cylindrical stem mesh
        # Height: 20cm = 0.2m
        # Diameter: 3mm = 0.003m, so radius = 0.0015m
        tri_points, tri_indices = create_cylinder_mesh(
            radius=0.0015,  # 1.5mm radius (3mm diameter)
            height=0.2,     # 20cm height
            num_segments=64  # High resolution for smoother thin cylinder
        )
        visual_mesh.GetPointsAttr().Set(tri_points)
        visual_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
        visual_mesh.GetFaceVertexCountsAttr().Set([3] * (len(tri_indices) // 3))
        physicsUtils.setup_transform_as_scale_orient_translate(visual_mesh)

        print("✓ Created thin stem visual mesh (20cm height, 3mm diameter)")

        # Step 3: Create material using experimental API
        # Stem should be stiffer than soft fruit but still flexible
        material_path = "/World/stem_material"
        self.material = VolumeDeformableMaterial(
            paths=material_path,
            densities=[800.0],  # kg/m³ - plant material density
            static_frictions=[0.6],
            dynamic_frictions=[0.3],
            youngs_moduli=[1e5],  # Pa - stiffer for stem-like behavior
            poissons_ratios=[0.35],
        )

        print("✓ Created VolumeDeformableMaterial for stem")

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

        # Step 8: Create attachment between rigid cube and deformable stem
        # This attaches the stem to the top of the cube
        attachment_path = root_path + "/attachment_to_cube"

        deformableUtils.create_auto_deformable_attachment(
            self.stage,
            target_attachment_path=attachment_path,
            attachable0_path=root_path,           # Deformable stem (Xform root)
            attachable1_path="/World/rigid_cube"  # Rigid cube path
        )

        print(f"\n✓ Created attachment: {attachment_path}")
        print("  - Attachable 0 (deformable): /World/stem_root")
        print("  - Attachable 1 (rigid): /World/rigid_cube")
        print("  - Attachment points computed automatically based on proximity")

        # Step 9: Set attachment parameters
        # Configure deformableVertexOverlapOffset and collisionFilteringOffset
        attachment_prim = self.stage.GetPrimAtPath(attachment_path)
        if attachment_prim.IsValid():
            # Apply PhysxAutoDeformableAttachmentAPI using string method
            attachment_prim.ApplyAPI("PhysxAutoDeformableAttachmentAPI")

            # Set deformableVertexOverlapOffset - controls how close vertices need to be to attach
            # Set to 100mm (0.1m) for wider attachment tolerance
            attachment_prim.GetAttribute("physxAutoDeformableAttachment:deformableVertexOverlapOffset").Set(0.01)

            # Set collisionFilteringOffset - controls collision filtering between attached objects
            # Set to 100mm (0.1m) for appropriate collision handling
            attachment_prim.GetAttribute("physxAutoDeformableAttachment:collisionFilteringOffset").Set(0.01)

            print("\n✓ Configured attachment parameters:")
            print("  - deformableVertexOverlapOffset: 0.01m (10mm)")
            print("  - collisionFilteringOffset: 0.01m (10mm)")

        print("\n" + "="*60)
        print("STEM - THREE MESH ARCHITECTURE:")
        print("="*60)
        print(f"1. VISUAL MESH: {visual_mesh_path}")
        print("   - Triangle mesh (thin cylinder: 20cm x 3mm)")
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

    def setup_camera(self):
        """
        Setup camera to view the scene.

        Position: Behind the scene looking forward
        Resolution: 1280x720 (HD)

        IMPORTANT: Camera class applies coordinate transformations based on camera_axes parameter:
        - "world" (default): +X forward, +Z up - applies W_U_TRANSFORM
        - "usd": +Y up, -Z forward - no transformation
        - "ros": +Y up, +Z forward - applies R_U_TRANSFORM

        We need to manually set the pose using set_world_pose with camera_axes="usd"
        to avoid automatic transformation.
        """
        # Calculate orientation quaternion from Euler angles
        # For USD convention: camera looks along -Z axis
        euler_angles = np.array([90, 0, 0])  # [roll, pitch, yaw] in degrees
        orientation_quat = rot_utils.euler_angles_to_quats(euler_angles, degrees=True)

        print("\n✓ Camera orientation calculation:")
        print(f"  - Euler angles (roll, pitch, yaw): {euler_angles} degrees")
        print(f"  - Quaternion [w, x, y, z]: {orientation_quat}")

        # Create camera WITHOUT position/orientation (we'll set it manually)
        self.camera = Camera(
            prim_path="/World/camera",
            frequency=30,  # 30 fps
            resolution=(1280, 720),
        )

        # Add camera to the scene
        self.my_world.scene.add(self.camera)
        self.my_world.reset()
        self.camera.initialize()

        # NOW set the pose using USD convention (no automatic transformation)
        self.camera.set_world_pose(
            position=np.array([0.0, -3.0, 0.1]),
            orientation=orientation_quat,
            camera_axes="usd"  # USD convention: +Y up, -Z forward (no transformation)
        )

        print("\n✓ Camera setup complete:")
        print("  - Position: [0.0, -3.0, 0.1]m")
        print("  - Orientation: [0, 0, 0] degrees (roll, pitch, yaw) in USD convention")
        print("  - Camera axes: USD (+Y up, -Z forward)")
        print("  - Resolution: 1280x720")
        print("  - Frequency: 30 fps")

    def play(self):
        """Run simulation loop with video recording."""
        print("\nStarting simulation with video recording...")
        print("Recording duration: 3 seconds")
        print(f"Output directory: {self.output_dir}\n")

        # Calculate number of steps for 3 seconds of recording
        # Physics time step is typically 1/60 = 0.016667s
        physics_dt = 1.0 / 60.0  # Default physics timestep
        camera_fps = 30  # Camera capture rate
        frame_interval = int((1.0 / camera_fps) / physics_dt)  # Capture every N steps

        total_steps = int(self.record_duration / physics_dt)

        print(f"Physics timestep: {physics_dt}s")
        print(f"Camera FPS: {camera_fps}")
        print(f"Total steps for recording: {total_steps}")
        print(f"Frame capture interval: every {frame_interval} steps")
        print(f"Expected frames: ~{total_steps // frame_interval}\n")

        step_count = 0
        frame_count = 0
        recording_complete = False

        while simulation_app.is_running():
            if self.my_world.is_playing():
                if self.my_world.current_time_step_index == 1:
                    self.my_world.reset(soft=False)

                # Capture frame at camera frequency (only during first 3 seconds)
                if step_count < total_steps and step_count % frame_interval == 0:
                    try:
                        # Get RGB frame from camera
                        rgba = self.camera.get_rgba()
                        if rgba is not None:
                            # Convert to RGB (remove alpha channel)
                            rgb = rgba[:, :, :3]
                            self.frames.append(rgb)
                            frame_count += 1

                            if frame_count % 10 == 0:
                                print(f"Captured {frame_count} frames (step {step_count}/{total_steps})")
                    except Exception as e:
                        print(f"Warning: Failed to capture frame at step {step_count}: {e}")

                # Save video once recording is complete
                if step_count == total_steps and not recording_complete:
                    print(f"\n✓ Recording complete! Captured {len(self.frames)} frames")
                    print("Saving frames to video...")
                    self.save_video()
                    print("\n✓ Continuing simulation... (Press Ctrl+C to exit)\n")
                    recording_complete = True

                # Print deformable info periodically
                if step_count % 500 == 0 and step_count > 0:
                    try:
                        positions = self.deformable.get_nodal_positions()
                        if positions and len(positions) > 0:
                            sim_positions = positions[0]
                            if sim_positions is not None:
                                avg_height = float(sim_positions[:, 2].mean())
                                print(f"Step {step_count}: Average stem height = {avg_height:.3f}m")
                    except:
                        pass

                step_count += 1

            self.my_world.step(render=True)

        simulation_app.close()

    def save_video(self):
        """Save captured frames as individual images and optionally as video."""
        import time
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_name = f"strawberry_deformation_{timestamp}"

        if len(self.frames) == 0:
            print("Warning: No frames captured!")
            return

        # Create output directory structure:
        # results/strawberry_deformation_YYYYMMDD_HHMMSS/
        #   ├── frames/
        #   └── video.mp4
        video_dir = os.path.join(self.output_dir, video_name)
        frames_dir = os.path.join(video_dir, "frames")
        os.makedirs(frames_dir, exist_ok=True)

        print(f"Saving {len(self.frames)} frames to {frames_dir}")

        # Save individual frames as images in the frames subfolder
        for i, frame in enumerate(self.frames):
            frame_path = os.path.join(frames_dir, f"frame_{i:04d}.png")
            plt.imsave(frame_path, frame)

        print(f"✓ Saved {len(self.frames)} frames to {frames_dir}/")
        print(f"  - Individual frames: frame_0000.png to frame_{len(self.frames)-1:04d}.png")

        # Try to create a video file using matplotlib animation
        # Save video in the timestamped directory (not in frames subfolder)
        try:
            import matplotlib.animation as animation

            fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)
            ax.axis('off')

            im = ax.imshow(self.frames[0])

            def update(frame_idx):
                im.set_array(self.frames[frame_idx])
                return [im]

            ani = animation.FuncAnimation(
                fig, update, frames=len(self.frames),
                interval=33, blit=True  # 33ms = ~30fps
            )

            video_path = os.path.join(video_dir, f"{video_name}.mp4")
            ani.save(video_path, writer='ffmpeg', fps=30)
            plt.close(fig)

            print(f"✓ Saved video: {video_path}")
        except Exception as e:
            print(f"Note: Could not create MP4 video: {e}")
            print("  (Individual frames are still available)")

        print(f"\n✓ Video recording saved successfully to {video_dir}/")


if __name__ == "__main__":
    print("="*60)
    print("STRAWBERRY - DEFORMABLE ATTACHMENT SCENE")
    print("="*60)
    print("\nScene components:")
    print("1. ✓ Deformable stem (20cm height, 3mm diameter)")
    print("2. ✓ Rigid cube (10x10x10cm, density 2000 kg/m³)")
    print("3. ✓ Stem attached to cube (5mm insertion) via deformable attachment")
    print("\nUsing experimental APIs:")
    print("- DeformablePrim for stem (auto-creates sim & collision meshes)")
    print("- Cube + RigidPrim for rigid body")
    print("- VolumeDeformableMaterial with stem-like properties")
    print("- deformableUtils.create_auto_deformable_attachment for attachment")
    print("="*60)
    print()

    Strawberry().play()
