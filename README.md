# Deformables - Strawberry Scene

This project demonstrates deformable body physics in Isaac Sim with a strawberry stem attached to a rigid cube.

## Camera Coordinate Conventions in Isaac Sim

Isaac Sim supports three different camera coordinate conventions. Understanding these is critical for setting camera orientation correctly.

### The Three Conventions

| Convention | Forward Axis | Up Axis | Right Axis | Used By |
|------------|--------------|---------|------------|---------|
| **USD** | -Z | +Y | +X | Computer Graphics (default internal) |
| **World** | +X | +Z | +Y | Robotics |
| **ROS** | +Z | +Y | +X | Computer Vision |

### Understanding Camera Viewing Direction

**CRITICAL:** In all conventions, the camera "looks" along its **forward axis**:
- **USD convention**: Camera looks along **-Z** (negative Z axis)
- **World convention**: Camera looks along **+X** (positive X axis)
- **ROS convention**: Camera looks along **+Z** (positive Z axis)

### Coordinate Frame Transformations

When you set a camera's pose, Isaac Sim automatically applies transformations based on the `camera_axes` parameter:

```python
camera.set_world_pose(
    position=np.array([0, -3, 0.1]),
    orientation=quaternion,
    camera_axes="world"  # or "usd" or "ros"
)
```

#### Transformation Matrices (from camera.py)

```python
# World to USD transformation
W_U_TRANSFORM = np.array([
    [ 0, -1,  0, 0],
    [ 0,  0,  1, 0],
    [-1,  0,  0, 0],
    [ 0,  0,  0, 1]
])

# ROS to USD transformation
R_U_TRANSFORM = np.array([
    [ 1,  0,  0, 0],
    [ 0, -1,  0, 0],
    [ 0,  0, -1, 0],
    [ 0,  0,  0, 1]
])
```

### How to Use Each Convention

#### 1. Using USD Convention (Recommended for Direct Control)

USD is Isaac Sim's internal convention. Use this when you want **no automatic transformation**.

```python
from isaacsim.sensors.camera import Camera
import isaacsim.core.utils.numpy.rotations as rot_utils
import numpy as np

# Create camera
camera = Camera(
    prim_path="/World/camera",
    frequency=30,
    resolution=(1280, 720),
)

# Set pose in USD convention (no transformation applied)
euler_angles = np.array([0, 0, 0])  # [roll, pitch, yaw] degrees
orientation = rot_utils.euler_angles_to_quats(euler_angles, degrees=True)

camera.set_world_pose(
    position=np.array([0.0, -3.0, 0.1]),
    orientation=orientation,
    camera_axes="usd"  # Camera looks along -Z axis
)
```

**USD Convention Rules:**
- Camera at [0, -3, 0] with [0, 0, 0] orientation looks along +Y axis (toward origin)
- To look down: rotate 90° around X axis → [90, 0, 0]
- To look left: rotate 90° around Z axis → [0, 0, 90]

#### 2. Using World Convention (Robotics)

Use this when working with robotics applications where +X is forward.

```python
# Same quaternion, different interpretation
camera.set_world_pose(
    position=np.array([0.0, -3.0, 0.1]),
    orientation=orientation,
    camera_axes="world"  # Camera looks along +X axis
)
```

**World Convention Rules:**
- Camera at [-3, 0, 0.1] with [0, 0, 0] orientation looks along +X axis (toward origin)
- Isaac Sim **automatically applies W_U_TRANSFORM** to convert to USD internally

#### 3. Using ROS Convention (Computer Vision)

Use this for ROS integration and computer vision applications.

```python
camera.set_world_pose(
    position=np.array([0.0, 0.0, 3.0]),
    orientation=orientation,
    camera_axes="ros"  # Camera looks along +Z axis
)
```

**ROS Convention Rules:**
- Camera at [0, 0, 3] with [0, 0, 0] orientation looks along +Z axis (down toward origin)
- Isaac Sim **automatically applies R_U_TRANSFORM** to convert to USD internally

### Common Pitfall: Automatic Transformation

**IMPORTANT:** If you pass `position` and `orientation` to the `Camera()` constructor, it defaults to `camera_axes="world"` and applies W_U_TRANSFORM automatically!

```python
# ❌ BAD: This applies automatic transformation!
camera = Camera(
    prim_path="/World/camera",
    position=np.array([0.0, -3.0, 0.1]),
    orientation=orientation,  # Will be transformed from "world" to "usd"!
)

# ✅ GOOD: Explicitly control the transformation
camera = Camera(prim_path="/World/camera", frequency=30, resolution=(1280, 720))
camera.initialize()
camera.set_world_pose(
    position=np.array([0.0, -3.0, 0.1]),
    orientation=orientation,
    camera_axes="usd"  # Explicit, no transformation
)
```

### Debugging Camera Orientation

To see what's happening:

```python
# Print quaternion before setting
print(f"Input quaternion: {orientation}")

# Set the pose
camera.set_world_pose(position, orientation, camera_axes="usd")

# Read it back
pos, orient = camera.get_world_pose(camera_axes="usd")
print(f"Actual quaternion: {orient}")

# Check in different conventions
pos_world, orient_world = camera.get_world_pose(camera_axes="world")
print(f"World convention: {orient_world}")
```

### Euler Angles to Quaternion Conversion

Isaac Sim provides `euler_angles_to_quats()` with two rotation order conventions:

```python
import isaacsim.core.utils.numpy.rotations as rot_utils

# Extrinsic (default): Fixed-axis rotations in xyz order
quat1 = rot_utils.euler_angles_to_quats(
    np.array([roll, pitch, yaw]),
    degrees=True,
    extrinsic=True  # Uses "xyz" order in scipy
)

# Intrinsic: Rotating-axis rotations in XYZ order
quat2 = rot_utils.euler_angles_to_quats(
    np.array([roll, pitch, yaw]),
    degrees=True,
    extrinsic=False  # Uses "XYZ" order in scipy
)
```

**Note:** Both can suffer from gimbal lock at ±90° rotations.

### Summary Table: Camera Axes Parameter

| `camera_axes` | Forward | Up | Transformation Applied | Use Case |
|---------------|---------|----|-----------------------|----------|
| `"usd"` | -Z | +Y | None | Direct control, graphics |
| `"world"` | +X | +Z | W_U_TRANSFORM | Robotics applications |
| `"ros"` | +Z | +Y | R_U_TRANSFORM | ROS integration, CV |

### Example: Positioning Camera to Look at Object

If you want a camera at position `[0, -3, 0.1]` looking at the origin `[0, 0, 0]`:

```python
import numpy as np
import isaacsim.core.utils.numpy.rotations as rot_utils
from isaacsim.sensors.camera import Camera

camera = Camera(prim_path="/World/camera", frequency=30, resolution=(1280, 720))
camera.initialize()

# USD convention: Camera looks along -Z axis
# From [0, -3, 0.1] to [0, 0, 0] is direction [0, 3, -0.1]
# We need -Z to point in this direction
# This means rotating the camera to align -Z with [0, 3, -0.1]

# For simplicity: no rotation means -Z points toward +Y in world
# So [0, 0, 0] euler angles makes camera at [0, -3, 0.1] look toward origin!
orientation = rot_utils.euler_angles_to_quats(np.array([0, 0, 0]), degrees=True)

camera.set_world_pose(
    position=np.array([0.0, -3.0, 0.1]),
    orientation=orientation,
    camera_axes="usd"
)
```

### References

- Camera class: `/exts/isaacsim.sensors.camera/isaacsim/sensors/camera/camera.py`
- Transformation matrices: Lines 54-70 in camera.py
- `set_world_pose()`: Lines 581-626 in camera.py
- Rotation utilities: `/exts/isaacsim.core.utils/isaacsim/core/utils/numpy/rotations.py`

---

## Project Structure

```
deformables/
├── strawberry.py          # Main simulation script
├── README.md              # This file
└── results/               # Video output directory
    └── strawberry_deformation_YYYYMMDD_HHMMSS/
        ├── frames/        # Individual PNG frames
        └── video.mp4      # Compiled video (if ffmpeg available)
```

## Running the Simulation

```bash
python strawberry.py
```

The simulation will:
1. Create a deformable stem (20cm height, 3mm diameter)
2. Attach it to a rigid cube (10x10x10cm)
3. Record 3 seconds of video at 30 fps
4. Save frames and video to `results/`
5. Continue running for observation

Press Ctrl+C to exit.
