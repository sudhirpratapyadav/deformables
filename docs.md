# Deformable Body Mesh Architecture in Isaac Sim

## Links
- https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.3/dev_guide/deformables_beta/omniphysics_deformable_schema.html

/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/extscache/omni.physx-107.3.18+107.3.1.lx64.r.cp311.u353/omni/physx/scripts/deformableUtils.py

/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/deformable_prim.py

isaacsim_5/extscache/omni.physx.demos-107.3.18+107.3.1.cp311.u353/omni/physxdemos/scenes/DeformableAttachmentsDemo.py

## Overview

Deformable bodies in Isaac Sim/PhysX require **three distinct meshes** working together:

1. **Visual/Render Mesh** (Triangle Mesh) - What is displayed
2. **Simulation Mesh** (Tetrahedral Mesh) - Used for physics computation
3. **Collision Mesh** (Tetrahedral Mesh) - Used for collision detection

## Three-Mesh Architecture

### 1. Visual/Render Mesh (Skin Mesh)
- **Type**: Triangle mesh (`UsdGeom.Mesh`)
- **Purpose**: Visual representation, what the user sees
- **Format**: Vertices and triangular faces
- **Location**: Created directly on the deformable prim path
- **Example in current code**:
  ```python
  skin_mesh = UsdGeom.Mesh.Define(self.stage, mesh_path)
  tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)
  skin_mesh.GetPointsAttr().Set(tri_points)
  skin_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
  ```

### 2. Simulation Mesh
- **Type**: Tetrahedral mesh (volume elements with 4 vertices each)
- **Purpose**: Physics simulation - computes deformation, stress, strain
- **Format**: Vertices (points) and tetrahedral element indices
- **Resolution**: Controlled by `simulation_hexahedral_resolution` parameter
- **Key Points**:
  - Higher resolution = more accurate physics but slower
  - Can be auto-generated from visual mesh or manually specified
  - Uses FEM (Finite Element Method) for physics computation

### 3. Collision Mesh
- **Type**: Simplified tetrahedral mesh
- **Purpose**: Efficient collision detection
- **Format**: Vertices (points) and tetrahedral element indices
- **Simplification**: Usually simplified from simulation mesh for performance
- **Key Points**:
  - Can be same as simulation mesh or simplified
  - Controlled by `collision_simplification` parameters
  - Embedding maps collision vertices to simulation tetrahedra

## Current Code Analysis (`test.py`)

### API Used: Deprecated `SingleDeformablePrim`
```python
from isaacsim.core.prims import SingleDeformablePrim
```

**Location**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.prims/isaacsim/core/prims/impl/single_deformable_prim.py`

### How Current Code Creates Meshes

1. **Creates Visual Mesh Manually**:
   ```python
   skin_mesh = UsdGeom.Mesh.Define(self.stage, mesh_path)
   tri_points, tri_indices = deformableMeshUtils.createTriangleMeshCube(8)
   skin_mesh.GetPointsAttr().Set(tri_points)
   skin_mesh.GetFaceVertexIndicesAttr().Set(tri_indices)
   ```

2. **Simulation & Collision Meshes Auto-Generated**:
   ```python
   self.deformable = SingleDeformablePrim(
       prim_path=str(mesh_path),
       simulation_hexahedral_resolution=2,  # Controls sim mesh density
       collision_simplification=True,       # Auto-simplify collision mesh
   )
   ```

   The `SingleDeformablePrim` internally calls:
   ```python
   deformableUtils.add_physx_deformable_body(
       simulation_rest_points=simulation_rest_points,  # If None, auto-generated
       simulation_indices=simulation_indices,          # If None, auto-generated
       collision_rest_points=collision_rest_points,    # If None, auto-generated
       collision_indices=collision_indices,            # If None, auto-generated
       simulation_hexahedral_resolution=simulation_hexahedral_resolution,
       collision_simplification=collision_simplification,
   )
   ```

### Mesh Generation Process

**When simulation/collision meshes are NOT provided**:

1. **Visual mesh** → PhysX cooking → **Voxelized tetrahedral mesh** (simulation)
   - Resolution controlled by `simulation_hexahedral_resolution`
   - Uses `compute_voxel_tetrahedral_mesh()` internally

2. **Simulation mesh** → Simplification → **Collision mesh**
   - If `collision_simplification=True`, creates simplified version
   - If `collision_simplification=False`, uses simulation mesh as-is

### Key Parameters in Current Code

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `simulation_hexahedral_resolution` | 2 | Voxel resolution for sim mesh (lower = coarser) |
| `collision_simplification` | True | Auto-simplify collision mesh |
| `collision_simplification_remeshing` | True | Use remeshing for simplification |
| `collision_simplification_target_triangle_count` | 0 | Auto-determine (heuristic) |
| `self_collision` | True | Enable self-collision detection |
| `self_collision_filter_distance` | 0.05 | Penetration threshold for self-collision |

## Experimental API (Recommended for New Code)

### Location
`isaacsim.core.experimental.prims.DeformablePrim`

**File**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/deformable_prim.py`

### Key Differences from Deprecated API

| Feature | Deprecated API | Experimental API |
|---------|---------------|------------------|
| **Import** | `from isaacsim.core.prims import SingleDeformablePrim` | `from isaacsim.core.experimental.prims import DeformablePrim` |
| **Deformable Types** | Volume only | Surface & Volume |
| **Backend** | Limited | Full tensor backend support (warp) |
| **Auto-Hierarchy** | No | Yes (auto-creates sim/collision meshes) |
| **API Status** | Deprecated ⚠️ | Current/Maintained ✓ |
| **Mesh Access** | Limited | Full access to all 3 meshes via tensor API |

### Experimental API Features

```python
from isaacsim.core.experimental.prims import DeformablePrim

# Auto-creates hierarchy from source mesh
prim = DeformablePrim(
    paths="/World/deformable",
    deformable_type="volume",  # or "surface"
)

# Access all mesh data
sim_positions, coll_positions, rest_positions = prim.get_nodal_positions()
sim_indices, coll_indices, rest_indices = prim.get_element_indices()

# Mesh properties
prim.simulation_mesh_paths  # List of sim mesh paths
prim.collision_mesh_paths   # List of collision mesh paths
prim.num_nodes_per_element  # 3 (triangle) or 4 (tetrahedron)
```

### Auto-Hierarchy Setup (Experimental API)

For volume deformables, uses:
```python
deformableUtils.create_auto_volume_deformable_hierarchy(
    stage,
    root_prim_path="/World/deformable_root",
    simulation_tetmesh_path="/World/deformable_root/simulation_mesh",
    collision_tetmesh_path="/World/deformable_root/collision_mesh",
    cooking_src_mesh_path="/World/deformable_root/visual_mesh",
    simulation_hex_mesh_enabled=True,
    cooking_src_simplification_enabled=True,
)
```

## Mesh Data Flow

```
┌─────────────────────┐
│   Visual Mesh       │ (Triangle mesh - what you create)
│   UsdGeom.Mesh      │
└──────────┬──────────┘
           │
           │ PhysX Cooking (Voxelization)
           ├─────────────────────┐
           │                     │
           ▼                     ▼
┌─────────────────────┐   ┌─────────────────────┐
│  Simulation Mesh    │   │   Collision Mesh    │
│  (Tetrahedral)      │   │   (Simplified Tet)  │
│                     │   │                     │
│ - Physics calc      │   │ - Collision detect  │
│ - FEM computation   │   │ - Performance opt   │
└─────────────────────┘   └─────────────────────┘
           │                     │
           │                     │
           └──────────┬──────────┘
                      │
                      │ Embedding (maps collision→simulation)
                      ▼
           ┌─────────────────────┐
           │   Simulation Loop   │
           │                     │
           │ 1. Collision (coll) │
           │ 2. Physics (sim)    │
           │ 3. Update visual    │
           └─────────────────────┘
```

## PhysX Deformable Body Schema

### Key USD Attributes

**On Deformable Prim**:
- `physxDeformable:simulationRestPoints` - Sim mesh vertices at rest
- `physxDeformable:simulationIndices` - Sim mesh tetrahedral indices
- `physxDeformable:collisionRestPoints` - Collision mesh vertices at rest
- `physxDeformable:collisionIndices` - Collision mesh tetrahedral indices
- `physxDeformable:simulationHexahedralResolution` - Voxel resolution
- `physxDeformable:collisionSimplification` - Enable collision simplification
- `physxDeformable:selfCollision` - Enable self-collision
- `physxDeformable:solverPositionIterationCount` - Solver iterations
- `physxDeformable:vertexVelocityDamping` - Velocity damping

### Applied USD APIs

1. **PhysxSchema.PhysxDeformableBodyAPI** - Base deformable body
2. **PhysxSchema.PhysxDeformableAPI** - Deformable-specific attributes
3. **PhysxSchema.PhysxCollisionAPI** - Collision properties
4. **UsdPhysics.CollisionAPI** - USD Physics collision

## Creating Custom Meshes

### Option 1: Auto-Generation (Current Approach)
```python
# Create visual mesh
skin_mesh = UsdGeom.Mesh.Define(stage, "/World/deformable")
skin_mesh.GetPointsAttr().Set(points)
skin_mesh.GetFaceVertexIndicesAttr().Set(indices)

# Auto-generate sim & collision meshes
deformable = SingleDeformablePrim(
    prim_path="/World/deformable",
    simulation_hexahedral_resolution=10,  # Higher = finer mesh
    collision_simplification=True,
)
```

### Option 2: Manual Specification
```python
# Create all three meshes manually
sim_points, sim_indices = compute_voxel_tetrahedral_mesh(...)
coll_points, coll_indices = compute_conforming_tetrahedral_mesh(...)

deformable = SingleDeformablePrim(
    prim_path="/World/deformable",
    simulation_rest_points=sim_points,
    simulation_indices=sim_indices,
    collision_rest_points=coll_points,
    collision_indices=coll_indices,
)
```

### Option 3: Experimental Auto-Hierarchy
```python
from isaacsim.core.experimental.prims import DeformablePrim

# Automatically creates sim/collision meshes as child prims
prim = DeformablePrim(
    paths="/World/deformable_root",
    deformable_type="volume",
)
# Creates:
# - /World/deformable_root (root with DeformableBodyAPI)
# - /World/deformable_root/simulation_mesh (TetMesh)
# - /World/deformable_root/collision_mesh (TetMesh)
# - /World/deformable_root/visual_mesh (Mesh - if exists)
```

## Recommendations for Cylindrical Stem

### Specs
- Height: 10cm (0.1m)
- Diameter: 3mm (0.003m)
- Density: 900 kg/m³

### Approach 1: Simple Auto-Generation (Recommended)
```python
# 1. Create cylinder visual mesh
from isaacsim.core.utils import create_cylinder_mesh  # Or use pxr utilities

cylinder_mesh = UsdGeom.Mesh.Define(stage, "/World/stem")
# Set cylinder geometry with height=0.1, radius=0.0015

# 2. Create deformable with auto-meshes
stem = SingleDeformablePrim(
    prim_path="/World/stem",
    deformable_material=stem_material,
    simulation_hexahedral_resolution=15,  # Higher for thin geometry
    collision_simplification=True,
    self_collision=False,  # Thin stem unlikely to self-collide
    solver_position_iteration_count=30,  # Higher for stability
)
```

**Pros**: Simple, automatic
**Cons**: Voxelization may not capture thin cylindrical shape well

### Approach 2: Custom Tetrahedral Mesh
```python
# 1. Generate custom tetrahedral mesh for cylinder
#    Use external tools (TetGen, gmsh) or PhysX cooking utilities

# 2. Load and apply
sim_points, sim_indices = load_cylinder_tet_mesh(height=0.1, radius=0.0015)

stem = SingleDeformablePrim(
    prim_path="/World/stem",
    simulation_rest_points=sim_points,
    simulation_indices=sim_indices,
    collision_simplification=True,
)
```

**Pros**: Better control over mesh quality
**Cons**: More complex, requires mesh generation tool

### Approach 3: Experimental API
```python
from isaacsim.core.experimental.prims import DeformablePrim

# Create hierarchy with auto-cooking
stem = DeformablePrim(
    paths="/World/stem_root",
    deformable_type="volume",
)
```

**Pros**: Modern API, better support
**Cons**: Different from current codebase

### Material Settings for Stem

#### Deprecated API (Current Code)
```python
from isaacsim.core.api.materials.deformable_material import DeformableMaterial

stem_material = DeformableMaterial(
    prim_path="/World/stem_material",
    density=900.0,  # kg/m³
    youngs_modulus=1e6,  # Pa (adjust for plant stem stiffness)
    poissons_ratio=0.3,  # Typical for biological materials
    dynamic_friction=0.5,
    damping_scale=0.05,
    elasticity_damping=0.01,
)
```

#### Experimental API (Recommended)
```python
from isaacsim.core.experimental.materials import VolumeDeformableMaterial

stem_material = VolumeDeformableMaterial(
    paths="/World/stem_material",
    densities=[900.0],  # kg/m³
    youngs_moduli=[1e6],  # Pa (adjust for plant stem stiffness)
    poissons_ratios=[0.3],  # Typical for biological materials
    static_frictions=[0.5],
    dynamic_frictions=[0.25],
)
```

## Materials API Comparison

### Deprecated Materials API

**Import**: `from isaacsim.core.api.materials.deformable_material import DeformableMaterial`

**Location**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.api/isaacsim/core/api/materials/deformable_material.py`

**Usage**:
```python
material = DeformableMaterial(
    prim_path="/World/material",
    dynamic_friction=0.5,
    youngs_modulus=5e4,
    poissons_ratio=0.4,
    damping_scale=0.1,
    elasticity_damping=0.1,
)
```

**Characteristics**:
- Single material at a time
- Scalar values for parameters
- Compatible with `SingleDeformablePrim`
- Status: ⚠️ Deprecated

### Experimental Materials API

**Import**: `from isaacsim.core.experimental.materials import VolumeDeformableMaterial, SurfaceDeformableMaterial`

**Location**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.experimental.materials/isaacsim/core/experimental/materials/`

#### VolumeDeformableMaterial

For **solid, volumetric deformable objects** (soft bodies, volume deformables).

**Key Features**:
- Batch operations support (multiple materials at once)
- NumPy broadcasting for efficient parameter setting
- Compatible with experimental `DeformablePrim`
- Requires: **Deformable feature (beta) enabled**

**USD Attributes Created**:
- `omniphysics:density` - Material density (kg/m³)
- `omniphysics:staticFriction` - Static friction coefficient
- `omniphysics:dynamicFriction` - Dynamic friction coefficient
- `omniphysics:youngsModulus` - Young's modulus (Pa)
- `omniphysics:poissonsRatio` - Poisson's ratio

**Example**:
```python
from isaacsim.core.experimental.materials import VolumeDeformableMaterial

# Create single material
material = VolumeDeformableMaterial(
    paths="/World/material",
    densities=[900.0],
    static_frictions=[0.5],
    dynamic_frictions=[0.25],
    youngs_moduli=[1e6],
    poissons_ratios=[0.3],
)

# Create multiple materials at once
materials = VolumeDeformableMaterial(
    paths=["/World/mat_0", "/World/mat_1", "/World/mat_2"],
    densities=[900.0],  # Broadcast to all
    youngs_moduli=[1e6, 2e6, 3e6],  # Different for each
)

# Access properties
densities = material.get_densities()
static_friction, dynamic_friction = material.get_friction_coefficients()
youngs = material.get_youngs_moduli()
poissons = material.get_poissons_ratios()

# Modify properties
material.set_densities([1000.0])
material.set_youngs_moduli([2e6])
```

**Methods**:
- `set_friction_coefficients(static_frictions, dynamic_frictions, indices)` - Set friction
- `get_friction_coefficients(indices)` - Get friction
- `set_youngs_moduli(youngs_moduli, indices)` - Set elasticity
- `get_youngs_moduli(indices)` - Get elasticity
- `set_poissons_ratios(poissons_ratios, indices)` - Set Poisson's ratio
- `get_poissons_ratios(indices)` - Get Poisson's ratio
- `set_densities(densities, indices)` - Set density
- `get_densities(indices)` - Get density
- `are_of_type(paths)` - Check if prims are valid volume deformable materials

#### SurfaceDeformableMaterial

For **cloth, membranes, thin deformable structures** (surface deformables).

**Key Features**:
- Same API as `VolumeDeformableMaterial`
- Additional surface-specific parameters (thickness, stiffness)
- Used with surface deformable bodies

**Additional USD Attributes**:
- `omniphysics:surfaceThickness` - Surface thickness
- `omniphysics:surfaceStretchStiffness` - Stretch stiffness
- `omniphysics:surfaceShearStiffness` - Shear stiffness
- `omniphysics:surfaceBendStiffness` - Bend stiffness

**Example**:
```python
from isaacsim.core.experimental.materials import SurfaceDeformableMaterial

cloth_material = SurfaceDeformableMaterial(
    paths="/World/cloth_material",
    densities=[500.0],
    youngs_moduli=[5e5],
    poissons_ratios=[0.3],
    # Surface-specific parameters handled via USD attributes
)
```

### Material API Comparison Table

| Feature | Deprecated API | Experimental API |
|---------|---------------|------------------|
| **Import** | `isaacsim.core.api.materials.deformable_material.DeformableMaterial` | `isaacsim.core.experimental.materials.VolumeDeformableMaterial` |
| **Status** | ⚠️ Deprecated | ✓ Current |
| **Batch Operations** | No | Yes |
| **Broadcasting** | No | Yes (NumPy rules) |
| **Parameter Names** | `dynamic_friction`, `youngs_modulus` | `dynamic_frictions`, `youngs_moduli` (plural) |
| **Data Format** | Scalar | Arrays/Lists |
| **Backend** | USD only | USD (future tensor support) |
| **Type Safety** | Limited | Type checking via `are_of_type()` |
| **Indexing** | N/A | Supports selective updates via `indices` |

### Applying Materials to Deformables

#### Deprecated API
```python
from isaacsim.core.api.materials.deformable_material import DeformableMaterial
from isaacsim.core.prims import SingleDeformablePrim

# Create material
material = DeformableMaterial(
    prim_path="/World/material",
    youngs_modulus=5e4,
    poissons_ratio=0.4,
)

# Create deformable with material
deformable = SingleDeformablePrim(
    prim_path="/World/deformable",
    deformable_material=material,  # Apply during creation
)

# Or apply later
deformable.apply_deformable_material(material)
```

#### Experimental API
```python
from isaacsim.core.experimental.prims import DeformablePrim
from isaacsim.core.experimental.materials import VolumeDeformableMaterial

# Create material
material = VolumeDeformableMaterial(
    paths="/World/material",
    youngs_moduli=[5e4],
    poissons_ratios=[0.4],
)

# Create deformable
deformable = DeformablePrim(
    paths="/World/deformable",
    deformable_type="volume",
)

# Apply material
deformable.apply_physics_materials(material)

# Get applied material
applied = deformable.get_applied_physics_materials()
```

### Material Parameter Guidelines

#### Young's Modulus (Elasticity)
- **Soft rubber**: 1e5 - 1e6 Pa
- **Plant tissue**: 1e6 - 1e7 Pa
- **Soft plastic**: 1e7 - 1e9 Pa
- **Hard plastic**: 1e9 - 3e9 Pa

For strawberry stem: **1e6 - 5e6 Pa** (plant tissue range)

#### Poisson's Ratio
- **Rubber-like**: 0.45 - 0.5 (nearly incompressible)
- **Biological tissue**: 0.3 - 0.4
- **Plastics**: 0.35 - 0.45

For strawberry stem: **0.3 - 0.35** (biological tissue)

#### Density
- **Water**: 1000 kg/m³
- **Plant tissue**: 800 - 1000 kg/m³
- **Strawberry stem**: **~900 kg/m³**

#### Friction
- **Static friction**: 0.4 - 0.8 (plant-on-plant)
- **Dynamic friction**: 0.2 - 0.5 (typically lower than static)

For strawberry stem:
- **Static**: 0.5
- **Dynamic**: 0.25

## Key Takeaways

1. **Three meshes required**: Visual (triangle), Simulation (tet), Collision (tet)
2. **Current code uses deprecated API** but with auto-mesh generation
3. **Meshes can be auto-generated** from visual mesh via PhysX cooking
4. **Resolution trade-off**: Higher `simulation_hexahedral_resolution` = better accuracy but slower
5. **Experimental API is recommended** for new development
6. **Thin geometries** (like 3mm stem) may need higher resolution or custom meshes

## References

### Local Files
- **Current implementation**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/deformables/test.py`
- **PhysX utilities**: `omni.physx.scripts.deformableUtils`
- **Deprecated Prims API**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.prims/isaacsim/core/prims/impl/single_deformable_prim.py`
- **Experimental Prims API**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.experimental.prims/isaacsim/core/experimental/prims/impl/deformable_prim.py`
- **Deprecated Materials API**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.api/isaacsim/core/api/materials/deformable_material.py`
- **Experimental Materials API**: `/media/cvlab/EXTDRIVE/sudhir/isaacsim_5/exts/isaacsim.core.experimental.materials/isaacsim/core/experimental/materials/impl/physics_materials/volume_deformable.py`

### Online Documentation
- **PhysX Soft Bodies**: https://nvidia-omniverse.github.io/PhysX/physx/5.4.1/docs/SoftBodies.html
- **Experimental Prims**: https://docs.isaacsim.omniverse.nvidia.com/latest/py/source/extensions/isaacsim.core.experimental.prims/docs/index.html#isaacsim.core.experimental.prims.DeformablePrim
- **Experimental Materials**: https://docs.isaacsim.omniverse.nvidia.com/latest/py/source/extensions/isaacsim.core.experimental.materials/docs/index.html#isaacsim.core.experimental.materials.VolumeDeformableMaterial

## Important Configuration: Enabling Deformable Beta Feature

⚠️ **Required for Experimental API**: The experimental materials API requires the **Deformable feature (beta)** to be enabled.

### How to Enable

Add the following to your `.kit` experience file under `[settings.persistent]`:

```toml
[settings.persistent]
physics.enableDeformableBeta = true
```

**Location**: Look for `.kit` files in:
- `/apps/*.kit` (application experience files)
- Or set programmatically:

```python
import carb
carb.settings.get_settings().set("/physics/enableDeformableBeta", True)
```

### Error Without Beta Enabled

If you try to use `VolumeDeformableMaterial` or `SurfaceDeformableMaterial` without enabling the beta feature:

```python
RuntimeError: Deformable materials require Deformable feature (beta) to be enabled.
Enable it in .kit experience settings ('physics.enableDeformableBeta = true') to use them.
```

## Deprecation Warning

⚠️ **Warning**: The current code uses deprecated APIs:
```python
from isaacsim.core.prims import DeformablePrim, SingleDeformablePrim
from isaacsim.core.api.materials.deformable_material import DeformableMaterial
```

Warning message from source:
```
"Please note that support for deformable prims in the current form is now deprecated.
Some features including stress/strain APIs may be removed in the future."
```

**Recommendation**: Migrate to experimental API when possible:
```python
from isaacsim.core.experimental.prims import DeformablePrim
from isaacsim.core.experimental.materials import VolumeDeformableMaterial
```
