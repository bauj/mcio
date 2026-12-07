# Exporting to GDML

MCIO can export both hand-built CSG models and decomposed CAD-to-CSG models to
[GDML](https://gdml.web.cern.ch/GDML/) (Geometry Description Markup Language)
XML files. The exporter operates purely on MCIO's analytical surfaces and NumPy
and does not require OCP at export time.

## Exporting a CSG model

Call `write_gdml()` on any `Model` instance, or access the `gdml_string`
property to obtain the XML text directly:

```python
from mcio.surface import XPlane, YPlane, ZPlane, SphereAtOrigin
from mcio.material import Material
from mcio.cell import Cell
from mcio.model import Model

mat_water = Material(1.0, {"H": 2, "O": 1}, name="light_water", fraction_type="ao")

vol_cube = (
    +XPlane(-10) & -XPlane(10)
    & +YPlane(-10) & -YPlane(10)
    & +ZPlane(-10) & -ZPlane(10)
)
vol_sphere = -SphereAtOrigin(radius=100.0) & ~vol_cube

cell_cube = Cell(volume=vol_cube, material=mat_water, name="cube")
cell_void = Cell(volume=vol_sphere, name="void")
cell_graveyard = Cell(volume=+SphereAtOrigin(radius=100.0), graveyard=True)

model = Model(cells=[cell_cube, cell_void, cell_graveyard])
model.write_gdml("model.gdml")
```

You can also call the module-level helpers directly:

```python
import mcio.gdml

xml_text = mcio.gdml.model_to_gdml_string(model, lunit="mm", scale=10.0)
mcio.gdml.write_gdml(model, "model_mm.gdml", lunit="mm", scale=10.0)
```

## Exporting from CAD-to-CSG decomposition

When exporting a decomposed STEP model, prefer `Decomposer.write_gdml()` over
`decomposer.model.write_gdml()`. `Decomposer.write_gdml()` forwards the exact
per-solid and per-split-solid bounding boxes from CAD decomposition so that any
unbounded half-spaces are clipped tightly to each solid's actual extents rather
than a large default box:

```python
import mcio

decomposer = mcio.decompose.Decomposer(["my_model.stp"], materials_file_path="materials.json")
decomposer.run(cores=4, generate_void=False)
decomposer.write_gdml("my_model.gdml")
```

```{tip}
If you only need GDML output, passing `generate_void=False` to `decomposer.run()`
skips building the void octree and speeds up conversion.
```

## Export options

`Model.write_gdml()`, `Decomposer.write_gdml()`, and `mcio.gdml.write_gdml()`
all accept the following keyword arguments:

| Option | Default | Description |
|---|---|---|
| `bbox` | `None` | Optional fallback `BoundingBox` used to clip unbounded half-spaces when per-volume bounds are not available (defaults to `[-1000, 1000]^3`). |
| `lunit` | `"cm"` | GDML length unit attribute written on solids and positions (e.g. `"cm"`, `"mm"`, `"m"`). |
| `aunit` | `"deg"` | GDML angle unit attribute written on solids and rotations (`"deg"` or `"rad"`). |
| `scale` | `1.0` | Positive multiplicative factor applied to all coordinates and dimensions before writing (for example, `scale=10.0, lunit="mm"` converts MCIO centimetres to millimetres). |
| `world_margin` | `0.05` | Fractional padding added around the exported geometry when sizing the enclosing `<world>` box. |
| `include_void_cells` | `False` | If `False`, cells with no assigned material (or marked `graveyard=True`) are skipped unless they act as a universe-fill container. |
| `preserve_hierarchy` | `True` | If `True`, preserves STEP assembly paths (`cell.structure`) as nested `<assembly>` elements. Set to `False` to place all volumes flat under the world volume. |

## Geometry representation and primitive recognition

During export, each cell's CSG expression is analysed and simplified into native
GDML primitives whenever possible:

- **Native primitives:** `<box>`, `<sphere>`, `<tube>`, `<cone>`, `<torus>`,
  and `<arb8>` (general convex hexahedra such as wedges and skewed prisms).
- **Macrobodies:** `Box`, `RightCircularCylinder`, `RightEllipticalCylinder`,
  `TruncatedRightAngleCone`, `SphereMacrobody`, `Wedge`, and `Ellipsoid` are
  mapped directly to their corresponding GDML solids.
- **Boolean CSG:** Regions that do not reduce to a single primitive are emitted
  using `<intersection>`, `<subtraction>`, and balanced `<union>` trees, with
  unbounded half-spaces clipped cleanly against the solid's bounding box.
- **Transforms:** `cell.transform` (`TRCL`) rotations and translations are
  decomposed into GDML Euler angles and applied at placement time.

## Assembly hierarchy and nested universes

The exporter preserves two forms of structural hierarchy:

1. **CAD assembly structure (`cell.structure`):** When `preserve_hierarchy=True`
   (the default), solids sharing an assembly path from a STEP file are grouped
   into nested `<assembly>` elements matching the STEP hierarchy, with the
   top-level assemblies placed inside the `<world>` logical volume.
2. **Nested universes (`cell.universe` and `cell.universe_fill`):** Cells
   belonging to a secondary universe are collected into a reusable `<assembly>`
   for that universe and placed inside any container cell that fills with it,
   composing any `cell.transform` (`TRCL`) onto the fill transform. Cyclic
   universe references are detected and raise a `ValueError`.

## Materials

Assigned `Material` objects are serialized in the `<materials>` section as
`<isotope>` definitions grouped into `<element>` and `<material>` entries:

- Natural element compositions are expanded into their constituent isotopes.
- Atom-fraction (`ao`) compositions are converted to mass fractions for GDML.
- Number densities (`atoms/barn-cm`) are converted to mass densities (`g/cm3`).
- Cells without an assigned material (when included) reference a built-in
  `Vacuum` material.

## Limitations

- **Unsupported surfaces:** General quadrics (`GQ`), non-circular elliptical
  tori, and degenerate/spindle tori (`r_major <= r_minor`) cannot be represented
  as standard GDML primitives and raise a `ValueError`.
- **Reflecting transforms:** Improper rotations with negative determinant
  (`det(R) < 0`) are not supported and raise a `ValueError`.
- **Transport cards:** GDML describes geometry and materials only; MCIO
  sources, tallies, and MCNP run parameters are not written to GDML files.
