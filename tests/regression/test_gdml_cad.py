"""regression: CAD STEP -> MCIO Decomposer -> GDML export tests."""

import xml.etree.ElementTree as ET

import pytest

cq = pytest.importorskip("cadquery")
pytest.importorskip("OCP")

from unitutils import TemporaryWorkingDirectory

from mcio.decompose import Decomposer


@pytest.fixture(autouse=True)
def _isolated_working_dir():
    wd = TemporaryWorkingDirectory()
    wd.enter()
    try:
        yield
    finally:
        wd.exit()


def test_decomposer_no_void_write_gdml_preserves_lazy_void(tmp_path):
    step_path = tmp_path / "block_with_hole.step"
    part = cq.Workplane("XY").box(10, 10, 10).faces(">Z").workplane().hole(4)
    cq.exporters.export(part, str(step_path))

    dec = Decomposer([str(step_path)])
    dec.run(cores=1, generate_void=False)

    gdml_path = tmp_path / "block_with_hole.gdml"
    dec.write_gdml(gdml_path)
    assert gdml_path.exists()

    # write_gdml must not have triggered void octree generation or cached a voidless _model
    assert dec._void_octree is None
    assert dec._model is None

    root = ET.fromstring(gdml_path.read_text())
    assert root.find("./setup/world").attrib["ref"] == "world"
    pvs = root.findall("./structure/volume[@name='world']/physvol")
    assert len(pvs) == 1
    solid_tags = {el.tag for el in root.findall("./solids/*")}
    assert solid_tags <= {
        "box",
        "sphere",
        "tube",
        "eltube",
        "cone",
        "torus",
        "trd",
        "para",
        "trap",
        "arb8",
        "ellipsoid",
        "union",
        "subtraction",
        "intersection",
    }

    # A2: subsequent access to dec.model must still lazily generate voids and graveyard
    full_model = dec.model
    assert dec._void_octree is not None
    assert any(c.graveyard for c in full_model.cells)
    assert full_model.source is not None
