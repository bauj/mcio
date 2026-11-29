import xml.etree.ElementTree as ET
import pytest

cq = pytest.importorskip("cadquery")
pytest.importorskip("OCP")

from mcio.decompose import Decomposer


def test_decomposer_no_void_write_gdml(tmp_path):
    step_path = tmp_path / "block_with_hole.step"
    part = cq.Workplane("XY").box(10, 10, 10).faces(">Z").workplane().hole(4)
    cq.exporters.export(part, str(step_path))

    dec = Decomposer([str(step_path)])
    dec.run(cores=1, generate_void=False)

    gdml_path = tmp_path / "block_with_hole.gdml"
    dec.write_gdml(gdml_path)
    assert gdml_path.exists()

    root = ET.fromstring(gdml_path.read_text())
    assert root.find("./setup/world").attrib["ref"] == "world"
    pvs = root.findall("./structure/volume[@name='world']/physvol")
    assert len(pvs) == 1
    solid_tags = {el.tag for el in root.findall("./solids/*")}
    assert solid_tags <= {
        "box", "sphere", "tube", "eltube", "cone", "torus",
        "trd", "para", "trap", "arb8", "ellipsoid",
        "union", "subtraction", "intersection",
    }
