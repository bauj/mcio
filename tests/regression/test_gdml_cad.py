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


def test_decomposer_nested_assembly_gdml_hierarchy(tmp_path):
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCP.gp import gp_Pnt
    from OCP.Interface import Interface_Static
    from OCP.STEPCAFControl import STEPCAFControl_Controller, STEPCAFControl_Writer
    from OCP.STEPControl import STEPControl_AsIs
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopLoc import TopLoc_Location
    from OCP.XCAFApp import XCAFApp_Application
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    app = XCAFApp_Application.GetApplication_s()
    doc = TDocStd_Document(TCollection_ExtendedString("XmlOcaf"))
    app.NewDocument(TCollection_ExtendedString("MDTV-XCAF"), doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def _name(label, text):
        TDataStd_Name.Set_s(label, TCollection_ExtendedString(text))

    root_lab = st.NewShape()
    _name(root_lab, "root")
    sub_lab = st.NewShape()
    _name(sub_lab, "subassembly")

    p1 = st.AddShape(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 10).Shape(), False)
    _name(p1, "part_1")
    p2 = st.AddShape(BRepPrimAPI_MakeBox(gp_Pnt(30, 0, 0), 10, 10, 10).Shape(), False)
    _name(p2, "part_2")

    inst_p1 = st.AddComponent(sub_lab, p1, TopLoc_Location())
    _name(inst_p1, "part_1")
    inst_sub = st.AddComponent(root_lab, sub_lab, TopLoc_Location())
    _name(inst_sub, "subassembly")
    inst_p2 = st.AddComponent(root_lab, p2, TopLoc_Location())
    _name(inst_p2, "part_2")
    st.UpdateAssemblies()

    step_path = tmp_path / "nested_assembly.step"
    STEPCAFControl_Controller.Init_s()
    Interface_Static.SetIVal_s("write.stepcaf.subshapes.name", 1)
    writer = STEPCAFControl_Writer()
    writer.SetColorMode(True)
    writer.SetNameMode(True)
    writer.Transfer(doc, STEPControl_AsIs)
    writer.Write(str(step_path))

    dec = Decomposer([str(step_path)])
    dec.run(cores=1, generate_void=False)

    # Hierarchical export (default)
    hier_path = tmp_path / "nested_hier.gdml"
    dec.write_gdml(hier_path)
    root = ET.fromstring(hier_path.read_text())

    # Bottom-up order check
    defined: set[str] = set()
    for node in root.findall("./structure/*"):
        for pv in node.findall("physvol"):
            assert pv.find("volumeref").attrib["ref"] in defined
        defined.add(node.attrib["name"])

    world_refs = [
        pv.find("volumeref").attrib["ref"]
        for pv in root.findall("./structure/volume[@name='world']/physvol")
    ]
    assert world_refs == ["root"]

    asm_by_name = {el.attrib["name"]: el for el in root.findall("./structure/assembly")}
    assert set(asm_by_name) == {"root", "subassembly"}
    root_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in asm_by_name["root"].findall("physvol")
    }
    assert root_refs == {"subassembly", "part_2"}
    sub_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in asm_by_name["subassembly"].findall("physvol")
    }
    assert sub_refs == {"part_1"}

    # Flat export (preserve_hierarchy=False)
    flat_path = tmp_path / "nested_flat.gdml"
    dec.write_gdml(flat_path, preserve_hierarchy=False)
    flat_root = ET.fromstring(flat_path.read_text())
    assert flat_root.findall("./structure/assembly") == []
    flat_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in flat_root.findall("./structure/volume[@name='world']/physvol")
    }
    assert flat_refs == {"part_1", "part_2"}
