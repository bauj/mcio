import ast
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from mcio.gdml_canonical import (
    CanonCone,
    CanonCylinder,
    CanonEllipsoid,
    CanonEllipticCylinder,
    CanonPlane,
    CanonSphere,
    CanonTorus,
    deduplicate_canonical,
    half_volume_to_canonical,
    transform_to_rt,
)
from mcio.gdml_primitives import (
    RecognizedPrimitive,
    recognize_and_primitive,
    recognize_macrobody_primitive,
)
from mcio.geometric import BoundingBox
from mcio.macrobody import Box, RectangularParallelepiped, RightCircularCylinder
from mcio.material import Material, Materials
from mcio.surface import (
    ConeOnXAxis,
    ConeOnYAxis,
    ConeOnZAxis,
    ConeParallelToXAxis,
    ConeParallelToYAxis,
    ConeParallelToZAxis,
    CylinderOnXAxis,
    CylinderOnYAxis,
    CylinderOnZAxis,
    CylinderParallelToXAxis,
    CylinderParallelToYAxis,
    CylinderParallelToZAxis,
    GeneralQuadratic,
    Plane,
    Sphere,
    SphereAtOrigin,
    SphereOnXAxis,
    SphereOnYAxis,
    SphereOnZAxis,
    ToriParralleltoXAxis,
    ToriParralleltoYAxis,
    ToriParralleltoZAxis,
    XPlane,
    YPlane,
    ZPlane,
)
from mcio.transform import Transform
from mcio.volume import And, Or, Volume


@pytest.mark.parametrize(
    "filename", ["gdml_canonical.py", "gdml_primitives.py", "gdml.py"]
)
def test_no_ocp_or_cadquery_imports(filename):
    src = Path(__file__).resolve().parents[2] / "mcio" / filename
    tree = ast.parse(src.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "OCP" not in imported
    assert "cadquery" not in imported


def test_transform_to_rt_degrees_and_m_flag():
    tr = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
        angle_type="degrees",
        displacement_vector_at_origin=False,
    )
    R, t = transform_to_rt(tr)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-9)
    assert np.allclose(t, [1.0, 2.0, 3.0])
    # x'=(0,1,0), y'=(-1,0,0), z'=(0,0,1) => R @ [1,0,0] + t = [1, 3, 3]
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]) + t, [1.0, 3.0, 3.0])

    tr_neg = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((0, 90, 90), (90, 0, 90), (90, 90, 0)),
        angle_type="degrees",
        displacement_vector_at_origin=True,
    )
    _, t_neg = transform_to_rt(tr_neg)
    assert np.allclose(t_neg, [-1.0, -2.0, -3.0])


def test_transform_to_rt_cosine_rounded_and_m_minus_one_rotated():
    c, s = round(math.cos(0.3), 4), round(math.sin(0.3), 4)
    tr = Transform(
        lateral=(0.0, 0.0, 0.0),
        rotation_matrix=((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0)),
        angle_type="cosine",
    )
    R, t = transform_to_rt(tr)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(R), 1.0, atol=1e-12)
    assert np.allclose(
        R @ np.array([1.0, 0.0, 0.0]), [math.cos(0.3), math.sin(0.3), 0.0], atol=1e-4
    )
    assert np.allclose(t, [0.0, 0.0, 0.0])

    tr_rot_neg = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
        angle_type="degrees",
        displacement_vector_at_origin=True,
    )
    R2, t2 = transform_to_rt(tr_rot_neg)
    assert np.allclose(t2, [2.0, -1.0, -3.0])
    assert np.allclose(R2 @ np.array([0.0, 0.0, 0.0]) + t2, [2.0, -1.0, -3.0])

    with pytest.raises(ValueError, match="angle_type"):
        transform_to_rt(Transform(angle_type="radians"))


def test_canonical_planes_and_sign_convention():
    # -XPlane(5) means x <= 5 -> outward normal +x, d = 5
    cp = half_volume_to_canonical(-XPlane(x0=5.0))
    assert isinstance(cp, CanonPlane)
    assert np.allclose(cp.normal, [1.0, 0.0, 0.0])
    assert math.isclose(cp.d, 5.0)

    # +XPlane(5) means x >= 5 -> -x <= -5 -> outward normal -x, d = -5
    cp_pos = half_volume_to_canonical(+XPlane(x0=5.0))
    assert np.allclose(cp_pos.normal, [-1.0, 0.0, 0.0])
    assert math.isclose(cp_pos.d, -5.0)

    # YPlane & ZPlane
    yp = half_volume_to_canonical(-YPlane(y0=-2.0))
    assert isinstance(yp, CanonPlane)
    assert np.allclose(yp.normal, [0.0, 1.0, 0.0]) and math.isclose(yp.d, -2.0)

    zp = half_volume_to_canonical(+ZPlane(z0=3.0))
    assert isinstance(zp, CanonPlane)
    assert np.allclose(zp.normal, [0.0, 0.0, -1.0]) and math.isclose(zp.d, -3.0)

    # General Plane 2x = 10 -> unit normal [1,0,0], d = 5
    cp_gen = half_volume_to_canonical(-Plane(a=2.0, b=0.0, c=0.0, d=10.0))
    assert np.allclose(cp_gen.normal, [1.0, 0.0, 0.0])
    assert math.isclose(cp_gen.d, 5.0)

    cp_gen_pos = half_volume_to_canonical(+Plane(a=3.0, b=4.0, c=0.0, d=10.0))
    assert np.allclose(cp_gen_pos.normal, [-0.6, -0.8, 0.0])
    assert math.isclose(cp_gen_pos.d, -2.0)

    # Transformed plane: local x <= 10 rotated 90 deg about z (x'->y) and shifted by (300, -200, 150)
    tr = Transform(
        lateral=(300.0, -200.0, 150.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )
    cp_tr = half_volume_to_canonical(-XPlane(x0=10.0, transform=tr))
    assert np.allclose(cp_tr.normal, [0.0, 1.0, 0.0])
    assert math.isclose(cp_tr.d, -190.0)

    with pytest.raises(ValueError):
        half_volume_to_canonical(-Plane(a=0.0, b=0.0, c=0.0, d=1.0))


def test_canonical_curved_surfaces_and_transform():
    tr = Transform(lateral=(10.0, 0.0, 0.0))
    s = half_volume_to_canonical(
        -Sphere(x0=1.0, y0=2.0, z0=3.0, radius=4.0, transform=tr)
    )
    assert isinstance(s, CanonSphere)
    assert np.allclose(s.center, [11.0, 2.0, 3.0])
    assert math.isclose(s.radius, 4.0) and s.inside is True

    c = half_volume_to_canonical(+CylinderParallelToZAxis(x0=1.0, y0=2.0, radius=3.0))
    assert isinstance(c, CanonCylinder) and c.inside is False
    assert np.allclose(c.origin, [1.0, 2.0, 0.0])
    assert np.allclose(c.axis, [0.0, 0.0, 1.0]) and math.isclose(c.radius, 3.0)

    k = half_volume_to_canonical(
        -ConeParallelToZAxis(x0=0.0, y0=0.0, z0=1.0, t_sq=1.0, sheet=1)
    )
    assert (
        isinstance(k, CanonCone)
        and k.sheet == 1
        and math.isclose(k.half_angle_rad, math.pi / 4)
    )
    assert np.allclose(k.apex, [0.0, 0.0, 1.0]) and np.allclose(k.axis, [0.0, 0.0, 1.0])
    assert k.inside is True

    tor = half_volume_to_canonical(
        -ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=10.0, b=2.0, c=2.0)
    )
    assert (
        isinstance(tor, CanonTorus)
        and math.isclose(tor.r_major, 10.0)
        and math.isclose(tor.r_minor, 2.0)
    )
    assert np.allclose(tor.axis, [0.0, 0.0, 1.0]) and tor.inside is True


def test_all_remaining_surface_classes():
    tr = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )

    # Spheres
    s0 = half_volume_to_canonical(+SphereAtOrigin(radius=5.0))
    assert (
        isinstance(s0, CanonSphere)
        and np.allclose(s0.center, [0.0, 0.0, 0.0])
        and s0.inside is False
    )

    sx = half_volume_to_canonical(-SphereOnXAxis(x0=2.0, radius=3.0, transform=tr))
    assert (
        isinstance(sx, CanonSphere)
        and np.allclose(sx.center, [1.0, 4.0, 3.0])
        and math.isclose(sx.radius, 3.0)
    )

    sy = half_volume_to_canonical(-SphereOnYAxis(y0=4.0, radius=3.0))
    assert isinstance(sy, CanonSphere) and np.allclose(sy.center, [0.0, 4.0, 0.0])

    sz = half_volume_to_canonical(-SphereOnZAxis(z0=-2.0, radius=3.0))
    assert isinstance(sz, CanonSphere) and np.allclose(sz.center, [0.0, 0.0, -2.0])

    # Cylinders
    cx = half_volume_to_canonical(-CylinderOnXAxis(radius=2.0, transform=tr))
    assert isinstance(cx, CanonCylinder) and np.allclose(cx.origin, [1.0, 2.0, 3.0])
    assert np.allclose(cx.axis, [0.0, 1.0, 0.0]) and math.isclose(cx.radius, 2.0)

    cy = half_volume_to_canonical(-CylinderOnYAxis(radius=2.5))
    assert isinstance(cy, CanonCylinder) and np.allclose(cy.origin, [0.0, 0.0, 0.0])
    assert np.allclose(cy.axis, [0.0, 1.0, 0.0])

    cz = half_volume_to_canonical(-CylinderOnZAxis(radius=3.5))
    assert isinstance(cz, CanonCylinder) and np.allclose(cz.axis, [0.0, 0.0, 1.0])

    cpx = half_volume_to_canonical(-CylinderParallelToXAxis(y0=4.0, z0=5.0, radius=1.5))
    assert isinstance(cpx, CanonCylinder) and np.allclose(cpx.origin, [0.0, 4.0, 5.0])
    assert np.allclose(cpx.axis, [1.0, 0.0, 0.0])

    cpy = half_volume_to_canonical(+CylinderParallelToYAxis(x0=4.0, z0=5.0, radius=1.5))
    assert isinstance(cpy, CanonCylinder) and np.allclose(cpy.origin, [4.0, 0.0, 5.0])
    assert np.allclose(cpy.axis, [0.0, 1.0, 0.0]) and cpy.inside is False

    # Cones
    kx = half_volume_to_canonical(-ConeOnXAxis(x0=2.0, t_sq=3.0, sheet=-1))
    assert isinstance(kx, CanonCone) and np.allclose(kx.apex, [2.0, 0.0, 0.0])
    assert np.allclose(kx.axis, [1.0, 0.0, 0.0]) and kx.sheet == -1
    assert math.isclose(kx.half_angle_rad, math.pi / 3)

    ky = half_volume_to_canonical(-ConeOnYAxis(y0=-1.0, t_sq=1.0, sheet=0))
    assert isinstance(ky, CanonCone) and np.allclose(ky.apex, [0.0, -1.0, 0.0])
    assert np.allclose(ky.axis, [0.0, 1.0, 0.0]) and ky.sheet is None

    kz = half_volume_to_canonical(+ConeOnZAxis(z0=3.0, t_sq=1.0, sheet=1))
    assert isinstance(kz, CanonCone) and np.allclose(kz.apex, [0.0, 0.0, 3.0])
    assert np.allclose(kz.axis, [0.0, 0.0, 1.0]) and kz.inside is False

    kpx = half_volume_to_canonical(
        -ConeParallelToXAxis(x0=1.0, y0=2.0, z0=3.0, t_sq=1.0, sheet=1, transform=tr)
    )
    assert isinstance(kpx, CanonCone) and np.allclose(kpx.apex, [-1.0, 3.0, 6.0])
    assert np.allclose(kpx.axis, [0.0, 1.0, 0.0])

    kpy = half_volume_to_canonical(
        -ConeParallelToYAxis(x0=1.0, y0=2.0, z0=3.0, t_sq=1.0, sheet=-1)
    )
    assert isinstance(kpy, CanonCone) and np.allclose(kpy.apex, [1.0, 2.0, 3.0])
    assert np.allclose(kpy.axis, [0.0, 1.0, 0.0]) and kpy.sheet == -1

    # Tori
    tx = half_volume_to_canonical(
        -ToriParralleltoXAxis(x0=1, y0=2, z0=3, a=5.0, b=1.0, c=1.0, transform=tr)
    )
    assert isinstance(tx, CanonTorus) and np.allclose(tx.center, [-1.0, 3.0, 6.0])
    assert np.allclose(tx.axis, [0.0, 1.0, 0.0])

    ty = half_volume_to_canonical(
        +ToriParralleltoYAxis(x0=1, y0=2, z0=3, a=5.0, b=1.0, c=1.0)
    )
    assert isinstance(ty, CanonTorus) and np.allclose(ty.center, [1.0, 2.0, 3.0])
    assert np.allclose(ty.axis, [0.0, 1.0, 0.0]) and ty.inside is False

    # Non-circular elliptical torus rejected
    ell_tor = ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=10.0, b=2.0, c=3.0)
    with pytest.raises(ValueError, match="torus|elliptical|non-circular"):
        half_volume_to_canonical(-ell_tor)

    # Macrobody rejected
    rpp = RectangularParallelepiped(0, 1, 0, 1, 0, 1)
    with pytest.raises(TypeError):
        half_volume_to_canonical(-rpp)


def test_canonical_general_quadratic_supported_and_rejected():
    # Ellipsoid x^2/4 + y^2/9 + z^2/16 - 1 <= 0
    gq_ell = GeneralQuadratic(
        a=0.25, b=1 / 9, c=1 / 16, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    ce = half_volume_to_canonical(-gq_ell)
    assert isinstance(ce, CanonEllipsoid) and ce.inside is True
    assert np.allclose(sorted(ce.radii), [2.0, 3.0, 4.0], atol=1e-6)
    assert np.allclose(ce.axes @ ce.axes.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(ce.axes), 1.0, atol=1e-9)

    # Negated ellipsoid -x^2/4 - y^2/9 - z^2/16 + 1 <= 0 means OUTSIDE
    gq_ell_neg = GeneralQuadratic(
        a=-0.25, b=-1 / 9, c=-1 / 16, d=0, e=0, f=0, g=0, h=0, j=0, k=1.0
    )
    ce_neg = half_volume_to_canonical(-gq_ell_neg)
    assert isinstance(ce_neg, CanonEllipsoid) and ce_neg.inside is False

    # Elliptic cylinder x^2/4 + y^2/9 - 1 <= 0
    gq_cyl = GeneralQuadratic(
        a=0.25, b=1 / 9, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    cc = half_volume_to_canonical(-gq_cyl)
    assert isinstance(cc, CanonEllipticCylinder) and cc.inside is True
    assert np.allclose(sorted([cc.rx, cc.ry]), [2.0, 3.0], atol=1e-6)
    assert np.allclose(cc.axes @ cc.axes.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(cc.axes), 1.0, atol=1e-9)

    # Circular cylinder via GQ -> CanonCylinder
    gq_circ_cyl = GeneralQuadratic(
        a=1.0, b=1.0, c=0.0, d=0, e=0, f=0, g=-4.0, h=0, j=0, k=0.0
    )
    cc_circ = half_volume_to_canonical(-gq_circ_cyl)
    assert isinstance(cc_circ, CanonCylinder) and math.isclose(
        cc_circ.radius, 2.0, rel_tol=1e-6
    )
    assert np.allclose(cc_circ.origin[:2], [2.0, 0.0], atol=1e-6)

    # Sphere via GQ -> CanonSphere
    gq_sph = GeneralQuadratic(
        a=1.0, b=1.0, c=1.0, d=0, e=0, f=0, g=-2.0, h=-4.0, j=-6.0, k=5.0
    )
    cs = half_volume_to_canonical(-gq_sph)
    assert isinstance(cs, CanonSphere) and math.isclose(cs.radius, 3.0, rel_tol=1e-6)
    assert np.allclose(cs.center, [1.0, 2.0, 3.0], atol=1e-6)

    # Circular cone via GQ -> CanonCone
    gq_cone = GeneralQuadratic(
        a=1.0, b=1.0, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=0.0
    )
    ck = half_volume_to_canonical(-gq_cone)
    assert isinstance(ck, CanonCone) and ck.sheet is None
    assert math.isclose(ck.half_angle_rad, math.pi / 4, rel_tol=1e-6)
    assert ck.inside is True

    # Hyperboloid x^2 + y^2 - z^2 - 1 = 0 -> rejected
    gq_hyp = GeneralQuadratic(
        a=1.0, b=1.0, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    with pytest.raises(ValueError, match="hyperboloid|unsupported|not supported"):
        half_volume_to_canonical(-gq_hyp)

    # Paraboloid x^2 + y^2 - z = 0 -> rejected
    gq_par = GeneralQuadratic(
        a=1.0, b=1.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=-1.0, k=0.0
    )
    with pytest.raises(ValueError, match="paraboloid|not supported"):
        half_volume_to_canonical(-gq_par)

    # Elliptic cone x^2/4 + y^2/9 - z^2 = 0 -> rejected
    gq_econe = GeneralQuadratic(
        a=0.25, b=1 / 9, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=0.0
    )
    with pytest.raises(ValueError, match="elliptic cone|not supported"):
        half_volume_to_canonical(-gq_econe)

    # Hyperbolic cylinder x^2 - y^2 - 1 = 0 -> rejected
    gq_hcyl = GeneralQuadratic(
        a=1.0, b=-1.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    with pytest.raises(ValueError, match="hyperbolic cylinder|not supported"):
        half_volume_to_canonical(-gq_hcyl)

    # Two zero eigenvalues x^2 - 1 = 0 -> rejected
    gq_two_zero = GeneralQuadratic(
        a=1.0, b=0.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    with pytest.raises(ValueError, match="zero eigenvalue|not supported"):
        half_volume_to_canonical(-gq_two_zero)

    # Zero quadratic part -> rejected
    gq_zero = GeneralQuadratic(
        a=0.0, b=0.0, c=0.0, d=0, e=0, f=0, g=1.0, h=0, j=0, k=-1.0
    )
    with pytest.raises(ValueError, match="not supported"):
        half_volume_to_canonical(-gq_zero)

    # Imaginary ellipsoid x^2 + y^2 + z^2 + 1 = 0 -> rejected
    gq_imag_ell = GeneralQuadratic(
        a=1.0, b=1.0, c=1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=1.0
    )
    with pytest.raises(ValueError, match="no real surface"):
        half_volume_to_canonical(-gq_imag_ell)

    # Imaginary cylinder x^2 + y^2 + 1 = 0 -> rejected
    gq_imag_cyl = GeneralQuadratic(
        a=1.0, b=1.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=1.0
    )
    with pytest.raises(ValueError, match="no real surface"):
        half_volume_to_canonical(-gq_imag_cyl)

    # Rotated & translated GQ ellipsoid with Transform applied
    # 5x^2 + 5y^2 + 4z^2 - 6xy - 16 = 0 => eigenvalues (8, 2, 4)/16 => radii (sqrt(2), sqrt(8), 2)
    tr_gq = Transform(lateral=(1.0, 2.0, 3.0))
    gq_rot = GeneralQuadratic(
        a=5.0,
        b=5.0,
        c=4.0,
        d=-6.0,
        e=0.0,
        f=0.0,
        g=0.0,
        h=0.0,
        j=0.0,
        k=-16.0,
        transform=tr_gq,
    )
    ce_rot = half_volume_to_canonical(-gq_rot)
    assert isinstance(ce_rot, CanonEllipsoid) and ce_rot.inside is True
    assert np.allclose(ce_rot.center, [1.0, 2.0, 3.0], atol=1e-6)
    assert np.allclose(
        sorted(ce_rot.radii), [math.sqrt(2.0), 2.0, math.sqrt(8.0)], atol=1e-6
    )
    assert np.allclose(ce_rot.axes @ ce_rot.axes.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(ce_rot.axes), 1.0, atol=1e-9)

    # Degenerate torus r_minor >= r_major -> rejected
    deg_tor = ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=2.0, b=3.0, c=3.0)
    with pytest.raises(ValueError, match="degenerate|torus"):
        half_volume_to_canonical(-deg_tor)

    # Invalid cone parameters
    with pytest.raises(ValueError):
        half_volume_to_canonical(-ConeOnZAxis(z0=0.0, t_sq=-1.0, sheet=0))
    with pytest.raises(ValueError):
        half_volume_to_canonical(-ConeOnZAxis(z0=0.0, t_sq=1.0, sheet=2))


def test_deduplicate_canonical_planes_and_curved():
    p1 = half_volume_to_canonical(-XPlane(x0=5.0))
    p2 = half_volume_to_canonical(-Plane(a=2.0, b=0.0, c=0.0, d=10.0))
    p_opp = half_volume_to_canonical(+XPlane(x0=5.0))
    assert len(deduplicate_canonical([p1, p2])) == 1
    assert len(deduplicate_canonical([p1, p_opp])) == 2

    # Spheres
    s1 = half_volume_to_canonical(-SphereAtOrigin(radius=3.0))
    s2 = half_volume_to_canonical(-Sphere(x0=0.0, y0=0.0, z0=0.0, radius=3.0))
    s3 = half_volume_to_canonical(+SphereAtOrigin(radius=3.0))
    assert len(deduplicate_canonical([s1, s2, s3])) == 2

    # Cylinders with different origins along the same axis and opposite axis directions
    c1 = CanonCylinder(
        origin=np.array([1.0, 2.0, 0.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        radius=3.0,
        inside=True,
    )
    c2 = CanonCylinder(
        origin=np.array([1.0, 2.0, 99.0]),
        axis=np.array([0.0, 0.0, -1.0]),
        radius=3.0,
        inside=True,
    )
    c3 = CanonCylinder(
        origin=np.array([1.0, 2.0, 0.0]),
        axis=np.array([0.0, 0.0, 1.0]),
        radius=3.0,
        inside=False,
    )
    assert len(deduplicate_canonical([c1, c2, c3])) == 2

    # Cones: one-sided flipped (axis, sheet) is identical; two-sided negated axis is identical
    k1 = CanonCone(
        apex=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        half_angle_rad=0.5,
        sheet=1,
        inside=True,
    )
    k2 = CanonCone(
        apex=np.zeros(3),
        axis=np.array([0.0, 0.0, -1.0]),
        half_angle_rad=0.5,
        sheet=-1,
        inside=True,
    )
    k3 = CanonCone(
        apex=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        half_angle_rad=0.5,
        sheet=-1,
        inside=True,
    )
    k4 = CanonCone(
        apex=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        half_angle_rad=0.5,
        sheet=None,
        inside=True,
    )
    k5 = CanonCone(
        apex=np.zeros(3),
        axis=np.array([0.0, 0.0, -1.0]),
        half_angle_rad=0.5,
        sheet=None,
        inside=True,
    )
    assert len(deduplicate_canonical([k1, k2, k3, k4, k5])) == 3

    # Tori: negated axis is identical
    t1 = CanonTorus(
        center=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        r_major=10.0,
        r_minor=2.0,
        inside=True,
    )
    t2 = CanonTorus(
        center=np.zeros(3),
        axis=np.array([0.0, 0.0, -1.0]),
        r_major=10.0,
        r_minor=2.0,
        inside=True,
    )
    t3 = CanonTorus(
        center=np.zeros(3),
        axis=np.array([0.0, 0.0, 1.0]),
        r_major=10.0,
        r_minor=2.5,
        inside=True,
    )
    assert len(deduplicate_canonical([t1, t2, t3])) == 2

    # Ellipsoids with permuted/sign-flipped principal axes are identical
    e1 = CanonEllipsoid(
        center=np.zeros(3), axes=np.eye(3), radii=np.array([2.0, 3.0, 4.0]), inside=True
    )
    axes_perm = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    e2 = CanonEllipsoid(
        center=np.zeros(3), axes=axes_perm, radii=np.array([3.0, 2.0, 4.0]), inside=True
    )
    assert len(deduplicate_canonical([e1, e2])) == 1

    # Elliptic cylinders with shifted origin, negated axis, swapped rx/ry are identical
    ec1 = CanonEllipticCylinder(
        origin=np.array([1.0, 2.0, 0.0]), axes=np.eye(3), rx=2.0, ry=3.0, inside=True
    )
    ec2 = CanonEllipticCylinder(
        origin=np.array([1.0, 2.0, 5.0]),
        axes=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
        rx=3.0,
        ry=2.0,
        inside=True,
    )
    ec3 = CanonEllipticCylinder(
        origin=np.array([1.0, 2.0, 0.0]), axes=np.eye(3), rx=2.0, ry=4.0, inside=True
    )
    assert len(deduplicate_canonical([ec1, ec2, ec3])) == 2


def _assert_so3(R: np.ndarray) -> None:
    assert R.shape == (3, 3)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert math.isclose(float(np.linalg.det(R)), 1.0, abs_tol=1e-9)


def test_recognize_box_axis_aligned_and_rotated():
    vol = +XPlane(-2) & -XPlane(6) & +YPlane(0) & -YPlane(4) & +ZPlane(-1) & -ZPlane(5)
    prim = recognize_and_primitive(vol)
    assert isinstance(prim, RecognizedPrimitive) and prim.tag == "box"
    assert sorted([prim.attrs["x"], prim.attrs["y"], prim.attrs["z"]]) == pytest.approx(
        [4.0, 6.0, 8.0]
    )
    assert np.allclose(prim.translation, [2.0, 2.0, 2.0])
    _assert_so3(prim.rotation)
    assert prim.bbox.minimums == pytest.approx((-2.0, 0.0, -1.0))
    assert prim.bbox.maximums == pytest.approx((6.0, 4.0, 5.0))

    # 45-degree rotated box in XY (passing And directly as well as Volume)
    c = math.sqrt(0.5)
    rot_box = (
        -Plane(c, c, 0, 2.0)
        & +Plane(c, c, 0, -2.0)
        & -Plane(-c, c, 0, 1.0)
        & +Plane(-c, c, 0, -1.0)
        & -ZPlane(3.0)
        & +ZPlane(-3.0)
    )
    rprim = recognize_and_primitive(rot_box.boolean)
    assert rprim is not None and rprim.tag == "box"
    assert sorted(
        [rprim.attrs["x"], rprim.attrs["y"], rprim.attrs["z"]]
    ) == pytest.approx([2.0, 4.0, 6.0])
    assert np.allclose(rprim.translation, [0.0, 0.0, 0.0])
    _assert_so3(rprim.rotation)
    # Bounding box extent in XY for rotated 4x2 box at 45 deg is (2*cos45 + 1*sin45) = 3*sqrt(0.5)
    xy_ext = 3.0 * c
    assert rprim.bbox.minimums == pytest.approx((-xy_ext, -xy_ext, -3.0))
    assert rprim.bbox.maximums == pytest.approx((xy_ext, xy_ext, 3.0))

    # Non-orthogonal 6-plane or open 6-plane set is NOT recognized as box
    open_box = (
        +XPlane(0) & +XPlane(1) & +YPlane(0) & -YPlane(2) & +ZPlane(0) & -ZPlane(2)
    )
    assert recognize_and_primitive(open_box) is None
    empty_box = (
        +XPlane(5) & -XPlane(2) & +YPlane(0) & -YPlane(2) & +ZPlane(0) & -ZPlane(2)
    )
    assert recognize_and_primitive(empty_box) is None


def test_recognize_sphere_and_hollow_sphere():
    p1 = recognize_and_primitive(And([-Sphere(1, 2, 3, 5.0)]))
    assert p1 is not None and p1.tag == "sphere"
    assert p1.attrs["rmin"] == pytest.approx(0.0) and p1.attrs["rmax"] == pytest.approx(
        5.0
    )
    assert p1.attrs["startphi"] == pytest.approx(0.0) and p1.attrs[
        "deltaphi"
    ] == pytest.approx(360.0)
    assert p1.attrs["starttheta"] == pytest.approx(0.0) and p1.attrs[
        "deltatheta"
    ] == pytest.approx(180.0)
    assert np.allclose(p1.translation, [1, 2, 3])
    _assert_so3(p1.rotation)
    assert p1.bbox.minimums == pytest.approx((-4.0, -3.0, -2.0))
    assert p1.bbox.maximums == pytest.approx((6.0, 7.0, 8.0))

    p2 = recognize_and_primitive(-Sphere(1, 2, 3, 5.0) & +Sphere(1, 2, 3, 2.0))
    assert p2 is not None and p2.tag == "sphere"
    assert p2.attrs["rmin"] == pytest.approx(2.0) and p2.attrs["rmax"] == pytest.approx(
        5.0
    )

    # Rejected sphere combinations: outside only, non-concentric, inner >= outer
    assert recognize_and_primitive(And([+Sphere(0, 0, 0, 2.0)])) is None
    assert (
        recognize_and_primitive(-Sphere(0, 0, 0, 5.0) & +Sphere(1, 0, 0, 2.0)) is None
    )
    assert (
        recognize_and_primitive(-Sphere(0, 0, 0, 2.0) & +Sphere(0, 0, 0, 5.0)) is None
    )


def test_recognize_tube_hollow_and_sector():
    vol = (
        -CylinderParallelToZAxis(0, 0, 5.0)
        & +CylinderParallelToZAxis(0, 0, 2.0)
        & +ZPlane(-3.0)
        & -ZPlane(7.0)
        & +YPlane(0.0)
        & +XPlane(0.0)
    )
    prim = recognize_and_primitive(vol)
    assert prim is not None and prim.tag == "tube"
    assert prim.attrs["rmin"] == pytest.approx(2.0)
    assert prim.attrs["rmax"] == pytest.approx(5.0)
    assert prim.attrs["z"] == pytest.approx(10.0)
    assert prim.attrs["startphi"] == pytest.approx(0.0)
    assert prim.attrs["deltaphi"] == pytest.approx(90.0)
    assert np.allclose(prim.translation, [0.0, 0.0, 2.0])
    _assert_so3(prim.rotation)
    # Local +X points along +X and +Y along +Y for 1st-quadrant wedge
    assert np.allclose(prim.rotation @ np.array([1.0, 0.0, 0.0]), [1.0, 0.0, 0.0])
    assert np.allclose(prim.rotation @ np.array([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0])

    # Rotated 3D cylinder wedge in 2nd/3rd-quadrant angular range [120, 210] deg
    tr = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )
    # Local wedge: phi in [120, 210] deg -> deltaphi = 90 deg
    c120, s120 = math.cos(math.radians(120)), math.sin(math.radians(120))
    c210, s210 = math.cos(math.radians(210)), math.sin(math.radians(210))
    # Inward boundaries: at 120 deg inward is (-sin120, cos120), at 210 deg inward is (sin210, -cos210)
    # Outward normals are opposite:
    n_start = np.array([s120, -c120, 0.0])
    n_end = np.array([-s210, c210, 0.0])
    rot_tube = (
        -CylinderParallelToZAxis(0, 0, 4.0, transform=tr)
        & +ZPlane(-1.0, transform=tr)
        & -ZPlane(5.0, transform=tr)
        & -Plane(n_start[0], n_start[1], 0.0, 0.0, transform=tr)
        & -Plane(n_end[0], n_end[1], 0.0, 0.0, transform=tr)
    )
    rprim = recognize_and_primitive(rot_tube)
    assert rprim is not None and rprim.tag == "tube"
    assert rprim.attrs["deltaphi"] == pytest.approx(90.0)
    assert rprim.attrs["z"] == pytest.approx(6.0)
    _assert_so3(rprim.rotation)
    # Transform maps local +Z to world +Z, local +X to world +Y, local +Y to world -X
    R_tr, t_tr = transform_to_rt(tr)
    # Midpoint of local [120, 210] is 165 deg -> in world: R_tr @ [cos165, sin165, 2] + t_tr
    mid_local_tube = np.array(
        [3.0 * math.cos(math.radians(45)), 3.0 * math.sin(math.radians(45)), 0.0]
    )
    mid_world = rprim.rotation @ mid_local_tube + rprim.translation
    expected_world = (
        R_tr
        @ np.array(
            [3.0 * math.cos(math.radians(165)), 3.0 * math.sin(math.radians(165)), 2.0]
        )
        + t_tr
    )
    assert np.allclose(mid_world, expected_world, atol=1e-6)

    # Reject unbounded cylinder, single radial plane (180 deg), and offset radial planes
    assert recognize_and_primitive(And([-CylinderParallelToZAxis(0, 0, 5.0)])) is None
    assert (
        recognize_and_primitive(
            -CylinderParallelToZAxis(0, 0, 5.0) & +ZPlane(0) & -ZPlane(5) & +XPlane(0)
        )
        is None
    )
    assert (
        recognize_and_primitive(
            -CylinderParallelToZAxis(0, 0, 5.0)
            & +ZPlane(0)
            & -ZPlane(5)
            & +XPlane(1.0)
            & +YPlane(0.0)
        )
        is None
    )


def test_recognize_cone_valid_and_straddling_apex_rejected():
    # Valid frustum above apex z=0: z in [2, 6], tan(theta)=0.5 -> rmax1=1, rmax2=3
    vol = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=1) & +ZPlane(2.0) & -ZPlane(6.0)
    )
    prim = recognize_and_primitive(vol)
    assert prim is not None and prim.tag == "cone"
    assert prim.attrs["rmin1"] == pytest.approx(0.0)
    assert prim.attrs["rmin2"] == pytest.approx(0.0)
    assert prim.attrs["rmax1"] == pytest.approx(1.0)
    assert prim.attrs["rmax2"] == pytest.approx(3.0)
    assert prim.attrs["z"] == pytest.approx(4.0)
    assert prim.attrs["startphi"] == pytest.approx(0.0)
    assert prim.attrs["deltaphi"] == pytest.approx(360.0)
    assert np.allclose(prim.translation, [0.0, 0.0, 4.0])
    _assert_so3(prim.rotation)
    assert prim.bbox.minimums == pytest.approx((-3.0, -3.0, 2.0))
    assert prim.bbox.maximums == pytest.approx((3.0, 3.0, 6.0))

    # Review Focus #4: end planes straddling apex z=0 -> must return None
    straddle = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=0) & +ZPlane(-2.0) & -ZPlane(2.0)
    )
    assert recognize_and_primitive(straddle) is None

    # Wrong nappe for sheet=+1 -> must return None
    wrong_nappe = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=1)
        & +ZPlane(-6.0)
        & -ZPlane(-2.0)
    )
    assert recognize_and_primitive(wrong_nappe) is None

    # Valid negative-side sheet=-1 frustum + radial sector
    neg_nappe = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=-1)
        & +ZPlane(-6.0)
        & -ZPlane(-2.0)
        & +XPlane(0.0)
        & +YPlane(0.0)
    )
    nprim = recognize_and_primitive(neg_nappe)
    assert nprim is not None and nprim.tag == "cone"
    assert nprim.attrs["rmax1"] == pytest.approx(3.0)
    assert nprim.attrs["rmax2"] == pytest.approx(1.0)
    assert nprim.attrs["deltaphi"] == pytest.approx(90.0)

    # Outer cone + inner coaxial cylinder bore (rmin <= rmax valid vs rmin > rmax rejected)
    cone_with_bore = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=1)
        & +CylinderParallelToZAxis(0, 0, 1.0)
        & +ZPlane(2.0)
        & -ZPlane(6.0)
    )
    bprim = recognize_and_primitive(cone_with_bore)
    assert bprim is not None and bprim.tag == "cone"
    assert bprim.attrs["rmin1"] == pytest.approx(1.0)
    assert bprim.attrs["rmax1"] == pytest.approx(1.0)
    assert bprim.attrs["rmin2"] == pytest.approx(1.0)
    assert bprim.attrs["rmax2"] == pytest.approx(3.0)

    bad_bore = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=1)
        & +CylinderParallelToZAxis(0, 0, 2.0)
        & +ZPlane(2.0)
        & -ZPlane(6.0)
    )
    assert recognize_and_primitive(bad_bore) is None

    # Outer cylinder + inner coaxial cone bore
    cyl_with_cone_bore = (
        -CylinderParallelToZAxis(0, 0, 4.0)
        & +ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=1)
        & +ZPlane(2.0)
        & -ZPlane(6.0)
    )
    cprim = recognize_and_primitive(cyl_with_cone_bore)
    assert cprim is not None and cprim.tag == "cone"
    assert cprim.attrs["rmin1"] == pytest.approx(1.0) and cprim.attrs[
        "rmax1"
    ] == pytest.approx(4.0)
    assert cprim.attrs["rmin2"] == pytest.approx(3.0) and cprim.attrs[
        "rmax2"
    ] == pytest.approx(4.0)


def test_recognize_torus_and_sector():
    vol = (
        -ToriParralleltoZAxis(0, 0, 0, a=10.0, b=3.0, c=3.0)
        & +ToriParralleltoZAxis(0, 0, 0, a=10.0, b=1.0, c=1.0)
        & +XPlane(0.0)
        & +YPlane(0.0)
    )
    prim = recognize_and_primitive(vol)
    assert prim is not None and prim.tag == "torus"
    assert prim.attrs["rmin"] == pytest.approx(1.0)
    assert prim.attrs["rmax"] == pytest.approx(3.0)
    assert prim.attrs["rtor"] == pytest.approx(10.0)
    assert prim.attrs["startphi"] == pytest.approx(0.0)
    assert prim.attrs["deltaphi"] == pytest.approx(90.0)
    _assert_so3(prim.rotation)
    assert prim.bbox.minimums == pytest.approx((-13.0, -13.0, -3.0))
    assert prim.bbox.maximums == pytest.approx((13.0, 13.0, 3.0))

    # Full torus (0 planes)
    full_tor = recognize_and_primitive(
        And([-ToriParralleltoZAxis(1, 2, 3, a=8.0, b=2.0, c=2.0)])
    )
    assert full_tor is not None and full_tor.tag == "torus"
    assert full_tor.attrs["rmin"] == pytest.approx(0.0)
    assert full_tor.attrs["rmax"] == pytest.approx(2.0)
    assert full_tor.attrs["rtor"] == pytest.approx(8.0)
    assert full_tor.attrs["deltaphi"] == pytest.approx(360.0)
    assert np.allclose(full_tor.translation, [1.0, 2.0, 3.0])

    # Reject mismatched r_major and 1-plane torus
    assert (
        recognize_and_primitive(
            -ToriParralleltoZAxis(0, 0, 0, a=10.0, b=3.0, c=3.0)
            & +ToriParralleltoZAxis(0, 0, 0, a=9.0, b=1.0, c=1.0)
        )
        is None
    )
    assert (
        recognize_and_primitive(
            -ToriParralleltoZAxis(0, 0, 0, a=10.0, b=3.0, c=3.0) & +XPlane(0.0)
        )
        is None
    )


def _arb8_signed_area(attrs: dict[str, float], base_offset: int) -> float:
    pts = [
        (attrs[f"v{i}x"], attrs[f"v{i}y"])
        for i in range(1 + base_offset, 5 + base_offset)
    ]
    return 0.5 * sum(
        pts[i][0] * pts[(i + 1) % 4][1] - pts[(i + 1) % 4][0] * pts[i][1]
        for i in range(4)
    )


def test_recognize_arb8_trapezoid_and_5plane_wedge():
    # 6-plane frustum (trapezoid): z in [-2, 2], x tapers with z
    trd_vol = (
        +ZPlane(-2.0)
        & -ZPlane(2.0)
        & -Plane(1.0, 0.0, 0.25, 2.0)
        & -Plane(-1.0, 0.0, 0.25, 2.0)
        & -Plane(0.0, 1.0, 0.0, 1.0)
        & -Plane(0.0, -1.0, 0.0, 1.0)
    )
    p_trd = recognize_and_primitive(trd_vol)
    assert p_trd is not None and p_trd.tag == "arb8"
    assert p_trd.attrs["dz"] == pytest.approx(2.0)
    _assert_so3(p_trd.rotation)
    assert _arb8_signed_area(p_trd.attrs, 0) < 0.0
    assert _arb8_signed_area(p_trd.attrs, 4) < 0.0
    # Verify bottom/top world vertices match the half-widths at z=-2 (x=+/-2.5) and z=+2 (x=+/-1.5)
    bot_pts = [
        p_trd.rotation @ np.array([p_trd.attrs[f"v{i}x"], p_trd.attrs[f"v{i}y"], -2.0])
        + p_trd.translation
        for i in range(1, 5)
    ]
    top_pts = [
        p_trd.rotation @ np.array([p_trd.attrs[f"v{i}x"], p_trd.attrs[f"v{i}y"], 2.0])
        + p_trd.translation
        for i in range(5, 9)
    ]
    assert max(abs(p[0]) for p in bot_pts) == pytest.approx(2.5)
    assert max(abs(p[0]) for p in top_pts) == pytest.approx(1.5)
    assert p_trd.bbox.minimums == pytest.approx((-2.5, -1.0, -2.0))
    assert p_trd.bbox.maximums == pytest.approx((2.5, 1.0, 2.0))

    # 5-plane triangular prism (wedge): z in [0, 4], x >= 0, y >= 0, x + y <= 2
    wedge = (
        +ZPlane(0.0)
        & -ZPlane(4.0)
        & +XPlane(0.0)
        & +YPlane(0.0)
        & -Plane(1.0, 1.0, 0.0, 2.0)
    )
    p_wedge = recognize_and_primitive(wedge)
    assert p_wedge is not None and p_wedge.tag == "arb8"
    assert p_wedge.attrs["dz"] == pytest.approx(2.0)
    # Check clockwise winding (signed area < 0) on bottom quad v1..v4 and top quad v5..v8
    assert _arb8_signed_area(p_wedge.attrs, 0) < 0.0
    assert _arb8_signed_area(p_wedge.attrs, 4) < 0.0
    # Collapsed edge: v4 == v3 and v8 == v7
    assert (p_wedge.attrs["v4x"], p_wedge.attrs["v4y"]) == pytest.approx(
        (p_wedge.attrs["v3x"], p_wedge.attrs["v3y"])
    )
    assert (p_wedge.attrs["v8x"], p_wedge.attrs["v8y"]) == pytest.approx(
        (p_wedge.attrs["v7x"], p_wedge.attrs["v7y"])
    )
    assert p_wedge.bbox.minimums == pytest.approx((0.0, 0.0, 0.0))
    assert p_wedge.bbox.maximums == pytest.approx((2.0, 2.0, 4.0))

    # Reject crossed/empty 6-plane set and 6-plane set with no anti-parallel bases
    crossed = (
        +ZPlane(-2.0)
        & -ZPlane(2.0)
        & -Plane(1.0, 0.0, 2.0, 1.0)
        & -Plane(-1.0, 0.0, 2.0, 1.0)
        & +YPlane(-1.0)
        & -YPlane(1.0)
    )
    assert recognize_and_primitive(crossed) is None

    no_parallel_bases = (
        +ZPlane(0.0)
        & -Plane(1.0, 0.0, 0.2, 2.0)
        & -Plane(-1.0, 0.0, 0.2, 2.0)
        & -Plane(0.0, 1.0, 0.2, 2.0)
        & -Plane(0.0, -1.0, 0.2, 2.0)
        & -Plane(0.1, 0.1, 1.0, 2.0)
    )
    assert recognize_and_primitive(no_parallel_bases) is None


def test_recognize_macrobodies():
    rpp = recognize_macrobody_primitive(-RectangularParallelepiped(-1, 3, -2, 2, 0, 6))
    assert rpp is not None and rpp.tag == "box"
    assert [rpp.attrs["x"], rpp.attrs["y"], rpp.attrs["z"]] == pytest.approx(
        [4.0, 4.0, 6.0]
    )
    assert np.allclose(rpp.translation, [1.0, 0.0, 3.0])

    box = recognize_macrobody_primitive(-Box(1, 2, 3, 2, 0, 0, 0, 4, 0, 0, 0, 6))
    assert box is not None and box.tag == "box"
    assert [box.attrs["x"], box.attrs["y"], box.attrs["z"]] == pytest.approx(
        [2.0, 4.0, 6.0]
    )
    assert np.allclose(box.translation, [2.0, 4.0, 6.0])
    _assert_so3(box.rotation)

    # Left-handed Box edges still produce det(R) == +1; non-orthogonal Box is rejected
    lh_box = recognize_macrobody_primitive(-Box(0, 0, 0, 2, 0, 0, 0, 4, 0, 0, 0, -6))
    assert lh_box is not None and lh_box.tag == "box"
    _assert_so3(lh_box.rotation)
    assert np.allclose(lh_box.translation, [1.0, 2.0, -3.0])
    assert (
        recognize_macrobody_primitive(-Box(0, 0, 0, 2, 0, 0, 1, 2, 0, 0, 0, 3)) is None
    )

    rcc = recognize_macrobody_primitive(-RightCircularCylinder(0, 0, 0, 0, 0, 10, 3.0))
    assert rcc is not None and rcc.tag == "tube"
    assert rcc.attrs["rmin"] == pytest.approx(0.0)
    assert rcc.attrs["rmax"] == pytest.approx(3.0)
    assert rcc.attrs["z"] == pytest.approx(10.0)
    assert rcc.attrs["deltaphi"] == pytest.approx(360.0)
    assert np.allclose(rcc.translation, [0.0, 0.0, 5.0])
    _assert_so3(rcc.rotation)

    # +Macrobody skipped
    assert (
        recognize_macrobody_primitive(+RectangularParallelepiped(0, 1, 0, 1, 0, 1))
        is None
    )
    assert (
        recognize_and_primitive(And([+RectangularParallelepiped(0, 1, 0, 1, 0, 1)]))
        is None
    )

    # Macrobodies with Transform and inside multi-term And
    tr = Transform(
        lateral=(10.0, -5.0, 2.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )
    rcc_tr = recognize_macrobody_primitive(
        -RightCircularCylinder(0, 0, 0, 0, 0, 4, 2.0, transform=tr)
    )
    assert rcc_tr is not None and rcc_tr.tag == "tube"
    assert np.allclose(rcc_tr.translation, [10.0, -5.0, 4.0])
    _assert_so3(rcc_tr.rotation)

    rpp_multi = -RectangularParallelepiped(0, 4, 0, 4, 0, 4) & -XPlane(4)
    assert recognize_and_primitive(rpp_multi) is not None
    assert recognize_and_primitive(rpp_multi).tag == "box"

    rcc_sector = (
        -RightCircularCylinder(0, 0, 0, 0, 0, 6, 3.0, transform=tr)
        & +XPlane(10.0)
        & +YPlane(-5.0)
    )
    rcc_sec_prim = recognize_and_primitive(rcc_sector)
    assert rcc_sec_prim is not None and rcc_sec_prim.tag == "tube"
    assert rcc_sec_prim.attrs["deltaphi"] == pytest.approx(90.0)
    assert np.allclose(rcc_sec_prim.translation, [10.0, -5.0, 5.0])


def test_recognize_transforms_skewed_arb8_and_fallbacks():
    tr = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )
    # Skewed parallelepiped (non-orthogonal bases -> R1 rejects, R6 arb8 accepts)
    skew = (
        +ZPlane(0.0, transform=tr)
        & -ZPlane(2.0, transform=tr)
        & +YPlane(0.0, transform=tr)
        & -YPlane(2.0, transform=tr)
        & -Plane(1.0, 0.0, -0.5, 2.0, transform=tr)
        & -Plane(-1.0, 0.0, 0.5, 0.0, transform=tr)
    )
    p_skew = recognize_and_primitive(skew)
    assert p_skew is not None and p_skew.tag == "arb8"
    assert p_skew.attrs["dz"] == pytest.approx(1.0)
    _assert_so3(p_skew.rotation)
    assert _arb8_signed_area(p_skew.attrs, 0) < 0.0
    assert _arb8_signed_area(p_skew.attrs, 4) < 0.0

    # Rotated cone & rotated torus via Transform
    cone_tr = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=1, transform=tr)
        & +ZPlane(2.0, transform=tr)
        & -ZPlane(6.0, transform=tr)
    )
    p_cone_tr = recognize_and_primitive(cone_tr)
    assert p_cone_tr is not None and p_cone_tr.tag == "cone"
    assert np.allclose(p_cone_tr.translation, [1.0, 2.0, 7.0])
    _assert_so3(p_cone_tr.rotation)

    tor_tr = (
        -ToriParralleltoZAxis(0, 0, 0, a=8.0, b=2.0, c=2.0, transform=tr)
        & +XPlane(1.0)
        & +YPlane(2.0)
    )
    p_tor_tr = recognize_and_primitive(tor_tr)
    assert p_tor_tr is not None and p_tor_tr.tag == "torus"
    assert p_tor_tr.attrs["deltaphi"] == pytest.approx(90.0)
    assert np.allclose(p_tor_tr.translation, [1.0, 2.0, 3.0])
    _assert_so3(p_tor_tr.rotation)

    # X-extruded 5-plane wedge: bases on X, check all 8 world vertices lie inside all 5 half-spaces
    x_wedge = (
        +XPlane(1.0)
        & -XPlane(5.0)
        & +YPlane(0.0)
        & +ZPlane(0.0)
        & -Plane(0.0, 1.0, 1.0, 3.0)
    )
    p_xw = recognize_and_primitive(x_wedge)
    assert p_xw is not None and p_xw.tag == "arb8"
    assert p_xw.attrs["dz"] == pytest.approx(2.0)
    _assert_so3(p_xw.rotation)
    assert _arb8_signed_area(p_xw.attrs, 0) < 0.0
    assert _arb8_signed_area(p_xw.attrs, 4) < 0.0
    x_planes = [half_volume_to_canonical(hv) for hv in x_wedge.boolean.sub_booleans]
    for idx in range(1, 9):
        z_loc = -p_xw.attrs["dz"] if idx <= 4 else p_xw.attrs["dz"]
        v_world = (
            p_xw.rotation
            @ np.array([p_xw.attrs[f"v{idx}x"], p_xw.attrs[f"v{idx}y"], z_loc])
            + p_xw.translation
        )
        for cp in x_planes:
            assert float(cp.normal @ v_world) <= cp.d + 1e-6

    # HalfVolume wrapped directly, Or, and unsupported GeneralQuadratic
    assert recognize_and_primitive(-Sphere(0, 0, 0, 3.0)).tag == "sphere"
    assert recognize_and_primitive(-Sphere(0, 0, 0, 2) | -Sphere(3, 0, 0, 2)) is None
    assert (
        recognize_and_primitive(
            And(
                [
                    -GeneralQuadratic(
                        a=1.0, b=1.0, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
                    )
                ]
            )
        )
        is None
    )


def test_material_gdml_wo_and_ao_conversion():
    m_wo = Material(
        name="Steel",
        density=7.85,
        composition={"Fe": 0.7, "Cr": 0.3},
        fraction_type="wo",
    )
    root = ET.fromstring(m_wo.gdml_xml_tag.as_string)
    assert root.tag == "material" and root.attrib["name"] == "Steel"
    d_el = root.find("D")
    assert d_el is not None and float(d_el.attrib["value"]) == pytest.approx(7.85)
    fracs = {f.attrib["ref"]: float(f.attrib["n"]) for f in root.findall("fraction")}
    assert sum(fracs.values()) == pytest.approx(1.0, rel=1e-5)

    # Atomic fraction H2O (2/3 H1, 1/3 O16) -> weight fraction O16 ~ 16/18 = 0.8889
    m_ao = Material(
        name="Water",
        density=1.0,
        composition={"H1": 2.0, "O16": 1.0},
        fraction_type="ao",
    )
    root_ao = ET.fromstring(m_ao.gdml_xml_tag.as_string)
    fracs_ao = {
        f.attrib["ref"]: float(f.attrib["n"]) for f in root_ao.findall("fraction")
    }
    assert fracs_ao["O16"] == pytest.approx(16.0 / (16.0 + 2 * 1.007825), rel=1e-2)
    assert sum(fracs_ao.values()) == pytest.approx(1.0, rel=1e-5)


def test_materials_gdml_deduplicates_isotopes_and_handles_dict():
    m1 = Material(
        name="MatA",
        density=1.0,
        composition={"H1": 0.5, "O16": 0.5},
        fraction_type="wo",
    )
    m2 = Material(
        name="MatB",
        density=2.0,
        composition={"H1": 0.2, "O16": 0.8},
        fraction_type="wo",
    )
    mats = Materials({"a": m1, "b": m2})
    root = ET.fromstring(mats.gdml_xml_tag.as_string)
    assert root.tag == "materials"
    iso_names = [el.attrib["name"] for el in root.findall("isotope")]
    assert len(iso_names) == len(set(iso_names))  # deduplicated
    mat_names = [el.attrib["name"] for el in root.findall("material")]
    assert mat_names == ["MatA", "MatB"]


def test_materials_gdml_isotope_attributes_elements_zaids_list_and_edge_cases():
    m_elem = Material(
        name="Steel",
        density=7.85,
        composition={"Fe": 70.0, "Cr": 30.0},
        fraction_type="wo",
    )
    m_zaid = Material(
        name="Fuel",
        density=10.5,
        composition={"92235": 0.05, "92238": 0.95},
        fraction_type="ao",
    )
    m_unnamed = Material(density=1.0, composition={"H1": 1.0}, number=7)
    m_empty = Material(name="VoidLike", density=0.0, composition={})

    mats = Materials([m_elem, m_zaid, m_elem, m_unnamed, m_empty])
    root = ET.fromstring(mats.gdml_xml_tag.as_string)
    child_tags = [child.tag for child in root]
    # All <isotope> definitions appear before <element>, which appear before <material>
    assert all(t in ("isotope", "element", "material") for t in child_tags)
    last_iso_idx = max(i for i, t in enumerate(child_tags) if t == "isotope")
    first_elem_idx = min(i for i, t in enumerate(child_tags) if t == "element")
    last_elem_idx = max(i for i, t in enumerate(child_tags) if t == "element")
    first_mat_idx = min(i for i, t in enumerate(child_tags) if t == "material")
    assert last_iso_idx < first_elem_idx <= last_elem_idx < first_mat_idx

    iso_by_name = {el.attrib["name"]: el for el in root.findall("isotope")}
    elem_by_name = {el.attrib["name"]: el for el in root.findall("element")}
    mat_els = root.findall("material")

    assert len(iso_by_name) == len(root.findall("isotope"))
    assert len(elem_by_name) == len(root.findall("element"))
    assert {"Fe56_iso", "Cr52_iso", "U235_iso", "U238_iso", "H1_iso"}.issubset(
        iso_by_name
    )
    assert {"Fe56", "Cr52", "U235", "U238", "H1"}.issubset(elem_by_name)

    assert iso_by_name["U235_iso"].attrib["Z"] == "92"
    assert iso_by_name["U235_iso"].attrib["N"] == "235"
    atom = iso_by_name["U235_iso"].find("atom")
    assert atom is not None and atom.attrib["type"] == "A"
    assert float(atom.attrib["value"]) == pytest.approx(235.0439, rel=1e-4)

    # Every <element> <fraction ref=...> resolves to a defined <isotope>
    for elem_name, elem_el in elem_by_name.items():
        fracs = elem_el.findall("fraction")
        assert len(fracs) == 1
        assert float(fracs[0].attrib["n"]) == pytest.approx(1.0)
        assert fracs[0].attrib["ref"] == f"{elem_name}_iso"
        assert fracs[0].attrib["ref"] in iso_by_name

    # Every <material> <fraction ref=...> resolves to a defined <element>
    mat_names = [el.attrib["name"] for el in mat_els]
    assert mat_names == ["Steel", "Fuel", "m7", "VoidLike"]
    for mat_el in mat_els:
        fracs = mat_el.findall("fraction")
        if mat_el.attrib["name"] == "VoidLike":
            assert fracs == []
        else:
            assert sum(float(f.attrib["n"]) for f in fracs) == pytest.approx(
                1.0, rel=1e-6
            )
            for f in fracs:
                assert f.attrib["ref"] in elem_by_name

    # All xs:ID names across <isotope>, <element>, <material> are globally unique
    all_names = [el.attrib["name"] for el in root]
    assert len(all_names) == len(set(all_names))

    # Dict-backed Materials.isotopes and Materials.elements work without error
    mats_dict = Materials({"s": m_elem, "z": m_unnamed})
    assert mats_dict.isotopes == ["H1"]
    assert mats_dict.elements == ["Fe", "Cr"]


# ---------------------------------------------------------------------------
# Task 4: GDMLExporter, Euler rotations & bounded half-space fallback
# ---------------------------------------------------------------------------

from mcio.cell import Cell
from mcio.gdml import (
    GDMLExporter,
    matrix_to_gdml_euler_deg,
    model_to_gdml_string,
    sanitize_gdml_name,
    write_gdml,
)
from mcio.model import Model
from mcio.universe import Universe, UniverseFill

_SHAPER_ALLOWED_SOLIDS = {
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


def _rot_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = map(math.radians, (rx_deg, ry_deg, rz_deg))
    Rx = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, math.cos(rx), -math.sin(rx)],
            [0.0, math.sin(rx), math.cos(rx)],
        ]
    )
    Ry = np.array(
        [
            [math.cos(ry), 0.0, math.sin(ry)],
            [0.0, 1.0, 0.0],
            [-math.sin(ry), 0.0, math.cos(ry)],
        ]
    )
    Rz = np.array(
        [
            [math.cos(rz), -math.sin(rz), 0.0],
            [math.sin(rz), math.cos(rz), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return Rz @ Ry @ Rx


def _assert_valid_gdml_structure_and_ids(root: ET.Element) -> None:
    assert root.tag == "gdml"
    assert [child.tag for child in root] == [
        "define",
        "materials",
        "solids",
        "structure",
        "setup",
    ]
    assert all(el.tag in _SHAPER_ALLOWED_SOLIDS for el in root.findall("./solids/*"))

    # Global xs:ID uniqueness across define / materials / solids / structure / setup
    all_ids: list[str] = []
    for section_name in ("define", "materials", "solids", "structure", "setup"):
        section = root.find(section_name)
        assert section is not None
        for el in section.iter():
            if "name" in el.attrib:
                all_ids.append(el.attrib["name"])
    assert len(all_ids) == len(set(all_ids))

    pos_names = {el.attrib["name"] for el in root.findall("./define/position")}
    rot_names = {el.attrib["name"] for el in root.findall("./define/rotation")}
    iso_names = {el.attrib["name"] for el in root.findall("./materials/isotope")}
    elem_names = {el.attrib["name"] for el in root.findall("./materials/element")}
    mat_names = {el.attrib["name"] for el in root.findall("./materials/material")}
    solid_names = {el.attrib["name"] for el in root.findall("./solids/*")}
    vol_names = {el.attrib["name"] for el in root.findall("./structure/volume")}

    for elem in root.findall("./materials/element"):
        for frac in elem.findall("fraction"):
            assert frac.attrib["ref"] in iso_names
    for mat in root.findall("./materials/material"):
        for frac in mat.findall("fraction"):
            assert frac.attrib["ref"] in elem_names
    for sol in root.findall("./solids/*"):
        if sol.tag in ("union", "subtraction", "intersection"):
            assert sol.find("first").attrib["ref"] in solid_names
            assert sol.find("second").attrib["ref"] in solid_names
            assert (
                sol.find("firstposition") is None and sol.find("firstrotation") is None
            )
            assert (
                sol.find("firstpositionref") is None
                and sol.find("firstrotationref") is None
            )
            posref = sol.find("positionref")
            rotref = sol.find("rotationref")
            if posref is not None:
                assert posref.attrib["ref"] in pos_names
            if rotref is not None:
                assert rotref.attrib["ref"] in rot_names

    defined_so_far: set[str] = set()
    for node in root.findall("./structure/*"):
        assert node.tag in ("volume", "assembly")
        if node.tag == "volume":
            assert node.find("materialref").attrib["ref"] in mat_names
            assert node.find("solidref").attrib["ref"] in solid_names
        else:
            assert node.find("materialref") is None
            assert node.find("solidref") is None
            assert len(node.findall("physvol")) > 0
        sibling_pv_names: set[str] = set()
        for pv in node.findall("physvol"):
            pv_name = pv.attrib.get("name")
            if pv_name is not None:
                assert pv_name not in sibling_pv_names
                sibling_pv_names.add(pv_name)
            assert pv.find("volumeref").attrib["ref"] in defined_so_far
            posref = pv.find("positionref")
            rotref = pv.find("rotationref")
            if posref is not None:
                assert posref.attrib["ref"] in pos_names
            if rotref is not None:
                assert rotref.attrib["ref"] in rot_names
        defined_so_far.add(node.attrib["name"])

    world_ref = root.find("./setup/world").attrib["ref"]
    assert world_ref in vol_names


def test_euler_roundtrip_and_gimbal_lock():
    # Review Focus #1: standard rotations + gimbal lock at ry = +90 and -90
    cases = [
        (0, 0, 0),
        (30, 45, 60),
        (-120, 35, 170),
        (25, 90, 40),
        (15, -90, -50),
        (0, 90, 0),
        (0, -90, 0),
        (180, 90, -180),
        (-180, -90, 90),
    ]
    rng = np.random.default_rng(42)
    for _ in range(10):
        cases.append(tuple(float(x) for x in rng.uniform(-180.0, 180.0, size=3)))

    for angles in cases:
        R = _rot_xyz(*angles)
        rx, ry, rz = matrix_to_gdml_euler_deg(R, passive=False)
        assert np.allclose(_rot_xyz(rx, ry, rz), R, atol=1e-7)

        px, py, pz = matrix_to_gdml_euler_deg(R, passive=True)
        # physvol applies Rx(-px) Ry(-py) Rz(-pz) = (Rz(pz) Ry(py) Rx(px))^T
        assert np.allclose(_rot_xyz(px, py, pz).T, R, atol=1e-7)


def test_gdml_name_sanitization_and_dedup():
    # Review Focus #2: invalid XML chars, leading digits, duplicate cell names, colliding IDs
    assert sanitize_gdml_name("1st Part (left)/body") == "_1st_Part__left__body"
    assert sanitize_gdml_name("-dash.name") == "_-dash.name"
    assert sanitize_gdml_name("") == "unnamed"

    m1 = Material(
        name="1st Mat (A)", density=7.8, composition={"Fe": 1.0}, fraction_type="wo"
    )
    m2 = Material(
        name="1st Mat (A)", density=8.0, composition={"Cu": 1.0}, fraction_type="wo"
    )
    m_collide_elem = Material(
        name="H1", density=1.0, composition={"H1": 1.0}, fraction_type="wo"
    )

    c1 = Cell(volume=-Sphere(0, 0, 0, 2.0), material=m1, name="1st Part (A)")
    c2 = Cell(volume=-Sphere(10, 0, 0, 2.0), material=m2, name="1st Part (A)")
    c3 = Cell(volume=-Sphere(20, 0, 0, 2.0), material=m_collide_elem, name="Vacuum")
    c4 = Cell(volume=-Sphere(30, 0, 0, 2.0), material=m1, name="_1st_Mat__A_")

    root = ET.fromstring(model_to_gdml_string(Model(cells=[c1, c2, c3, c4])))
    _assert_valid_gdml_structure_and_ids(root)

    vols = [
        v.attrib["name"]
        for v in root.findall("./structure/volume")
        if v.attrib["name"] != "world"
    ]
    assert len(vols) == 4 and len(set(vols)) == 4
    assert "_1st_Part__A_" in vols


def test_gdml_halfspace_subtraction_and_all_positive_and():
    # Box with cylindrical hole -> recognizes box (6 planes + 1 cylinder = 7) -> uses <subtraction>
    box_with_hole = (
        +XPlane(-5)
        & -XPlane(5)
        & +YPlane(-5)
        & -YPlane(5)
        & +ZPlane(-5)
        & -ZPlane(5)
        & +CylinderParallelToZAxis(0, 0, 2.0)
    )
    root = ET.fromstring(
        model_to_gdml_string(
            Model(cells=[Cell(volume=box_with_hole, name="drilled")]),
            bbox=BoundingBox(-10, 10, -10, 10, -10, 10),
        )
    )
    _assert_valid_gdml_structure_and_ids(root)
    assert root.find("./solids/subtraction") is not None

    # Review Focus #3: all-positive (+curved only) And clause
    all_pos = +Sphere(0, 0, 0, 2.0) & +CylinderParallelToZAxis(5, 0, 1.0)
    root_pos = ET.fromstring(
        model_to_gdml_string(
            Model(cells=[Cell(volume=all_pos, name="shell_void")]),
            bbox=BoundingBox(-10, 10, -10, 10, -10, 10),
        )
    )
    _assert_valid_gdml_structure_and_ids(root_pos)
    assert root_pos.find("./solids/subtraction") is not None

    # +Macrobody subtraction
    macro_sub = -RectangularParallelepiped(
        -4, 4, -4, 4, -4, 4
    ) & +RightCircularCylinder(0, 0, -5, 0, 0, 10, 1.5)
    root_macro = ET.fromstring(
        model_to_gdml_string(Model(cells=[Cell(volume=macro_sub, name="macro_hole")]))
    )
    _assert_valid_gdml_structure_and_ids(root_macro)
    assert root_macro.find("./solids/subtraction") is not None
    assert root_macro.find("./solids/box") is not None
    assert root_macro.find("./solids/tube") is not None


def test_gdml_empty_and_graveyard_only_model():
    # Review Focus #5: empty or graveyard-only model still produces valid GDML with <world>
    m_empty = Model(cells=[])
    root = ET.fromstring(model_to_gdml_string(m_empty))
    _assert_valid_gdml_structure_and_ids(root)
    assert root.find("./setup/world").attrib["ref"] == "world"
    assert root.find("./structure/volume[@name='world']") is not None
    assert len(root.findall("./structure/volume[@name='world']/physvol")) == 0
    world_solid_ref = root.find("./structure/volume[@name='world']/solidref").attrib[
        "ref"
    ]
    world_box = root.find(f"./solids/box[@name='{world_solid_ref}']")
    assert world_box is not None and float(world_box.attrib["x"]) == pytest.approx(
        100.0
    )

    # Scaled empty model
    root_scaled = ET.fromstring(model_to_gdml_string(m_empty, lunit="mm", scale=10.0))
    w_ref_s = root_scaled.find("./structure/volume[@name='world']/solidref").attrib[
        "ref"
    ]
    w_box_s = root_scaled.find(f"./solids/box[@name='{w_ref_s}']")
    assert float(w_box_s.attrib["x"]) == pytest.approx(1000.0)
    assert w_box_s.attrib["lunit"] == "mm"

    # Graveyard + void filtering
    gy = Cell(volume=+Sphere(0, 0, 0, 50.0), name="graveyard", graveyard=True)
    void_cell = Cell(volume=-Sphere(0, 0, 0, 10.0), name="Void_outer", material=None)
    m_gy = Model(cells=[gy, void_cell])
    root_gy = ET.fromstring(model_to_gdml_string(m_gy))
    _assert_valid_gdml_structure_and_ids(root_gy)
    assert len(root_gy.findall("./structure/volume[@name='world']/physvol")) == 0

    # include_void_cells=True keeps non-graveyard void cell, still drops graveyard
    root_inc = ET.fromstring(model_to_gdml_string(m_gy, include_void_cells=True))
    _assert_valid_gdml_structure_and_ids(root_inc)
    assert len(root_inc.findall("./structure/volume[@name='world']/physvol")) == 1


def _pv_rt(
    pv: ET.Element,
    pos_by_name: dict[str, np.ndarray],
    rot_by_name: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract active (R, t) of a <physvol> using passive GDML rotation convention."""
    posref = pv.find("positionref")
    rotref = pv.find("rotationref")
    t = (
        pos_by_name[posref.attrib["ref"]].copy()
        if posref is not None
        else np.zeros(3, dtype=float)
    )
    if rotref is not None:
        rx, ry, rz = rot_by_name[rotref.attrib["ref"]]
        # Passive physvol rotation: active R = (Rz(rz) @ Ry(ry) @ Rx(rx)).T
        R = _rot_xyz(rx, ry, rz).T
    else:
        R = np.eye(3, dtype=float)
    return R, t


def test_gdml_universe_fill_basic_and_transform_roundtrip():
    u = Universe(number=10)
    u_sphere = Cell(volume=-Sphere(2.0, 0.0, 0.0, 1.0), name="u_sphere", universe=u)
    u_box = Cell(
        volume=-RectangularParallelepiped(-3.0, -1.0, -1.0, 1.0, -1.0, 1.0),
        name="u_box",
        universe=u,
    )
    # 90-degree rotation around Z in MCNP Transform (rows = local axes in world -> R_active = mat.T)
    rot_90z = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    fill_tr = Transform(
        lateral=[10.0, 5.0, 0.0], rotation_matrix=rot_90z, angle_type="cosine"
    )
    mother = Cell(
        volume=-RectangularParallelepiped(5.0, 15.0, 0.0, 10.0, -5.0, 5.0),
        name="mother_box",
        universe_fill=UniverseFill(u, transform=fill_tr),
    )

    root = ET.fromstring(model_to_gdml_string(Model(cells=[mother, u_sphere, u_box])))
    _assert_valid_gdml_structure_and_ids(root)

    pos_by_name = {
        el.attrib["name"]: np.array(
            [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
        )
        for el in root.findall("./define/position")
    }
    rot_by_name = {
        el.attrib["name"]: np.array(
            [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
        )
        for el in root.findall("./define/rotation")
    }

    world_pvs = root.findall("./structure/volume[@name='world']/physvol")
    assert len(world_pvs) == 1
    mother_pv = world_pvs[0]
    assert mother_pv.find("volumeref").attrib["ref"] == "mother_box"

    mother_vol = root.find("./structure/volume[@name='mother_box']")
    assert mother_vol is not None
    fill_pvs = mother_vol.findall("physvol")
    assert len(fill_pvs) == 1
    asm_name = fill_pvs[0].find("volumeref").attrib["ref"]
    u_asm = root.find(f"./structure/assembly[@name='{asm_name}']")
    assert u_asm is not None
    u_pvs = {pv.find("volumeref").attrib["ref"]: pv for pv in u_asm.findall("physvol")}
    assert set(u_pvs) == {"u_sphere", "u_box"}

    # Compose world <- mother_pv <- fill_pv <- u_sphere_pv on local origin (0, 0, 0)
    R_m, t_m = _pv_rt(mother_pv, pos_by_name, rot_by_name)
    R_rel, t_rel = _pv_rt(fill_pvs[0], pos_by_name, rot_by_name)
    _R_s, t_s = _pv_rt(u_pvs["u_sphere"], pos_by_name, rot_by_name)
    world_sphere_center = R_m @ (R_rel @ t_s + t_rel) + t_m

    R_fill, t_fill = transform_to_rt(fill_tr)
    expected_center = R_fill @ np.array([2.0, 0.0, 0.0]) + t_fill
    np.testing.assert_allclose(world_sphere_center, expected_center, atol=1e-6)


def test_gdml_universe_fill_shared_reuse_and_nested():
    u_inner = Universe(number=2)
    inner_ball = Cell(
        volume=-Sphere(0.0, 0.0, 0.0, 0.5), name="inner_ball", universe=u_inner
    )

    u_mid = Universe(number=1)
    mid_holder = Cell(
        volume=-RectangularParallelepiped(-2.0, 2.0, -2.0, 2.0, -2.0, 2.0),
        name="mid_holder",
        universe=u_mid,
        universe_fill=UniverseFill(u_inner),
    )

    mother_a = Cell(
        volume=-RectangularParallelepiped(-5.0, 5.0, -5.0, 5.0, -5.0, 5.0),
        name="mother_a",
        universe_fill=UniverseFill(u_mid),
    )
    mother_b = Cell(
        volume=-RectangularParallelepiped(25.0, 35.0, -5.0, 5.0, -5.0, 5.0),
        name="mother_b",
        universe_fill=UniverseFill(
            u_mid, transform=Transform(lateral=[30.0, 0.0, 0.0])
        ),
    )

    root = ET.fromstring(
        model_to_gdml_string(Model(cells=[mother_a, mother_b, mid_holder, inner_ball]))
    )
    _assert_valid_gdml_structure_and_ids(root)

    assemblies = root.findall("./structure/assembly")
    # Exactly one <assembly> for u_inner and one for u_mid (no duplication)
    assert len(assemblies) == 2

    ref_a = root.find("./structure/volume[@name='mother_a']/physvol/volumeref").attrib[
        "ref"
    ]
    ref_b = root.find("./structure/volume[@name='mother_b']/physvol/volumeref").attrib[
        "ref"
    ]
    assert ref_a == ref_b

    # inner_ball and mid_holder are each emitted once as a <volume>
    vol_names = [v.attrib["name"] for v in root.findall("./structure/volume")]
    assert vol_names.count("inner_ball") == 1
    assert vol_names.count("mid_holder") == 1


def test_gdml_universe_fill_edge_cases():
    # 1. Void-named container cell with universe_fill must be kept (material -> Vacuum)
    u_filled = Universe(number=5)
    u_part = Cell(volume=-Sphere(0, 0, 0, 1.0), name="u_part", universe=u_filled)
    void_container = Cell(
        volume=-Sphere(0, 0, 0, 5.0),
        name="void_container",
        material=None,
        universe_fill=UniverseFill(u_filled),
    )
    root_vc = ET.fromstring(model_to_gdml_string(Model(cells=[void_container, u_part])))
    _assert_valid_gdml_structure_and_ids(root_vc)
    vc_vol = root_vc.find("./structure/volume[@name='void_container']")
    assert vc_vol is not None
    assert vc_vol.find("materialref").attrib["ref"] == "Vacuum"
    assert len(vc_vol.findall("physvol")) == 1

    # 2. Empty universe -> mother emitted with 0 physvols and no empty <assembly>
    u_empty = Universe(number=6)
    empty_mother = Cell(
        volume=-Sphere(0, 0, 0, 3.0),
        name="empty_mother",
        universe_fill=UniverseFill(u_empty),
    )
    root_emp = ET.fromstring(model_to_gdml_string(Model(cells=[empty_mother])))
    _assert_valid_gdml_structure_and_ids(root_emp)
    assert root_emp.findall("./structure/assembly") == []
    assert root_emp.findall("./structure/volume[@name='empty_mother']/physvol") == []

    # 3. Universe-only model (e.g. Decomposer(universe=u)) exports cells under world
    u_only = Universe(number=7)
    c_only = Cell(volume=-Sphere(0, 0, 0, 2.0), name="only_cell", universe=u_only)
    root_only = ET.fromstring(model_to_gdml_string(Model(cells=[c_only])))
    _assert_valid_gdml_structure_and_ids(root_only)
    world_refs = [
        pv.find("volumeref").attrib["ref"]
        for pv in root_only.findall("./structure/volume[@name='world']/physvol")
    ]
    assert world_refs == ["only_cell"]

    # 4. Cyclic universe_fill raises ValueError
    u_a = Universe(number=8)
    u_b = Universe(number=9)
    ca = Cell(
        volume=-Sphere(0, 0, 0, 2.0),
        name="ca",
        universe=u_a,
        universe_fill=UniverseFill(u_b),
    )
    cb = Cell(
        volume=-Sphere(0, 0, 0, 1.0),
        name="cb",
        universe=u_b,
        universe_fill=UniverseFill(u_a),
    )
    root_m = Cell(
        volume=-Sphere(0, 0, 0, 5.0),
        name="root_m",
        universe_fill=UniverseFill(u_a),
    )
    with pytest.raises(ValueError, match="[Cc]yclic"):
        model_to_gdml_string(Model(cells=[root_m, ca, cb]))


def test_gdml_universe_fill_with_trcl_rotated_mother_and_universe_transform():
    """Critical #1 + Important #2: TRCL, rotated mother solid, Universe.transform, scale/rad."""
    # 90-deg rotation around Z (MCNP cosine matrix: R_active = mat.T -> maps +X to -Y)
    rot_90z = [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    # 90-deg rotation around X (R_active = mat.T -> maps +Y to -Z)
    rot_90x = [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]

    u_tr = Transform(
        lateral=[0.0, 1.0, 0.0], rotation_matrix=rot_90x, angle_type="cosine"
    )
    u = Universe(number=20, transform=u_tr)
    u_ball = Cell(
        volume=-Sphere(2.0, 0.0, 0.0, 0.5),
        name="u_ball",
        structure=["SubGrp", "u_ball"],
        universe=u,
    )

    trcl = Transform(
        lateral=[20.0, 0.0, 0.0], rotation_matrix=rot_90z, angle_type="cosine"
    )
    fill_tr = Transform(lateral=[0.0, 3.0, 0.0])
    # Rotated mother solid (via Box macrobody) + TRCL + UniverseFill.transform
    mother_box = RectangularParallelepiped(
        -5.0,
        5.0,
        -5.0,
        5.0,
        -5.0,
        5.0,
        transform=Transform(rotation_matrix=rot_90x, angle_type="cosine"),
    )
    mother = Cell(
        volume=-mother_box,
        name="trcl_mother",
        transform=trcl,
        universe_fill=UniverseFill(u, transform=fill_tr),
    )

    root = ET.fromstring(
        model_to_gdml_string(Model(cells=[mother, u_ball]), scale=10.0, aunit="rad")
    )
    _assert_valid_gdml_structure_and_ids(root)

    pos_by_name = {
        el.attrib["name"]: np.array(
            [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
        )
        for el in root.findall("./define/position")
    }
    rot_by_name = {
        el.attrib["name"]: np.degrees(
            np.array(
                [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
            )
        )
        for el in root.findall("./define/rotation")
    }

    mother_pv = root.find("./structure/volume[@name='world']/physvol")
    fill_pv = root.find("./structure/volume[@name='trcl_mother']/physvol")
    u_asm_name = fill_pv.find("volumeref").attrib["ref"]
    u_asm = root.find(f"./structure/assembly[@name='{u_asm_name}']")
    # cell.structure inside filled universe is preserved as nested SubGrp <assembly>
    sub_pv = u_asm.find("physvol")
    sub_asm = root.find(
        f"./structure/assembly[@name='{sub_pv.find('volumeref').attrib['ref']}']"
    )
    ball_pv = sub_asm.find("physvol")

    R_m, t_m = _pv_rt(mother_pv, pos_by_name, rot_by_name)
    R_rel, t_rel = _pv_rt(fill_pv, pos_by_name, rot_by_name)
    _R_b, t_b = _pv_rt(ball_pv, pos_by_name, rot_by_name)
    world_pos = R_m @ (R_rel @ t_b + t_rel) + t_m

    # Expected: scale * (R_tr @ (R_f @ (R_u @ [2, 0, 0] + t_u) + t_f) + t_tr)
    R_tr, t_tr = transform_to_rt(trcl)
    R_f, t_f = transform_to_rt(fill_tr)
    R_u, t_u = transform_to_rt(u_tr)
    expected = 10.0 * (
        R_tr @ (R_f @ (R_u @ np.array([2.0, 0.0, 0.0]) + t_u) + t_f) + t_tr
    )
    np.testing.assert_allclose(world_pos, expected, atol=1e-5)


def test_gdml_universe_fill_clips_unbounded_halfspaces_in_universe_frame():
    """Important #1: unbounded half-spaces inside a filled universe clip in universe frame."""
    u = Universe(number=21)
    rod = Cell(
        volume=Volume(
            +Plane(a=0.0, b=0.0, c=1.0, d=0.0) & -CylinderOnZAxis(radius=1.0)
        ),
        name="u_rod",
        universe=u,
    )
    mother = Cell(
        volume=-RectangularParallelepiped(-10.0, 10.0, -10.0, 10.0, 4990.0, 5100.0),
        name="high_z_mother",
        universe_fill=UniverseFill(u, transform=Transform(lateral=[0.0, 0.0, 5000.0])),
    )
    world_bbox = BoundingBox(-10.0, 10.0, -10.0, 10.0, 4990.0, 5100.0)
    root = ET.fromstring(
        model_to_gdml_string(Model(cells=[mother, rod]), bbox=world_bbox)
    )
    _assert_valid_gdml_structure_and_ids(root)

    pos_by_name = {
        el.attrib["name"]: np.array(
            [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
        )
        for el in root.findall("./define/position")
    }
    rot_by_name = {
        el.attrib["name"]: np.array(
            [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
        )
        for el in root.findall("./define/rotation")
    }
    mother_pv = root.find("./structure/volume[@name='world']/physvol")
    fill_pv = root.find("./structure/volume[@name='high_z_mother']/physvol")
    u_asm_name = fill_pv.find("volumeref").attrib["ref"]
    rod_pv = root.find(f"./structure/assembly[@name='{u_asm_name}']/physvol")

    R_m, t_m = _pv_rt(mother_pv, pos_by_name, rot_by_name)
    R_rel, t_rel = _pv_rt(fill_pv, pos_by_name, rot_by_name)
    _R_r, t_r = _pv_rt(rod_pv, pos_by_name, rot_by_name)
    world_rod_center = R_m @ (R_rel @ t_r + t_rel) + t_m
    # World rod centre must lie inside [4980, 5120], not ~10045
    assert 4980.0 <= world_rod_center[2] <= 5120.0


def test_gdml_all_void_universe_and_structure_edge_strings():
    """Important #2: all-void filled universe + empty/slash structure strings."""
    u_void = Universe(number=22)
    v_inner = Cell(
        volume=-Sphere(0, 0, 0, 1.0), name="void_inner", material=None, universe=u_void
    )
    mother = Cell(
        volume=-Sphere(0, 0, 0, 5.0),
        name="mother",
        structure="",
        universe_fill=UniverseFill(u_void),
    )
    c_slash = Cell(volume=-Sphere(10, 0, 0, 1.0), name="slash_cell", structure="/")
    c_gaps = Cell(
        volume=-Sphere(20, 0, 0, 1.0),
        name="gap_cell",
        structure=["A", "", "B", "gap_cell"],
    )
    model = Model(cells=[mother, v_inner, c_slash, c_gaps])

    root_excl = ET.fromstring(model_to_gdml_string(model, include_void_cells=False))
    _assert_valid_gdml_structure_and_ids(root_excl)
    assert root_excl.findall("./structure/volume[@name='mother']/physvol") == []

    root_incl = ET.fromstring(model_to_gdml_string(model, include_void_cells=True))
    _assert_valid_gdml_structure_and_ids(root_incl)
    assert len(root_incl.findall("./structure/volume[@name='mother']/physvol")) == 1


def test_gdml_or_balanced_union_and_relative_placement():
    # Union of 4 spheres -> balanced binary tree of depth 2
    s0 = -Sphere(0, 0, 0, 1.0)
    s1 = -Sphere(5, 0, 0, 1.0)
    s2 = -Sphere(10, 0, 0, 1.0)
    s3 = -Sphere(15, 0, 0, 1.0)
    u_vol = Volume(Or([s0, s1, s2, s3]))

    root = ET.fromstring(
        model_to_gdml_string(Model(cells=[Cell(volume=u_vol, name="quad")]))
    )
    _assert_valid_gdml_structure_and_ids(root)
    solids_by_name = {el.attrib["name"]: el for el in root.findall("./solids/*")}
    quad_solid = root.find("./structure/volume[@name='quad']/solidref").attrib["ref"]

    def _union_depth(name: str) -> int:
        el = solids_by_name[name]
        if el.tag != "union":
            return 0
        return 1 + max(
            _union_depth(el.find("first").attrib["ref"]),
            _union_depth(el.find("second").attrib["ref"]),
        )

    assert _union_depth(quad_solid) == 2

    # Relative placement: rotated & translated first operand, translated second operand
    box_a = -RectangularParallelepiped(
        -1,
        1,
        -1,
        1,
        -1,
        1,
        transform=Transform(
            lateral=(10.0, 0.0, 0.0),
            rotation_matrix=(
                (90, 0, 90),
                (180, 90, 90),
                (90, 90, 0),
            ),  # +90 deg around Z
        ),
    )
    sph_b = -Sphere(10.0, 3.0, 0.0, 0.5)
    root_rel = ET.fromstring(
        model_to_gdml_string(
            Model(cells=[Cell(volume=Volume(Or([box_a, sph_b])), name="rel")])
        )
    )
    _assert_valid_gdml_structure_and_ids(root_rel)

    union_el = root_rel.find("./solids/union")
    assert union_el is not None
    # R_A rotates X->Y, Y->-X; t_B - t_A = (0, 3, 0) => R_A^T @ (0, 3, 0) = (3, 0, 0)
    posref = union_el.find("positionref")
    assert posref is not None
    pos_el = root_rel.find(f"./define/position[@name='{posref.attrib['ref']}']")
    assert [float(pos_el.attrib[k]) for k in ("x", "y", "z")] == pytest.approx(
        [3.0, 0.0, 0.0], abs=1e-7
    )

    # Resulting PlacedSolid carries (t_A, R_A) out to <physvol> with passive=True
    pv = root_rel.find("./structure/volume[@name='world']/physvol")
    pv_pos = root_rel.find(
        f"./define/position[@name='{pv.find('positionref').attrib['ref']}']"
    )
    pv_rot = root_rel.find(
        f"./define/rotation[@name='{pv.find('rotationref').attrib['ref']}']"
    )
    assert [float(pv_pos.attrib[k]) for k in ("x", "y", "z")] == pytest.approx(
        [10.0, 0.0, 0.0], abs=1e-7
    )
    rx, ry, rz = (float(pv_rot.attrib[k]) for k in ("x", "y", "z"))
    # R_A is +90 deg around Z => passive=True gives R_A^T = Rz(-90)
    assert np.allclose(_rot_xyz(rx, ry, rz).T, _rot_xyz(0.0, 0.0, 90.0), atol=1e-7)


def test_gdml_scale_volume_bboxes_cell_transform_and_write(tmp_path):
    # volume_bboxes looked up on Volume BEFORE unwrapping node.boolean
    cyl_vol = Volume(-CylinderParallelToZAxis(0, 0, 1.0))
    tight_bbox = BoundingBox(-2.0, 2.0, -2.0, 2.0, -3.0, 3.0)
    tr_cell = Transform(
        lateral=(5.0, 0.0, 0.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),  # +90 deg around Z
    )
    mat = Material(
        name="Lead", density=11.34, composition={"Pb": 1.0}, fraction_type="wo"
    )
    cell = Cell(volume=cyl_vol, material=mat, name="rod", transform=tr_cell)
    model = Model(cells=[cell])

    out_path = tmp_path / "nested" / "rod.gdml"
    write_gdml(
        model, out_path, volume_bboxes={id(cyl_vol): tight_bbox}, lunit="mm", scale=10.0
    )
    assert out_path.exists()

    root = ET.fromstring(out_path.read_text())
    _assert_valid_gdml_structure_and_ids(root)
    tube = root.find("./solids/tube")
    assert tube is not None and tube.attrib["lunit"] == "mm"
    assert float(tube.attrib["rmax"]) == pytest.approx(10.0)
    # Length comes from tight_bbox (diagonal ~ sqrt(16+16+36) = 8.246) * 10, NOT ±1000 default (~3464 * 10)
    assert float(tube.attrib["z"]) < 200.0

    # Physvol position is scaled (50, 0, 0) and passive rotation reconstructs +90 deg around Z
    pv = root.find("./structure/volume[@name='world']/physvol")
    pv_pos = root.find(
        f"./define/position[@name='{pv.find('positionref').attrib['ref']}']"
    )
    assert float(pv_pos.attrib["x"]) == pytest.approx(50.0)
    assert pv_pos.attrib["unit"] == "mm"
    pv_rot = root.find(
        f"./define/rotation[@name='{pv.find('rotationref').attrib['ref']}']"
    )
    rx, ry, rz = (float(pv_rot.attrib[k]) for k in ("x", "y", "z"))
    assert np.allclose(_rot_xyz(rx, ry, rz).T, _rot_xyz(0.0, 0.0, 90.0), atol=1e-7)

    # World box encloses transformed cell centered at x=50 mm
    w_ref = root.find("./structure/volume[@name='world']/solidref").attrib["ref"]
    w_box = root.find(f"./solids/box[@name='{w_ref}']")
    assert float(w_box.attrib["x"]) > 120.0

    # Idempotent to_string() and aunit="rad"
    exporter = GDMLExporter(
        model,
        volume_bboxes={id(cyl_vol): tight_bbox},
        lunit="mm",
        aunit="rad",
        scale=10.0,
    )
    xml_rad = exporter.to_string()
    assert xml_rad == exporter.to_string()
    root_rad = ET.fromstring(xml_rad)
    _assert_valid_gdml_structure_and_ids(root_rad)
    tube_rad = root_rad.find("./solids/tube")
    assert tube_rad.attrib["aunit"] == "rad"
    assert float(tube_rad.attrib["deltaphi"]) == pytest.approx(2.0 * math.pi)
    rot_rad = root_rad.find("./define/rotation")
    assert rot_rad is not None and rot_rad.attrib["unit"] == "rad"
    assert float(rot_rad.attrib["z"]) == pytest.approx(-0.5 * math.pi)


def test_gdml_halfspace_fallback_ellipsoid_eltube_cone_torus_and_errors():
    # Ellipsoid x^2/4 + y^2/9 + z^2/16 - 1 <= 0, rotated by Transform
    tr = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )
    gq_ell = GeneralQuadratic(
        a=0.25, b=1 / 9, c=1 / 16, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0, transform=tr
    )
    gq_ecyl = GeneralQuadratic(
        a=0.25, b=1 / 9, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    cone_single = -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=-1) & +XPlane(-5.0)
    cone_double = (
        -ConeParallelToZAxis(0, 0, 0, t_sq=0.25, sheet=0) & +ZPlane(-3.0) & -ZPlane(3.0)
    )
    tor_plane = -ToriParralleltoZAxis(0, 0, 0, a=8.0, b=2.0, c=2.0) & +ZPlane(-1.0)

    cells = [
        Cell(volume=Volume(-gq_ell), name="ell"),
        Cell(volume=Volume(-gq_ecyl), name="ecyl"),
        Cell(volume=cone_single, name="cone_s"),
        Cell(volume=cone_double, name="cone_d"),
        Cell(volume=tor_plane, name="tor_p"),
    ]
    root = ET.fromstring(
        model_to_gdml_string(
            Model(cells=cells), bbox=BoundingBox(-12, 12, -12, 12, -12, 12)
        )
    )
    _assert_valid_gdml_structure_and_ids(root)

    ell_el = root.find("./solids/ellipsoid")
    assert ell_el is not None
    assert sorted(
        [float(ell_el.attrib[k]) for k in ("ax", "by", "cz")]
    ) == pytest.approx([2.0, 3.0, 4.0], rel=1e-5)

    eltube_el = root.find("./solids/eltube")
    assert eltube_el is not None
    assert sorted(
        [float(eltube_el.attrib["dx"]), float(eltube_el.attrib["dy"])]
    ) == pytest.approx([2.0, 3.0], rel=1e-5)
    # dz is half-length (reach > half-diagonal of padded bbox)
    assert float(eltube_el.attrib["dz"]) > 20.0

    # cone_double uses a <union> of 2 <cone> nappes, plus cone_single has 1 <cone>
    assert len(root.findall("./solids/cone")) == 3
    assert root.find("./solids/union") is not None
    assert root.find("./solids/torus") is not None

    # Unsupported hyperboloid raises ValueError
    gq_hyp = GeneralQuadratic(
        a=1.0, b=1.0, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0
    )
    with pytest.raises(ValueError, match="hyperboloid|not supported"):
        GDMLExporter(
            Model(cells=[Cell(volume=Volume(-gq_hyp), name="bad")])
        ).to_string()


# ---------------------------------------------------------------------------
# Task 5: Model.gdml_string, Model.write_gdml(), and mcio.gdml export
# ---------------------------------------------------------------------------


def test_model_write_gdml_end_to_end(tmp_path):
    mat = Material(
        name="Lead", density=11.34, composition={"Pb": 1.0}, fraction_type="wo"
    )
    box_vol = (
        +XPlane(-1) & -XPlane(1) & +YPlane(-2) & -YPlane(2) & +ZPlane(-3) & -ZPlane(3)
    )
    m = Model(cells=[Cell(volume=box_vol, material=mat, name="shield")])
    out = tmp_path / "sub" / "shield.gdml"
    m.write_gdml(out, lunit="mm", scale=10.0)
    assert out.exists()
    root = ET.fromstring(out.read_text())
    assert "xmls:gdml" not in root.attrib
    assert len(root.findall("./materials")) == 1
    shield_ref = root.find("./structure/volume[@name='shield']/solidref").attrib["ref"]
    box_el = root.find(f"./solids/box[@name='{shield_ref}']")
    assert box_el is not None and box_el.attrib["lunit"] == "mm"
    assert sorted(
        [
            float(box_el.attrib["x"]),
            float(box_el.attrib["y"]),
            float(box_el.attrib["z"]),
        ]
    ) == pytest.approx([20.0, 40.0, 60.0])


def test_model_gdml_string_and_package_export():
    import mcio

    assert hasattr(mcio, "gdml")
    assert mcio.gdml.write_gdml is write_gdml
    assert mcio.gdml.model_to_gdml_string is model_to_gdml_string

    mat = Material(
        name="Lead", density=11.34, composition={"Pb": 1.0}, fraction_type="wo"
    )
    box_vol = (
        +XPlane(-1) & -XPlane(1) & +YPlane(-2) & -YPlane(2) & +ZPlane(-3) & -ZPlane(3)
    )
    m = Model(cells=[Cell(volume=box_vol, material=mat, name="shield")])
    xml = m.gdml_string
    assert xml == model_to_gdml_string(m)
    root = ET.fromstring(xml)
    _assert_valid_gdml_structure_and_ids(root)
    assert "xmls:gdml" not in root.attrib


# ---------------------------------------------------------------------------
# Task 6: Decomposer generate_void=False and Decomposer.write_gdml()
# ---------------------------------------------------------------------------


def test_decomposer_generate_mcio_model_without_void_octree(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import mcio.decompose as decompose_mod
    from mcio.cell import Cell
    from mcio.decompose import Decomposer
    from mcio.source import Point

    void_calls = 0

    def _fail_void_octree(*args, **kwargs):
        nonlocal void_calls
        void_calls += 1
        raise RuntimeError("lazy void_octree triggered")

    monkeypatch.setattr(decompose_mod, "generate_mcio_void_octree", _fail_void_octree)

    mat = Material(
        name="Iron", density=7.87, composition={"Fe": 1.0}, fraction_type="wo"
    )
    box_vol = (
        +XPlane(-1) & -XPlane(1) & +YPlane(-2) & -YPlane(2) & +ZPlane(-3) & -ZPlane(3)
    )
    cell = Cell(volume=box_vol, material=mat, name="block")
    bbox = BoundingBox(-1.0, 1.0, -2.0, 2.0, -3.0, 3.0)

    dec = Decomposer()
    assert dec._void_octree is None
    dec._decomposition_solids = [
        SimpleNamespace(
            mcio_cell=cell,
            bounding_box=bbox,
            _solid_original_bounding_box=bbox,
            name="block",
            structure_in_input_file=["assy", "block"],
            _volume_original_solid=48.0,
            split_solids=[SimpleNamespace(volume=box_vol, bounding_box=bbox)],
        )
    ]

    # Explicit include_void=False skips void_octree
    model, _ = dec._generate_mcio_model(include_void=False)
    assert void_calls == 0
    assert dec._void_octree is None
    assert len(model.cells) == 1
    assert model.cells[0] is cell
    assert isinstance(model.source, Point)

    # write_gdml also skips void_octree and does not cache a voidless _model
    out_gdml = tmp_path / "block.gdml"
    dec.write_gdml(out_gdml)
    assert out_gdml.exists()
    assert void_calls == 0
    assert dec._model is None

    # A2: accessing dec.model still lazily triggers generate_mcio_void_octree
    with pytest.raises(RuntimeError, match="lazy void_octree triggered"):
        _ = dec.model
    assert void_calls == 1


def test_decomposer_write_gdml_forwards_volume_bboxes_and_units(tmp_path):
    from types import SimpleNamespace

    from mcio.cell import Cell
    from mcio.decompose import Decomposer

    mat = Material(
        name="Lead", density=11.34, composition={"Pb": 1.0}, fraction_type="wo"
    )
    # Non-recognized half-space intersection (infinite along Z and +X unless clipped)
    cyl_halfspace = -CylinderParallelToZAxis(x0=0.0, y0=0.0, radius=1.0) & +XPlane(-0.5)
    tight_bbox = BoundingBox(-0.5, 1.0, -1.0, 1.0, -2.0, 2.0)
    cell = Cell(volume=cyl_halfspace, material=mat, name="rod_cut")

    dec = Decomposer()
    dec._decomposition_solids = [
        SimpleNamespace(
            mcio_cell=cell,
            bounding_box=BoundingBox(-500.0, 500.0, -500.0, 500.0, -500.0, 500.0),
            _solid_original_bounding_box=BoundingBox(
                -500.0, 500.0, -500.0, 500.0, -500.0, 500.0
            ),
            name="rod_cut",
            structure_in_input_file=["rod_cut"],
            _volume_original_solid=10.0,
            split_solids=[
                SimpleNamespace(volume=cyl_halfspace, bounding_box=tight_bbox),
                SimpleNamespace(volume=None, bounding_box=tight_bbox),
                SimpleNamespace(volume=cyl_halfspace, bounding_box=None),
            ],
        )
    ]

    gdml_path = tmp_path / "decomposed" / "rod_cut.gdml"
    dec.write_gdml(gdml_path, lunit="mm", scale=10.0)
    assert gdml_path.exists()

    root = ET.fromstring(gdml_path.read_text())
    _assert_valid_gdml_structure_and_ids(root)

    pvs = root.findall("./structure/volume[@name='world']/physvol")
    assert len(pvs) == 1

    tube = root.find("./solids/tube")
    assert tube is not None and tube.attrib["lunit"] == "mm"
    assert float(tube.attrib["rmax"]) == pytest.approx(10.0)
    # Clipped by tight_bbox (diagonal ~ sqrt(1.5^2 + 2^2 + 4^2) = 4.717 -> 47.17 mm),
    # NOT ±1000 default (~34640 mm).
    assert float(tube.attrib["z"]) < 200.0

    # Also guard when split_solids is None
    box_vol = (
        +XPlane(-1) & -XPlane(1) & +YPlane(-1) & -YPlane(1) & +ZPlane(-1) & -ZPlane(1)
    )
    cell2 = Cell(volume=box_vol, material=mat, name="cube")
    dec2 = Decomposer()
    dec2._decomposition_solids = [
        SimpleNamespace(
            mcio_cell=cell2,
            bounding_box=BoundingBox(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
            _solid_original_bounding_box=BoundingBox(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
            name="cube",
            structure_in_input_file=["cube"],
            _volume_original_solid=8.0,
            split_solids=None,
        )
    ]
    gdml_path2 = tmp_path / "decomposed" / "cube.gdml"
    dec2.write_gdml(gdml_path2)
    assert gdml_path2.exists()
    root2 = ET.fromstring(gdml_path2.read_text())
    _assert_valid_gdml_structure_and_ids(root2)


# ---------------------------------------------------------------------------
# Final review fixes: multi-SplitSolid bboxes, atoms/barn-cm, non-finite args
# ---------------------------------------------------------------------------


def test_decomposer_write_gdml_multi_split_solid_volume_bboxes(tmp_path):
    from types import SimpleNamespace

    from mcio.decompose import Decomposer

    mat = Material(
        name="Lead", density=11.34, composition={"Pb": 1.0}, fraction_type="wo"
    )

    # Two non-recognized half-space split solids with distinct tight bounding boxes
    ss0_vol = -CylinderParallelToZAxis(x0=0.0, y0=0.0, radius=1.0) & +XPlane(-0.5)
    ss0_bbox = BoundingBox(-0.5, 1.0, -1.0, 1.0, -2.0, 2.0)

    ss1_vol = -CylinderParallelToZAxis(x0=10.0, y0=0.0, radius=2.0) & +XPlane(9.0)
    ss1_bbox = BoundingBox(9.0, 12.0, -2.0, 2.0, -10.0, 10.0)

    wide_bbox = BoundingBox(-500.0, 500.0, -500.0, 500.0, -500.0, 500.0)

    class _LazyCellDS:
        def __init__(self) -> None:
            self._cell: Cell | None = None
            self.bounding_box = wide_bbox
            self._solid_original_bounding_box = wide_bbox
            self.name = "multi_split"
            self.structure_in_input_file = ["multi_split"]
            self._volume_original_solid = 20.0
            self.split_solids = [
                SimpleNamespace(volume=ss0_vol, bounding_box=ss0_bbox),
                SimpleNamespace(volume=ss1_vol, bounding_box=ss1_bbox),
            ]

        @property
        def mcio_cell(self) -> Cell:
            if self._cell is None:
                self._cell = Cell(
                    volume=ss0_vol | ss1_vol,
                    material=mat,
                    name="multi_split",
                )
            return self._cell

    dec = Decomposer()
    dec._decomposition_solids = [_LazyCellDS()]

    gdml_path = tmp_path / "decomposed" / "multi_split.gdml"
    dec.write_gdml(gdml_path)
    assert gdml_path.exists()

    root = ET.fromstring(gdml_path.read_text())
    _assert_valid_gdml_structure_and_ids(root)

    def _expected_tube_z(b: BoundingBox) -> float:
        pad = max(0.01 * max(b.x_length, b.y_length, b.z_length, 0.0), 1e-3)
        padded = b + pad
        diag = math.sqrt(padded.x_length**2 + padded.y_length**2 + padded.z_length**2)
        return 2.0 * max(1.01 * 0.5 * diag, 1e-3)

    tubes_by_rmax = {
        round(float(el.attrib["rmax"]), 6): float(el.attrib["z"])
        for el in root.findall("./solids/tube")
    }
    assert set(tubes_by_rmax) == {1.0, 2.0}
    assert tubes_by_rmax[1.0] == pytest.approx(_expected_tube_z(ss0_bbox), rel=1e-6)
    assert tubes_by_rmax[2.0] == pytest.approx(_expected_tube_z(ss1_bbox), rel=1e-6)
    assert tubes_by_rmax[1.0] < 10.0
    assert tubes_by_rmax[2.0] < 30.0


def test_material_gdml_atoms_per_barn_cm_conversion_and_errors():
    from mcio.data import RELATIVE_ATOMIC_MASS

    avogadro_barn_cm = 0.602214076
    box_vol = (
        +XPlane(-1) & -XPlane(1) & +YPlane(-1) & -YPlane(1) & +ZPlane(-1) & -ZPlane(1)
    )

    # Pure C12 (ao and wo) at 0.1 atoms/barn-cm
    n_c12 = 0.1
    expected_c12 = n_c12 * RELATIVE_ATOMIC_MASS["C12"] / avogadro_barn_cm
    for frac_type in ("ao", "wo"):
        m_c12 = Material(
            name=f"Graphite_{frac_type}",
            density=n_c12,
            composition={"C12": 1.0},
            fraction_type=frac_type,
            density_unit="atoms/barn-cm",
        )
        d_tag = ET.fromstring(m_c12.gdml_xml_tag.as_string).find("D")
        assert d_tag is not None and d_tag.attrib["unit"] == "g/cm3"
        assert float(d_tag.attrib["value"]) == pytest.approx(expected_c12, rel=1e-9)

        model_root = ET.fromstring(
            model_to_gdml_string(
                Model(cells=[Cell(volume=box_vol, material=m_c12, name="c12")])
            )
        )
        d_model = model_root.find(
            f"./materials/material[@name='Graphite_{frac_type}']/D"
        )
        assert d_model is not None and d_model.attrib["unit"] == "g/cm3"
        assert float(d_model.attrib["value"]) == pytest.approx(expected_c12, rel=1e-9)

    # H2O in ao (2 H1 : 1 O16) and equivalent weight fractions in wo
    n_h2o = 0.1
    m_h1 = RELATIVE_ATOMIC_MASS["H1"]
    m_o16 = RELATIVE_ATOMIC_MASS["O16"]
    mean_m_h2o = (2.0 * m_h1 + 1.0 * m_o16) / 3.0
    expected_h2o = n_h2o * mean_m_h2o / avogadro_barn_cm

    m_h2o_ao = Material(
        name="WaterAO",
        density=n_h2o,
        composition={"H1": 2.0, "O16": 1.0},
        fraction_type="ao",
        density_unit="atoms/barn-cm",
    )
    m_h2o_wo = Material(
        name="WaterWO",
        density=n_h2o,
        composition={"H1": 2.0 * m_h1, "O16": 1.0 * m_o16},
        fraction_type="wo",
        density_unit="atoms/barn-cm",
    )

    for mat in (m_h2o_ao, m_h2o_wo):
        d_tag = ET.fromstring(mat.gdml_xml_tag.as_string).find("D")
        assert d_tag is not None and d_tag.attrib["unit"] == "g/cm3"
        assert float(d_tag.attrib["value"]) == pytest.approx(expected_h2o, rel=1e-9)

        model_root = ET.fromstring(
            model_to_gdml_string(
                Model(cells=[Cell(volume=box_vol, material=mat, name="water")])
            )
        )
        d_model = model_root.find(f"./materials/material[@name='{mat.name}']/D")
        assert d_model is not None and d_model.attrib["unit"] == "g/cm3"
        assert float(d_model.attrib["value"]) == pytest.approx(expected_h2o, rel=1e-9)

    # Empty or zero-total composition cannot convert atoms/barn-cm to g/cm3
    for comp in ({}, {"C12": 0.0}):
        m_empty = Material(
            name="BadEmpty",
            density=0.1,
            composition=comp,
            fraction_type="ao",
            density_unit="atoms/barn-cm",
        )
        with pytest.raises(ValueError, match="atoms/barn-cm"):
            _ = m_empty.gdml_xml_tag
        with pytest.raises(ValueError, match="atoms/barn-cm"):
            model_to_gdml_string(
                Model(cells=[Cell(volume=box_vol, material=m_empty, name="bad")])
            )

    # g/cc passes through directly; mutated unsupported density_unit raises ValueError
    m_gcc = Material(
        name="LeadGCC", density=11.34, composition={"Pb": 1.0}, density_unit="g/cc"
    )
    d_gcc = ET.fromstring(m_gcc.gdml_xml_tag.as_string).find("D")
    assert d_gcc is not None and d_gcc.attrib["unit"] == "g/cm3"
    assert float(d_gcc.attrib["value"]) == pytest.approx(11.34)

    m_gcc.density_unit = "kg/m3"
    with pytest.raises(ValueError, match="Unsupported density_unit"):
        _ = m_gcc.gdml_xml_tag
    with pytest.raises(ValueError, match="Unsupported density_unit"):
        model_to_gdml_string(
            Model(cells=[Cell(volume=box_vol, material=m_gcc, name="bad_unit")])
        )


def test_gdml_exporter_rejects_nonfinite_scale_and_world_margin():
    empty_model = Model(cells=[])
    for bad_scale in (0.0, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="scale"):
            GDMLExporter(empty_model, scale=bad_scale)

    for bad_margin in (-0.01, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="world_margin"):
            GDMLExporter(empty_model, world_margin=bad_margin)

    # Zero world_margin remains valid
    exp = GDMLExporter(empty_model, world_margin=0.0)
    assert exp.world_margin == 0.0


def test_recognize_and_primitive_type_annotation_includes_half_volume():
    from typing import get_type_hints

    from mcio.volume import HalfVolume

    hints = get_type_hints(recognize_and_primitive)
    assert hints["and_vol"] == (And | Volume | HalfVolume)


def test_large_solid_hole_and_plane_cut_extend_past_default_clip_bbox():
    """A1: subtractions and plane cuts must size from bounded inclusions, not only default clip."""
    big_box = RectangularParallelepiped(
        -3000.0, 3000.0, -3000.0, 3000.0, -3000.0, 3000.0
    )
    hole = CylinderOnZAxis(radius=10.0)
    oblique = Plane(a=1.0, b=1.0, c=0.0, d=0.0)

    cell = Cell(
        volume=Volume(-big_box & +hole & -oblique),
        name="big_cut_block",
    )
    root = ET.fromstring(model_to_gdml_string(Model(cells=[cell])))

    # Subtracted tube must extend past the 6000 cm box height
    tubes = root.findall("./solids/tube")
    assert len(tubes) == 1
    assert float(tubes[0].attrib["z"]) > 6000.0

    # Oblique plane slab must extend past the 6000 cm box diagonal
    boxes = [b for b in root.findall("./solids/box") if b.attrib["name"] != "world_box"]
    slab_boxes = [b for b in boxes if float(b.attrib["x"]) > 6000.0]
    assert len(slab_boxes) >= 1

    # Infinite cylinder inclusion intersected with a large bounded body must also span >= 6000 cm
    rod_cell = Cell(
        volume=Volume(-big_box & -hole),
        name="long_rod",
    )
    rod_root = ET.fromstring(model_to_gdml_string(Model(cells=[rod_cell])))
    rod_tubes = rod_root.findall("./solids/tube")
    assert len(rod_tubes) == 1
    assert float(rod_tubes[0].attrib["z"]) > 6000.0


def test_trcl_cell_clips_unbounded_halfspaces_in_local_frame():
    """A3: clip bbox must be transformed into the cell's local frame before emitting."""
    tr = Transform(lateral=[0.0, 0.0, 5000.0])
    rod = Cell(
        volume=Volume(
            +Plane(a=0.0, b=0.0, c=1.0, d=0.0) & -CylinderOnZAxis(radius=1.0)
        ),
        transform=tr,
        name="shifted_rod",
    )
    world_bbox = BoundingBox(-10.0, 10.0, -10.0, 10.0, 4990.0, 5100.0)
    root = ET.fromstring(model_to_gdml_string(Model(cells=[rod]), bbox=world_bbox))

    pos_by_name = {
        el.attrib["name"]: np.array(
            [float(el.attrib["x"]), float(el.attrib["y"]), float(el.attrib["z"])]
        )
        for el in root.findall("./define/position")
    }
    pv = root.find("./structure/volume[@name='world']/physvol")
    assert pv is not None
    pv_pos_ref = pv.find("positionref")
    assert pv_pos_ref is not None
    pv_pos = pos_by_name[pv_pos_ref.attrib["ref"]]

    # World placement of the rod centre must be near z=5050 (within [5000, 5100]), not ~10000
    assert 4980.0 <= pv_pos[2] <= 5120.0


def test_reflecting_transform_raises_value_error():
    """A4: reflecting transforms (det < 0) must raise ValueError rather than silently rotating."""
    ref_tr = Transform(
        lateral=[0.0, 0.0, 0.0],
        rotation_matrix=[[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        angle_type="cosine",
    )
    with pytest.raises(ValueError, match="Reflecting"):
        transform_to_rt(ref_tr)

    cell = Cell(
        volume=Volume(-RectangularParallelepiped(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)),
        transform=ref_tr,
        name="reflected_box",
    )
    with pytest.raises(ValueError, match="Reflecting"):
        model_to_gdml_string(Model(cells=[cell]))


def test_gdml_structure_assembly_hierarchy():
    c1 = Cell(
        volume=-Sphere(0, 0, 0, 1.0),
        name="part1",
        structure=["Root", "SubA", "part1"],
    )
    c2 = Cell(
        volume=-Sphere(5, 0, 0, 1.0),
        name="part2",
        structure="Root/SubA/part2",
    )
    c3 = Cell(
        volume=-Sphere(10, 0, 0, 1.0),
        name="part3",
        structure="Root/SubB/part3",
    )
    c4 = Cell(
        volume=-Sphere(15, 0, 0, 1.0),
        name="part4",
        structure="Root//SubA/part4",
    )
    c_bare = Cell(
        volume=-Sphere(20, 0, 0, 1.0),
        name="bare",
        structure=["bare"],
    )
    c_none = Cell(
        volume=-Sphere(25, 0, 0, 1.0),
        name="nostruct",
        structure=None,
    )
    model = Model(cells=[c1, c2, c3, c4, c_bare, c_none])

    # Default preserve_hierarchy=True builds nested <assembly> tree
    root = ET.fromstring(model_to_gdml_string(model))
    _assert_valid_gdml_structure_and_ids(root)

    world_pvs = root.findall("./structure/volume[@name='world']/physvol")
    world_refs = {pv.find("volumeref").attrib["ref"] for pv in world_pvs}
    assert world_refs == {"Root", "bare", "nostruct"}

    asm_by_name = {el.attrib["name"]: el for el in root.findall("./structure/assembly")}
    assert set(asm_by_name) == {"Root", "SubA", "SubB"}

    root_pvs = asm_by_name["Root"].findall("physvol")
    assert {pv.find("volumeref").attrib["ref"] for pv in root_pvs} == {"SubA", "SubB"}
    # Intermediate assembly placements are identity (no positionref/rotationref)
    for pv in root_pvs:
        assert pv.find("positionref") is None
        assert pv.find("rotationref") is None

    suba_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in asm_by_name["SubA"].findall("physvol")
    }
    assert suba_refs == {"part1", "part2", "part4"}
    subb_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in asm_by_name["SubB"].findall("physvol")
    }
    assert subb_refs == {"part3"}

    # preserve_hierarchy=False flattens everything directly under world
    flat_root = ET.fromstring(model_to_gdml_string(model, preserve_hierarchy=False))
    _assert_valid_gdml_structure_and_ids(flat_root)
    assert flat_root.findall("./structure/assembly") == []
    flat_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in flat_root.findall("./structure/volume[@name='world']/physvol")
    }
    assert flat_refs == {"part1", "part2", "part3", "part4", "bare", "nostruct"}


def test_gdml_structure_duplicate_subassembly_and_name_collision():
    c_left_bolt = Cell(
        volume=-Sphere(0, 0, 0, 1.0),
        name="bolt",
        structure=["Left", "Bracket", "bolt"],
    )
    c_right_bolt = Cell(
        volume=-Sphere(10, 0, 0, 1.0),
        name="bolt",
        structure=["Right", "Bracket", "bolt"],
    )
    # Leaf volume named "Bracket" sitting directly under "Left" alongside "Left/Bracket/bolt"
    c_leaf_bracket = Cell(
        volume=-Sphere(20, 0, 0, 1.0),
        name="Bracket",
        structure=["Left", "Bracket"],
    )
    root = ET.fromstring(
        model_to_gdml_string(Model(cells=[c_left_bolt, c_right_bolt, c_leaf_bracket]))
    )
    _assert_valid_gdml_structure_and_ids(root)

    asm_by_name = {el.attrib["name"]: el for el in root.findall("./structure/assembly")}
    # Left, Right, plus two distinct Bracket sub-assemblies
    assert len(asm_by_name) == 4
    left_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in asm_by_name["Left"].findall("physvol")
    }
    right_refs = {
        pv.find("volumeref").attrib["ref"]
        for pv in asm_by_name["Right"].findall("physvol")
    }
    assert len(left_refs) == 2  # sub-assembly + leaf volume
    assert len(right_refs) == 1  # distinct sub-assembly
    assert left_refs.isdisjoint(right_refs)
