import ast
import math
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
from mcio.macrobody import RectangularParallelepiped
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


def test_no_ocp_or_cadquery_imports():
    src = Path(__file__).resolve().parent.parent / "mcio" / "gdml_canonical.py"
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
    assert np.allclose(R @ np.array([1.0, 0.0, 0.0]), [math.cos(0.3), math.sin(0.3), 0.0], atol=1e-4)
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
    s = half_volume_to_canonical(-Sphere(x0=1.0, y0=2.0, z0=3.0, radius=4.0, transform=tr))
    assert isinstance(s, CanonSphere)
    assert np.allclose(s.center, [11.0, 2.0, 3.0])
    assert math.isclose(s.radius, 4.0) and s.inside is True

    c = half_volume_to_canonical(+CylinderParallelToZAxis(x0=1.0, y0=2.0, radius=3.0))
    assert isinstance(c, CanonCylinder) and c.inside is False
    assert np.allclose(c.origin, [1.0, 2.0, 0.0])
    assert np.allclose(c.axis, [0.0, 0.0, 1.0]) and math.isclose(c.radius, 3.0)

    k = half_volume_to_canonical(-ConeParallelToZAxis(x0=0.0, y0=0.0, z0=1.0, t_sq=1.0, sheet=1))
    assert isinstance(k, CanonCone) and k.sheet == 1 and math.isclose(k.half_angle_rad, math.pi / 4)
    assert np.allclose(k.apex, [0.0, 0.0, 1.0]) and np.allclose(k.axis, [0.0, 0.0, 1.0])
    assert k.inside is True

    tor = half_volume_to_canonical(-ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=10.0, b=2.0, c=2.0))
    assert isinstance(tor, CanonTorus) and math.isclose(tor.r_major, 10.0) and math.isclose(tor.r_minor, 2.0)
    assert np.allclose(tor.axis, [0.0, 0.0, 1.0]) and tor.inside is True


def test_all_remaining_surface_classes():
    tr = Transform(
        lateral=(1.0, 2.0, 3.0),
        rotation_matrix=((90, 0, 90), (180, 90, 90), (90, 90, 0)),
    )

    # Spheres
    s0 = half_volume_to_canonical(+SphereAtOrigin(radius=5.0))
    assert isinstance(s0, CanonSphere) and np.allclose(s0.center, [0.0, 0.0, 0.0]) and s0.inside is False

    sx = half_volume_to_canonical(-SphereOnXAxis(x0=2.0, radius=3.0, transform=tr))
    assert isinstance(sx, CanonSphere) and np.allclose(sx.center, [1.0, 4.0, 3.0]) and math.isclose(sx.radius, 3.0)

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

    kpx = half_volume_to_canonical(-ConeParallelToXAxis(x0=1.0, y0=2.0, z0=3.0, t_sq=1.0, sheet=1, transform=tr))
    assert isinstance(kpx, CanonCone) and np.allclose(kpx.apex, [-1.0, 3.0, 6.0])
    assert np.allclose(kpx.axis, [0.0, 1.0, 0.0])

    kpy = half_volume_to_canonical(-ConeParallelToYAxis(x0=1.0, y0=2.0, z0=3.0, t_sq=1.0, sheet=-1))
    assert isinstance(kpy, CanonCone) and np.allclose(kpy.apex, [1.0, 2.0, 3.0])
    assert np.allclose(kpy.axis, [0.0, 1.0, 0.0]) and kpy.sheet == -1

    # Tori
    tx = half_volume_to_canonical(-ToriParralleltoXAxis(x0=1, y0=2, z0=3, a=5.0, b=1.0, c=1.0, transform=tr))
    assert isinstance(tx, CanonTorus) and np.allclose(tx.center, [-1.0, 3.0, 6.0])
    assert np.allclose(tx.axis, [0.0, 1.0, 0.0])

    ty = half_volume_to_canonical(+ToriParralleltoYAxis(x0=1, y0=2, z0=3, a=5.0, b=1.0, c=1.0))
    assert isinstance(ty, CanonTorus) and np.allclose(ty.center, [1.0, 2.0, 3.0])
    assert np.allclose(ty.axis, [0.0, 1.0, 0.0]) and ty.inside is False

    # Non-circular elliptical torus rejected
    ell_tor = ToriParralleltoZAxis(x0=0, y0=0, z0=0, a=10.0, b=2.0, c=3.0)
    with pytest.raises(ValueError, match="torus|elliptical|non-circular"):
        half_volume_to_canonical(-ell_tor)

    # Macrobody rejected
    rpp = RectangularParallelepiped(0, 1, 0, 1, 0, 1)
    with pytest.raises(ValueError):
        half_volume_to_canonical(-rpp)


def test_canonical_general_quadratic_supported_and_rejected():
    # Ellipsoid x^2/4 + y^2/9 + z^2/16 - 1 <= 0
    gq_ell = GeneralQuadratic(a=0.25, b=1 / 9, c=1 / 16, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0)
    ce = half_volume_to_canonical(-gq_ell)
    assert isinstance(ce, CanonEllipsoid) and ce.inside is True
    assert np.allclose(sorted(ce.radii), [2.0, 3.0, 4.0], atol=1e-6)
    assert np.allclose(ce.axes @ ce.axes.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(ce.axes), 1.0, atol=1e-9)

    # Negated ellipsoid -x^2/4 - y^2/9 - z^2/16 + 1 <= 0 means OUTSIDE
    gq_ell_neg = GeneralQuadratic(a=-0.25, b=-1 / 9, c=-1 / 16, d=0, e=0, f=0, g=0, h=0, j=0, k=1.0)
    ce_neg = half_volume_to_canonical(-gq_ell_neg)
    assert isinstance(ce_neg, CanonEllipsoid) and ce_neg.inside is False

    # Elliptic cylinder x^2/4 + y^2/9 - 1 <= 0
    gq_cyl = GeneralQuadratic(a=0.25, b=1 / 9, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0)
    cc = half_volume_to_canonical(-gq_cyl)
    assert isinstance(cc, CanonEllipticCylinder) and cc.inside is True
    assert np.allclose(sorted([cc.rx, cc.ry]), [2.0, 3.0], atol=1e-6)
    assert np.allclose(cc.axes @ cc.axes.T, np.eye(3), atol=1e-9)
    assert np.allclose(np.linalg.det(cc.axes), 1.0, atol=1e-9)

    # Circular cylinder via GQ -> CanonCylinder
    gq_circ_cyl = GeneralQuadratic(a=1.0, b=1.0, c=0.0, d=0, e=0, f=0, g=-4.0, h=0, j=0, k=0.0)
    cc_circ = half_volume_to_canonical(-gq_circ_cyl)
    assert isinstance(cc_circ, CanonCylinder) and math.isclose(cc_circ.radius, 2.0, rel_tol=1e-6)
    assert np.allclose(cc_circ.origin[:2], [2.0, 0.0], atol=1e-6)

    # Sphere via GQ -> CanonSphere
    gq_sph = GeneralQuadratic(a=1.0, b=1.0, c=1.0, d=0, e=0, f=0, g=-2.0, h=-4.0, j=-6.0, k=5.0)
    cs = half_volume_to_canonical(-gq_sph)
    assert isinstance(cs, CanonSphere) and math.isclose(cs.radius, 3.0, rel_tol=1e-6)
    assert np.allclose(cs.center, [1.0, 2.0, 3.0], atol=1e-6)

    # Circular cone via GQ -> CanonCone
    gq_cone = GeneralQuadratic(a=1.0, b=1.0, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=0.0)
    ck = half_volume_to_canonical(-gq_cone)
    assert isinstance(ck, CanonCone) and ck.sheet is None
    assert math.isclose(ck.half_angle_rad, math.pi / 4, rel_tol=1e-6)
    assert ck.inside is True

    # Hyperboloid x^2 + y^2 - z^2 - 1 = 0 -> rejected
    gq_hyp = GeneralQuadratic(a=1.0, b=1.0, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0)
    with pytest.raises(ValueError, match="hyperboloid|unsupported|not supported"):
        half_volume_to_canonical(-gq_hyp)

    # Paraboloid x^2 + y^2 - z = 0 -> rejected
    gq_par = GeneralQuadratic(a=1.0, b=1.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=-1.0, k=0.0)
    with pytest.raises(ValueError, match="paraboloid|not supported"):
        half_volume_to_canonical(-gq_par)

    # Elliptic cone x^2/4 + y^2/9 - z^2 = 0 -> rejected
    gq_econe = GeneralQuadratic(a=0.25, b=1 / 9, c=-1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=0.0)
    with pytest.raises(ValueError, match="elliptic cone|not supported"):
        half_volume_to_canonical(-gq_econe)

    # Hyperbolic cylinder x^2 - y^2 - 1 = 0 -> rejected
    gq_hcyl = GeneralQuadratic(a=1.0, b=-1.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0)
    with pytest.raises(ValueError, match="hyperbolic cylinder|not supported"):
        half_volume_to_canonical(-gq_hcyl)

    # Two zero eigenvalues x^2 - 1 = 0 -> rejected
    gq_two_zero = GeneralQuadratic(a=1.0, b=0.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=-1.0)
    with pytest.raises(ValueError, match="zero eigenvalue|not supported"):
        half_volume_to_canonical(-gq_two_zero)

    # Zero quadratic part -> rejected
    gq_zero = GeneralQuadratic(a=0.0, b=0.0, c=0.0, d=0, e=0, f=0, g=1.0, h=0, j=0, k=-1.0)
    with pytest.raises(ValueError, match="not supported"):
        half_volume_to_canonical(-gq_zero)

    # Imaginary ellipsoid x^2 + y^2 + z^2 + 1 = 0 -> rejected
    gq_imag_ell = GeneralQuadratic(a=1.0, b=1.0, c=1.0, d=0, e=0, f=0, g=0, h=0, j=0, k=1.0)
    with pytest.raises(ValueError, match="no real surface"):
        half_volume_to_canonical(-gq_imag_ell)

    # Imaginary cylinder x^2 + y^2 + 1 = 0 -> rejected
    gq_imag_cyl = GeneralQuadratic(a=1.0, b=1.0, c=0.0, d=0, e=0, f=0, g=0, h=0, j=0, k=1.0)
    with pytest.raises(ValueError, match="no real surface"):
        half_volume_to_canonical(-gq_imag_cyl)

    # Rotated & translated GQ ellipsoid with Transform applied
    # 5x^2 + 5y^2 + 4z^2 - 6xy - 16 = 0 => eigenvalues (8, 2, 4)/16 => radii (sqrt(2), sqrt(8), 2)
    tr_gq = Transform(lateral=(1.0, 2.0, 3.0))
    gq_rot = GeneralQuadratic(a=5.0, b=5.0, c=4.0, d=-6.0, e=0.0, f=0.0, g=0.0, h=0.0, j=0.0, k=-16.0, transform=tr_gq)
    ce_rot = half_volume_to_canonical(-gq_rot)
    assert isinstance(ce_rot, CanonEllipsoid) and ce_rot.inside is True
    assert np.allclose(ce_rot.center, [1.0, 2.0, 3.0], atol=1e-6)
    assert np.allclose(sorted(ce_rot.radii), [math.sqrt(2.0), 2.0, math.sqrt(8.0)], atol=1e-6)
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
    c1 = CanonCylinder(origin=np.array([1.0, 2.0, 0.0]), axis=np.array([0.0, 0.0, 1.0]), radius=3.0, inside=True)
    c2 = CanonCylinder(origin=np.array([1.0, 2.0, 99.0]), axis=np.array([0.0, 0.0, -1.0]), radius=3.0, inside=True)
    c3 = CanonCylinder(origin=np.array([1.0, 2.0, 0.0]), axis=np.array([0.0, 0.0, 1.0]), radius=3.0, inside=False)
    assert len(deduplicate_canonical([c1, c2, c3])) == 2

    # Cones: one-sided flipped (axis, sheet) is identical; two-sided negated axis is identical
    k1 = CanonCone(apex=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), half_angle_rad=0.5, sheet=1, inside=True)
    k2 = CanonCone(apex=np.zeros(3), axis=np.array([0.0, 0.0, -1.0]), half_angle_rad=0.5, sheet=-1, inside=True)
    k3 = CanonCone(apex=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), half_angle_rad=0.5, sheet=-1, inside=True)
    k4 = CanonCone(apex=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), half_angle_rad=0.5, sheet=None, inside=True)
    k5 = CanonCone(apex=np.zeros(3), axis=np.array([0.0, 0.0, -1.0]), half_angle_rad=0.5, sheet=None, inside=True)
    assert len(deduplicate_canonical([k1, k2, k3, k4, k5])) == 3

    # Tori: negated axis is identical
    t1 = CanonTorus(center=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), r_major=10.0, r_minor=2.0, inside=True)
    t2 = CanonTorus(center=np.zeros(3), axis=np.array([0.0, 0.0, -1.0]), r_major=10.0, r_minor=2.0, inside=True)
    t3 = CanonTorus(center=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), r_major=10.0, r_minor=2.5, inside=True)
    assert len(deduplicate_canonical([t1, t2, t3])) == 2

    # Ellipsoids with permuted/sign-flipped principal axes are identical
    e1 = CanonEllipsoid(center=np.zeros(3), axes=np.eye(3), radii=np.array([2.0, 3.0, 4.0]), inside=True)
    axes_perm = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    e2 = CanonEllipsoid(center=np.zeros(3), axes=axes_perm, radii=np.array([3.0, 2.0, 4.0]), inside=True)
    assert len(deduplicate_canonical([e1, e2])) == 1

    # Elliptic cylinders with shifted origin, negated axis, swapped rx/ry are identical
    ec1 = CanonEllipticCylinder(origin=np.array([1.0, 2.0, 0.0]), axes=np.eye(3), rx=2.0, ry=3.0, inside=True)
    ec2 = CanonEllipticCylinder(
        origin=np.array([1.0, 2.0, 5.0]),
        axes=np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
        rx=3.0,
        ry=2.0,
        inside=True,
    )
    ec3 = CanonEllipticCylinder(origin=np.array([1.0, 2.0, 0.0]), axes=np.eye(3), rx=2.0, ry=4.0, inside=True)
    assert len(deduplicate_canonical([ec1, ec2, ec3])) == 2
