"""Algebraic GDML primitive recognizers (R1--R6) without OCP/cadquery.

Inspects MCIO :class:`~mcio.volume.And`, :class:`~mcio.volume.Volume`, and
:class:`~mcio.volume.HalfVolume` (macrobody) nodes using canonical surface
descriptors from :mod:`mcio.gdml_canonical` and recognizes SHAPER-supported
native GDML solids (``box``, ``sphere``, ``tube``, ``cone``, ``torus``,
``arb8``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .gdml_canonical import (
    CanonCone,
    CanonCylinder,
    CanonPlane,
    CanonSphere,
    CanonSurface,
    CanonTorus,
    deduplicate_canonical,
    half_volume_to_canonical,
    transform_to_rt,
)
from .geometric import BoundingBox
from .macrobody import (
    Box,
    Macrobody,
    RectangularParallelepiped,
    RightCircularCylinder,
)
from .volume import And, HalfVolume, Or, Volume


@dataclass
class RecognizedPrimitive:
    """Native GDML primitive recognized from an MCIO CSG clause.

    Attributes
    ----------
    tag : str
        SHAPER-supported GDML solid tag: one of ``"box"``, ``"sphere"``,
        ``"tube"``, ``"cone"``, ``"torus"``, or ``"arb8"``.
    attrs : dict[str, float]
        Numeric GDML solid attributes (lengths in model units, angles in degrees).
    translation : np.ndarray
        Shape ``(3,)`` world-space translation of the primitive's local origin.
    rotation : np.ndarray
        Shape ``(3, 3)`` active local-to-world rotation matrix in ``SO(3)``.
    bbox : BoundingBox
        Conservative world-space axis-aligned bounding box of the primitive.
    """

    tag: str
    attrs: dict[str, float]
    translation: np.ndarray
    rotation: np.ndarray
    bbox: BoundingBox


def _normalize(vec: np.ndarray) -> np.ndarray:
    """Return a unit-length copy of ``vec``."""
    return vec / float(np.linalg.norm(vec))


def _ensure_so3(matrix: np.ndarray) -> np.ndarray:
    """Return a right-handed orthonormal 3x3 matrix from nearly orthonormal columns."""
    mat = np.array(matrix, dtype=float, copy=True)
    if np.linalg.det(mat) < 0.0:
        mat[:, 2] *= -1.0
    u, _, vt = np.linalg.svd(mat)
    out = u @ vt
    if np.linalg.det(out) < 0.0:
        u[:, -1] *= -1.0
        out = u @ vt
    return out


def _orthonormal_basis_from_z(ez: np.ndarray) -> np.ndarray:
    """Build a right-handed ``SO(3)`` frame ``[ex, ey, ez]`` with column 2 equal to ``ez``."""
    ez_u = _normalize(ez)
    ref = np.array([0.0, 1.0, 0.0]) if abs(float(ez_u[1])) < 0.9 else np.array([0.0, 0.0, 1.0])
    ex = _normalize(np.cross(ref, ez_u))
    ey = _normalize(np.cross(ez_u, ex))
    return _ensure_so3(np.column_stack([ex, ey, ez_u]))


def _axes_parallel(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """Return True if unit vectors ``a`` and ``b`` are parallel up to sign."""
    return float(np.linalg.norm(np.cross(a, b))) <= tol


def _point_line_dist(point: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> float:
    """Return perpendicular distance from ``point`` to line ``(origin, axis)``."""
    diff = point - origin
    perp = diff - float(diff @ axis) * axis
    return float(np.linalg.norm(perp))


def _bbox_from_bounds(lo: np.ndarray, hi: np.ndarray) -> BoundingBox:
    """Construct a :class:`BoundingBox` from min/max 3-vectors."""
    return BoundingBox(
        float(lo[0]),
        float(hi[0]),
        float(lo[1]),
        float(hi[1]),
        float(lo[2]),
        float(hi[2]),
    )


def _box_bbox(translation: np.ndarray, rotation: np.ndarray, lx: float, ly: float, lz: float) -> BoundingBox:
    """Exact world-space AABB for an oriented box centered at ``translation``."""
    half = np.abs(rotation) @ np.array([0.5 * lx, 0.5 * ly, 0.5 * lz], dtype=float)
    return _bbox_from_bounds(translation - half, translation + half)


def _tube_cone_bbox(
    translation: np.ndarray,
    ez: np.ndarray,
    length: float,
    rmax1: float,
    rmax2: float,
) -> BoundingBox:
    """Exact world-space AABB for a full cylinder or cone frustum (conservative for sectors)."""
    half_z = 0.5 * length
    c1 = translation - half_z * ez
    c2 = translation + half_z * ez
    radial = np.sqrt(np.maximum(0.0, 1.0 - ez * ez))
    lo = np.minimum(c1 - rmax1 * radial, c2 - rmax2 * radial)
    hi = np.maximum(c1 + rmax1 * radial, c2 + rmax2 * radial)
    return _bbox_from_bounds(lo, hi)


def _torus_bbox(
    translation: np.ndarray,
    ez: np.ndarray,
    r_major: float,
    r_minor: float,
) -> BoundingBox:
    """Exact world-space AABB for a full torus (conservative for sectors)."""
    radial = np.sqrt(np.maximum(0.0, 1.0 - ez * ez))
    half = r_major * radial + r_minor
    return _bbox_from_bounds(translation - half, translation + half)


def _box_macrobody_geometry(
    box: Box,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]] | None:
    """Extract world ``(translation, rotation, (lx, ly, lz))`` for an orthogonal MCNP ``Box``."""
    corner = np.array([box._vx, box._vy, box._vz], dtype=float)
    edges = [
        np.array([box._a1x, box._a1y, box._a1z], dtype=float),
        np.array([box._a2x, box._a2y, box._a2z], dtype=float),
        np.array([box._a3x, box._a3y, box._a3z], dtype=float),
    ]
    lengths = [float(np.linalg.norm(edge)) for edge in edges]
    if any(length <= tol for length in lengths):
        return None
    axes = [edge / length for edge, length in zip(edges, lengths)]
    if (
        abs(float(axes[0] @ axes[1])) > tol
        or abs(float(axes[0] @ axes[2])) > tol
        or abs(float(axes[1] @ axes[2])) > tol
    ):
        return None

    center = corner + 0.5 * (edges[0] + edges[1] + edges[2])
    R = _ensure_so3(np.column_stack(axes))
    if box.transform is not None:
        R_tr, t_tr = transform_to_rt(box.transform)
        R = _ensure_so3(R_tr @ R)
        center = R_tr @ center + t_tr
    return center, R, (lengths[0], lengths[1], lengths[2])


def _rcc_macrobody_geometry(
    rcc: RightCircularCylinder,
    tol: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float] | None:
    """Extract world ``(center, rotation, height, radius)`` for an MCNP ``RCC``."""
    base = np.array([rcc._x0, rcc._y0, rcc._z0], dtype=float)
    h_vec = np.array([rcc._h_x, rcc._h_y, rcc._h_z], dtype=float)
    height = float(np.linalg.norm(h_vec))
    radius = float(rcc._radius)
    if height <= tol or radius <= tol:
        return None
    ez = h_vec / height
    center = base + 0.5 * h_vec
    R = _orthonormal_basis_from_z(ez)
    if rcc.transform is not None:
        R_tr, t_tr = transform_to_rt(rcc.transform)
        R = _ensure_so3(R_tr @ R)
        center = R_tr @ center + t_tr
    return center, R, height, radius


def _expand_macrobody_to_canonical(hv: HalfVolume, tol: float) -> list[CanonSurface] | None:
    """Expand a negative-sense ``Macrobody`` half-volume into canonical surfaces."""
    if hv.direction != "-":
        return None
    surf = hv.surface

    if isinstance(surf, Box):
        geom = _box_macrobody_geometry(surf, tol=tol)
        if geom is None:
            return None
        center, R, (lx, ly, lz) = geom
        out: list[CanonSurface] = []
        for idx, length in enumerate((lx, ly, lz)):
            axis = R[:, idx]
            half_len = 0.5 * length
            out.append(CanonPlane(normal=axis, d=float(axis @ center + half_len)))
            out.append(CanonPlane(normal=-axis, d=float(-axis @ center + half_len)))
        return out

    if isinstance(surf, RightCircularCylinder):
        rcc_geom = _rcc_macrobody_geometry(surf, tol=tol)
        if rcc_geom is None:
            return None
        center, R, height, radius = rcc_geom
        ez = R[:, 2]
        half_h = 0.5 * height
        return [
            CanonCylinder(origin=center, axis=ez, radius=radius, inside=True),
            CanonPlane(normal=-ez, d=float(-ez @ (center - half_h * ez))),
            CanonPlane(normal=ez, d=float(ez @ (center + half_h * ez))),
        ]

    if hasattr(surf, "as_volume_of_surfaces"):
        try:
            vol = surf.as_volume_of_surfaces()
        except ValueError:
            return None
        return _collect_canonical_from_boolean(vol.boolean, tol=tol)

    return None


def _collect_canonical_from_boolean(
    node: And | Or | HalfVolume,
    tol: float,
) -> list[CanonSurface] | None:
    """Flatten an ``And`` tree into canonical half-spaces, returning ``None`` on any blocker."""
    if isinstance(node, HalfVolume):
        if isinstance(node.surface, Macrobody):
            return _expand_macrobody_to_canonical(node, tol=tol)
        try:
            return [half_volume_to_canonical(node)]
        except (ValueError, TypeError):
            return None

    if not isinstance(node, And) or not node.sub_booleans:
        return None

    out: list[CanonSurface] = []
    for sub in node.sub_booleans:
        if isinstance(sub, Or):
            return None
        items = _collect_canonical_from_boolean(sub, tol=tol)
        if items is None:
            return None
        out.extend(items)
    return out


def recognize_macrobody_primitive(hv: HalfVolume) -> RecognizedPrimitive | None:
    """Fast-path primitive recognizer for negative-sense ``RPP``, ``Box``, and ``RCC`` macrobodies."""
    if not isinstance(hv, HalfVolume) or hv.direction != "-":
        return None

    surf = hv.surface
    if isinstance(surf, RectangularParallelepiped):
        lx = float(surf._x_max - surf._x_min)
        ly = float(surf._y_max - surf._y_min)
        lz = float(surf._z_max - surf._z_min)
        if lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
            return None
        center = np.array(
            [
                0.5 * (surf._x_min + surf._x_max),
                0.5 * (surf._y_min + surf._y_max),
                0.5 * (surf._z_min + surf._z_max),
            ],
            dtype=float,
        )
        R = np.eye(3, dtype=float)
        if surf.transform is not None:
            R_tr, t_tr = transform_to_rt(surf.transform)
            R = R_tr
            center = R_tr @ center + t_tr
        return RecognizedPrimitive(
            tag="box",
            attrs={"x": lx, "y": ly, "z": lz},
            translation=center,
            rotation=R,
            bbox=_box_bbox(center, R, lx, ly, lz),
        )

    if isinstance(surf, Box):
        geom = _box_macrobody_geometry(surf)
        if geom is None:
            return None
        center, R, (lx, ly, lz) = geom
        return RecognizedPrimitive(
            tag="box",
            attrs={"x": lx, "y": ly, "z": lz},
            translation=center,
            rotation=R,
            bbox=_box_bbox(center, R, lx, ly, lz),
        )

    if isinstance(surf, RightCircularCylinder):
        rcc_geom = _rcc_macrobody_geometry(surf, tol=0.0)
        if rcc_geom is None:
            return None
        center, R, height, radius = rcc_geom
        return RecognizedPrimitive(
            tag="tube",
            attrs={
                "rmin": 0.0,
                "rmax": radius,
                "z": height,
                "startphi": 0.0,
                "deltaphi": 360.0,
            },
            translation=center,
            rotation=R,
            bbox=_tube_cone_bbox(center, R[:, 2], height, radius, radius),
        )

    return None


def _extract_radial_sector(
    radial_planes: list[CanonPlane],
    axis_point: np.ndarray,
    ez: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, float] | None:
    """Compute ``(R, deltaphi_deg)`` for two radial planes containing ``(axis_point, ez)``.

    Orients local ``+X`` along the starting boundary ray so ``startphi == 0`` and
    ``0 < deltaphi < 180`` degrees under right-handed rotation around ``ez``.
    """
    if len(radial_planes) != 2:
        return None
    for plane in radial_planes:
        if abs(float(plane.normal @ ez)) > tol:
            return None
        if abs(float(plane.normal @ axis_point) - plane.d) > tol:
            return None

    m1 = -radial_planes[0].normal
    m1 = _normalize(m1 - float(m1 @ ez) * ez)
    m2 = -radial_planes[1].normal
    m2 = _normalize(m2 - float(m2 @ ez) * ez)

    cross = np.cross(m1, m2)
    if float(np.linalg.norm(cross)) <= tol:
        return None
    if float(ez @ cross) < 0.0:
        m1, m2 = m2, m1

    b_start = _normalize(np.cross(m2, ez))
    b_end = _normalize(np.cross(ez, m1))
    ey = _normalize(np.cross(ez, b_start))
    R = _ensure_so3(np.column_stack([b_start, ey, ez]))

    dphi_rad = math.atan2(float(ez @ np.cross(b_start, b_end)), float(b_start @ b_end))
    if not (tol < dphi_rad < math.pi - tol):
        return None
    return R, math.degrees(dphi_rad)


def _parse_axial_sector_planes(
    planes: list[CanonPlane],
    axis_point: np.ndarray,
    ez: np.ndarray,
    tol: float,
) -> tuple[float, float, np.ndarray, float] | None:
    """Extract ``(s_min, s_max, R, deltaphi_deg)`` from 2 end + 0 or 2 radial planes."""
    if len(planes) not in (2, 4):
        return None

    end_planes: list[CanonPlane] = []
    radial_planes: list[CanonPlane] = []
    for plane in planes:
        if _axes_parallel(plane.normal, ez, tol):
            end_planes.append(plane)
        else:
            radial_planes.append(plane)

    if len(end_planes) != 2 or len(radial_planes) not in (0, 2):
        return None

    s_min: float | None = None
    s_max: float | None = None
    for plane in end_planes:
        dot = float(plane.normal @ ez)
        s_val = float(plane.d - plane.normal @ axis_point) / dot
        if dot > 0.0:
            if s_max is not None:
                return None
            s_max = s_val
        else:
            if s_min is not None:
                return None
            s_min = s_val

    if s_min is None or s_max is None or (s_max - s_min) <= tol:
        return None

    if radial_planes:
        sector = _extract_radial_sector(radial_planes, axis_point, ez, tol)
        if sector is None:
            return None
        R, deltaphi = sector
    else:
        R = _orthonormal_basis_from_z(ez)
        deltaphi = 360.0

    return s_min, s_max, R, deltaphi


def _recognize_box(planes: list[CanonPlane], curved: list[CanonSurface], tol: float) -> RecognizedPrimitive | None:
    """R1: 6 planes forming 3 mutually orthogonal anti-parallel pairs."""
    if curved or len(planes) != 6:
        return None

    used = [False] * 6
    pairs: list[tuple[CanonPlane, CanonPlane]] = []
    for i in range(6):
        if used[i]:
            continue
        match_idx = None
        for j in range(i + 1, 6):
            if not used[j] and float(np.linalg.norm(planes[i].normal + planes[j].normal)) <= tol:
                match_idx = j
                break
        if match_idx is None:
            return None
        used[i] = True
        used[match_idx] = True
        p_a, p_b = planes[i], planes[match_idx]
        dom = int(np.argmax(np.abs(p_a.normal)))
        if float(p_a.normal[dom]) < 0.0:
            p_a, p_b = p_b, p_a
        pairs.append((p_a, p_b))

    if len(pairs) != 3:
        return None

    # Sort canonically by dominant Cartesian coordinate so axis-aligned boxes get R = I.
    pairs.sort(key=lambda pair: int(np.argmax(np.abs(pair[0].normal))))

    axes = [pair[0].normal for pair in pairs]
    if (
        abs(float(axes[0] @ axes[1])) > tol
        or abs(float(axes[0] @ axes[2])) > tol
        or abs(float(axes[1] @ axes[2])) > tol
    ):
        return None

    lengths = [float(p_pos.d + p_neg.d) for p_pos, p_neg in pairs]
    if any(length <= tol for length in lengths):
        return None

    mid_offsets = np.array([0.5 * (p_pos.d - p_neg.d) for p_pos, p_neg in pairs], dtype=float)
    center = np.linalg.solve(np.vstack(axes), mid_offsets)

    M = np.column_stack(axes)
    if np.linalg.det(M) < 0.0:
        M[:, 2] *= -1.0
    R = _ensure_so3(M)

    return RecognizedPrimitive(
        tag="box",
        attrs={"x": lengths[0], "y": lengths[1], "z": lengths[2]},
        translation=center,
        rotation=R,
        bbox=_box_bbox(center, R, lengths[0], lengths[1], lengths[2]),
    )


def _split_outer_inner(curved: list[CanonSurface]) -> tuple[CanonSurface, CanonSurface | None] | None:
    """Return ``(outer, inner)`` from 1 or 2 curved surfaces with 1 ``inside=True``."""
    outer = [s for s in curved if s.inside]  # type: ignore[union-attr]
    inner = [s for s in curved if not s.inside]  # type: ignore[union-attr]
    if len(outer) != 1 or len(inner) > 1:
        return None
    return outer[0], (inner[0] if inner else None)


def _recognize_sphere(planes: list[CanonPlane], curved: list[CanonSurface], tol: float) -> RecognizedPrimitive | None:
    """R2: 0 planes and 1 or 2 concentric spheres."""
    if planes or len(curved) not in (1, 2):
        return None
    if not all(isinstance(surf, CanonSphere) for surf in curved):
        return None

    split = _split_outer_inner(curved)
    if split is None:
        return None
    s_out, s_in = split
    assert isinstance(s_out, CanonSphere)
    if s_out.radius <= tol:
        return None
    rmin = 0.0
    if s_in is not None:
        assert isinstance(s_in, CanonSphere)
        if float(np.linalg.norm(s_in.center - s_out.center)) > tol:
            return None
        if s_in.radius <= 0.0 or (s_out.radius - s_in.radius) <= tol:
            return None
        rmin = float(s_in.radius)

    rmax = float(s_out.radius)
    center = np.array(s_out.center, dtype=float, copy=True)
    return RecognizedPrimitive(
        tag="sphere",
        attrs={
            "rmin": rmin,
            "rmax": rmax,
            "startphi": 0.0,
            "deltaphi": 360.0,
            "starttheta": 0.0,
            "deltatheta": 180.0,
        },
        translation=center,
        rotation=np.eye(3, dtype=float),
        bbox=_bbox_from_bounds(center - rmax, center + rmax),
    )


def _recognize_tube(planes: list[CanonPlane], curved: list[CanonSurface], tol: float) -> RecognizedPrimitive | None:
    """R3: 1 or 2 coaxial cylinders + 2 end planes + 0 or 2 radial planes."""
    if len(curved) not in (1, 2) or len(planes) not in (2, 4):
        return None
    if not all(isinstance(surf, CanonCylinder) for surf in curved):
        return None

    split = _split_outer_inner(curved)
    if split is None:
        return None
    c_out, c_in = split
    assert isinstance(c_out, CanonCylinder)
    if c_out.radius <= tol:
        return None
    ez = _normalize(c_out.axis)
    rmin = 0.0
    if c_in is not None:
        assert isinstance(c_in, CanonCylinder)
        if not _axes_parallel(ez, c_in.axis, tol):
            return None
        if _point_line_dist(c_in.origin, c_out.origin, ez) > tol:
            return None
        if c_in.radius <= 0.0 or (c_out.radius - c_in.radius) <= tol:
            return None
        rmin = float(c_in.radius)

    parsed = _parse_axial_sector_planes(planes, c_out.origin, ez, tol)
    if parsed is None:
        return None
    s_min, s_max, R, deltaphi = parsed
    length = float(s_max - s_min)
    center = c_out.origin + 0.5 * (s_min + s_max) * ez
    rmax = float(c_out.radius)

    return RecognizedPrimitive(
        tag="tube",
        attrs={
            "rmin": rmin,
            "rmax": rmax,
            "z": length,
            "startphi": 0.0,
            "deltaphi": deltaphi,
        },
        translation=center,
        rotation=R,
        bbox=_tube_cone_bbox(center, R[:, 2], length, rmax, rmax),
    )


def _cone_or_cyl_radii(
    surf: CanonCone | CanonCylinder,
    ref_point: np.ndarray,
    ez: np.ndarray,
    s_min: float,
    s_max: float,
    tol: float,
) -> tuple[float, float] | None:
    """Validate nappe/apex constraints along ``[s_min, s_max]`` and return ``(r1, r2)``."""
    if isinstance(surf, CanonCylinder):
        return float(surf.radius), float(surf.radius)

    s_apex = float((surf.apex - ref_point) @ ez)
    rel_1 = s_min - s_apex
    rel_2 = s_max - s_apex
    if rel_1 < -tol and rel_2 > tol:
        return None

    if surf.sheet is not None:
        dir_sign = 1.0 if float(surf.axis @ ez) >= 0.0 else -1.0
        nappe_sign = dir_sign * float(surf.sheet)
        if rel_1 * nappe_sign < -tol or rel_2 * nappe_sign < -tol:
            return None

    tan_half = math.tan(surf.half_angle_rad)
    r1 = max(0.0, abs(rel_1) * tan_half) if abs(rel_1) > tol else 0.0
    r2 = max(0.0, abs(rel_2) * tan_half) if abs(rel_2) > tol else 0.0
    return float(r1), float(r2)


def _recognize_cone(planes: list[CanonPlane], curved: list[CanonSurface], tol: float) -> RecognizedPrimitive | None:
    """R4: 1 or 2 coaxial cones (or cone + cylinder) + 2 end planes + 0 or 2 radial planes."""
    if len(curved) not in (1, 2) or len(planes) not in (2, 4):
        return None
    if not all(isinstance(surf, (CanonCone, CanonCylinder)) for surf in curved):
        return None
    if not any(isinstance(surf, CanonCone) for surf in curved):
        return None

    split = _split_outer_inner(curved)
    if split is None:
        return None
    s_out, s_in = split
    assert isinstance(s_out, (CanonCone, CanonCylinder))
    ref_point = s_out.apex if isinstance(s_out, CanonCone) else s_out.origin
    ez = _normalize(s_out.axis)

    if s_in is not None:
        assert isinstance(s_in, (CanonCone, CanonCylinder))
        in_point = s_in.apex if isinstance(s_in, CanonCone) else s_in.origin
        if not _axes_parallel(ez, s_in.axis, tol):
            return None
        if _point_line_dist(in_point, ref_point, ez) > tol:
            return None

    parsed = _parse_axial_sector_planes(planes, ref_point, ez, tol)
    if parsed is None:
        return None
    s_min, s_max, R, deltaphi = parsed

    out_radii = _cone_or_cyl_radii(s_out, ref_point, ez, s_min, s_max, tol)
    if out_radii is None:
        return None
    rmax1, rmax2 = out_radii

    if s_in is not None:
        assert isinstance(s_in, (CanonCone, CanonCylinder))
        in_radii = _cone_or_cyl_radii(s_in, ref_point, ez, s_min, s_max, tol)
        if in_radii is None:
            return None
        rmin1, rmin2 = in_radii
        if rmin1 > rmax1 + tol or rmin2 > rmax2 + tol:
            return None
        rmin1 = min(rmin1, rmax1)
        rmin2 = min(rmin2, rmax2)
        if max(rmax1 - rmin1, rmax2 - rmin2) <= tol:
            return None
    else:
        rmin1, rmin2 = 0.0, 0.0
        if max(rmax1, rmax2) <= tol:
            return None

    length = float(s_max - s_min)
    center = ref_point + 0.5 * (s_min + s_max) * ez

    return RecognizedPrimitive(
        tag="cone",
        attrs={
            "rmin1": rmin1,
            "rmax1": rmax1,
            "rmin2": rmin2,
            "rmax2": rmax2,
            "z": length,
            "startphi": 0.0,
            "deltaphi": deltaphi,
        },
        translation=center,
        rotation=R,
        bbox=_tube_cone_bbox(center, R[:, 2], length, rmax1, rmax2),
    )


def _recognize_torus(planes: list[CanonPlane], curved: list[CanonSurface], tol: float) -> RecognizedPrimitive | None:
    """R5: 1 or 2 coaxial tori sharing center/axis/r_major + 0 or 2 radial planes."""
    if len(curved) not in (1, 2) or len(planes) not in (0, 2):
        return None
    if not all(isinstance(surf, CanonTorus) for surf in curved):
        return None

    split = _split_outer_inner(curved)
    if split is None:
        return None
    t_out, t_in = split
    assert isinstance(t_out, CanonTorus)
    if t_out.r_minor <= tol or (t_out.r_major - t_out.r_minor) <= tol:
        return None

    rmin = 0.0
    if t_in is not None:
        assert isinstance(t_in, CanonTorus)
        if float(np.linalg.norm(t_in.center - t_out.center)) > tol:
            return None
        if not _axes_parallel(t_out.axis, t_in.axis, tol):
            return None
        if abs(t_in.r_major - t_out.r_major) > tol:
            return None
        if t_in.r_minor <= 0.0 or (t_out.r_minor - t_in.r_minor) <= tol:
            return None
        rmin = float(t_in.r_minor)

    ez = _normalize(t_out.axis)
    center = np.array(t_out.center, dtype=float, copy=True)
    if planes:
        sector = _extract_radial_sector(planes, center, ez, tol)
        if sector is None:
            return None
        R, deltaphi = sector
    else:
        R = _orthonormal_basis_from_z(ez)
        deltaphi = 360.0

    rmax = float(t_out.r_minor)
    rtor = float(t_out.r_major)
    return RecognizedPrimitive(
        tag="torus",
        attrs={
            "rmin": rmin,
            "rmax": rmax,
            "rtor": rtor,
            "startphi": 0.0,
            "deltaphi": deltaphi,
        },
        translation=center,
        rotation=R,
        bbox=_torus_bbox(center, R[:, 2], rtor, rmax),
    )


def _signed_area_2d(pts: list[np.ndarray]) -> float:
    """Compute signed polygon area in 2D (negative for clockwise when viewed from +z)."""
    n = len(pts)
    return 0.5 * sum(
        float(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1])
        for i in range(n)
    )


def _try_arb8_base_pair(
    planes: list[CanonPlane],
    idx_a: int,
    idx_b: int,
    tol: float,
) -> RecognizedPrimitive | None:
    """Attempt to build a valid ``arb8`` using ``planes[idx_a]`` and ``planes[idx_b]`` as bases."""
    b_top, b_bot = planes[idx_a], planes[idx_b]
    dom = int(np.argmax(np.abs(b_top.normal)))
    if float(b_top.normal[dom]) < 0.0:
        b_top, b_bot = b_bot, b_top

    thickness = float(b_top.d + b_bot.d)
    if thickness <= tol:
        return None
    dz = 0.5 * thickness
    z_mid = 0.5 * (b_top.d - b_bot.d)
    ez = _normalize(b_top.normal)
    R = _orthonormal_basis_from_z(ez)
    origin_tmp = z_mid * ez

    local_planes = [
        (R.T @ plane.normal, float(plane.d - plane.normal @ origin_tmp))
        for plane in planes
    ]
    sides = [local_planes[m] for m in range(len(planes)) if m not in (idx_a, idx_b)]

    side_entries: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for n_loc, d_loc in sides:
        norm_xy = math.hypot(float(n_loc[0]), float(n_loc[1]))
        if norm_xy <= tol:
            return None
        g_xy = np.array([n_loc[0] / norm_xy, n_loc[1] / norm_xy], dtype=float)
        angle = math.atan2(float(g_xy[1]), float(g_xy[0]))
        side_entries.append((angle, g_xy, n_loc, d_loc))

    # Decreasing atan2 orders outward normals clockwise when seen from +z.
    side_entries.sort(key=lambda item: item[0], reverse=True)
    k = len(side_entries)
    for m in range(k):
        g_curr = side_entries[m][1]
        g_next = side_entries[(m + 1) % k][1]
        if float(g_curr[0] * g_next[1] - g_curr[1] * g_next[0]) >= -tol:
            return None

    bot_verts: list[np.ndarray] = []
    top_verts: list[np.ndarray] = []
    for m in range(k):
        _, _, n1, d1 = side_entries[m]
        _, _, n2, d2 = side_entries[(m + 1) % k]
        mat = np.array([[n1[0], n1[1]], [n2[0], n2[1]]], dtype=float)
        rhs_bot = np.array([d1 - n1[2] * (-dz), d2 - n2[2] * (-dz)], dtype=float)
        rhs_top = np.array([d1 - n1[2] * dz, d2 - n2[2] * dz], dtype=float)
        bot_verts.append(np.linalg.solve(mat, rhs_bot))
        top_verts.append(np.linalg.solve(mat, rhs_top))

    # Every vertex must satisfy all plane inequalities and every side plane must form a valid face.
    for v_xy in bot_verts:
        pt = np.array([v_xy[0], v_xy[1], -dz], dtype=float)
        if any(float(n_loc @ pt) > d_loc + tol for n_loc, d_loc in local_planes):
            return None
    for v_xy in top_verts:
        pt = np.array([v_xy[0], v_xy[1], dz], dtype=float)
        if any(float(n_loc @ pt) > d_loc + tol for n_loc, d_loc in local_planes):
            return None

    for m in range(k):
        prev = (m - 1) % k
        bot_edge = float(np.linalg.norm(bot_verts[m] - bot_verts[prev]))
        top_edge = float(np.linalg.norm(top_verts[m] - top_verts[prev]))
        if max(bot_edge, top_edge) <= tol:
            return None

    if k == 3:
        bot_verts.append(bot_verts[-1].copy())
        top_verts.append(top_verts[-1].copy())

    area_bot = _signed_area_2d(bot_verts)
    area_top = _signed_area_2d(top_verts)
    if area_bot > tol or area_top > tol or min(area_bot, area_top) >= -tol:
        return None

    distinct_xy = bot_verts[:k] + top_verts[:k]
    centroid_xy = sum(distinct_xy) / float(len(distinct_xy))
    cx, cy = float(centroid_xy[0]), float(centroid_xy[1])
    translation = origin_tmp + cx * R[:, 0] + cy * R[:, 1]

    shifted_bot = [v - centroid_xy for v in bot_verts]
    shifted_top = [v - centroid_xy for v in top_verts]

    def _clean(val: float) -> float:
        return 0.0 if abs(val) == 0.0 else float(val)

    attrs: dict[str, float] = {}
    for idx, v in enumerate(shifted_bot, start=1):
        attrs[f"v{idx}x"] = _clean(v[0])
        attrs[f"v{idx}y"] = _clean(v[1])
    for idx, v in enumerate(shifted_top, start=5):
        attrs[f"v{idx}x"] = _clean(v[0])
        attrs[f"v{idx}y"] = _clean(v[1])
    attrs["dz"] = _clean(dz)

    world_pts = np.vstack(
        [
            *(R @ np.array([v[0], v[1], -dz], dtype=float) + translation for v in shifted_bot),
            *(R @ np.array([v[0], v[1], dz], dtype=float) + translation for v in shifted_top),
        ]
    )
    bbox = _bbox_from_bounds(world_pts.min(axis=0), world_pts.max(axis=0))

    return RecognizedPrimitive(
        tag="arb8",
        attrs=attrs,
        translation=translation,
        rotation=R,
        bbox=bbox,
    )


def _recognize_arb8(planes: list[CanonPlane], curved: list[CanonSurface], tol: float) -> RecognizedPrimitive | None:
    """R6: 5 or 6 planes with an anti-parallel base pair forming a valid hexahedron or wedge."""
    if curved or len(planes) not in (5, 6):
        return None

    candidates: list[tuple[float, int, int]] = []
    n_planes = len(planes)
    for i in range(n_planes):
        for j in range(i + 1, n_planes):
            if float(np.linalg.norm(planes[i].normal + planes[j].normal)) <= tol:
                normal = planes[i].normal
                score = (abs(float(normal[2])), abs(float(normal[1])), abs(float(normal[0])))
                candidates.append((score[0] * 4.0 + score[1] * 2.0 + score[2], i, j))

    candidates.sort(reverse=True)
    for _, idx_a, idx_b in candidates:
        prim = _try_arb8_base_pair(planes, idx_a, idx_b, tol)
        if prim is not None:
            return prim
    return None


_RECOGNIZERS = (
    _recognize_box,
    _recognize_sphere,
    _recognize_tube,
    _recognize_cone,
    _recognize_torus,
    _recognize_arb8,
)


def recognize_and_primitive(
    and_vol: And | Volume | HalfVolume, tol: float = 1e-5
) -> RecognizedPrimitive | None:
    """Recognize an MCIO ``And``, ``Volume``, or ``HalfVolume`` as a native GDML primitive.

    Returns ``None`` if the expression is not an ``And`` or ``HalfVolume``,
    contains an ``Or`` or unsupported surface, or fails any geometric invariant
    for R1--R6.
    """
    node = and_vol.boolean if isinstance(and_vol, Volume) else and_vol

    if isinstance(node, HalfVolume):
        if isinstance(node.surface, Macrobody):
            return recognize_macrobody_primitive(node)
        operands: list[HalfVolume | And | Or] = [node]
        node = And(operands)
    elif not isinstance(node, And):
        return None

    if len(node.sub_booleans) == 1 and isinstance(node.sub_booleans[0], HalfVolume):
        sole = node.sub_booleans[0]
        if isinstance(sole.surface, Macrobody):
            return recognize_macrobody_primitive(sole)

    canon = _collect_canonical_from_boolean(node, tol=tol)
    if not canon:
        return None

    unique = deduplicate_canonical(canon, tol=tol)
    planes = [surf for surf in unique if isinstance(surf, CanonPlane)]
    curved = [surf for surf in unique if not isinstance(surf, CanonPlane)]

    for recognizer in _RECOGNIZERS:
        prim = recognizer(planes, curved, tol)
        if prim is not None:
            return prim
    return None
