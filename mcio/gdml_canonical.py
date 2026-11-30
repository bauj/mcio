"""Pure-NumPy canonical surface descriptors and transform math for GDML export.

Normalizes all 25 MCIO :mod:`mcio.surface` classes (and their associated
:class:`mcio.transform.Transform` objects) into world-frame canonical geometric
descriptors without importing ``OCP`` or ``cadquery``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .macrobody import Macrobody
from .surface import (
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
    Surface,
    ToriParralleltoXAxis,
    ToriParralleltoYAxis,
    ToriParralleltoZAxis,
    XPlane,
    YPlane,
    ZPlane,
)
from .transform import Transform
from .volume import HalfVolume


@dataclass
class CanonPlane:
    """Half-space bounded by a plane: ``normal @ x <= d`` with ``||normal|| == 1``."""

    normal: np.ndarray
    d: float


@dataclass
class CanonCylinder:
    """Infinite circular cylinder half-space."""

    origin: np.ndarray
    axis: np.ndarray
    radius: float
    inside: bool


@dataclass
class CanonCone:
    """Circular cone half-space (one-sided when ``sheet`` is +/-1, two-sided when ``None``)."""

    apex: np.ndarray
    axis: np.ndarray
    half_angle_rad: float
    sheet: int | None
    inside: bool


@dataclass
class CanonSphere:
    """Sphere half-space."""

    center: np.ndarray
    radius: float
    inside: bool


@dataclass
class CanonTorus:
    """Circular torus half-space."""

    center: np.ndarray
    axis: np.ndarray
    r_major: float
    r_minor: float
    inside: bool


@dataclass
class CanonEllipsoid:
    """Ellipsoid half-space with ``axes`` having 3x3 orthonormal columns in SO(3)."""

    center: np.ndarray
    axes: np.ndarray
    radii: np.ndarray
    inside: bool


@dataclass
class CanonEllipticCylinder:
    """Elliptic cylinder half-space with ``axes`` having 3x3 orthonormal columns in SO(3)."""

    origin: np.ndarray
    axes: np.ndarray
    rx: float
    ry: float
    inside: bool


CanonSurface = (
    CanonPlane
    | CanonCylinder
    | CanonCone
    | CanonSphere
    | CanonTorus
    | CanonEllipsoid
    | CanonEllipticCylinder
)


_CARTESIAN_AXIS_INDEX: dict[str, int] = {"x": 0, "y": 1, "z": 2}

_AXIS_PLANE_MAP: dict[type[Surface], tuple[int, str]] = {
    XPlane: (0, "x0"),
    YPlane: (1, "y0"),
    ZPlane: (2, "z0"),
}

_AXIS_SPHERE_MAP: dict[type[Surface], tuple[int, str] | None] = {
    SphereAtOrigin: None,
    SphereOnXAxis: (0, "x0"),
    SphereOnYAxis: (1, "y0"),
    SphereOnZAxis: (2, "z0"),
}

_CYLINDER_MAP: dict[type[Surface], tuple[int, tuple[str, ...]]] = {
    CylinderOnXAxis: (0, ()),
    CylinderOnYAxis: (1, ()),
    CylinderOnZAxis: (2, ()),
    CylinderParallelToXAxis: (0, ("y0", "z0")),
    CylinderParallelToYAxis: (1, ("x0", "z0")),
    CylinderParallelToZAxis: (2, ("x0", "y0")),
}

_CONE_MAP: dict[type[Surface], tuple[int, tuple[str, ...]]] = {
    ConeOnXAxis: (0, ("x0",)),
    ConeOnYAxis: (1, ("y0",)),
    ConeOnZAxis: (2, ("z0",)),
    ConeParallelToXAxis: (0, ("x0", "y0", "z0")),
    ConeParallelToYAxis: (1, ("x0", "y0", "z0")),
    ConeParallelToZAxis: (2, ("x0", "y0", "z0")),
}

_TORUS_MAP: dict[type[Surface], int] = {
    ToriParralleltoXAxis: 0,
    ToriParralleltoYAxis: 1,
    ToriParralleltoZAxis: 2,
}


def ensure_so3(matrix: np.ndarray) -> np.ndarray:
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


def _unit_axis(index: int) -> np.ndarray:
    """Return standard Cartesian unit basis vector for axis index 0, 1, or 2."""
    vec = np.zeros(3, dtype=float)
    vec[index] = 1.0
    return vec


def normalize(vec: np.ndarray) -> np.ndarray:
    """Return unit-length copy of ``vec``."""
    norm = float(np.linalg.norm(vec))
    return vec / norm


def axes_parallel(a: np.ndarray, b: np.ndarray, tol: float) -> bool:
    """Return True if unit vectors ``a`` and ``b`` are parallel up to sign."""
    return float(np.linalg.norm(np.cross(a, b))) <= tol


def point_line_dist(point: np.ndarray, origin: np.ndarray, axis: np.ndarray) -> float:
    """Perpendicular Euclidean distance from ``point`` to line ``(origin, axis)``."""
    diff = point - origin
    perp = diff - float(diff @ axis) * axis
    return float(np.linalg.norm(perp))


_ensure_so3 = ensure_so3
_normalize = normalize
_axes_parallel = axes_parallel
_point_line_dist = point_line_dist


def transform_to_rt(transform: Transform) -> tuple[np.ndarray, np.ndarray]:
    """Convert an MCNP :class:`Transform` into active local->world ``(R, t)``.

    Matches :meth:`Transform.ocp_transform` without importing ``OCP``:
    ``x_world = R @ x_local + t`` with ``R = rotation.T`` in ``SO(3)``.
    """
    rotation = np.array(transform.rotation_matrix, dtype=float)
    if transform.angle_type == "degrees":
        rotation = np.cos(np.radians(rotation))
    elif transform.angle_type != "cosine":
        raise ValueError("angle_type must be 'degrees' or 'cosine'")

    u, _, vt = np.linalg.svd(rotation)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0.0:
        raise ValueError(
            "Reflecting transforms (det(R) < 0) are not supported by GDML export."
        )

    lateral = np.array(transform.lateral, dtype=float)
    if transform.displacement_vector_at_origin:
        translation = -rotation.T @ lateral
    else:
        translation = lateral

    return rotation.T, translation


def _apply_rt(canon: CanonSurface, R: np.ndarray, t: np.ndarray) -> CanonSurface:
    """Transform a canonical surface from local coordinates to world coordinates."""
    if isinstance(canon, CanonPlane):
        n_world = _normalize(R @ canon.normal)
        d_world = float(canon.d + n_world @ t)
        return CanonPlane(normal=n_world, d=d_world)
    if isinstance(canon, CanonSphere):
        return CanonSphere(
            center=R @ canon.center + t, radius=canon.radius, inside=canon.inside
        )
    if isinstance(canon, CanonCylinder):
        return CanonCylinder(
            origin=R @ canon.origin + t,
            axis=_normalize(R @ canon.axis),
            radius=canon.radius,
            inside=canon.inside,
        )
    if isinstance(canon, CanonCone):
        return CanonCone(
            apex=R @ canon.apex + t,
            axis=_normalize(R @ canon.axis),
            half_angle_rad=canon.half_angle_rad,
            sheet=canon.sheet,
            inside=canon.inside,
        )
    if isinstance(canon, CanonTorus):
        return CanonTorus(
            center=R @ canon.center + t,
            axis=_normalize(R @ canon.axis),
            r_major=canon.r_major,
            r_minor=canon.r_minor,
            inside=canon.inside,
        )
    if isinstance(canon, CanonEllipsoid):
        return CanonEllipsoid(
            center=R @ canon.center + t,
            axes=R @ canon.axes,
            radii=canon.radii.copy(),
            inside=canon.inside,
        )
    if isinstance(canon, CanonEllipticCylinder):
        return CanonEllipticCylinder(
            origin=R @ canon.origin + t,
            axes=R @ canon.axes,
            rx=canon.rx,
            ry=canon.ry,
            inside=canon.inside,
        )
    raise TypeError(f"Unsupported canonical surface type: {type(canon).__name__}")


def _general_quadratic_to_canonical(
    s: GeneralQuadratic, direction: str
) -> CanonSurface:
    """Convert a :class:`GeneralQuadratic` half-space into a canonical descriptor."""
    quadratic = np.array(
        [
            [s.a, s.d / 2.0, s.f / 2.0],
            [s.d / 2.0, s.b, s.e / 2.0],
            [s.f / 2.0, s.e / 2.0, s.c],
        ],
        dtype=float,
    )
    linear_half = np.array([s.g, s.h, s.j], dtype=float) / 2.0
    constant = float(s.k)

    eigenvalues, eigenvectors = np.linalg.eigh(quadratic)
    scale = float(np.abs(eigenvalues).max())
    if scale < 1e-12:
        raise ValueError(
            "general quadratic has zero quadratic part, which is not supported"
        )

    zero = np.abs(eigenvalues) < 1e-5 * scale
    eigenvalues = np.where(zero, 0.0, eigenvalues)
    quadratic = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T

    centre = -np.linalg.pinv(quadratic) @ linear_half
    reduced_constant = constant + float(linear_half @ centre)

    if zero.sum() == 1 and abs(
        float(linear_half @ eigenvectors[:, zero][:, 0])
    ) > 1e-5 * max(1.0, float(np.abs(linear_half).max())):
        raise ValueError("general quadratic is a paraboloid, which is not supported")
    if zero.sum() > 1:
        raise ValueError(
            "general quadratic with more than one zero eigenvalue is not supported"
        )

    positive = eigenvalues > 0

    if zero.sum() == 1:
        axis_index = int(np.argmax(zero))
        others = [i for i in range(3) if i != axis_index]
        if positive[others[0]] != positive[others[1]]:
            raise ValueError(
                "general quadratic is a hyperbolic cylinder, which is not supported"
            )
        sign = 1.0 if positive[others[0]] else -1.0
        if reduced_constant * sign >= 0.0:
            raise ValueError("general quadratic cylinder has no real surface")
        r1 = math.sqrt(-reduced_constant / eigenvalues[others[0]])
        r2 = math.sqrt(-reduced_constant / eigenvalues[others[1]])
        inside = (direction == "-") if sign > 0 else (direction == "+")
        if abs(r1 - r2) <= 1e-5 * max(r1, r2):
            return CanonCylinder(
                origin=centre,
                axis=_normalize(eigenvectors[:, axis_index]),
                radius=0.5 * (r1 + r2),
                inside=inside,
            )
        axes = _ensure_so3(
            np.column_stack(
                [
                    eigenvectors[:, others[0]],
                    eigenvectors[:, others[1]],
                    eigenvectors[:, axis_index],
                ]
            )
        )
        return CanonEllipticCylinder(
            origin=centre,
            axes=axes,
            rx=r1,
            ry=r2,
            inside=inside,
        )

    if positive.all() or (~positive).all():
        sign = 1.0 if positive[0] else -1.0
        if reduced_constant * sign >= 0.0:
            raise ValueError("general quadratic ellipsoid has no real surface")
        radii = np.sqrt(-reduced_constant / eigenvalues)
        inside = (direction == "-") if sign > 0 else (direction == "+")
        if float(radii.max() - radii.min()) <= 1e-5 * float(radii.max()):
            return CanonSphere(center=centre, radius=float(radii.mean()), inside=inside)
        axes = _ensure_so3(eigenvectors)
        return CanonEllipsoid(center=centre, axes=axes, radii=radii, inside=inside)

    if abs(reduced_constant) > 1e-5 * max(1.0, scale * float(centre @ centre)):
        raise ValueError("general quadratic is a hyperboloid, which is not supported")
    odd = int(np.argmax(positive)) if positive.sum() == 1 else int(np.argmax(~positive))
    others = [i for i in range(3) if i != odd]
    tan_1 = math.sqrt(abs(eigenvalues[odd]) / abs(eigenvalues[others[0]]))
    tan_2 = math.sqrt(abs(eigenvalues[odd]) / abs(eigenvalues[others[1]]))
    if abs(tan_1 - tan_2) > 1e-5 * max(tan_1, tan_2):
        raise ValueError(
            "general quadratic is an elliptic cone, which is not supported"
        )
    inside_is_negative = bool(positive[others[0]])
    inside = (direction == "-") if inside_is_negative else (direction == "+")
    return CanonCone(
        apex=centre,
        axis=_normalize(eigenvectors[:, odd]),
        half_angle_rad=math.atan(0.5 * (tan_1 + tan_2)),
        sheet=None,
        inside=inside,
    )


def _local_surface_to_canonical(s: Surface, direction: str) -> CanonSurface:
    """Convert an untransformed MCIO :class:`Surface` + direction to local canonical form."""
    if isinstance(s, Macrobody):
        raise TypeError(
            f"Macrobody {type(s).__name__} must be expanded before canonicalizing"
        )

    stype = type(s)
    inside = direction == "-"

    if isinstance(s, Plane):
        normal = np.array([s.a, s.b, s.c], dtype=float)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-12:
            raise ValueError(
                "Invalid plane equation: coefficients A, B, and C cannot all be zero."
            )
        n_unit = normal / norm
        d_unit = float(s.d) / norm
        return (
            CanonPlane(normal=n_unit, d=d_unit)
            if inside
            else CanonPlane(normal=-n_unit, d=-d_unit)
        )

    if stype in _AXIS_PLANE_MAP:
        axis_idx, attr = _AXIS_PLANE_MAP[stype]
        coord = float(getattr(s, attr))
        normal = _unit_axis(axis_idx)
        return (
            CanonPlane(normal=normal, d=coord)
            if inside
            else CanonPlane(normal=-normal, d=-coord)
        )

    if isinstance(s, Sphere):
        return CanonSphere(
            center=np.array([s.x0, s.y0, s.z0], dtype=float),
            radius=float(s.radius),
            inside=inside,
        )

    if stype in _AXIS_SPHERE_MAP:
        spec = _AXIS_SPHERE_MAP[stype]
        center = np.zeros(3, dtype=float)
        if spec is not None:
            axis_idx, attr = spec
            center[axis_idx] = float(getattr(s, attr))
        return CanonSphere(center=center, radius=float(s.radius), inside=inside)

    if stype in _CYLINDER_MAP:
        axis_idx, attrs = _CYLINDER_MAP[stype]
        origin = np.zeros(3, dtype=float)
        for attr in attrs:
            origin[_CARTESIAN_AXIS_INDEX[attr[0]]] = float(getattr(s, attr))
        return CanonCylinder(
            origin=origin,
            axis=_unit_axis(axis_idx),
            radius=float(s.radius),
            inside=inside,
        )

    if stype in _CONE_MAP:
        axis_idx, attrs = _CONE_MAP[stype]
        if s.t_sq < 0.0:
            raise ValueError(f"Cone t_sq must be non-negative, got {s.t_sq}")
        sheet_val = int(s.sheet)
        if sheet_val not in (-1, 0, 1):
            raise ValueError(f"Cone sheet must be -1, 0, or 1, got {s.sheet}")
        apex = np.zeros(3, dtype=float)
        for attr in attrs:
            apex[_CARTESIAN_AXIS_INDEX[attr[0]]] = float(getattr(s, attr))
        return CanonCone(
            apex=apex,
            axis=_unit_axis(axis_idx),
            half_angle_rad=math.atan(math.sqrt(float(s.t_sq))),
            sheet=None if sheet_val == 0 else sheet_val,
            inside=inside,
        )

    if stype in _TORUS_MAP:
        axis_idx = _TORUS_MAP[stype]
        r_major = float(s.a)
        b_val, c_val = float(s.b), float(s.c)
        if abs(b_val - c_val) > 1e-6 * max(1.0, abs(b_val), abs(c_val)):
            raise ValueError(
                f"Non-circular elliptical torus (b={b_val}, c={c_val}) is not supported"
            )
        r_minor = 0.5 * (b_val + c_val)
        if r_major <= 0.0 or r_minor <= 0.0 or r_minor >= r_major:
            raise ValueError(
                f"degenerate torus (r_major={r_major}, r_minor={r_minor}) is not supported"
            )
        return CanonTorus(
            center=np.array([s.x0, s.y0, s.z0], dtype=float),
            axis=_unit_axis(axis_idx),
            r_major=r_major,
            r_minor=r_minor,
            inside=inside,
        )

    if isinstance(s, GeneralQuadratic):
        return _general_quadratic_to_canonical(s, direction)

    raise ValueError(f"Unsupported surface type: {type(s).__name__}")


def half_volume_to_canonical(hv: HalfVolume) -> CanonSurface:
    """Convert an MCIO :class:`HalfVolume` into a world-frame canonical descriptor."""
    if hv.direction not in ("+", "-"):
        raise ValueError(f"Invalid half-volume direction: {hv.direction!r}")

    canon = _local_surface_to_canonical(hv.surface, hv.direction)
    if hv.surface.transform is not None:
        R, t = transform_to_rt(hv.surface.transform)
        canon = _apply_rt(canon, R, t)
    return canon


def _canonical_equal(a: CanonSurface, b: CanonSurface, tol: float) -> bool:
    """Check whether two canonical descriptors represent the same half-space within ``tol``."""
    if type(a) is not type(b):
        return False

    if isinstance(a, CanonPlane) and isinstance(b, CanonPlane):
        return (
            float(np.linalg.norm(a.normal - b.normal)) <= tol and abs(a.d - b.d) <= tol
        )

    if isinstance(a, CanonSphere) and isinstance(b, CanonSphere):
        return (
            a.inside == b.inside
            and float(np.linalg.norm(a.center - b.center)) <= tol
            and abs(a.radius - b.radius) <= tol
        )

    if isinstance(a, CanonCylinder) and isinstance(b, CanonCylinder):
        return (
            a.inside == b.inside
            and abs(a.radius - b.radius) <= tol
            and _axes_parallel(a.axis, b.axis, tol)
            and _point_line_dist(b.origin, a.origin, a.axis) <= tol
        )

    if isinstance(a, CanonCone) and isinstance(b, CanonCone):
        if (
            a.inside != b.inside
            or float(np.linalg.norm(a.apex - b.apex)) > tol
            or abs(a.half_angle_rad - b.half_angle_rad) > tol
        ):
            return False
        if a.sheet is None and b.sheet is None:
            return _axes_parallel(a.axis, b.axis, tol)
        if a.sheet is not None and b.sheet is not None:
            return float(np.linalg.norm(a.sheet * a.axis - b.sheet * b.axis)) <= tol
        return False

    if isinstance(a, CanonTorus) and isinstance(b, CanonTorus):
        return (
            a.inside == b.inside
            and float(np.linalg.norm(a.center - b.center)) <= tol
            and abs(a.r_major - b.r_major) <= tol
            and abs(a.r_minor - b.r_minor) <= tol
            and _axes_parallel(a.axis, b.axis, tol)
        )

    if isinstance(a, CanonEllipsoid) and isinstance(b, CanonEllipsoid):
        if a.inside != b.inside or float(np.linalg.norm(a.center - b.center)) > tol:
            return False
        # Compare axes @ diag(radii) @ axes.T, which is invariant to axis permutation/sign flips.
        shape_a = (a.axes * a.radii) @ a.axes.T
        shape_b = (b.axes * b.radii) @ b.axes.T
        return float(np.max(np.abs(shape_a - shape_b))) <= tol

    if isinstance(a, CanonEllipticCylinder) and isinstance(b, CanonEllipticCylinder):
        if a.inside != b.inside:
            return False
        axis_a = a.axes[:, 2]
        axis_b = b.axes[:, 2]
        if not _axes_parallel(axis_a, axis_b, tol):
            return False
        if _point_line_dist(b.origin, a.origin, axis_a) > tol:
            return False
        shape_a = (a.axes[:, :2] * np.array([a.rx, a.ry])) @ a.axes[:, :2].T
        shape_b = (b.axes[:, :2] * np.array([b.rx, b.ry])) @ b.axes[:, :2].T
        return float(np.max(np.abs(shape_a - shape_b))) <= tol

    return False


def deduplicate_canonical(
    surfaces: list[CanonSurface], tol: float = 1e-6
) -> list[CanonSurface]:
    """Remove duplicate canonical half-spaces within ``tol``, preserving first-seen order."""
    unique: list[CanonSurface] = []
    for surf in surfaces:
        if not any(_canonical_equal(surf, seen, tol) for seen in unique):
            unique.append(surf)
    return unique
