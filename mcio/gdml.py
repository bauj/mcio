"""OCP-free GDML exporter for MCIO models.

Converts MCIO CSG volumes, macrobodies, materials, and cell placements into
GDML 2.0/3.x XML compatible with SHAPER ``ExchangePlugin_ImportCSG``, Geant4,
and ROOT without importing ``OCP`` or ``cadquery``.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .data import ATOMIC_NUMBER, ELEMENT_FROM_ISOTOPE, RELATIVE_ATOMIC_MASS
from .gdml_canonical import (
    CanonCone,
    CanonCylinder,
    CanonEllipsoid,
    CanonEllipticCylinder,
    CanonPlane,
    CanonSphere,
    CanonSurface,
    CanonTorus,
    deduplicate_canonical,
    half_volume_to_canonical,
    transform_to_rt,
)
from .gdml_primitives import (
    RecognizedPrimitive,
    _bbox_from_bounds,
    _box_bbox,
    _ensure_so3,
    _normalize,
    _orthonormal_basis_from_z,
    _torus_bbox,
    _tube_cone_bbox,
    recognize_and_primitive,
    recognize_macrobody_primitive,
)
from .geometric import BoundingBox
from .macrobody import Macrobody
from .utils import check_folder_exists_for_file_path
from .volume import And, HalfVolume, Or, Volume
from .xml import XMLTag

if TYPE_CHECKING:
    from .cell import Cell
    from .material import Material
    from .model import Model


_DEFAULT_CLIP_BBOX = BoundingBox(-1000.0, 1000.0, -1000.0, 1000.0, -1000.0, 1000.0)
_DEFAULT_EMPTY_WORLD_SIZE = 100.0
_ANGLE_ATTR_NAMES = frozenset({"startphi", "deltaphi", "starttheta", "deltatheta"})
_POS_ZERO_TOL = 1e-11
_ROT_ZERO_TOL = 1e-9
_GIMBAL_COS_TOL = 1e-8
_CANON_DEDUP_TOL = 1e-6

_GDML_ROOT_ATTRS = {
    "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
    "xsi:noNamespaceSchemaLocation": (
        "http://service-spi.web.cern.ch/service-spi/app/releases/GDML/schema/gdml.xsd"
    ),
}


@dataclass
class PlacedSolid:
    """Intermediate GDML solid reference with world-space active placement.

    Attributes
    ----------
    solid_name : str
        Name of an already-emitted ``<solids>`` element in its own local frame.
    translation : np.ndarray
        Shape ``(3,)`` world-space translation of the local origin (model units).
    rotation : np.ndarray
        Shape ``(3, 3)`` active local-to-world rotation matrix in ``SO(3)``.
    bbox : BoundingBox
        Conservative world-space axis-aligned bounding box (model units).
    """

    solid_name: str
    translation: np.ndarray
    rotation: np.ndarray
    bbox: BoundingBox


def _fmt(value: float) -> str:
    """Format a float cleanly with ``-0.0`` normalized to ``0``."""
    val = float(value)
    if val == 0.0:
        val = 0.0
    text = f"{val:.12g}"
    return "0" if text == "-0" else text


def sanitize_gdml_name(name: str) -> str:
    """Convert an arbitrary string into a valid GDML XML NCName.

    Replaces characters outside ``[A-Za-z0-9_.-]`` with ``'_'`` and prepends
    ``'_'`` if the resulting name does not begin with ``[A-Za-z_]``.
    """
    if not name:
        return "unnamed"
    cleaned = re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))
    if not cleaned:
        return "unnamed"
    if not re.match(r"[A-Za-z_]", cleaned[0]):
        cleaned = f"_{cleaned}"
    return cleaned


def matrix_to_gdml_euler_deg(
    R: np.ndarray,
    *,
    passive: bool = False,
) -> tuple[float, float, float]:
    """Decompose an ``SO(3)`` matrix into GDML ``(rx, ry, rz)`` angles in degrees.

    When ``passive=False`` (boolean operand placement), solves
    ``Rz(rz) @ Ry(ry) @ Rx(rx) == R``.
    When ``passive=True`` (``<physvol>`` placement), decomposes ``R.T`` so that
    ``Rx(-rx) @ Ry(-ry) @ Rz(-rz) == R``.
    """
    mat = np.asarray(R, dtype=float)
    if mat.shape != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix, got shape {mat.shape}")
    m = mat.T if passive else mat

    cos_y = 0.5 * (
        math.hypot(float(m[0, 0]), float(m[1, 0]))
        + math.hypot(float(m[2, 1]), float(m[2, 2]))
    )
    if cos_y <= _GIMBAL_COS_TOL:
        if float(m[2, 0]) < 0.0:
            ry = 90.0
            rx = math.degrees(math.atan2(float(m[0, 1]), float(m[1, 1])))
        else:
            ry = -90.0
            rx = math.degrees(math.atan2(-float(m[0, 1]), float(m[1, 1])))
        rz = 0.0
    else:
        rx = math.degrees(math.atan2(float(m[2, 1]), float(m[2, 2])))
        ry = math.degrees(math.atan2(-float(m[2, 0]), cos_y))
        rz = math.degrees(math.atan2(float(m[1, 0]), float(m[0, 0])))

    return tuple(0.0 if v == 0.0 else float(v) for v in (rx, ry, rz))  # type: ignore[return-value]


def _pad_bbox(bbox: BoundingBox) -> BoundingBox:
    """Expand ``bbox`` on every face by ``max(0.01 * max_extent, 1e-3)``."""
    max_extent = max(bbox.x_length, bbox.y_length, bbox.z_length, 0.0)
    pad = max(0.01 * max_extent, 1e-3)
    return bbox + pad


def _bbox_union(a: BoundingBox, b: BoundingBox) -> BoundingBox:
    """Return the bounding box enclosing both ``a`` and ``b``."""
    return BoundingBox(
        min(a.x_min, b.x_min),
        max(a.x_max, b.x_max),
        min(a.y_min, b.y_min),
        max(a.y_max, b.y_max),
        min(a.z_min, b.z_min),
        max(a.z_max, b.z_max),
    )


def _bbox_intersection(a: BoundingBox, b: BoundingBox) -> BoundingBox:
    """Return the intersection of ``a`` and ``b``, falling back to ``a`` if disjoint."""
    x_min, x_max = max(a.x_min, b.x_min), min(a.x_max, b.x_max)
    y_min, y_max = max(a.y_min, b.y_min), min(a.y_max, b.y_max)
    z_min, z_max = max(a.z_min, b.z_min), min(a.z_max, b.z_max)
    if x_min <= x_max and y_min <= y_max and z_min <= z_max:
        return BoundingBox(x_min, x_max, y_min, y_max, z_min, z_max)
    return a


def _transform_bbox(bbox: BoundingBox, R: np.ndarray, t: np.ndarray) -> BoundingBox:
    """Return the conservative world-space AABB of ``bbox`` under ``R @ x + t``."""
    center = np.array(bbox.centre, dtype=float)
    half = 0.5 * np.array([bbox.x_length, bbox.y_length, bbox.z_length], dtype=float)
    new_center = R @ center + t
    new_half = np.abs(R) @ half
    return _bbox_from_bounds(new_center - new_half, new_center + new_half)


def _ellipsoid_bbox(center: np.ndarray, R: np.ndarray, radii: np.ndarray) -> BoundingBox:
    """Exact world-space AABB of an oriented ellipsoid."""
    half = np.sqrt(np.sum((R * radii) ** 2, axis=1))
    return _bbox_from_bounds(center - half, center + half)


def _eltube_bbox(
    center: np.ndarray,
    R: np.ndarray,
    rx: float,
    ry: float,
    half_len: float,
) -> BoundingBox:
    """Exact world-space AABB of an oriented finite elliptic cylinder."""
    half = np.sqrt((R[:, 0] * rx) ** 2 + (R[:, 1] * ry) ** 2) + np.abs(R[:, 2]) * half_len
    return _bbox_from_bounds(center - half, center + half)


def _flatten_and_operands(node: And) -> list[Any]:
    """Flatten nested ``And`` nodes into a single operand list."""
    out: list[Any] = []
    for sub in node.sub_booleans:
        if isinstance(sub, And):
            out.extend(_flatten_and_operands(sub))
        else:
            out.append(sub)
    return out


def _is_void_cell(cell: Cell) -> bool:
    """Return True if ``cell`` is an explicit void cell (name starts with 'void' and no material)."""
    return (
        cell.material is None
        and cell.name is not None
        and str(cell.name).lower().startswith("void")
    )


class GDMLExporter:
    """Assemble a GDML document from an MCIO :class:`~mcio.model.Model`.

    Parameters
    ----------
    model : Model
        Source MCIO model.
    bbox : BoundingBox, optional
        Fallback clipping bounding box for unbounded half-spaces when no entry
        in ``volume_bboxes`` applies, by default None (``[-1000, 1000]^3``).
    volume_bboxes : dict[int, BoundingBox], optional
        Per-node clipping bounding boxes keyed by ``id(volume)``, by default None.
    lunit : str, optional
        GDML length unit attribute, by default ``"cm"``.
    aunit : str, optional
        GDML angle unit attribute (``"deg"`` or ``"rad"``), by default ``"deg"``.
    scale : float, optional
        Scale factor applied to all length attributes and translations, by default ``1.0``.
    world_margin : float, optional
        Fractional margin added around placed solids for the world box, by default ``0.05``.
    include_void_cells : bool, optional
        Whether to keep non-graveyard cells named ``void*`` with ``material is None``,
        by default False.
    """

    def __init__(
        self,
        model: Model,
        *,
        bbox: BoundingBox | None = None,
        volume_bboxes: dict[int, BoundingBox] | None = None,
        lunit: str = "cm",
        aunit: str = "deg",
        scale: float = 1.0,
        world_margin: float = 0.05,
        include_void_cells: bool = False,
    ) -> None:
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"scale must be finite and positive, got {scale}")
        if aunit not in ("deg", "rad"):
            raise ValueError(f"Unsupported aunit {aunit!r}; expected 'deg' or 'rad'")
        if not math.isfinite(world_margin) or world_margin < 0.0:
            raise ValueError(
                f"world_margin must be finite and non-negative, got {world_margin}"
            )

        self.model = model
        self.bbox = bbox
        self.volume_bboxes = volume_bboxes or {}
        self.lunit = lunit
        self.aunit = aunit
        self.scale = float(scale)
        self.world_margin = float(world_margin)
        self.include_void_cells = include_void_cells
        self._ang_scale = 1.0 if aunit == "deg" else math.pi / 180.0

    def _reset_state(self) -> None:
        """Reset per-export XML accumulators and ID registries."""
        self._used_names: set[str] = {"world", "Default", "Vacuum"}
        self._pos_cache: dict[tuple[str, str, str], str] = {}
        self._rot_cache: dict[tuple[str, str, str], str] = {}
        self._pos_tags: list[XMLTag] = []
        self._rot_tags: list[XMLTag] = []
        self._solid_tags: list[XMLTag] = []
        self._mat_name_by_id: dict[int, str] = {}
        self._mat_name_by_hash: dict[str, str] = {}

    def _alloc_name(self, base: str) -> str:
        """Sanitize ``base`` to a valid NCName and guarantee global ``xs:ID`` uniqueness."""
        clean = sanitize_gdml_name(base)
        if clean not in self._used_names:
            self._used_names.add(clean)
            return clean
        idx = 2
        while f"{clean}_{idx}" in self._used_names:
            idx += 1
        unique = f"{clean}_{idx}"
        self._used_names.add(unique)
        return unique

    def _register_define(
        self,
        values: tuple[float, float, float],
        zero_tol: float,
        unit: str,
        tag_name: str,
        prefix: str,
        cache: dict[tuple[str, str, str], str],
        tags: list[XMLTag],
    ) -> str | None:
        """Register a deduplicated 3-vector ``<define>`` tag; return None if near zero."""
        cleaned = tuple(0.0 if abs(float(v)) <= zero_tol else float(v) for v in values)
        key = (_fmt(cleaned[0]), _fmt(cleaned[1]), _fmt(cleaned[2]))
        if key == ("0", "0", "0"):
            return None
        if key in cache:
            return cache[key]
        name = self._alloc_name(f"{prefix}_{len(tags)}")
        cache[key] = name
        tags.append(
            XMLTag(
                tag_name,
                attributes={
                    "name": name,
                    "x": key[0],
                    "y": key[1],
                    "z": key[2],
                    "unit": unit,
                },
            )
        )
        return name

    def _register_position(self, translation_model: np.ndarray) -> str | None:
        """Register a scaled ``<position>`` in ``<define>``; return None if near zero."""
        scaled = np.asarray(translation_model, dtype=float) * self.scale
        return self._register_define(
            (float(scaled[0]), float(scaled[1]), float(scaled[2])),
            _POS_ZERO_TOL,
            self.lunit,
            "position",
            "pos",
            self._pos_cache,
            self._pos_tags,
        )

    def _register_rotation(self, R: np.ndarray, *, passive: bool = False) -> str | None:
        """Register a ``<rotation>`` in ``<define>``; return None if near identity."""
        angles_deg = matrix_to_gdml_euler_deg(R, passive=passive)
        angles_out = tuple(
            (0.0 if abs(ang) <= _ROT_ZERO_TOL else ang) * self._ang_scale
            for ang in angles_deg
        )
        return self._register_define(
            (angles_out[0], angles_out[1], angles_out[2]),
            _ROT_ZERO_TOL * self._ang_scale,
            self.aunit,
            "rotation",
            "rot",
            self._rot_cache,
            self._rot_tags,
        )

    def _emit_recognized_primitive(
        self,
        prim: RecognizedPrimitive,
        name_hint: str,
    ) -> PlacedSolid:
        """Emit a ``<solids>`` entry for a :class:`RecognizedPrimitive`."""
        solid_name = self._emit_primitive_tag(
            prim.tag, prim.attrs, f"{name_hint}_{prim.tag}"
        )
        return PlacedSolid(
            solid_name=solid_name,
            translation=prim.translation.copy(),
            rotation=prim.rotation.copy(),
            bbox=prim.bbox,
        )

    def _emit_primitive_tag(
        self,
        tag: str,
        attrs: dict[str, float],
        name_hint: str,
    ) -> str:
        """Emit a native GDML solid element into ``<solids>`` and return its ID."""
        solid_name = self._alloc_name(name_hint)
        xml_attrs: dict[str, str] = {"name": solid_name}
        for key, value in attrs.items():
            if key in _ANGLE_ATTR_NAMES:
                xml_attrs[key] = _fmt(value * self._ang_scale)
            else:
                xml_attrs[key] = _fmt(value * self.scale)
        xml_attrs["lunit"] = self.lunit
        if tag in ("sphere", "tube", "cone", "torus"):
            xml_attrs["aunit"] = self.aunit
        self._solid_tags.append(XMLTag(tag, attributes=xml_attrs))
        return solid_name

    def _emit_clip_box(self, clip_box: BoundingBox, name_hint: str) -> PlacedSolid:
        """Emit a ``<box>`` covering ``clip_box`` centered at ``clip_box.centre``."""
        solid_name = self._emit_primitive_tag(
            "box",
            {
                "x": clip_box.x_length,
                "y": clip_box.y_length,
                "z": clip_box.z_length,
            },
            name_hint,
        )
        return PlacedSolid(
            solid_name=solid_name,
            translation=np.array(clip_box.centre, dtype=float),
            rotation=np.eye(3, dtype=float),
            bbox=clip_box,
        )

    def _append_placement_refs(
        self,
        parent: XMLTag,
        translation_model: np.ndarray,
        rotation: np.ndarray,
        *,
        passive: bool,
    ) -> None:
        """Append non-identity ``<positionref>`` and ``<rotationref>`` children."""
        pos_ref = self._register_position(translation_model)
        rot_ref = self._register_rotation(rotation, passive=passive)
        if pos_ref is not None:
            parent.add_child(XMLTag("positionref", attributes={"ref": pos_ref}))
        if rot_ref is not None:
            parent.add_child(XMLTag("rotationref", attributes={"ref": rot_ref}))

    def _emit_boolean(
        self,
        op: str,
        first: PlacedSolid,
        second: PlacedSolid,
        name_hint: str,
    ) -> PlacedSolid:
        """Combine two placed solids with relative placement on ``<second>``."""
        R_rel = first.rotation.T @ second.rotation
        t_rel = first.rotation.T @ (second.translation - first.translation)

        solid_name = self._alloc_name(name_hint)
        bool_tag = XMLTag(op, attributes={"name": solid_name})
        bool_tag.add_child(XMLTag("first", attributes={"ref": first.solid_name}))
        bool_tag.add_child(XMLTag("second", attributes={"ref": second.solid_name}))
        self._append_placement_refs(bool_tag, t_rel, R_rel, passive=False)
        self._solid_tags.append(bool_tag)

        if op == "union":
            bbox = _bbox_union(first.bbox, second.bbox)
        elif op == "intersection":
            bbox = _bbox_intersection(first.bbox, second.bbox)
        elif op == "subtraction":
            bbox = first.bbox
        else:
            raise ValueError(f"Unsupported boolean operation: {op!r}")

        return PlacedSolid(
            solid_name=solid_name,
            translation=first.translation.copy(),
            rotation=first.rotation.copy(),
            bbox=bbox,
        )

    def _emit_balanced_union(
        self,
        items: list[PlacedSolid],
        name_hint: str,
    ) -> PlacedSolid:
        """Fold ``items`` using a balanced binary tree of ``<union>`` solids."""
        if not items:
            raise ValueError("Cannot build union of zero solids")
        if len(items) == 1:
            return items[0]
        mid = len(items) // 2
        left = self._emit_balanced_union(items[:mid], name_hint)
        right = self._emit_balanced_union(items[mid:], name_hint)
        return self._emit_boolean("union", left, right, f"{name_hint}_union")

    def _emit_cone_canonical(
        self,
        canon: CanonCone,
        c_box: np.ndarray,
        half_diag: float,
        name_hint: str,
    ) -> PlacedSolid:
        """Emit one nappe (or a union of both nappes) for a ``CanonCone``."""
        if canon.half_angle_rad <= 0.0 or canon.half_angle_rad >= 0.5 * math.pi:
            raise ValueError(
                f"Cone half-angle must lie in (0, pi/2), got {canon.half_angle_rad}"
            )
        axis = _normalize(canon.axis)
        reach = max(1.01 * (float(np.linalg.norm(c_box - canon.apex)) + half_diag), 1e-3)
        r_end = reach * math.tan(canon.half_angle_rad)
        signs = [float(canon.sheet)] if canon.sheet is not None else [1.0, -1.0]
        nappes: list[PlacedSolid] = []
        for sign in signs:
            ez_nappe = sign * axis
            R_nappe = _orthonormal_basis_from_z(ez_nappe)
            center_nappe = canon.apex + 0.5 * reach * ez_nappe
            solid_name = self._emit_primitive_tag(
                "cone",
                {
                    "rmin1": 0.0,
                    "rmax1": 0.0,
                    "rmin2": 0.0,
                    "rmax2": r_end,
                    "z": reach,
                    "startphi": 0.0,
                    "deltaphi": 360.0,
                },
                f"{name_hint}_cone",
            )
            nappes.append(
                PlacedSolid(
                    solid_name=solid_name,
                    translation=center_nappe,
                    rotation=R_nappe,
                    bbox=_tube_cone_bbox(center_nappe, ez_nappe, reach, 0.0, r_end),
                )
            )
        return (
            nappes[0]
            if len(nappes) == 1
            else self._emit_balanced_union(nappes, name_hint)
        )

    def _emit_canonical_primitive(
        self,
        canon: CanonSurface,
        padded_bbox: BoundingBox,
        name_hint: str,
    ) -> PlacedSolid:
        """Emit a finite GDML primitive (or union of two cone nappes) for ``canon``."""
        c_box = np.array(padded_bbox.centre, dtype=float)
        diag = math.sqrt(
            padded_bbox.x_length**2 + padded_bbox.y_length**2 + padded_bbox.z_length**2
        )
        half_diag = 0.5 * diag

        if isinstance(canon, CanonPlane):
            n = _normalize(canon.normal)
            dist_to_plane = canon.d - float(n @ c_box)
            p_proj = c_box + dist_to_plane * n
            depth = (
                diag
                if dist_to_plane <= half_diag
                else dist_to_plane + half_diag + max(0.01 * diag, 1e-3)
            )
            center = p_proj - 0.5 * depth * n
            R = _orthonormal_basis_from_z(n)
            solid_name = self._emit_primitive_tag(
                "box",
                {"x": 2.0 * diag, "y": 2.0 * diag, "z": depth},
                f"{name_hint}_plane",
            )
            return PlacedSolid(
                solid_name=solid_name,
                translation=center,
                rotation=R,
                bbox=_box_bbox(center, R, 2.0 * diag, 2.0 * diag, depth),
            )

        if isinstance(canon, CanonSphere):
            if canon.radius <= 0.0:
                raise ValueError(f"Sphere radius must be positive, got {canon.radius}")
            r = float(canon.radius)
            solid_name = self._emit_primitive_tag(
                "sphere",
                {
                    "rmin": 0.0,
                    "rmax": r,
                    "startphi": 0.0,
                    "deltaphi": 360.0,
                    "starttheta": 0.0,
                    "deltatheta": 180.0,
                },
                f"{name_hint}_sphere",
            )
            center = canon.center.copy()
            return PlacedSolid(
                solid_name=solid_name,
                translation=center,
                rotation=np.eye(3, dtype=float),
                bbox=_bbox_from_bounds(center - r, center + r),
            )

        if isinstance(canon, CanonCylinder):
            if canon.radius <= 0.0:
                raise ValueError(f"Cylinder radius must be positive, got {canon.radius}")
            ez = _normalize(canon.axis)
            center = canon.origin + float((c_box - canon.origin) @ ez) * ez
            reach = max(1.01 * half_diag, 1e-3)
            length = 2.0 * reach
            r = float(canon.radius)
            R = _orthonormal_basis_from_z(ez)
            solid_name = self._emit_primitive_tag(
                "tube",
                {
                    "rmin": 0.0,
                    "rmax": r,
                    "z": length,
                    "startphi": 0.0,
                    "deltaphi": 360.0,
                },
                f"{name_hint}_tube",
            )
            return PlacedSolid(
                solid_name=solid_name,
                translation=center,
                rotation=R,
                bbox=_tube_cone_bbox(center, ez, length, r, r),
            )

        if isinstance(canon, CanonCone):
            return self._emit_cone_canonical(canon, c_box, half_diag, name_hint)

        if isinstance(canon, CanonTorus):
            ez = _normalize(canon.axis)
            R = _orthonormal_basis_from_z(ez)
            center = canon.center.copy()
            solid_name = self._emit_primitive_tag(
                "torus",
                {
                    "rmin": 0.0,
                    "rmax": float(canon.r_minor),
                    "rtor": float(canon.r_major),
                    "startphi": 0.0,
                    "deltaphi": 360.0,
                },
                f"{name_hint}_torus",
            )
            return PlacedSolid(
                solid_name=solid_name,
                translation=center,
                rotation=R,
                bbox=_torus_bbox(center, ez, canon.r_major, canon.r_minor),
            )

        if isinstance(canon, CanonEllipsoid):
            if np.any(canon.radii <= 0.0):
                raise ValueError(f"Ellipsoid radii must be positive, got {canon.radii}")
            R = _ensure_so3(canon.axes)
            center = canon.center.copy()
            solid_name = self._emit_primitive_tag(
                "ellipsoid",
                {
                    "ax": float(canon.radii[0]),
                    "by": float(canon.radii[1]),
                    "cz": float(canon.radii[2]),
                },
                f"{name_hint}_ellipsoid",
            )
            return PlacedSolid(
                solid_name=solid_name,
                translation=center,
                rotation=R,
                bbox=_ellipsoid_bbox(center, R, canon.radii),
            )

        if isinstance(canon, CanonEllipticCylinder):
            if canon.rx <= 0.0 or canon.ry <= 0.0:
                raise ValueError(
                    f"Elliptic cylinder radii must be positive, got ({canon.rx}, {canon.ry})"
                )
            R = _ensure_so3(canon.axes)
            ez = R[:, 2]
            center = canon.origin + float((c_box - canon.origin) @ ez) * ez
            reach = max(1.01 * half_diag, 1e-3)
            solid_name = self._emit_primitive_tag(
                "eltube",
                {
                    "dx": float(canon.rx),
                    "dy": float(canon.ry),
                    "dz": reach,
                },
                f"{name_hint}_eltube",
            )
            return PlacedSolid(
                solid_name=solid_name,
                translation=center,
                rotation=R,
                bbox=_eltube_bbox(center, R, canon.rx, canon.ry, reach),
            )

        raise TypeError(f"Unsupported canonical surface type: {type(canon).__name__}")

    def _emit_macrobody_interior(
        self,
        surface: Macrobody,
        clip_bbox: BoundingBox,
        name_hint: str,
        cell_name: str,
    ) -> PlacedSolid:
        """Emit the interior solid of a ``Macrobody`` using fast-path recognition or expansion."""
        prim = recognize_macrobody_primitive(HalfVolume("-", surface))
        if prim is not None:
            return self._emit_recognized_primitive(prim, name_hint)
        if hasattr(surface, "as_volume_of_surfaces"):
            try:
                vol = surface.as_volume_of_surfaces()
            except ValueError as exc:
                raise ValueError(
                    f"Invalid macrobody {type(surface).__name__} in cell {cell_name!r}: {exc}"
                ) from exc
            return self._emit_node(vol, clip_bbox, name_hint, cell_name)
        raise ValueError(
            f"Unsupported macrobody {type(surface).__name__} in cell {cell_name!r}"
        )

    def _emit_and_fallback(
        self,
        operands: list[Any],
        clip_bbox: BoundingBox,
        name_hint: str,
        cell_name: str,
    ) -> PlacedSolid:
        """Emit an ``And`` operand list using bounded half-space fallback."""
        padded = _pad_bbox(clip_bbox)
        canon_surfaces: list[CanonSurface] = []
        macrobody_hvs: list[HalfVolume] = []
        complex_nodes: list[Any] = []

        for op in operands:
            if isinstance(op, HalfVolume):
                if isinstance(op.surface, Macrobody):
                    macrobody_hvs.append(op)
                else:
                    try:
                        canon_surfaces.append(half_volume_to_canonical(op))
                    except (ValueError, TypeError) as exc:
                        raise ValueError(
                            f"Unsupported surface {type(op.surface).__name__} "
                            f"in cell {cell_name!r}: {exc}"
                        ) from exc
            else:
                complex_nodes.append(op)

        unique_canon = deduplicate_canonical(canon_surfaces, tol=_CANON_DEDUP_TOL)

        curved_inclusions: list[PlacedSolid] = []
        plane_inclusions: list[PlacedSolid] = []
        other_inclusions: list[PlacedSolid] = []
        subtractions: list[PlacedSolid] = []

        for canon in unique_canon:
            placed = self._emit_canonical_primitive(canon, padded, name_hint)
            if isinstance(canon, CanonPlane):
                plane_inclusions.append(placed)
            elif canon.inside:
                curved_inclusions.append(placed)
            else:
                subtractions.append(placed)

        for mhv in macrobody_hvs:
            placed_mb = self._emit_macrobody_interior(
                mhv.surface, clip_bbox, name_hint, cell_name
            )
            if mhv.direction == "-":
                curved_inclusions.append(placed_mb)
            else:
                subtractions.append(placed_mb)

        for cnode in complex_nodes:
            other_inclusions.append(
                self._emit_node(cnode, clip_bbox, name_hint, cell_name)
            )

        inclusions = curved_inclusions + other_inclusions + plane_inclusions
        if inclusions:
            acc = inclusions[0]
            for inc in inclusions[1:]:
                acc = self._emit_boolean("intersection", acc, inc, f"{name_hint}_inter")
        else:
            acc = self._emit_clip_box(padded, f"{name_hint}_clip")

        for sub in subtractions:
            acc = self._emit_boolean("subtraction", acc, sub, f"{name_hint}_sub")

        return acc

    def _emit_node(
        self,
        node: Volume | And | Or | HalfVolume,
        inherited_bbox: BoundingBox,
        name_hint: str,
        cell_name: str,
    ) -> PlacedSolid:
        """Emit GDML solid(s) for any CSG node, propagating ``volume_bboxes``."""
        local_clip = self.volume_bboxes.get(id(node), inherited_bbox)

        if isinstance(node, Volume):
            return self._emit_node(node.boolean, local_clip, name_hint, cell_name)

        if isinstance(node, Or):
            if not node.sub_booleans:
                raise ValueError(f"Empty Or node in cell {cell_name!r}")
            children = [
                self._emit_node(sub, local_clip, name_hint, cell_name)
                for sub in node.sub_booleans
            ]
            return self._emit_balanced_union(children, name_hint)

        if isinstance(node, (HalfVolume, And)):
            if isinstance(node, And) and not node.sub_booleans:
                raise ValueError(f"Empty And node in cell {cell_name!r}")
            prim = recognize_and_primitive(node)
            if prim is not None:
                return self._emit_recognized_primitive(prim, name_hint)
            operands = [node] if isinstance(node, HalfVolume) else _flatten_and_operands(node)
            return self._emit_and_fallback(operands, local_clip, name_hint, cell_name)

        raise TypeError(f"Unsupported volume node type {type(node).__name__} in cell {cell_name!r}")

    def _collect_materials(self, kept_cells: list[Cell]) -> list[Material]:
        """Return unique materials from ``model.materials`` and ``kept_cells``."""
        unique: list[Material] = []
        seen_hashes: set[str] = set()
        seen_ids: set[int] = set()

        def _add(mat: Material | None) -> None:
            if mat is None or id(mat) in seen_ids:
                return
            seen_ids.add(id(mat))
            h = mat.__hash_string__()
            if h in seen_hashes:
                return
            seen_hashes.add(h)
            unique.append(mat)

        if getattr(self.model, "materials", None) is not None:
            for mat in self.model.materials._iter_materials():
                _add(mat)
        for cell in kept_cells:
            _add(cell.material)
        return unique

    def _build_materials_tag(self, kept_cells: list[Cell]) -> XMLTag:
        """Build the ``<materials>`` XML section with deduplicated isotopes/elements and Vacuum."""
        materials_tag = XMLTag("materials")
        materials = self._collect_materials(kept_cells)

        iso_to_elem: dict[str, str] = {}
        isotope_tags: list[XMLTag] = []
        element_tags: list[XMLTag] = []

        for mat in materials:
            for iso in mat._combine_isotopes():
                if iso in iso_to_elem:
                    continue
                element_sym = ELEMENT_FROM_ISOTOPE[iso]
                mass_num = int(iso[len(element_sym) :])
                rel_mass = _fmt(RELATIVE_ATOMIC_MASS[iso])
                iso_id = self._alloc_name(f"{iso}_iso")
                elem_id = self._alloc_name(iso)
                iso_to_elem[iso] = elem_id

                iso_tag = XMLTag(
                    "isotope",
                    attributes={
                        "Z": str(ATOMIC_NUMBER[element_sym]),
                        "N": str(mass_num),
                        "name": iso_id,
                    },
                )
                iso_tag.add_child(
                    XMLTag("atom", attributes={"type": "A", "value": rel_mass})
                )
                isotope_tags.append(iso_tag)

                elem_tag = XMLTag("element", attributes={"name": elem_id})
                elem_tag.add_child(
                    XMLTag("fraction", attributes={"n": "1", "ref": iso_id})
                )
                element_tags.append(elem_tag)

        vacuum_tag = XMLTag("material", attributes={"name": "Vacuum", "Z": "1"})
        vacuum_tag.add_child(XMLTag("D", attributes={"value": "1e-25", "unit": "g/cm3"}))
        vacuum_tag.add_child(XMLTag("atom", attributes={"value": "1.008"}))

        material_tags: list[XMLTag] = [vacuum_tag]
        for mat in materials:
            mat_name = self._alloc_name(mat._gdml_material_name())
            self._mat_name_by_id[id(mat)] = mat_name
            self._mat_name_by_hash[mat.__hash_string__()] = mat_name

            mat_tag = XMLTag("material", attributes={"name": mat_name})
            mat_tag.add_child(
                XMLTag(
                    "D",
                    attributes={
                        "value": _fmt(mat._gdml_density_g_cm3()),
                        "unit": "g/cm3",
                    },
                )
            )
            for iso, weight_frac in mat._gdml_weight_fractions().items():
                mat_tag.add_child(
                    XMLTag(
                        "fraction",
                        attributes={
                            "n": _fmt(weight_frac),
                            "ref": iso_to_elem[iso],
                        },
                    )
                )
            material_tags.append(mat_tag)

        for tag in isotope_tags:
            materials_tag.add_child(tag)
        for tag in element_tags:
            materials_tag.add_child(tag)
        for tag in material_tags:
            materials_tag.add_child(tag)

        return materials_tag

    def _resolve_material_ref(self, mat: Material | None) -> str:
        """Resolve a cell's material reference name (defaulting to ``'Vacuum'``)."""
        if mat is None:
            return "Vacuum"
        if id(mat) in self._mat_name_by_id:
            return self._mat_name_by_id[id(mat)]
        return self._mat_name_by_hash.get(mat.__hash_string__(), "Vacuum")

    def _build_world_box(self, placed_bboxes: list[BoundingBox]) -> str:
        """Emit the world ``<box>`` centered at the origin and return its solid ID."""
        if not placed_bboxes:
            wx = wy = wz = _DEFAULT_EMPTY_WORLD_SIZE
        else:
            u_xmin = min(b.x_min for b in placed_bboxes)
            u_xmax = max(b.x_max for b in placed_bboxes)
            u_ymin = min(b.y_min for b in placed_bboxes)
            u_ymax = max(b.y_max for b in placed_bboxes)
            u_zmin = min(b.z_min for b in placed_bboxes)
            u_zmax = max(b.z_max for b in placed_bboxes)

            hx_raw = max(abs(u_xmin), abs(u_xmax))
            hy_raw = max(abs(u_ymin), abs(u_ymax))
            hz_raw = max(abs(u_zmin), abs(u_zmax))

            pad_x = max(self.world_margin * (2.0 * hx_raw), 1.0)
            pad_y = max(self.world_margin * (2.0 * hy_raw), 1.0)
            pad_z = max(self.world_margin * (2.0 * hz_raw), 1.0)

            wx = 2.0 * (hx_raw + pad_x)
            wy = 2.0 * (hy_raw + pad_y)
            wz = 2.0 * (hz_raw + pad_z)

        return self._emit_primitive_tag(
            "box", {"x": wx, "y": wy, "z": wz}, "world_box"
        )

    def _emit_cell(
        self,
        cell: Cell,
        idx: int,
        default_clip: BoundingBox,
    ) -> tuple[XMLTag, XMLTag, BoundingBox]:
        """Emit solid, ``<volume>``, and ``<physvol>`` tags for one kept cell."""
        raw_name = (
            cell.name
            if cell.name
            else (f"cell_{cell.number}" if cell.number is not None else f"cell_{idx}")
        )
        if cell.volume is None:
            raise ValueError(f"Cell {raw_name!r} has no volume")

        vol_name = self._alloc_name(raw_name)
        placed = self._emit_node(
            cell.volume, default_clip, f"{vol_name}_solid", raw_name
        )

        R_final = placed.rotation
        t_final = placed.translation
        bbox_final = placed.bbox
        if cell.transform is not None:
            R_tr, t_tr = transform_to_rt(cell.transform)
            R_final = R_tr @ placed.rotation
            t_final = R_tr @ placed.translation + t_tr
            bbox_final = _transform_bbox(placed.bbox, R_tr, t_tr)

        vol_tag = XMLTag("volume", attributes={"name": vol_name})
        vol_tag.add_child(
            XMLTag(
                "materialref",
                attributes={"ref": self._resolve_material_ref(cell.material)},
            )
        )
        vol_tag.add_child(XMLTag("solidref", attributes={"ref": placed.solid_name}))

        pv_name = self._alloc_name(f"{vol_name}_pv")
        pv_tag = XMLTag("physvol", attributes={"name": pv_name})
        pv_tag.add_child(XMLTag("volumeref", attributes={"ref": vol_name}))
        self._append_placement_refs(pv_tag, t_final, R_final, passive=True)
        return vol_tag, pv_tag, bbox_final

    def to_string(self) -> str:
        """Serialize the MCIO model to a GDML XML string."""
        self._reset_state()

        cells = list(self.model.cells or [])
        for cell in cells:
            if cell.universe_fill is not None:
                raise NotImplementedError(
                    f"GDML export does not support universe_fill (cell {cell.name!r})"
                )

        kept_cells = [
            cell
            for cell in cells
            if not cell.graveyard and (self.include_void_cells or not _is_void_cell(cell))
        ]
        materials_tag = self._build_materials_tag(kept_cells)

        default_clip = self.bbox if self.bbox is not None else _DEFAULT_CLIP_BBOX
        structure_tag = XMLTag("structure")
        physvol_tags: list[XMLTag] = []
        placed_bboxes: list[BoundingBox] = []

        for idx, cell in enumerate(kept_cells, start=1):
            vol_tag, pv_tag, bbox_final = self._emit_cell(cell, idx, default_clip)
            structure_tag.add_child(vol_tag)
            physvol_tags.append(pv_tag)
            placed_bboxes.append(bbox_final)

        world_solid_name = self._build_world_box(placed_bboxes)

        world_vol_tag = XMLTag("volume", attributes={"name": "world"})
        world_vol_tag.add_child(XMLTag("materialref", attributes={"ref": "Vacuum"}))
        world_vol_tag.add_child(
            XMLTag("solidref", attributes={"ref": world_solid_name})
        )
        for pv_tag in physvol_tags:
            world_vol_tag.add_child(pv_tag)
        structure_tag.add_child(world_vol_tag)

        define_tag = XMLTag("define")
        for tag in self._pos_tags:
            define_tag.add_child(tag)
        for tag in self._rot_tags:
            define_tag.add_child(tag)

        solids_tag = XMLTag("solids")
        for tag in self._solid_tags:
            solids_tag.add_child(tag)

        setup_tag = XMLTag("setup", attributes={"name": "Default", "version": "1.0"})
        setup_tag.add_child(XMLTag("world", attributes={"ref": "world"}))

        root_tag = XMLTag("gdml", attributes=_GDML_ROOT_ATTRS)
        root_tag.add_child(define_tag)
        root_tag.add_child(materials_tag)
        root_tag.add_child(solids_tag)
        root_tag.add_child(structure_tag)
        root_tag.add_child(setup_tag)
        return root_tag.as_string


def model_to_gdml_string(model: Model, **kwargs: Any) -> str:
    """Export an MCIO :class:`~mcio.model.Model` to a GDML XML string."""
    return GDMLExporter(model, **kwargs).to_string()


@check_folder_exists_for_file_path("filepath")
def write_gdml(model: Model, filepath: str | os.PathLike, **kwargs: Any) -> None:
    """Write an MCIO :class:`~mcio.model.Model` to a GDML file."""
    content = model_to_gdml_string(model, **kwargs)
    with open(filepath, "w", encoding="utf-8") as output_file:
        output_file.write(content)
