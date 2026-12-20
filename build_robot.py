"""Build a two-cable SpiRob MuJoCo model headlessly from OpenSpiRobs.

The desktop DesignTool needs PySide6, VTK and CadQuery to export a model.
This script follows the same approach as
Open-Spiral-Robots/web/tests/fixtures/gen_fixtures.py: it pulls the pure
geometry code out of DesignTool.py with `ast`, runs it on a stub object, and
then calls the unchanged xml_generator.generate_mujoco_xml.

Differences from DesignTool.export_xml (documented, intentional):
- By default (cone1_deg = cone2_deg = 0) the link STL is a plain extrusion
  of the base-unit polygon (primary + mirror). With --cone1-deg / --cone2-deg
  the tool's cone cuts are applied analytically:
      cone1: the thickness tapers from the base face, |x| <= h - z tan(cone1/2)
      cone2: four bevels through the central axis, |x| <= ... - |y| tan(cone2)
  (h = half the extrusion, z = axial distance from the unit's proximal face,
  y = distance from the central axis in the bending plane). The cut unit is
  convex and written as the hull of its 12 vertices; this matches the
  OpenCascade export of the web tool (tools/export_baselink.ts). Cuts that
  leave a ridge instead of a flat inner face are rejected.
  Note: the tool's defaults are cone1 5 deg (clamped to what the thickness
  allows) and cone2 15 deg; this script's defaults are 0 (earlier runs).
- Only the planar two-cable variant (hinge joints) is supported.

Usage:
    python build_robot.py --out build/robot
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import struct
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "Open-Spiral-Robots"
TOOL = REPO / "design-tool"


@dataclass
class SpiRobDesign:
    """Spin-box values of the DesignTool GUI (same names and units)."""

    a: float = 4.95            # spiral parameter a
    b: float = 0.1764          # spiral parameter b
    dtheta_deg: float = 30.0   # discretisation angle = joint limit
    theta_max_pi: float = 6.0  # spiral extent, in units of pi
    p: float = 0.5             # central-axis position ratio
    elastic_percent: float = 5.0
    tip_hole_pos: float = 50.0   # % of half tip width
    base_hole_pos: float = 90.0  # % of half base width
    thickness_ratio: float = 0.2  # extrusion depth / base width (GUI min 0.2, tool default 0.6)
    joint_stiffness: float = 5.0
    joint_damping: float = 0.2
    gravity: float = 0.0
    tendon_gear: float = 50.0    # N of tendon force at ctrl = 1
    cone1_deg: float = 0.0       # tool default 5 (thickness taper); 0 = no cut
    cone2_deg: float = 0.0       # tool default 15 (bevels); 0 = no cut
    # 1 = the design tool's thickness: one straight cone1 taper along the whole
    # arm, instead of self-similar units (each unit a scaled copy of the cut
    # base unit). The tool's arm is then thicker towards the tip (0.6 arm,
    # cone1 5 deg: unit 7 +7 %, unit 12 +17 %, unit 24 +70 %). Each unit's mesh
    # is widened along the extrusion, so its mass follows; the joint stiffness
    # and damping scale with the elastic layer's width at the joint (linear in
    # the width: k ~ E w h^3 / l with w along the joint axis).
    tool_taper: float = 0.0


@dataclass
class RobotInfo:
    """Geometry facts the sucker post-processor needs (all in mm)."""

    num_units: int
    robot_length: float
    base_width: float
    tip_width: float
    unit_height: float
    thickness: float
    scale: float  # gamma: each unit is 1/gamma the size of its parent
    # Base-unit outer (+y) face, in link-local coordinates (mm)
    face_y: float
    face_z0: float
    face_z1: float
    site_points: Tuple[float, float, float, float]
    design: dict = field(default_factory=dict)
    # Real (cone-cut) links have no flat inner face but a ridge from
    # (face_z0, face_y) to (face_z1, face_y_end). None = flat face at face_y.
    face_y_end: Optional[float] = None
    # Cone cuts of the unit (see the module docstring); 0 = none
    cone1_deg: float = 0.0
    cone2_deg: float = 0.0
    # tool_taper: per unit (1 = base), width along the extrusion relative to the
    # self-similar unit; None = self-similar
    width_factor: Optional[List[float]] = None


def face_halfwidth(info: RobotInfo, z_mm: float, s: float = 1.0) -> float:
    """Half-width (mm, along the extrusion) of the flat inner face of a unit
    scaled by s, at axial position z_mm (in that unit's frame, 0 = proximal
    face). Without cone cuts this is s * thickness / 2."""
    hw = (s * info.thickness / 2 - z_mm * math.tan(math.radians(info.cone1_deg / 2))
          - s * info.face_y * math.tan(math.radians(info.cone2_deg)))
    if info.width_factor:
        i = int(round(-math.log(s) / math.log(info.scale)))
        hw *= info.width_factor[min(max(i, 0), len(info.width_factor) - 1)]
    return hw


def tool_taper_factors(unit_height: float, gamma: float, num_units: int, thickness: float,
                       cone1_deg: float) -> Tuple[List[float], List[float]]:
    """Width of the design tool's arm (one straight cone1 taper from the base,
    thickness - 2 Z tan(cone1/2) at axial position Z) relative to the
    self-similar units, at each unit's mid-height and at each joint (the
    elastic layer at a unit's proximal face). All lengths in mm."""
    tn = math.tan(math.radians(cone1_deg / 2))
    unit_f, joint_f, z0 = [], [], 0.0
    for i in range(num_units):
        s = gamma ** -i
        h = unit_height * s
        zm = z0 + h / 2
        t_model = s * thickness - 2 * (zm - z0) * tn
        t_tool = thickness - 2 * zm * tn
        if t_tool <= 0:
            raise ValueError(f"cone1 {cone1_deg} deg leaves no material at unit {i + 1}")
        unit_f.append(t_tool / t_model)
        if i > 0:
            joint_f.append((thickness - 2 * z0 * tn) / (s * thickness))
        z0 += h
    return unit_f, joint_f


def _apply_tool_taper(xml_path: Path, unit_f: List[float], joint_f: List[float]) -> None:
    import xml.etree.ElementTree as ET
    tree = ET.parse(xml_path)
    root = tree.getroot()
    for mesh in root.iter("mesh"):
        name = mesh.get("name") or ""
        if name.startswith("baselink_"):
            i = int(name.split("_")[1]) - 1
            sx, sy, sz = (float(v) for v in mesh.get("scale").split())
            mesh.set("scale", f"{sx * unit_f[i]:.9f} {sy:.9f} {sz:.9f}")
    for body in root.iter("body"):
        name = body.get("name") or ""
        if not name.startswith("link") or name == "link1":
            continue
        f = joint_f[int(name[4:]) - 2]
        for j in body.findall("joint"):
            for key in ("stiffness", "damping"):
                if j.get(key) is not None:
                    j.set(key, f"{float(j.get(key)) * f:.6f}")
    tree.write(xml_path, encoding="unicode")


# ---------------------------------------------------------------- geometry
_FUNCS = {
    "_polar_to_cart", "_cart_to_polar", "_reflect_point_across_line",
    "_line_segment_intersection", "_build_unfold_polygons", "_build_polar_units",
}
_METHODS = {"update_2d"}


def _load_designtool_geometry() -> dict:
    src = (TOOL / "DesignTool.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    body = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _FUNCS:
            body.append(node)
        if isinstance(node, ast.ClassDef) and node.name == "MainWindow":
            body.extend(
                item for item in node.body
                if isinstance(item, ast.FunctionDef) and item.name in _METHODS
            )
    found = {n.name for n in body}
    missing = (_FUNCS | _METHODS) - found
    if missing:
        raise RuntimeError(f"DesignTool.py no longer defines: {sorted(missing)}")
    ns = {"math": math, "List": List, "Tuple": Tuple, "Point2D": Tuple[float, float]}
    exec(compile(ast.Module(body=body, type_ignores=[]), "DesignTool.py", "exec"), ns)
    return ns


class _Box:
    def __init__(self, v):
        self.v = v

    def value(self):
        return self.v

    def isChecked(self):
        return bool(self.v)

    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Dummy:
    def __getattr__(self, _name):
        return self

    def __call__(self, *a, **k):
        return self


class _Params:
    pass


def _make_stub(ns: dict, design: SpiRobDesign):
    spins = dict(
        a_spin=design.a, b_spin=design.b, dtheta_spin=design.dtheta_deg,
        theta_max_spin=design.theta_max_pi, p_spin=design.p,
        elastic_spin=design.elastic_percent, elastic_check=True,
        tip_hole_pos_spin=design.tip_hole_pos, tip_hole_size_spin=1.4,
        base_hole_pos_spin=design.base_hole_pos, base_hole_size_spin=3.0,
        cable3_cut_check=False, cable3_cut_pos_spin=0.0, cable3_cut_size_spin=14.0,
        cable_count_spin=3, teardrop_check=False,
        sim_stiffness_spin=design.joint_stiffness, sim_damping_spin=design.joint_damping,
        sim_gravity_spin=design.gravity, bend_dir_spin=0.0, extrusion_spin=5.0,
    )

    class Stub:
        def __init__(self):
            self.params = _Params()
            self._joint_spins = []
            for k, v in spins.items():
                setattr(self, k, _Box(v))
            self.filler_auto_check = None

        def __getattr__(self, _name):
            return _Dummy()

    Stub.update_2d = ns["update_2d"]
    return Stub()


def _site_points(stub, line_intersection) -> Tuple[float, float, float, float]:
    """Same computation as DesignTool.export_xml (two-cable branch)."""
    last = stub._polys_primary[-1]
    p0 = (0.0, stub.params.tip_hole_pos * stub._tip_size * 0.5)
    p1 = (stub._robot_length, stub.params.base_hole_pos * stub._base_size * 0.5)
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    n = math.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    L = 1e6
    a = (p0[0] - dx * L, p0[1] - dy * L)
    b = (p0[0] + dx * L, p0[1] + dy * L)
    left = line_intersection(a, b, last[3], last[0])
    right = line_intersection(a, b, last[2], last[1])
    if not (left and right):
        raise RuntimeError("cable line does not cross the base unit; check hole positions")
    return (left[0], left[1], right[0], right[1])


# ---------------------------------------------------------------- STL
def _write_prism_stl(path: Path, poly_yz: List[Tuple[float, float]], thickness: float) -> None:
    """Binary STL of a convex polygon in the y-z plane extruded along x."""
    h = thickness / 2.0
    # make counter-clockwise in (y, z)
    area = sum(y0 * z1 - y1 * z0 for (y0, z0), (y1, z1) in zip(poly_yz, poly_yz[1:] + poly_yz[:1]))
    if area < 0:
        poly_yz = poly_yz[::-1]
    tris = []
    top = [(h, y, z) for y, z in poly_yz]
    bot = [(-h, y, z) for y, z in poly_yz]
    for i in range(1, len(poly_yz) - 1):
        tris.append(((1, 0, 0), top[0], top[i], top[i + 1]))
        tris.append(((-1, 0, 0), bot[0], bot[i + 1], bot[i]))
    n = len(poly_yz)
    for i in range(n):
        j = (i + 1) % n
        (y0, z0), (y1, z1) = poly_yz[i], poly_yz[j]
        ny, nz = (z1 - z0), -(y1 - y0)
        ln = math.hypot(ny, nz) or 1.0
        nrm = (0.0, ny / ln, nz / ln)
        tris.append((nrm, bot[i], bot[j], top[j]))
        tris.append((nrm, bot[i], top[j], top[i]))
    with open(path, "wb") as f:
        f.write(b"spirob base unit".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(tris)))
        for nrm, *verts in tris:
            f.write(struct.pack("<3f", *nrm))
            for v in verts:
                f.write(struct.pack("<3f", *v))
            f.write(b"\0\0")


def _write_cone_cut_stl(path: Path, poly_yz: List[Tuple[float, float]], thickness: float,
                        cone1_deg: float, cone2_deg: float) -> None:
    """The extruded hexagon with the tool's cone1/cone2 cuts (convex hull of
    its 12 vertices). Raises if a cut would reach the hexagon's edge (ridge)."""
    import numpy as np
    import trimesh

    t1 = math.tan(math.radians(cone1_deg / 2))
    t2 = math.tan(math.radians(cone2_deg))
    pts = []
    for y, z in poly_yz:
        f = thickness / 2 - z * t1 - abs(y) * t2
        if f <= 1e-6:
            raise ValueError(f"cone cuts leave no flat face at (y {y:.2f}, z {z:.2f}) mm (half-width {f:.3f}); "
                             "export the unit with tools/export_baselink.ts instead")
        pts += [(f, y, z), (-f, y, z)]
    hull = trimesh.convex.convex_hull(np.array(pts))
    hull.export(path)


# ---------------------------------------------------------------- main API
def build(out_dir: str | Path, design: SpiRobDesign | None = None) -> Tuple[Path, RobotInfo]:
    """Write baselink.stl, robot.xml and robot_info.json into out_dir."""
    design = design or SpiRobDesign()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ns = _load_designtool_geometry()
    stub = _make_stub(ns, design)
    stub.update_2d()
    if not stub._polys_primary:
        raise RuntimeError("design produced no units")

    L = float(stub._robot_length)
    base_w = float(stub._base_size)
    thickness = design.thickness_ratio * base_w

    # Base unit (largest, at x = L in the sketch). DesignTool translates by -L
    # and rotates 90 deg about y, so link-local (x, y, z) = (extrude, y, L - x).
    prim = stub._polys_primary[-1]
    mirr = [(x, -y) for x, y in prim]
    # convex hexagon: primary outer edge, axis points, mirrored outer edge
    pts = {(round(L - x, 9), round(y, 9)) for x, y in prim + mirr}
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    hexagon = sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))
    poly_yz = [(y, z) for z, y in hexagon]
    stl_path = out_dir / "baselink.stl"
    if design.cone1_deg > 0 or design.cone2_deg > 0:
        _write_cone_cut_stl(stl_path, poly_yz, thickness, design.cone1_deg, design.cone2_deg)
    else:
        _write_prism_stl(stl_path, poly_yz, thickness)

    # unit height = axis edge length of the base unit (same as export_xml)
    axis_pts = [p for p in prim if abs(p[1]) < 1e-6]
    unit_height = abs(axis_pts[1][0] - axis_pts[0][0])
    outer = [p for p in prim if abs(p[1]) > 1e-6]
    face_y = max(p[1] for p in outer)
    face_z = sorted(L - p[0] for p in outer)

    site_points = _site_points(stub, ns["_line_segment_intersection"])
    gamma = math.exp(design.b * math.radians(design.dtheta_deg))
    num_units = len(stub._polys_primary)

    sys.path.insert(0, str(TOOL))
    from xml_generator import generate_mujoco_xml  # noqa: E402

    xml_path = out_dir / "robot.xml"
    generate_mujoco_xml(
        xml_path,
        stl_name=stl_path.name,
        unit_height=unit_height,
        scale=gamma,
        num_units=num_units,
        joint_type="hinge",
        joint_limit_deg=design.dtheta_deg,
        robot_length=L,
        site_points=site_points,
        cable_mode=2,
        joint_stiffness=design.joint_stiffness,
        joint_damping=design.joint_damping,
        gravity=design.gravity,
        joint_angles=None,
        # In MuJoCo a positive tendon-actuator force lengthens the tendon
        # (pushes). A cable can only pull, so use a negative gear: ctrl in
        # [0, 1] then means "pull with up to tendon_gear newtons", and ctrl=1
        # on tendon1 curls the arm towards +y.
        tendon_configs=[
            {"gear": -design.tendon_gear, "ctrl_lo": 0.0, "ctrl_hi": 1.0},
            {"gear": -design.tendon_gear, "ctrl_lo": 0.0, "ctrl_hi": 1.0},
        ],
    )

    width_factor = None
    if design.tool_taper and design.cone1_deg > 0:
        unit_f, joint_f = tool_taper_factors(unit_height, gamma, num_units, thickness, design.cone1_deg)
        _apply_tool_taper(xml_path, unit_f, joint_f)
        width_factor = unit_f

    info = RobotInfo(
        num_units=num_units, robot_length=L, base_width=base_w,
        tip_width=float(stub._tip_size), unit_height=unit_height,
        thickness=thickness, scale=gamma, face_y=face_y,
        face_z0=face_z[0], face_z1=face_z[-1], site_points=site_points,
        design=asdict(design), cone1_deg=design.cone1_deg, cone2_deg=design.cone2_deg,
        width_factor=width_factor,
    )
    (out_dir / "robot_info.json").write_text(json.dumps(asdict(info), indent=2), encoding="utf-8")
    return xml_path, info


def load_info(path: str | Path) -> RobotInfo:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    d["site_points"] = tuple(d["site_points"])
    return RobotInfo(**d)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="build/robot")
    for name, f in SpiRobDesign.__dataclass_fields__.items():
        ap.add_argument(f"--{name.replace('_', '-')}", type=float, default=f.default)
    args = ap.parse_args()
    design = SpiRobDesign(**{k: getattr(args, k) for k in SpiRobDesign.__dataclass_fields__})
    xml_path, info = build(args.out, design)
    print(f"wrote {xml_path}")
    print(json.dumps({k: v for k, v in asdict(info).items() if k != "design"}, indent=2))


if __name__ == "__main__":
    main()
