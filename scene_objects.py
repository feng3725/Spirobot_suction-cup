"""Test objects for pulloff_test.py: primitives and preprocessed meshes.

An object spec is a plain JSON-serialisable dict:
    kind       "cylinder" | "sphere" | "box" | "mesh"
    size_mm    cylinder: [radius, length]; sphere: [radius]; box: [x, y, z] full sides;
               mesh: [max extent]
    mesh_dir   mesh only: a data/objects/<name> directory (see objects.py)
    quat       orientation, wxyz (default: identity; cylinder axis along x)
    mass_g, friction, name

The helpers here build the MuJoCo body, give surface points for placement and
look up the local surface radius of curvature (for cup derating).
"""
from __future__ import annotations

import functools
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def default_cylinder(radius_mm=30.0, length_mm=60.0, mass_g=50.0, friction=0.8) -> dict:
    # axis along world x (normal to the bending plane), as in the first tests
    return {"kind": "cylinder", "size_mm": [radius_mm, length_mm], "mass_g": mass_g,
            "friction": friction, "quat": [0.7071067811865476, 0, 0.7071067811865476, 0],
            "name": f"cylinder_R{radius_mm:g}"}


def _rot(quat) -> np.ndarray:
    w, x, y, z = quat
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _mesh_dir(spec) -> Path:
    p = Path(spec["mesh_dir"])
    return p if p.is_absolute() else HERE / p


@functools.lru_cache(maxsize=256)
def _mesh_data(mesh_dir: str):
    import trimesh

    d = Path(mesh_dir)
    full = trimesh.load(d / "full.stl", force="mesh")
    parts = sorted(d.glob("part_*.stl"), key=lambda p: int(p.stem.split("_")[1]))
    vols = [float(trimesh.load(p, force="mesh").convex_hull.volume) for p in parts]
    c = np.load(d / "curv.npz")
    return np.asarray(full.vertices), [str(p) for p in parts], vols, c["points"], c["radius"]


def surface_points(spec) -> np.ndarray:
    """Points on the object surface in the object frame (m), before rotation."""
    k, s = spec["kind"], np.asarray(spec["size_mm"], float) * 1e-3
    if k == "mesh":
        return _mesh_data(str(_mesh_dir(spec)))[0] * s[0]
    if k == "sphere":
        v = np.random.default_rng(0).normal(size=(2000, 3))
        return s[0] * v / np.linalg.norm(v, axis=1, keepdims=True)
    if k == "cylinder":
        t = np.linspace(0, 2 * np.pi, 200)
        zz = np.array([-s[1] / 2, s[1] / 2])
        return np.array([[s[0] * np.cos(a), s[0] * np.sin(a), z] for a in t for z in zz])
    if k == "box":
        h = s / 2
        return np.array([[x, y, z] for x in (-h[0], h[0]) for y in (-h[1], h[1]) for z in (-h[2], h[2])])
    raise ValueError(k)


def add_object(root: ET.Element, spec: dict, pos, contype: int) -> None:
    """Add body 'object' (free joint) with geoms named object_g*."""
    quat = spec.get("quat", [1, 0, 0, 0])
    world = root.find("worldbody")
    body = ET.SubElement(world, "body", name="object", pos=" ".join(f"{v:.9g}" for v in pos),
                         quat=" ".join(f"{v:.9g}" for v in quat))
    ET.SubElement(body, "freejoint", name="object_free")
    common = dict(condim="3", friction=f"{spec.get('friction', 0.8):g} 0.005 0.0001",
                  contype=str(contype), conaffinity=str(contype), rgba=".3 .6 .9 1")
    mass = spec.get("mass_g", 50.0) * 1e-3
    k, s = spec["kind"], np.asarray(spec["size_mm"], float) * 1e-3
    if k == "mesh":
        _, parts, vols, _, _ = _mesh_data(str(_mesh_dir(spec)))
        asset = root.find("asset")
        tot = sum(vols)
        for i, (p, v) in enumerate(zip(parts, vols)):
            ET.SubElement(asset, "mesh", name=f"object_m{i}", file=p, scale=f"{s[0]:.9g} " * 3)
            ET.SubElement(body, "geom", name=f"object_g{i}", type="mesh", mesh=f"object_m{i}",
                          mass=f"{mass * v / tot:.9g}", **common)
        return
    if k == "cylinder":
        size = f"{s[0]:.9g} {s[1] / 2:.9g}"
    elif k == "sphere":
        size = f"{s[0]:.9g}"
    elif k == "box":
        size = " ".join(f"{v / 2:.9g}" for v in s)
    else:
        raise ValueError(k)
    ET.SubElement(body, "geom", name="object_g0", type=k, size=size, mass=f"{mass:.9g}", **common)


class CurvatureLookup:
    """Local surface radius (m, + convex) at points given in the object frame.

    Primitives use the larger principal curvature (cylinder: its radius;
    sphere: its radius; box faces: flat). Meshes use the sphere-fit radii from
    objects.py at the nearest sample point.
    """

    def __init__(self, spec: dict):
        self.kind = spec["kind"]
        s = np.asarray(spec["size_mm"], float) * 1e-3
        if self.kind == "mesh":
            from scipy.spatial import cKDTree

            _, _, _, pts, rad = _mesh_data(str(_mesh_dir(spec)))
            self.tree = cKDTree(pts * s[0])
            self.rad = rad * s[0]
        elif self.kind in ("cylinder", "sphere"):
            self.r = s[0]
        else:
            self.r = np.inf

    def radius(self, p_obj: np.ndarray) -> float:
        if self.kind == "mesh":
            _, i = self.tree.query(p_obj)
            return float(self.rad[i])
        return float(self.r)


def load_meta(mesh_dir) -> dict:
    return json.loads((Path(mesh_dir) / "meta.json").read_text())
