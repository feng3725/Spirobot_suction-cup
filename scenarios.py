"""Random test scenarios: object, size, mass, pose, height and pull direction.

Objects are split into disjoint train and test pools (EGAD and YCB by a
fixed hash of the name, primitives in both), so held-out validation uses
shapes the optimiser never saw.

Sampling ranges (ScenarioRanges):
- EGAD and primitives: largest extent uniform in size_mm.
- YCB: native size times uniform ycb_scale (objects whose native size
  exceeds ycb_max_native_mm are left out).
- mass: density uniform in density_kg_m3 times volume, clipped to mass_g.
- orientation: uniform random rotation.
- object centre height uniform in height_mm, x offset uniform in x_offset_mm.
- pull direction: "x" or "-x" (out of the wrap sideways), "away" (in the
  bending plane), or a uniform random unit vector, with direction_weights.

Usage:
    python scenarios.py sample --n 24 --seed 1 --pool train --out build/train.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from objects import list_objects

HERE = Path(__file__).resolve().parent


@dataclass
class ScenarioRanges:
    size_mm: tuple = (45.0, 90.0)
    ycb_scale: tuple = (0.85, 1.15)
    ycb_max_native_mm: float = 125.0
    density_kg_m3: tuple = (300.0, 900.0)
    mass_g: tuple = (10.0, 300.0)
    height_mm: tuple = (270.0, 360.0)
    x_offset_mm: tuple = (-10.0, 10.0)
    friction: tuple = (0.5, 1.0)
    p_primitive: float = 0.2           # share of primitive objects
    direction_weights: tuple = (0.4, 0.3, 0.3)   # (+-x, away, random)
    test_fraction: float = 0.3         # share of EGAD/YCB objects in the test pool


def _pool_of(name: str, test_fraction: float) -> str:
    h = int(hashlib.sha1(name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test_fraction else "train"


def object_pool(pool: str, r: ScenarioRanges) -> list[dict]:
    objs = []
    for m in list_objects():
        if m["source"] == "ycb" and m["native_size_m"] * 1e3 > r.ycb_max_native_mm:
            continue
        if _pool_of(f"{m['source']}_{m['name']}", r.test_fraction) == pool:
            objs.append(m)
    return objs


def _random_quat(rng) -> list:
    u1, u2, u3 = rng.random(3)
    q = [np.sqrt(1 - u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
         np.sqrt(u1) * np.sin(2 * np.pi * u3), np.sqrt(u1) * np.cos(2 * np.pi * u3)]
    return [float(q[3]), float(q[0]), float(q[1]), float(q[2])]  # wxyz


def _uni(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def sample(n: int, seed: int, pool: str = "train", r: ScenarioRanges | None = None) -> list[dict]:
    r = r or ScenarioRanges()
    rng = np.random.default_rng(seed)
    meshes = object_pool(pool, r)
    out = []
    for i in range(n):
        if not meshes or rng.random() < r.p_primitive:
            kind = str(rng.choice(["cylinder", "sphere", "box"]))
            size = _uni(rng, r.size_mm)
            if kind == "cylinder":
                dims = [size / 2 * _uni(rng, (0.6, 1.0)), size]
                vol = np.pi * dims[0] ** 2 * dims[1]
            elif kind == "sphere":
                dims = [size / 2]
                vol = 4 / 3 * np.pi * dims[0] ** 3
            else:
                dims = [size, size * _uni(rng, (0.5, 1.0)), size * _uni(rng, (0.5, 1.0))]
                vol = float(np.prod(dims))
            obj = {"kind": kind, "size_mm": dims, "name": f"{kind}_{i}"}
            vol_m3 = vol * 1e-9
        else:
            meta = meshes[int(rng.integers(len(meshes)))]
            if meta["native_size_m"]:
                size = meta["native_size_m"] * 1e3 * _uni(rng, r.ycb_scale)
            else:
                size = _uni(rng, r.size_mm)
            rel = Path(meta["dir"]).resolve().relative_to(HERE)
            obj = {"kind": "mesh", "mesh_dir": str(rel), "size_mm": [size],
                   "name": f"{meta['source']}_{meta['name']}"}
            vol_m3 = meta["volume_unit"] * (size * 1e-3) ** 3
        mass = float(np.clip(_uni(rng, r.density_kg_m3) * vol_m3 * 1e3, *r.mass_g))
        obj.update(mass_g=round(mass, 2), friction=round(_uni(rng, r.friction), 3),
                   quat=_random_quat(rng), x_offset_mm=round(_uni(rng, r.x_offset_mm), 2))
        k = rng.choice(3, p=np.asarray(r.direction_weights) / sum(r.direction_weights))
        if k == 0:
            direction = [float(rng.choice([-1.0, 1.0])), 0.0, 0.0]
        elif k == 1:
            direction = "away"
        else:
            v = rng.normal(size=3)
            direction = [float(x) for x in v / np.linalg.norm(v)]
        out.append({"id": f"{pool}{seed}_{i}", "object": obj, "direction": direction,
                    "obj_height_mm": round(_uni(rng, r.height_mm), 2)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=24)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--pool", choices=["train", "test"], default="train")
    s.add_argument("--out", default=None)
    p = sub.add_parser("pools")
    args = ap.parse_args()
    if args.cmd == "pools":
        for pool in ("train", "test"):
            objs = object_pool(pool, ScenarioRanges())
            print(f"{pool}: {len(objs)} objects: " + ", ".join(f"{o['source']}_{o['name']}" for o in objs))
        return
    sc = sample(args.n, args.seed, args.pool)
    text = json.dumps({"ranges": asdict(ScenarioRanges()), "scenarios": sc}, indent=1)
    if args.out:
        Path(args.out).write_text(text)
        print(f"wrote {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
