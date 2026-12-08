"""Download and preprocess test objects (EGAD evaluation set, YCB subset).

For each object this writes data/objects/<source>_<name>/:
    full.stl     mesh centred on its bounding-box centre, scaled so the
                 largest oriented-bounding-box extent is 1 (unit size)
    part_*.stl   convex decomposition (CoACD). MuJoCo collides meshes as
                 convex hulls, so a non-convex object needs this to be
                 wrapped realistically.
    curv.npz     surface sample points and signed local radius of curvature
                 (unit size; positive = convex), for cup derating
    meta.json    source, license, native size (YCB, metres), volume, parts

Sources:
- EGAD evaluation set (49 objects, 7 shape-complexity x 7 grasp-difficulty
  levels), Morrison et al. 2020, https://dougsm.github.io/egad/ . No native
  scale: the scenario sampler picks a size.
- YCB object set (Calli et al. 2015), Google 16k scans, CC BY 4.0,
  http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/ . A subset whose
  native size is in the range this arm can wrap.

Usage:
    python objects.py fetch            # download + preprocess everything
    python objects.py fetch --source egad
    python objects.py list
"""
from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUT = DATA / "objects"

EGAD_URL = ("https://data.researchdatafinder.qut.edu.au/dataset/c5a0ccba-fa28-4cb7-a9f8-4a7f93670344/"
            "resource/f01c0b75-aa6d-4af9-b2a9-5edfee823e03/download/egadevalset.zip")
YCB_URL = "http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/{name}_google_16k.tgz"
YCB_SUBSET = [
    "005_tomato_soup_can", "007_tuna_fish_can", "010_potted_meat_can", "011_banana",
    "013_apple", "014_lemon", "015_peach", "016_pear", "017_orange", "018_plum",
    "025_mug", "040_large_marker", "055_baseball", "056_tennis_ball", "057_racquetball",
    "061_foam_brick", "077_rubiks_cube",
]
CURV_SAMPLES = 3000
CURV_NEIGHBOURHOOD = 0.08   # sphere-fit neighbourhood, fraction of object size


# ------------------------------------------------------------ download
def _fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as r:
        return r.read()


def download_egad() -> list[Path]:
    dst = DATA / "egad"
    if not (dst / "egad_eval_set").exists():
        dst.mkdir(parents=True, exist_ok=True)
        zipfile.ZipFile(io.BytesIO(_fetch(EGAD_URL))).extractall(dst)
    return sorted((dst / "egad_eval_set").glob("*.obj"))


def download_ycb(names=YCB_SUBSET) -> list[Path]:
    dst = DATA / "ycb"
    dst.mkdir(parents=True, exist_ok=True)
    paths = []
    for n in names:
        mesh = dst / n / "google_16k" / "textured.obj"
        if not mesh.exists():
            tarfile.open(fileobj=io.BytesIO(_fetch(YCB_URL.format(name=n)))).extractall(dst, filter="data")
        paths.append(mesh)
    return paths


# ------------------------------------------------------------ processing
def _local_radius(mesh, n_samples: int, radius: float, seed: int = 0):
    """Signed radius of a sphere fitted to the surface around sample points."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(seed)
    pts, fidx = mesh.sample(max(n_samples * 8, 20000), return_index=True, seed=int(rng.integers(1 << 31)))
    nrm = mesh.face_normals[fidx]
    tree = cKDTree(pts)
    pick = rng.choice(len(pts), size=min(n_samples, len(pts)), replace=False)
    out = np.full(len(pick), np.inf)
    for k, i in enumerate(pick):
        nb = tree.query_ball_point(pts[i], radius)
        if len(nb) < 10:
            continue
        P = pts[nb]
        # algebraic sphere fit: |p|^2 = 2 c.p + (r^2 - |c|^2)
        A = np.c_[2 * P, np.ones(len(P))]
        b = (P ** 2).sum(1)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        c = sol[:3]
        r = np.sqrt(max(sol[3] + c @ c, 0.0))
        resid = np.abs(np.linalg.norm(P - c, axis=1) - r).mean()
        if r > 50 * radius or resid > 0.25 * radius:  # flat or not sphere-like
            continue
        # convex if the centre lies behind the outward normal
        out[k] = r if (c - pts[i]) @ nrm[i] < 0 else -r
    return pts[pick], out


def preprocess(src: Path, source: str, overwrite: bool = False) -> Path:
    import coacd
    import trimesh

    name = src.stem if source == "egad" else src.parents[1].name
    od = OUT / f"{source}_{name}"
    if (od / "meta.json").exists() and not overwrite:
        return od
    od.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(src, force="mesh", process=True)
    native = float(max(mesh.bounding_box_oriented.primitive.extents))
    mesh.apply_translation(-mesh.bounding_box.centroid)
    mesh.apply_scale(1.0 / native)
    mesh.export(od / "full.stl")

    coacd.set_log_level("error")
    parts = coacd.run_coacd(coacd.Mesh(mesh.vertices, mesh.faces), threshold=0.05,
                            max_convex_hull=12, preprocess_mode="auto")
    for old in od.glob("part_*.stl"):
        old.unlink()
    for i, (v, f) in enumerate(parts):
        trimesh.Trimesh(v, f).export(od / f"part_{i}.stl")

    pts, rad = _local_radius(mesh, CURV_SAMPLES, CURV_NEIGHBOURHOOD)
    np.savez_compressed(od / "curv.npz", points=pts, radius=rad)
    vol = float(mesh.volume) if mesh.is_watertight else float(mesh.convex_hull.volume)
    meta = {
        "name": name, "source": source, "file": str(src.relative_to(HERE)),
        "license": "CC BY 4.0 (YCB)" if source == "ycb" else "see EGAD dataset page",
        # YCB meshes are in metres; EGAD has no physical scale
        "native_size_m": native if source == "ycb" else None,
        "extents_unit": [float(e) for e in sorted(mesh.bounding_box_oriented.primitive.extents)],
        "volume_unit": vol, "watertight": bool(mesh.is_watertight), "n_parts": len(parts),
        "curv_valid_fraction": float(np.isfinite(rad).mean()),
    }
    (od / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return od


def _job(args):
    p, src = args
    try:
        return str(preprocess(Path(p), src)), None
    except Exception as e:  # keep going, report at the end
        return p, f"{type(e).__name__}: {e}"


def list_objects() -> list[dict]:
    out = []
    for m in sorted(OUT.glob("*/meta.json")):
        meta = json.loads(m.read_text())
        meta["dir"] = str(m.parent)
        out.append(meta)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--source", choices=["all", "egad", "ycb"], default="all")
    f.add_argument("--workers", type=int, default=8)
    sub.add_parser("list")
    args = ap.parse_args()
    if args.cmd == "list":
        for m in list_objects():
            size = f"{m['native_size_m'] * 1e3:.0f} mm" if m["native_size_m"] else "unscaled"
            print(f"{m['source']:<5} {m['name']:<22} {size:>9}  parts {m['n_parts']:>2}  "
                  f"watertight {m['watertight']}  curvature samples {m['curv_valid_fraction']:.0%}")
        return
    jobs = []
    if args.source in ("all", "egad"):
        jobs += [(str(p), "egad") for p in download_egad()]
    if args.source in ("all", "ycb"):
        jobs += [(str(p), "ycb") for p in download_ycb()]
    with ProcessPoolExecutor(args.workers) as ex:
        res = list(ex.map(_job, jobs))
    bad = [(p, e) for p, e in res if e]
    print(f"processed {len(res) - len(bad)} objects into {OUT}")
    for p, e in bad:
        print(f"  FAILED {p}: {e}")


if __name__ == "__main__":
    main()
