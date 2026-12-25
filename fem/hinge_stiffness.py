"""Torsion and bending stiffness of one SpiRob joint: linear FEM.

    python fem/hinge_stiffness.py --case std t60 t60d          # self-similar units
    python fem/hinge_stiffness.py --case std t60 --taper tool  # the tool's straight taper
    python fem/hinge_stiffness.py --check-bar                  # solver check on a straight bar

Why: the MuJoCo models give every joint one hinge about the bending axis and
treat everything else as rigid. experiment_torsion.py adds a torsion hinge
about the arm axis with stiffness k_t = ratio * k_b and finds that wrapping
needs ratio >= 30 (t60). The README estimated the ratio of the real joint with
the long thin strip formula 4G/E = 1.4. The joint of the design tool is not a
long strip, so this script computes the ratio of the actual geometry.

Geometry (Open-Spiral-Robots design tool, default design, as in build_robot.py):
  * units: the hexagon of build_robot.py in the y-z plane (y lateral, z along
    the arm), unit k scaled by gamma^-k, extruded along x (the bending axis);
  * elastic layer: the tool's wedge band |y| < m (L - z - x0) along the whole
    arm (DesignTool.update_2d: elastic_percent 5 % of the half taper angle);
  * the V gaps between the units therefore end on the band surface: each joint
    is a ligament 2b thick (b = 2.08 mm at the root) under a notch whose root
    is 0.55 b wide (1.15 mm). The units and the band are one material (TPU).
  * extrusion half-width f(y, z) with the tool's cone cuts as in build_robot:
    self-similar units f = s t/2 - z_unit tan(cone1/2) - |y| tan(cone2), or the
    tool's straight taper f = t/2 - z tan(cone1/2) (cone2 = 0 only).

Model: 5 units, linear elasticity, quadratic tetrahedra (P2), one material
(E = 1 MPa, nu = 0.45; the stiffness ratios do not depend on E). By symmetry
only x >= 0, y >= 0 is meshed. Unit 0 is clamped, unit 4 carries a distributed
couple (zero net force), so every joint transmits a pure moment. The rotation
of a unit is its best-fit rigid rotation (least squares over its volume).
The compliance lumped into a MuJoCo joint between units k and k+1 is
(rotation of unit k+1 - rotation of unit k) / moment: it contains the ligament
and the twist and bending of the units themselves, as the rigid links of the
MuJoCo model require. Units 1-2 and 2-3 are reported.

Mesh: gmsh (2-D profile, refined at the notch roots) extruded along x in
layers clustered towards the free face, each prism split into 3 tetrahedra.
gmsh needs libGLU from PyPI wheels; on a headless machine use the "nox" SDK
(https://gmsh.info/bin/Linux/, gmsh-nox-git-Linux64-sdk.tgz) and put its lib/
on PYTHONPATH, or set GMSH_SDK to that directory.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_SDK = os.environ.get("GMSH_SDK", "/projects/sandbox/tools/gmsh-nox-git-Linux64-sdk/lib")
if _SDK and Path(_SDK).is_dir() and _SDK not in sys.path:
    sys.path.insert(0, _SDK)

# ------------------------------------------------------------------ design
GAMMA = 1.096762681740216      # unit size ratio (build/fixture_default/robot_info.json)
H = 45.95115243901057          # unit height of unit 0 (mm)
Y1, A1, A2 = 41.85206241678626, 19.31366191776914, 42.121783134762325   # hexagon (y, z) corners
BASE_W = 2 * Y1                # base width d (mm)
L_ARM = 464.08212036062895     # robot length (mm)
BAND_M = 0.004363708           # tan of the band half-angle (DesignTool: 5 % of half taper 10.0004 deg)
BAND_X0 = -57.407347216632004  # virtual tip in the tool's x (x_tool = L_ARM - z)
TOP_SLOPE = (A2 - H) / Y1      # top face of a unit, dz/dy (-0.0915)
BOT_SLOPE = A1 / Y1            # bottom face of a unit, dz/dy (0.4615)

CASES = {
    "std": dict(ratio=0.2, cone1=0.0, cone2=0.0),
    "t60": dict(ratio=0.6, cone1=5.0, cone2=0.0),
    "t60d": dict(ratio=0.6, cone1=5.0, cone2=15.0),
}


def band_half(z):
    return BAND_M * (L_ARM - z - BAND_X0)


class Arm:
    def __init__(self, case: str, taper: str = "self", n_units: int = 5, fill: bool = False):
        c = CASES[case]
        self.case, self.taper, self.n, self.fill = case, taper, n_units, fill
        self.t = c["ratio"] * BASE_W
        self.t1 = math.tan(math.radians(c["cone1"] / 2))
        self.t2 = math.tan(math.radians(c["cone2"]))
        if taper == "tool" and c["cone2"] > 0:
            raise ValueError("--taper tool is only implemented for cone2 = 0")
        self.s = GAMMA ** -np.arange(n_units)
        self.Z = np.concatenate([[0.0], np.cumsum(H * self.s)])   # unit k spans Z[k]..Z[k+1] on the axis

    def unit_poly(self, k):
        s, z0 = self.s[k], self.Z[k]
        return [(0.0, z0), (Y1 * s, z0 + A1 * s), (Y1 * s, z0 + A2 * s), (0.0, self.Z[k + 1])]

    def f_unit(self, k, y, z):
        if self.taper == "tool":
            return self.t / 2 - z * self.t1
        return self.s[k] * self.t / 2 - (z - self.Z[k]) * self.t1 - np.abs(y) * self.t2

    def f_node(self, labels, y, z):
        """Half-width at a 2-D node; labels = regions of the triangles around it
        (k = unit k, 100 + k = band in the notch between units k and k+1)."""
        vals = []
        for lab in labels:
            if lab < 100:
                vals.append(self.f_unit(lab, y, z))
            else:
                k = lab - 100
                zj = self.Z[k + 1]
                zt, zb = zj + TOP_SLOPE * y, zj + BOT_SLOPE * y
                w = 0.5 if zb - zt < 1e-12 else min(1.0, max(0.0, (z - zt) / (zb - zt)))
                vals.append((1 - w) * self.f_unit(k, y, zt) + w * self.f_unit(k + 1, y, zb))
        return float(np.mean(vals))


# ------------------------------------------------------------------ 2-D mesh
def _point_in_poly(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xc = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if xc > x:
                inside = not inside
    return inside


def profile_mesh(arm: Arm, h_min: float, h_max: float, grad: float, verbose=False):
    """Quarter profile (y >= 0) of units + band, triangles with region labels."""
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
    gmsh.model.add("profile")
    occ = gmsh.model.occ

    def poly_surface(pts):
        tags = [occ.addPoint(x, y, 0.0) for x, y in pts]
        lines = [occ.addLine(tags[i], tags[(i + 1) % len(tags)]) for i in range(len(tags))]
        return occ.addPlaneSurface([occ.addCurveLoop(lines)])

    surfs = [poly_surface(arm.unit_poly(k)) for k in range(arm.n)]
    zt = arm.Z[-1]
    tools = [poly_surface([(0.0, 0.0), (band_half(0.0), 0.0), (band_half(zt), zt), (0.0, zt)])]
    if arm.fill:
        # reference without joints: fill each V gap up to the outer face of
        # the smaller unit, so only the units themselves are compliant
        for j in range(1, arm.n):
            yf = Y1 * arm.s[j]
            tools.append(poly_surface([(0.0, arm.Z[j]), (yf, arm.Z[j] + TOP_SLOPE * yf),
                                       (yf, arm.Z[j] + BOT_SLOPE * yf)]))
    occ.fragment([(2, s) for s in surfs], [(2, t) for t in tools])
    occ.synchronize()

    # label every fragment by its centre of mass
    labels = {}
    for _, tag in gmsh.model.getEntities(2):
        cx, cz, _ = occ.getCenterOfMass(2, tag)
        lab = None
        for k in range(arm.n):
            if _point_in_poly((cx, cz), arm.unit_poly(k)):
                lab = k
                break
        if lab is None:
            j = int(np.argmin(np.abs(arm.Z[1:-1] - cz))) if arm.n > 1 else 0
            if cz < arm.Z[0] + 0.5 * band_half(0.0):
                lab = 0                       # band below unit 0 (clamped)
            elif cz > arm.Z[-1] - 0.5 * band_half(arm.Z[-1]) and abs(arm.Z[1 + j] - cz) > 1.0:
                lab = arm.n - 1               # band above the last unit (loaded)
            else:
                lab = 100 + j                 # band in the notch between units j and j+1
        labels[tag] = lab

    roots = []
    for j in range(1, arm.n):
        b = band_half(arm.Z[j])
        roots.append((b, arm.Z[j] + TOP_SLOPE * b, arm.Z[j] + BOT_SLOPE * b, arm.s[j]))

    def size(dim, tag, x, y, z, lc):
        best = h_max
        for b, z0, z1, s in roots:
            zc = min(max(y, z0), z1)
            d = math.hypot(x - b, y - zc)
            best = min(best, h_min * s + grad * d)
        return best

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.setSizeCallback(size)
    gmsh.model.mesh.generate(2)

    ntags, coords, _ = gmsh.model.mesh.getNodes()
    index = {int(t): i for i, t in enumerate(ntags)}
    nodes = coords.reshape(-1, 3)[:, :2].copy()          # (y, z)
    tris, tlab = [], []
    for _, tag in gmsh.model.getEntities(2):
        etypes, _, enodes = gmsh.model.mesh.getElements(2, tag)
        for et, en in zip(etypes, enodes):
            if et != 2:
                raise RuntimeError("expected linear triangles")
            tri = np.array([index[int(t)] for t in en]).reshape(-1, 3)
            tris.append(tri)
            tlab.append(np.full(len(tri), labels[tag]))
    version = gmsh.__version__
    gmsh.finalize()
    tris = np.vstack(tris)
    tlab = np.concatenate(tlab)
    used = np.unique(tris)
    remap = -np.ones(len(nodes), dtype=int)
    remap[used] = np.arange(len(used))
    return nodes[used], remap[tris], tlab, version


# ------------------------------------------------------------------ 3-D mesh
def extrude(nodes2d, tris, tlab, fnode, n_x):
    """Extrude along x from 0 to f(node), layers clustered at the free face."""
    N2 = len(nodes2d)
    xi = np.sin(0.5 * np.pi * np.arange(n_x + 1) / n_x)
    P = np.zeros((3, N2 * (n_x + 1)))
    for j, x in enumerate(xi):
        P[0, j * N2:(j + 1) * N2] = x * fnode
        P[1, j * N2:(j + 1) * N2] = nodes2d[:, 0]
        P[2, j * N2:(j + 1) * N2] = nodes2d[:, 1]
    srt = np.sort(tris, axis=1)            # consistent diagonals: a < b < c
    a, b, c = srt[:, 0], srt[:, 1], srt[:, 2]
    tets, lab = [], []
    for j in range(n_x):
        o, o1 = j * N2, (j + 1) * N2
        for tt in ((a + o, b + o, c + o, c + o1), (a + o, b + o, b + o1, c + o1),
                   (a + o, a + o1, b + o1, c + o1)):
            tets.append(np.stack(tt))
            lab.append(tlab)
    T = np.hstack(tets)
    lab = np.concatenate(lab)
    # positive orientation
    v = P[:, T]
    det = np.einsum("ij,ij->j", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], axis=0), v[:, 3] - v[:, 0])
    neg = det < 0
    T[:, neg] = T[:, neg][[0, 2, 1, 3]]
    return P, T, lab


# ------------------------------------------------------------------ FEM
LOADS = {   # name: (omega, symmetry components fixed on x = 0, on y = 0)
    "bend_x": (np.array([1.0, 0.0, 0.0]), ["u^1"], ["u^1", "u^3"]),
    "torsion_z": (np.array([0.0, 0.0, 1.0]), ["u^2", "u^3"], ["u^1", "u^3"]),
    "bend_y": (np.array([0.0, 1.0, 0.0]), ["u^2", "u^3"], ["u^2"]),
}


def solve(P, T, lab, n_units, E=1.0, nu=0.45, loads=("bend_x", "torsion_z", "bend_y")):
    import pypardiso
    from skfem import Basis, ElementTetP2, ElementVector, LinearForm, MeshTet, asm, condense
    from skfem import solve as fsolve
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = MeshTet(P, T)
    e = ElementVector(ElementTetP2())
    basis = Basis(mesh, e)
    lam, mu = lame_parameters(E, nu)
    K = asm(linear_elasticity(lam, mu), basis)
    clamp = np.unique(basis.element_dofs[:, lab == 0])
    x0 = basis.get_dofs(lambda X: np.isclose(X[0], 0.0, atol=1e-9))
    y0 = basis.get_dofs(lambda X: np.isclose(X[1], 0.0, atol=1e-9))
    subs = {k: Basis(mesh, e, elements=np.flatnonzero(lab == k)) for k in range(n_units)}

    def moments(k):
        sb = subs[k]
        X = sb.global_coordinates().value
        dx = sb.dx
        vol = float(np.sum(dx))
        zc = float(np.sum(X[2] * dx)) / vol      # x_c = y_c = 0 for the full unit
        return sb, X, dx, zc

    geo = {k: moments(k) for k in range(n_units)}
    out = {"ndofs": int(basis.N), "nelems": int(T.shape[1])}
    for name in loads:
        om, fx, fy = LOADS[name]
        sb, X4, _, zc4 = geo[n_units - 1]

        @LinearForm
        def couple(v, w):
            r = np.stack([w.x[0], w.x[1], w.x[2] - zc4])
            f = np.stack([om[1] * r[2] - om[2] * r[1], om[2] * r[0] - om[0] * r[2], om[0] * r[1] - om[1] * r[0]])
            return f[0] * v[0] + f[1] * v[1] + f[2] * v[2]

        rhs = asm(couple, sb)
        D = np.unique(np.concatenate([clamp, x0.all(fx), y0.all(fy)]))
        t0 = time.time()
        u = fsolve(*condense(K, rhs, D=D), solver=lambda A, b: pypardiso.spsolve(A.tocsr(), b))
        tsolve = time.time() - t0
        rot = []
        for k in range(n_units):
            sbk, X, dx, zc = geo[k]
            U = sbk.interpolate(u).value
            r = np.stack([X[0], X[1], X[2] - zc])
            cr = np.cross(r, U, axis=0)              # r x u
            num = float(np.sum((om[:, None, None] * cr).sum(0) * dx))
            den = float(np.sum((np.sum(r * r, 0) - np.sum(om[:, None, None] * r, 0) ** 2) * dx))
            rot.append(num / den)
            if k == n_units - 1:
                M = den                               # applied moment (quarter model, couple density 1)
        rot = np.array(rot)
        k_period = [4.0 * M / (rot[k + 1] - rot[k]) for k in range(n_units - 1)]
        out[name] = dict(rotations=rot.tolist(), k_period=k_period, moment_quarter=M, solve_s=tsolve)
    return out


# ------------------------------------------------------------------ checks and cases
def check_bar(h=0.8, n_x=8, E=1.0, nu=0.45):
    """Straight bar 2a x 2b (x by y), 5 segments of length l along z."""
    import gmsh

    a, b, l, n = 8.0, 4.0, 30.0, 5
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    occ.addRectangle(0, 0, 0, b, n * l)
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.model.mesh.generate(2)
    ntags, coords, _ = gmsh.model.mesh.getNodes()
    index = {int(t): i for i, t in enumerate(ntags)}
    nodes = coords.reshape(-1, 3)[:, :2]
    _, _, en = gmsh.model.mesh.getElements(2, 1)
    tris = np.array([index[int(t)] for t in en[0]]).reshape(-1, 3)
    gmsh.finalize()
    zc = nodes[tris].mean(axis=1)[:, 1]
    tlab = np.minimum((zc // l).astype(int), n - 1)
    P, T, lab = extrude(nodes, tris, tlab, np.full(len(nodes), a), n_x)
    res = solve(P, T, lab, n, E, nu)
    G = E / (2 * (1 + nu))
    A, B = 2 * a, 2 * b                      # full section: A along x, B along y
    Ix, Iy = A * B ** 3 / 12, B * A ** 3 / 12
    beta = 1 / 3 - 0.21 * (B / A) * (1 - (B / A) ** 4 / 12)   # Roark, B <= A
    J = beta * A * B ** 3
    ref = {"bend_x": E * Ix / l, "torsion_z": G * J / l, "bend_y": E * Iy / l}
    print(f"bar {A:g} x {B:g} mm, segments {l:g} mm, h {h:g}, {n_x} layers: {res['ndofs']} dofs")
    for name, kr in ref.items():
        k = res[name]["k_period"]
        print(f"  {name:9s} FEM {k[1]:10.2f} {k[2]:10.2f}   beam theory {kr:10.2f}   ratio {k[1] / kr:.4f} {k[2] / kr:.4f}")
    return res, ref


def run_case(case, taper, h_min, h_max, grad, n_x, nu, fill=False):
    arm = Arm(case, taper, fill=fill)
    t0 = time.time()
    nodes, tris, tlab, gver = profile_mesh(arm, h_min, h_max, grad)
    labs_at = [set() for _ in range(len(nodes))]
    for tri, lb in zip(tris, tlab):
        for i in tri:
            labs_at[i].add(int(lb))
    fnode = np.array([arm.f_node(sorted(labs_at[i]), nodes[i, 0], nodes[i, 1]) for i in range(len(nodes))])
    if np.any(fnode <= 0):
        raise ValueError("cone cuts leave no material at some node")
    P, T, lab = extrude(nodes, tris, tlab, fnode, n_x)
    res = solve(P, T, lab, arm.n, 1.0, nu)
    res.update(case=case, taper=taper, fill=fill, h_min=h_min, h_max=h_max, grad=grad, n_x=n_x, nu=nu,
               n_tri=int(len(tris)), gmsh=gver, wall_s=time.time() - t0,
               ligament_half_mm=[float(band_half(z)) for z in arm.Z[1:-1]],
               half_width_at_joint_mm=[float(arm.f_unit(k, 0.0, arm.Z[k])) for k in range(1, arm.n)])
    return res


def summary(res):
    rows = []
    for p in (1, 2):
        kb = res["bend_x"]["k_period"][p]
        kt = res["torsion_z"]["k_period"][p]
        ky = res["bend_y"]["k_period"][p]
        rows.append(dict(period=f"{p}-{p + 1}", k_b=kb, k_t=kt, k_y=ky, kt_kb=kt / kb, ky_kb=ky / kb))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", nargs="*", default=["std", "t60", "t60d"])
    ap.add_argument("--taper", default="self", choices=["self", "tool"])
    ap.add_argument("--hmin", type=float, default=0.25, help="element size at the notch roots of unit 0 (mm)")
    ap.add_argument("--hmax", type=float, default=4.0)
    ap.add_argument("--grad", type=float, default=0.3, help="size growth per mm from the notch roots")
    ap.add_argument("--nx", type=int, default=8, help="element layers across the half thickness")
    ap.add_argument("--nu", type=float, default=0.45)
    ap.add_argument("--fill", action="store_true",
                    help="reference: V gaps filled, only the units are compliant")
    ap.add_argument("--check-bar", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results" / "hinge_stiffness.json"))
    args = ap.parse_args()
    if args.check_bar:
        check_bar()
        return
    out_path = Path(args.out)
    store = json.loads(out_path.read_text()) if out_path.exists() else {}
    for case in args.case:
        res = run_case(case, args.taper, args.hmin, args.hmax, args.grad, args.nx, args.nu, args.fill)
        key = f"{case}/{args.taper}{'/filled' if args.fill else ''}/h{args.hmin:g}/nx{args.nx}/nu{args.nu:g}"
        res["summary"] = summary(res)
        store[key] = res
        print(f"{key}: {res['ndofs']} dofs, {res['wall_s']:.0f} s")
        for r in res["summary"]:
            print(f"   period {r['period']}: k_b {r['k_b']:9.2f}  k_t {r['k_t']:9.2f}  k_y {r['k_y']:9.2f}"
                  f" N*mm/rad per MPa  ->  k_t/k_b {r['kt_kb']:6.2f}  k_y/k_b {r['ky_kb']:6.2f}")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(store, indent=1))


if __name__ == "__main__":
    main()
