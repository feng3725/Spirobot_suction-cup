#!/usr/bin/env python3
"""
3D finite-element model of a single passive suction cup pulled off a TILTED
rigid plane, with checkpoint/resume so that one case can be run in chunks.

This is the 3D counterpart of suction_cup_axisym.py and reuses its
formulation, parameters and load procedure. A tilted substrate breaks the
axial symmetry; the mirror plane y = 0 (containing the cup axis and the tilt
direction) is kept, so only the half cup 0 <= phi <= pi is meshed.

Model
  * Geometry: conical elastomer shell, apex on the axis (z axis), rim outer
    diameter d, wall thickness t = td*d (normal to the wall), wall at
    cone_deg to the base plane z = 0, flat-cut rim (annulus of width
    t/sin(alpha) in z = 0). Rigid stalk bonded to the outer (top) surface for
    R <= r_stalk = 0.15 d. Identical to the axisymmetric model.
  * Mesh: the meridional (s, tau) grid of the axisymmetric model is swept
    around the axis over 0..pi: 27-node (triquadratic) hexahedra, ns along
    the wall (graded towards the rim), nt through the thickness, nph around
    the half circumference. The element row at the axis is collapsed
    (degenerate hexes; the axis nodes are shared), 3x3x3 Gauss rule.
  * Material: compressible neo-Hookean
        W = mu/2 (I1 - 3) - mu ln J + lam/2 (ln J)^2,  lam = 2 mu nu/(1-2 nu)
    total Lagrangian, full Newton with the exact (JAX autodiff) tangent.
  * Boundary conditions: stalk nodes u_x = u_y = 0, u_z = delta (prescribed;
    the cup axis and the stalk stay vertical, the machine moves along the cup
    axis). Mirror plane: u_y = 0 on phi = 0 and phi = pi.
  * Substrate: rigid plane through the rim point (r_o, 0, 0), tilted by theta
    about the y axis so that it touches the undeformed cup at exactly that
    point and falls away towards -x:
        n = (-sin theta, 0, cos theta),  gap g = n . (x - p0),  p0 = (r_o,0,0).
    The contact surface is the inner cup surface plus the flat rim face (the
    same "curve" as the axisymmetric model, swept around the axis).
  * Contact: node-to-plane penalty, k = kpen*mu/t times consistent (reference)
    tributary areas. Regularised Coulomb friction mu_f in the 2D tangent
    plane: tangential penalty spring to an anchor, elastic predictor + radial
    return map (stick/slip), semi-smooth Newton with the non-symmetric
    tangent; anchors are committed only at converged load steps. Frozen-
    anchor energy minimisation is used as a fallback when Newton fails (as in
    the axisymmetric code).
  * Seal: the contact set "forms a closed ring" when every meridian node
    column (phi = 0..pi, axis node excluded) has at least one contact node
    and the contact sets of neighbouring columns touch (8-neighbour
    connectivity on the structured surface grid). The mirror image closes the
    ring on the other half.
  * Cavity: open (ambient) during the preload; sealed at maximum preload if
    the ring is closed. The cavity is bounded by the inner surface out to the
    outermost contact node of each column (face-row granularity), a ruled
    "skirt" from that seal line straight down to the plane, the plane and the
    mirror plane. Its volume follows from the divergence theorem with the
    origin p0 on both the plane and the mirror plane (so those two patches
    contribute nothing):
        V_half = 1/3 [ sum_faces int (x-p0).(x_xi x x_eta) dA
                     + sum_boundary_edges int h (x-p0).(x_xi x n) dxi ]
        h = n.(x-p0).
    Isothermal gas p = p_amb (V0 + Vd)/(V + Vd), Vd = vd_frac * undeformed
    cavity volume; pressure as a conservative follower load through the gas
    energy G(V) = -[C ln((V+Vd)/(V0+Vd)) - p_amb (V - V0)], C = p_amb(V0+Vd).
    The dense rank-one part of the gas Hessian is handled with the
    Sherman-Morrison formula.
  * Detachment: the contact ring opens anywhere (seal_lost). Other ends:
    no_seal (ring never closed at the preload -> pull-off 0),
    no_convergence, max_displacement (pull longer than max_pull_factor*h).
  * Pull-off force: peak stalk force (full cup = 2 x half model) during the
    sealed pull.

Checkpointing: after every committed load step the full state (U, friction
anchors and committed positions, load-step index, step size, phase, cavity
state and seal mask, history, peak) is written atomically to
<out>/<case>/checkpoint.npz and a status.json is updated. With
--time-budget-min the run stops cleanly (status "paused") once the budget is
used; call again with --resume to continue.

Units: mm, N, MPa (= N/mm^2), mm^3.

Example
  python suction_cup_3d.py --d 8 --theta 0 --out results/tilt3d            # chunk 1
  python suction_cup_3d.py --d 8 --theta 0 --out results/tilt3d --resume   # chunk 2..
"""
import argparse
import csv
import json
import math
import os
import sys
import time


def _set_threads(argv):
    """Thread counts must be set before numpy/MKL/JAX are imported."""
    n = None
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = argv[i + 1]
        elif a.startswith("--threads="):
            n = a.split("=", 1)[1]
    if n:
        for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = str(n)
        os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") +
                                   f" --xla_cpu_multi_thread_eigen={'true' if int(n) > 1 else 'false'}"
                                   f" intra_op_parallelism_threads={n}")


if __name__ == "__main__":
    _set_threads(sys.argv)

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spla  # noqa: E402
from scipy import ndimage  # noqa: E402

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

try:
    import pypardiso  # noqa: E402
    HAVE_PARDISO = True
except Exception:  # pragma: no cover
    HAVE_PARDISO = False

P_AMB = 0.101325  # MPa
CKPT_VERSION = 1


# --------------------------------------------------------------------------
# shape functions
# --------------------------------------------------------------------------
_GP = np.array([-math.sqrt(0.6), 0.0, math.sqrt(0.6)])
_GW = np.array([5.0, 8.0, 5.0]) / 9.0


def _q1(x):
    """1D quadratic Lagrange on nodes -1, 0, 1: values and derivatives."""
    N = np.array([0.5 * x * (x - 1), 1 - x * x, 0.5 * x * (x + 1)])
    dN = np.array([x - 0.5, -2 * x, x + 0.5])
    return N, dN


def hex27_tables():
    """Shape-function derivatives (27 qp, 27 nodes, 3) and weights (27,).
    Local node index = a*9 + b*3 + c, a,b,c in {0,1,2}."""
    dN = np.zeros((27, 27, 3))
    w = np.zeros(27)
    q = 0
    for i, xi in enumerate(_GP):
        for j, et in enumerate(_GP):
            for k, ze in enumerate(_GP):
                Na, da = _q1(xi)
                Nb, db = _q1(et)
                Nc, dc = _q1(ze)
                for a in range(3):
                    for b in range(3):
                        for c in range(3):
                            n = a * 9 + b * 3 + c
                            dN[q, n] = [da[a] * Nb[b] * Nc[c], Na[a] * db[b] * Nc[c],
                                        Na[a] * Nb[b] * dc[c]]
                w[q] = _GW[i] * _GW[j] * _GW[k]
                q += 1
    return dN, w


def quad9_tables():
    """9-node quad: N (9 qp, 9), dN (9 qp, 9, 2), w (9,). Local = a*3 + b."""
    N = np.zeros((9, 9))
    dN = np.zeros((9, 9, 2))
    w = np.zeros(9)
    q = 0
    for i, xi in enumerate(_GP):
        for j, et in enumerate(_GP):
            Na, da = _q1(xi)
            Nb, db = _q1(et)
            for a in range(3):
                for b in range(3):
                    N[q, a * 3 + b] = Na[a] * Nb[b]
                    dN[q, a * 3 + b] = [da[a] * Nb[b], Na[a] * db[b]]
            w[q] = _GW[i] * _GW[j]
            q += 1
    return N, dN, w


def line3_tables():
    N = np.zeros((3, 3))
    dN = np.zeros((3, 3))
    for q, x in enumerate(_GP):
        N[q], dN[q] = _q1(x)
    return N, dN, _GW.copy()


# --------------------------------------------------------------------------
# mesh
# --------------------------------------------------------------------------
def build_mesh(d, td, cone_deg, ns, nt, nph, grade=2.0, r_stalk_frac=0.15):
    """Half-cup (0 <= phi <= pi) structured 27-node hex mesh.

    Returns a dict with node coordinates X (nn,3), elements E (ne,27),
    the surface grid sn (Nc, Nk) of global node ids (c = 0 axis ... rim outer
    corner, k = phi index), stalk / mirror node sets and geometry data."""
    a = math.radians(cone_deg)
    t = td * d
    w = t / math.sin(a)
    r_o = d / 2.0
    r_i = r_o - w
    if r_i <= 0.05 * r_o:
        raise ValueError("rim annulus leaves no cavity; use larger cone angle or thinner wall")
    S, T, K = 2 * ns + 1, 2 * nt + 1, 2 * nph + 1
    s = np.linspace(0.0, 1.0, S) ** grade
    tau = np.linspace(0.0, 1.0, T)
    phi = np.linspace(0.0, math.pi, K)
    nid = -np.ones((S, T, K), dtype=np.int64)
    X = []
    for i in range(S):
        for j in range(T):
            rr = r_i + tau[j] * (r_o - r_i)
            R = (1.0 - s[i]) * rr
            Z = s[i] * math.tan(a) * rr
            if i == S - 1:  # axis: one node per j
                nid[i, j, :] = len(X)
                X.append([0.0, 0.0, Z])
                continue
            for k in range(K):
                nid[i, j, k] = len(X)
                X.append([R * math.cos(phi[k]), R * math.sin(phi[k]), Z])
    X = np.array(X)
    X[np.abs(X) < 1e-14] = 0.0
    X[nid[:, :, 0].ravel(), 1] = 0.0
    X[nid[:, :, K - 1].ravel(), 1] = 0.0

    dN, wq = hex27_tables()
    elems = []
    for ia in range(ns):
        for jb in range(nt):
            for kc in range(nph):
                e = [nid[2 * ia + aa, 2 * jb + bb, 2 * kc + cc]
                     for aa in range(3) for bb in range(3) for cc in range(3)]
                elems.append(e)
    E = np.array(elems, dtype=np.int64)
    # orientation: positive Jacobian at all Gauss points
    Jc = np.einsum("eia,qib->eqab", X[E], dN)
    det = np.linalg.det(Jc)
    if np.all(det < 0):
        perm = np.array([aa * 9 + bb * 3 + (2 - cc) for aa in range(3) for bb in range(3)
                         for cc in range(3)])
        E = E[:, perm]
    elif not np.all(det > 0):
        raise RuntimeError("mixed Jacobian signs in reference mesh")

    # surface grid: axis -> inner surface -> rim inner corner -> rim face -> outer corner
    rows = [nid[S - 1 - c, 0, :] for c in range(S)] + [nid[0, jj, :] for jj in range(1, T)]
    sn = np.array(rows, dtype=np.int64)  # (Nc, K)
    outer = nid[:, T - 1, :]
    R_all = np.hypot(X[:, 0], X[:, 1])
    r_stalk = r_stalk_frac * d
    stalk = np.unique(outer[R_all[outer] <= r_stalk + 1e-12])
    mirror = np.unique(np.concatenate([nid[:, :, 0].ravel(), nid[:, :, K - 1].ravel()]))
    h_inner = r_i * math.tan(a)
    geom = dict(d=d, t=t, w=w, r_i=r_i, r_o=r_o, h_inner=h_inner, cone_deg=cone_deg,
                r_stalk=r_stalk, V_cav0=math.pi * r_i ** 2 * h_inner / 3.0,
                S=S, T=T, K=K, ns=ns, nt=nt, nph=nph, c_rim_inner=S - 1)
    return dict(X=X, E=E, sn=sn, stalk=stalk, mirror=mirror, geom=geom, nid=nid)


# --------------------------------------------------------------------------
# JAX kernels
# --------------------------------------------------------------------------
def _elem_W(ue, dNdX, wq, mu, lam):
    H = jnp.einsum("ia,qib->qab", ue, dNdX)
    F = jnp.eye(3)[None] + H
    J = jnp.linalg.det(F)
    I1 = jnp.sum(F * F, axis=(1, 2))
    lnJ = jnp.log(J)
    W = 0.5 * mu * (I1 - 3) - mu * lnJ + 0.5 * lam * lnJ ** 2
    return jnp.sum(W * wq)


_eW = jax.vmap(_elem_W, in_axes=(0, 0, 0, None, None))
_eG = jax.vmap(jax.grad(_elem_W), in_axes=(0, 0, 0, None, None))
_eH = jax.vmap(jax.hessian(_elem_W), in_axes=(0, 0, 0, None, None))


@jax.jit
def elastic_energy(ue, dNdX, wq, mu, lam):
    return jnp.sum(_eW(ue, dNdX, wq, mu, lam))


@jax.jit
def elastic_grad(ue, dNdX, wq, mu, lam):
    return _eG(ue, dNdX, wq, mu, lam)


def _W_point(F, mu, lam):
    J = jnp.linalg.det(F)
    lnJ = jnp.log(J)
    return 0.5 * mu * (jnp.sum(F * F) - 3) - mu * lnJ + 0.5 * lam * lnJ ** 2


_P_point = jax.vmap(jax.vmap(jax.grad(_W_point), in_axes=(0, None, None)), in_axes=(0, None, None))
_A_point = jax.vmap(jax.vmap(jax.hessian(_W_point), in_axes=(0, None, None)), in_axes=(0, None, None))


@jax.jit
def elastic_grad_hess(ue, dNdX, wq, mu, lam):
    """Element gradients (ne,27,3) and Hessians (ne,27,3,27,3) from the
    pointwise first Piola stress P = dW/dF and tangent A = d2W/dF2
    (much cheaper than differentiating the element energy twice)."""
    F = jnp.eye(3)[None, None] + jnp.einsum("eia,eqib->eqab", ue, dNdX)
    P = _P_point(F, mu, lam)  # (e,q,3,3)
    A = _A_point(F, mu, lam)  # (e,q,3,3,3,3)
    dw = dNdX * wq[:, :, None, None]
    ge = jnp.einsum("eqiB,eqaB->eia", dw, P)
    T = jnp.einsum("eqiA,eqaAbB->eqiabB", dw, A)
    He = jnp.einsum("eqiabB,eqjB->eiajb", T, dNdX)
    return ge, He


_QN, _QdN, _QW = quad9_tables()
_LN, _LdN, _LW = line3_tables()
_QN, _QdN, _QW, _LN, _LdN, _LW = map(jnp.asarray, (_QN, _QdN, _QW, _LN, _LdN, _LW))


def _face_vol(xf, p0):
    """1/3 int (x-p0).(x_xi x x_eta) over a 9-node face (parametric orientation)."""
    x = _QN @ xf - p0
    dx = jnp.einsum("qib,ia->qab", _QdN, xf)  # (q, xyz, xi/eta)
    cr = jnp.cross(dx[:, :, 0], dx[:, :, 1])
    return jnp.sum(_QW * jnp.sum(x * cr, axis=1)) / 3.0


def _edge_vol(xe, p0, n):
    """1/3 int h (x-p0).(x_xi x n) along a 3-node edge (skirt down to the plane)."""
    x = _LN @ xe - p0
    dx = _LdN @ xe
    h = x @ n
    cr = jnp.cross(dx, n[None, :])
    return jnp.sum(_LW * h * jnp.sum(x * cr, axis=1)) / 3.0


_fV = jax.jit(jax.vmap(_face_vol, in_axes=(0, None)))
_fG = jax.jit(jax.vmap(jax.grad(_face_vol), in_axes=(0, None)))
_fH = jax.jit(jax.vmap(jax.hessian(_face_vol), in_axes=(0, None)))
_lV = jax.jit(jax.vmap(_edge_vol, in_axes=(0, None, None)))
_lG = jax.jit(jax.vmap(jax.grad(_edge_vol), in_axes=(0, None, None)))
_lH = jax.jit(jax.vmap(jax.hessian(_edge_vol), in_axes=(0, None, None)))


# --------------------------------------------------------------------------
# linear solver
# --------------------------------------------------------------------------
class LinSolver:
    """Factorise once, solve several right-hand sides (PARDISO if available)."""

    def __init__(self):
        self.use_pardiso = HAVE_PARDISO
        if self.use_pardiso:
            self.ps = pypardiso.PyPardisoSolver(mtype=11)

    def factor(self, A):
        self.A = A.tocsr()
        self.A.sort_indices()
        if self.use_pardiso:
            self.ps.factorize(self.A)
        else:
            self.lu = spla.splu(self.A.tocsc())

    def solve(self, b):
        if self.use_pardiso:
            return self.ps.solve(self.A, b)
        return self.lu.solve(b)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class SuctionCup3D:
    def __init__(self, d=8.0, theta_deg=0.0, td=0.1, mu=0.2, nu=0.45, cone_deg=30.0,
                 mu_f=0.5, ns=20, nt=4, nph=8, kpen=1e3, vd_frac=0.01,
                 r_stalk_frac=0.15, grade=2.0, tol_rel=1e-8, seal_tol=None, verbose=True,
                 active_dp=None):
        self.p = dict(d=d, theta_deg=theta_deg, td=td, mu=mu, nu=nu, cone_deg=cone_deg,
                      mu_f=mu_f, ns=ns, nt=nt, nph=nph, kpen=kpen, vd_frac=vd_frac,
                      r_stalk_frac=r_stalk_frac, grade=grade, tol_rel=tol_rel,
                      seal_tol=seal_tol)
        # ACTIVE vacuum: pump holds the cavity at p_amb - active_dp [MPa] after
        # sealing. None = passive cup (original code path; the key is only
        # added when active so that passive checkpoints still resume).
        if active_dp is not None:
            if not 0 < active_dp < P_AMB:
                raise ValueError("active dp must be in (0, p_amb)")
            self.p["active_dp"] = float(active_dp)
        self.active_dp = active_dp
        self.verbose = verbose
        m = build_mesh(d, td, cone_deg, ns, nt, nph, grade, r_stalk_frac)
        self.X, self.E, self.sn, self.geom = m["X"], m["E"], m["sn"], m["geom"]
        self.stalk, self.mirror = m["stalk"], m["mirror"]
        self.nn = len(self.X)
        self.ndof = 3 * self.nn
        self.mu, self.lam = mu, 2 * mu * nu / (1 - 2 * nu)
        th = math.radians(theta_deg)
        self.n = np.array([-math.sin(th), 0.0, math.cos(th)])
        self.p0 = np.array([self.geom["r_o"], 0.0, 0.0])
        self.P = np.eye(3) - np.outer(self.n, self.n)
        self.jn, self.jp0 = jnp.asarray(self.n), jnp.asarray(self.p0)

        # element tables
        dN, wq = hex27_tables()
        Xe = self.X[self.E]
        J = np.einsum("eia,qib->eqab", Xe, dN)
        detJ = np.linalg.det(J)
        Jinv = np.linalg.inv(J)
        self.dNdX = jnp.asarray(np.einsum("qib,eqba->eqia", dN, Jinv))
        self.wq = jnp.asarray(wq[None, :] * detJ)
        self.vol_solid = float(np.sum(self.wq))
        ed = (3 * self.E[:, :, None] + np.arange(3)[None, None, :]).reshape(len(self.E), 81)
        self.edofs = ed

        # sparse pattern (elastic pattern contains all node blocks and face couplings)
        rows = np.repeat(ed, 81, axis=1).ravel()
        cols = np.tile(ed, (1, 81)).ravel()
        Kp = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.ndof,) * 2).tocsr()
        Kp.sum_duplicates()
        Kp.sort_indices()
        self.indptr, self.indices = Kp.indptr.copy(), Kp.indices.copy()
        self.nnz = Kp.nnz
        self.keys = np.repeat(np.arange(self.ndof, dtype=np.int64), np.diff(self.indptr)) * self.ndof \
            + self.indices
        self.emap = self._map(rows, cols)
        # Dirichlet: stalk xyz, mirror y
        fixed = np.zeros(self.ndof, bool)
        fixed[3 * self.stalk] = fixed[3 * self.stalk + 1] = fixed[3 * self.stalk + 2] = True
        fixed[3 * self.mirror + 1] = True
        self.fixed = fixed
        self.free = np.where(~fixed)[0]
        self.stalk_z = 3 * self.stalk + 2
        self.stalk_x = 3 * self.stalk
        Kp.data = np.arange(1, self.nnz + 1, dtype=float)
        Kff = Kp[self.free][:, self.free].tocsr()
        Kff.sort_indices()
        self.ff_indptr, self.ff_indices = Kff.indptr, Kff.indices
        self.ff_map = Kff.data.astype(np.int64) - 1

        # surface: unique contact nodes, faces, edges
        sn = self.sn
        self.Nc, self.Nk = sn.shape
        self.nrows = (self.Nc - 1) // 2
        self.cn, inv = np.unique(sn, return_inverse=True)
        self.sidx = inv.reshape(sn.shape)  # index into cn
        self.cn_dofs = 3 * self.cn[:, None] + np.arange(3)[None, :]
        fn_ = []
        for ce in range(self.nrows):
            for ke in range(nph):
                fn_.append([sn[2 * ce + a, 2 * ke + b] for a in range(3) for b in range(3)])
        self.faces = np.array(fn_, dtype=np.int64).reshape(self.nrows, nph, 9)
        # c-edges at node rows 2r (r = 1..nrows), increasing k
        ce_ = [[[sn[2 * r, 2 * ke + b] for b in range(3)] for ke in range(nph)]
               for r in range(1, self.nrows + 1)]
        self.cedges = np.array(ce_, dtype=np.int64)  # (nrows, nph, 3)
        # k-edges at node cols 2kk (kk = 1..nph-1), increasing c
        ke_ = [[[sn[2 * ce + a, 2 * kk] for a in range(3)] for kk in range(1, nph)]
               for ce in range(self.nrows)]
        self.kedges = np.array(ke_, dtype=np.int64).reshape(self.nrows, max(nph - 1, 0), 3)
        # tributary (reference) areas of the contact nodes
        A = np.zeros(len(self.cn))
        Xf = self.X[self.faces.reshape(-1, 9)]
        dX = np.einsum("qib,fia->fqab", np.asarray(_QdN), Xf)
        jac = np.linalg.norm(np.cross(dX[..., 0], dX[..., 1]), axis=-1)  # (f,q)
        contrib = np.einsum("fq,q,qi->fi", jac, np.asarray(_QW), np.asarray(_QN))
        fidx = self.sidx_of(self.faces.reshape(-1, 9))
        np.add.at(A, fidx.ravel(), contrib.ravel())
        self.Ac = np.maximum(A, 1e-9 * A.max())
        self.k = kpen * mu / self.geom["t"]
        self.kA = self.k * self.Ac
        # seal tolerance: interpolated gaps below this count as sealed. Default
        # (None) = p_amb / k, the penalty penetration at ambient pressure, i.e.
        # the resolution of the penalty contact itself (0.4 um for d = 8 mm).
        self.seal_tol = P_AMB / self.k if seal_tol is None else float(seal_tol)
        self.mu_f = mu_f
        self.friction = mu_f > 0
        # volume orientation sign: undeformed full-mask cavity must be positive
        self.vsign = 1.0
        self.set_mask(np.full(nph, self.nrows))
        Vraw = self.volume(np.zeros(self.ndof))
        self.vsign = 1.0 if Vraw > 0 else -1.0
        self.V_half_full_ref = abs(Vraw)
        self.force_scale = mu * (d / 2) ** 2
        self.tol = tol_rel * self.force_scale
        self.lin = LinSolver()
        self.n_newton = self.n_iter = self.n_fallback = 0
        self.t_factor = self.t_assemble = 0.0
        self.reset_state()

    # ---- state ---------------------------------------------------------
    def reset_state(self):
        self.U = np.zeros(self.ndof)
        self.anchor = np.full((len(self.cn), 3), np.nan)
        self.x_prev = self.X[self.cn].copy()
        self.frozen = False
        self.gas = None
        self.set_mask(np.zeros(self.p["nph"], dtype=np.int64))

    def sidx_of(self, nodes):
        return np.searchsorted(self.cn, nodes)

    def _map(self, rows, cols):
        k = rows.astype(np.int64) * self.ndof + cols
        idx = np.searchsorted(self.keys, k)
        if np.any(self.keys[np.minimum(idx, len(self.keys) - 1)] != k):
            raise RuntimeError("entry outside sparse pattern")
        return idx

    # ---- seal mask / volume -------------------------------------------
    def set_mask(self, m):
        """m[ke] = number of included face rows (from the axis) in face column ke."""
        m = np.asarray(m, dtype=np.int64)
        self.mask = m.copy()
        nr, nph = self.nrows, self.p["nph"]
        fm = (np.arange(nr)[:, None] < m[None, :]).astype(float)  # (nr, nph)
        fm_ext = np.vstack([fm, np.zeros((1, nph))])
        wc = fm_ext[:-1] - fm_ext[1:]  # edge at row r+1 (outer side of row r)
        wk = fm[:, 1:] - fm[:, :-1] if nph > 1 else np.zeros((nr, 0))
        self.fm, self.wc, self.wk = fm, wc, wk
        self.f_sel = np.where(fm.ravel() != 0)[0]
        self.c_sel = np.where(wc.ravel() != 0)[0]
        self.k_sel = np.where(wk.ravel() != 0)[0]

    def _vol_parts(self, U):
        x = self.X + U.reshape(-1, 3)
        F = self.faces.reshape(-1, 9)[self.f_sel]
        C = self.cedges.reshape(-1, 3)[self.c_sel]
        Kk = self.kedges.reshape(-1, 3)[self.k_sel]
        return x, F, C, Kk

    def volume(self, U):
        x, F, C, Kk = self._vol_parts(U)
        V = 0.0
        if len(F):
            V += float(jnp.sum(_fV(jnp.asarray(x[F]), self.jp0)))
        if len(C):
            V += float(jnp.sum(jnp.asarray(self.wc.ravel()[self.c_sel]) *
                               _lV(jnp.asarray(x[C]), self.jp0, self.jn)))
        if len(Kk):
            V += float(jnp.sum(jnp.asarray(self.wk.ravel()[self.k_sel]) *
                               _lV(jnp.asarray(x[Kk]), self.jp0, self.jn)))
        return self.vsign * V

    def volume_gh(self, U, need_H=True):
        """Half-cavity volume, gradient (ndof,), Hessian as (rows, cols, vals)."""
        x, F, C, Kk = self._vol_parts(U)
        g = np.zeros(self.ndof)
        V = 0.0
        R, Cc, Vv = [], [], []
        for nodes, w, kind in ((F, np.ones(len(F)), "f"), (C, self.wc.ravel()[self.c_sel], "e"),
                               (Kk, self.wk.ravel()[self.k_sel], "e")):
            if len(nodes) == 0:
                continue
            w = self.vsign * w
            xs = jnp.asarray(x[nodes])
            if kind == "f":
                v, gr = _fV(xs, self.jp0), _fG(xs, self.jp0)
                hs = _fH(xs, self.jp0) if need_H else None
            else:
                v, gr = _lV(xs, self.jp0, self.jn), _lG(xs, self.jp0, self.jn)
                hs = _lH(xs, self.jp0, self.jn) if need_H else None
            V += float(np.sum(w * np.asarray(v)))
            nd = (3 * nodes[:, :, None] + np.arange(3)).reshape(len(nodes), -1)
            np.add.at(g, nd.ravel(), (w[:, None] * np.asarray(gr).reshape(len(nodes), -1)).ravel())
            if need_H:
                m = nd.shape[1]
                R.append(np.repeat(nd, m, axis=1).ravel())
                Cc.append(np.tile(nd, (1, m)).ravel())
                Vv.append((w[:, None, None] * np.asarray(hs).reshape(len(nodes), m, m)).ravel())
        return V, g, (R, Cc, Vv)

    # ---- contact helpers ------------------------------------------------
    def xc(self, U):
        return self.X[self.cn] + U.reshape(-1, 3)[self.cn]

    def gaps(self, U):
        return (self.xc(U) - self.p0) @ self.n

    @staticmethod
    def _ring_closed(act):
        """act (rows, cols): every column has contact and neighbouring columns'
        contact sets touch (8-neighbour connectivity)."""
        has = act.any(axis=0)
        dil = act.copy()
        dil[1:] |= act[:-1]
        dil[:-1] |= act[1:]
        conn = np.all(np.any(dil[:, :-1] & act[:, 1:], axis=0)) if act.shape[1] > 1 else True
        return bool(np.all(has) and conn), has

    _NSUB = 4  # sub-samples per face edge for the interpolated ring check

    def fine_gap_grid(self, U, return_x=False):
        """Gap of the interpolated (9-node) contact surface sampled on a
        (4*nrows+1) x (4*nph+1) grid that includes all nodes."""
        if not hasattr(self, "_Nsub"):
            pts = np.linspace(-1, 1, self._NSUB + 1)
            Ns = np.zeros((len(pts), len(pts), 9))
            for i, xi in enumerate(pts):
                for j, et in enumerate(pts):
                    Na, _ = _q1(xi)
                    Nb, _ = _q1(et)
                    Ns[i, j] = np.outer(Na, Nb).ravel()
            self._Nsub = Ns
        x = self.X + U.reshape(-1, 3)
        xf = x[self.faces]  # (nr, nph, 9, 3)
        xs = np.einsum("ijn,rkna->rkija", self._Nsub, xf)  # (nr, nph, n+1, n+1, 3)
        n = self._NSUB
        XG = np.zeros((n * self.nrows + 1, n * self.p["nph"] + 1, 3))
        for i in range(n + 1):
            for j in range(n + 1):
                # rows i, i+n, ... <- faces 0..nr-1 (shared edges written twice, same values)
                XG[i::n, j::n][:self.nrows, :self.p["nph"]] = xs[:, :, i, j]
        G = (XG - self.p0) @ self.n
        return (G, XG) if return_x else G

    def ring_info(self, U):
        """Seal ring analysis. 'closed' uses the interpolated surface sampled
        between the nodes (robust for seal lines that cross the mesh
        diagonally); 'closed_nodes' uses the contact nodes only."""
        act = (self.gaps(U) < 0.0)[self.sidx]  # (Nc, Nk)
        act[0, :] = False  # the shared axis node does not close a ring
        closed_nodes, has = self._ring_closed(act)
        Gf, Xf = self.fine_gap_grid(U, return_x=True)
        actf = Gf < self.seal_tol
        actf[0, :] = False
        # the seal is a connected contact component that closes the ring by
        # itself; separate contact patches outside it (which would trap
        # ambient air) are not part of the seal
        lab, nlab = ndimage.label(actf, structure=np.ones((3, 3), dtype=int))
        ring = np.zeros_like(actf)
        for lb in range(1, nlab + 1):
            comp = lab == lb
            if self._ring_closed(comp)[0]:
                ring |= comp
        closed = bool(ring.any())
        n = self._NSUB
        hasf = ring.any(axis=0)
        kf = np.where(hasf, ring.shape[0] - 1 - np.argmax(ring[::-1], axis=0), -1)
        mask = np.zeros(self.p["nph"], dtype=np.int64)
        for ke in range(self.p["nph"]):
            km = int(np.max(kf[n * ke:n * ke + n + 1]))
            mask[ke] = min(int(math.ceil(km / n)), self.nrows) if km >= 1 else 0
        Rk = np.array([np.hypot(*Xf[kf[j], j, :2]) if kf[j] >= 0 else np.nan
                       for j in range(len(kf))])
        crim = self.geom["c_rim_inner"]
        rim_all = bool(np.all(act[crim:, :].any(axis=0)))
        return dict(closed=closed, closed_nodes=closed_nodes, has=has, mask=mask, rim_all=rim_all,
                    frac_cols=float(np.mean(has)), seal_R=Rk, n_patches=int(nlab),
                    n_contact=int(np.sum(self.gaps(U) < 0)))

    def trial_anchor(self):
        return np.where(np.isfinite(self.anchor), self.anchor, self.x_prev)

    def friction_state(self, U):
        x = self.xc(U)
        g = (x - self.p0) @ self.n
        act = g < 0
        fn = self.kA * np.maximum(-g, 0.0)
        ftr = self.kA[:, None] * ((x - self.trial_anchor()) @ self.P)
        nt = np.linalg.norm(ftr, axis=1)
        if np.isfinite(self.mu_f):
            stick = act & (nt <= self.mu_f * fn)
        else:
            stick = act.copy()
        e = ftr / np.maximum(nt, 1e-300)[:, None]
        ft = np.where(stick[:, None], ftr,
                      np.where(act[:, None], (self.mu_f * fn)[:, None] * e if np.isfinite(self.mu_f)
                               else 0.0, 0.0))
        return act, stick, ft, fn, e, nt, g

    # ---- energy / gradient / Hessian ----------------------------------
    def energy(self, U):
        ue = jnp.asarray(U.reshape(-1, 3)[self.E])
        Ee = float(elastic_energy(ue, self.dNdX, self.wq, self.mu, self.lam))
        if not np.isfinite(Ee):
            return np.inf
        g = self.gaps(U)
        Ec = 0.5 * np.sum(self.kA * np.minimum(g, 0.0) ** 2)
        if self.frozen:
            a = np.isfinite(self.anchor[:, 0])
            dt = (self.xc(U) - np.nan_to_num(self.anchor)) @ self.P
            Ec += 0.5 * np.sum(np.where(a, self.kA * np.sum(dt * dt, axis=1), 0.0))
        Eg = 0.0
        if self.gas is not None and self.gas.get("active"):
            # pump-regulated cavity: G(V) = dp (V - V0) (half model)
            Eg = self.gas["dp"] * (self.volume(U) - self.gas["V0"])
        elif self.gas is not None:
            V = self.volume(U)
            Vt = V + self.gas["Vd"]
            if Vt <= 0:
                return np.inf
            Eg = -(self.gas["C"] * math.log(Vt / self.gas["Vt0"]) - P_AMB * (V - self.gas["V0"]))
        return Ee + Ec + Eg

    def _blocks(self, nodes, B):
        d3 = 3 * nodes[:, None] + np.arange(3)[None, :]
        r = np.repeat(d3[:, :, None], 3, axis=2).ravel()
        c = np.repeat(d3[:, None, :], 3, axis=1).ravel()
        return r, c, B.ravel()

    def grad_hess(self, U, need_K=True):
        t0 = time.time()
        ue = jnp.asarray(U.reshape(-1, 3)[self.E])
        if need_K:
            ge, He = elastic_grad_hess(ue, self.dNdX, self.wq, self.mu, self.lam)
            He = np.asarray(He).reshape(-1)
        else:
            ge = elastic_grad(ue, self.dNdX, self.wq, self.mu, self.lam)
        ge = np.asarray(ge).reshape(len(self.E), 81)
        g = np.bincount(self.edofs.ravel(), weights=ge.ravel(), minlength=self.ndof)
        er, ec, ev = [], [], []
        x = self.xc(U)
        gap = (x - self.p0) @ self.n
        act = gap < 0
        # normal penalty
        fnv = self.kA * np.minimum(gap, 0.0)
        np.add.at(g, self.cn_dofs.ravel(), (fnv[:, None] * self.n[None, :]).ravel())
        if need_K and act.any():
            B = self.kA[act][:, None, None] * np.outer(self.n, self.n)[None]
            r, c, v = self._blocks(self.cn[act], B)
            er.append(r); ec.append(c); ev.append(v)
        if self.frozen:
            a = np.isfinite(self.anchor[:, 0])
            dt = (x - np.nan_to_num(self.anchor)) @ self.P
            f = np.where(a[:, None], self.kA[:, None] * dt, 0.0)
            np.add.at(g, self.cn_dofs.ravel(), f.ravel())
            if need_K and a.any():
                B = self.kA[a][:, None, None] * self.P[None]
                r, c, v = self._blocks(self.cn[a], B)
                er.append(r); ec.append(c); ev.append(v)
        elif self.friction:
            act, stick, ft, fn, e, nt, _ = self.friction_state(U)
            np.add.at(g, self.cn_dofs.ravel(), ft.ravel())
            if need_K:
                if stick.any():
                    B = self.kA[stick][:, None, None] * self.P[None]
                    r, c, v = self._blocks(self.cn[stick], B)
                    er.append(r); ec.append(c); ev.append(v)
                slip = act & ~stick
                if np.isfinite(self.mu_f) and slip.any():
                    es = e[slip]
                    kA = self.kA[slip]
                    ratio = fn[slip] / np.maximum(nt[slip], 1e-300)
                    B = self.mu_f * kA[:, None, None] * (
                        -es[:, :, None] * self.n[None, None, :]
                        + ratio[:, None, None] * (self.P[None] - es[:, :, None] * es[:, None, :]))
                    r, c, v = self._blocks(self.cn[slip], B)
                    er.append(r); ec.append(c); ev.append(v)
        rank1 = None
        if self.gas is not None and self.gas.get("active"):
            # constant pressure difference: gradient dp dV, Hessian dp d2V
            # (no rank-one term)
            _, dV, (hr, hc, hv) = self.volume_gh(U, need_H=need_K)
            dp = self.gas["dp"]
            g += dp * dV
            if need_K:
                for r, c, v in zip(hr, hc, hv):
                    er.append(r); ec.append(c); ev.append(dp * v)
        elif self.gas is not None:
            V, dV, (hr, hc, hv) = self.volume_gh(U, need_H=need_K)
            Vt = V + self.gas["Vd"]
            if Vt <= 0:  # only reached by line-search trial points
                g[:] = np.nan
                Vt = 1e-300
            C = self.gas["C"]
            G1 = P_AMB - C / Vt
            G2 = C / Vt ** 2 if Vt > 1e-100 else 0.0
            g += G1 * dV
            if need_K:
                for r, c, v in zip(hr, hc, hv):
                    er.append(r); ec.append(c); ev.append(G1 * v)
                rank1 = (G2, dV)
        if not need_K:
            self.t_assemble += time.time() - t0
            return g, None, None
        data = np.bincount(self.emap, weights=He, minlength=self.nnz)
        if er:
            r = np.concatenate(er); c = np.concatenate(ec); v = np.concatenate(ev)
            data += np.bincount(self._map(r, c), weights=v, minlength=self.nnz)
        Kff = sp.csr_matrix((data[self.ff_map], self.ff_indices, self.ff_indptr),
                            shape=(len(self.free),) * 2)
        self.t_assemble += time.time() - t0
        return g, Kff, rank1

    # ---- Newton --------------------------------------------------------
    def _solve_lin(self, Kff, rank1, gf, need_descent):
        dscale = np.mean(np.abs(Kff.diagonal()))
        shift = 0.0
        u = rank1[1][self.free] if rank1 is not None else None
        for _ in range(8):
            A = Kff if shift == 0 else (Kff + shift * sp.identity(Kff.shape[0], format="csr")).tocsr()
            try:
                t0 = time.time()
                self.lin.factor(A)
                x1 = self.lin.solve(-gf)
                if u is not None:
                    G2 = rank1[0]
                    x2 = self.lin.solve(u)
                    du = x1 - G2 * x2 * (u @ x1) / (1.0 + G2 * (u @ x2))
                else:
                    du = x1
                self.t_factor += time.time() - t0
            except Exception:
                du = np.full(len(gf), np.nan)
            if np.all(np.isfinite(du)) and (not need_descent or gf @ du < 0):
                return du
            shift = dscale * 1e-4 if shift == 0 else shift * 10
        return None

    def newton(self, U, maxit=40):
        f = self.free
        self.n_newton += 1
        tol = self.tol
        if self.friction and not self.frozen:
            g, K, r1 = self.grad_hess(U)
            phi = np.sum(g[f] ** 2)
            if not np.isfinite(phi):
                return None
            for it in range(maxit):
                self.n_iter += 1
                gf = g[f]
                if np.max(np.abs(gf)) < tol:
                    return U
                du = self._solve_lin(K, r1, gf, need_descent=False)
                if du is None:
                    return None
                alpha, ok = 1.0, False
                for _ in range(20):
                    Un = U.copy()
                    Un[f] += alpha * du
                    gn_, _, _ = self.grad_hess(Un, need_K=False)
                    phin = np.sum(gn_[f] ** 2)
                    if np.isfinite(phin) and phin <= (1 - 1e-4 * alpha) * phi:
                        ok = True
                        break
                    alpha *= 0.5
                if not ok:
                    return U if np.max(np.abs(gf)) < 1e3 * tol else None
                U = Un
                g, K, r1 = self.grad_hess(U)
                phi = np.sum(g[f] ** 2)
            return U if np.max(np.abs(g[f])) < 1e3 * tol else None
        E0 = self.energy(U)
        if not np.isfinite(E0):
            return None
        for it in range(maxit):
            self.n_iter += 1
            g, K, r1 = self.grad_hess(U)
            gf = g[f]
            gn = np.max(np.abs(gf))
            if gn < tol:
                return U
            du = self._solve_lin(K, r1, gf, need_descent=True)
            if du is None:
                return None
            alpha, slope, accepted = 1.0, gf @ du, False
            for _ in range(25):
                Un = U.copy()
                Un[f] += alpha * du
                En = self.energy(Un)
                if np.isfinite(En) and En <= E0 + 1e-4 * alpha * slope + 1e-13 * abs(E0):
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                return U if gn < 1e3 * tol else None
            U, E0 = Un, En
        g, _, _ = self.grad_hess(U, need_K=False)
        return U if np.max(np.abs(g[f])) < 1e3 * tol else None

    def solve_step(self, delta, U_guess, U_pred=None):
        """Equilibrium at stalk displacement delta; while sealed, the seal mask
        is updated to the outermost contact nodes and the step re-solved."""
        U = U_guess.copy()
        U[self.stalk_z] = delta
        U[self.stalk_x] = 0.0
        U[3 * self.stalk + 1] = 0.0
        for it_seal in range(8):
            U0 = U
            U = None
            if it_seal == 0 and U_pred is not None:
                # linear extrapolation of the last committed increment
                Up = U_pred.copy()
                Up[self.stalk_z] = delta
                Up[self.stalk_x] = 0.0
                Up[3 * self.stalk + 1] = 0.0
                U = self.newton(Up)
            if U is None:
                U = self.newton(U0)
            if U is None and self.friction:
                self.frozen = True
                Uf = self.newton(U0)
                self.frozen = False
                if Uf is not None:
                    self.n_fallback += 1
                    U = self.newton(Uf)
                    if U is None:
                        U = Uf
            if U is None:
                return None
            if self.gas is None:
                break
            ri = self.ring_info(U)
            if not ri["closed"]:
                break
            m = ri["mask"]
            if np.array_equal(m, self.mask):
                break
            self.set_mask(m)
        return U

    def commit(self, U):
        if self.friction:
            act, stick, ft, fn, e, nt, _ = self.friction_state(U)
            x = self.xc(U)
            a = self.trial_anchor()
            slip = act & ~stick
            newa = np.where(stick[:, None], a, np.nan)
            if np.isfinite(self.mu_f):
                newa = np.where(slip[:, None], x - (self.mu_f * fn / self.kA)[:, None] * e, newa)
            self.anchor = newa
            self.x_prev = x.copy()

    def reaction(self, U):
        """Full-cup stalk force (z, +ve = pulling up) and lateral force (x)."""
        g, _, _ = self.grad_hess(U, need_K=False)
        return 2.0 * float(np.sum(g[self.stalk_z])), 2.0 * float(np.sum(g[self.stalk_x]))

    def force_parts(self, U):
        """Full-cup z forces on the cup from the substrate contact (normal +
        friction) and from the cavity gas. At equilibrium their sum equals
        the stalk force (the elastic forces sum to zero)."""
        x = self.xc(U)
        gap = (x - self.p0) @ self.n
        f = (self.kA * np.minimum(gap, 0.0))[:, None] * self.n[None, :]
        if self.friction:
            f = f + self.friction_state(U)[2]
        fc = 2.0 * float(np.sum(f[:, 2]))
        fg = 0.0
        if self.gas is not None:
            V, dV, _ = self.volume_gh(U, need_H=False)
            if self.gas.get("active"):
                G1 = self.gas["dp"]
            else:
                G1 = P_AMB - self.gas["C"] / (V + self.gas["Vd"])
            fg = 2.0 * G1 * float(np.sum(dV.reshape(-1, 3)[:, 2]))
        return fc, fg

    def record(self, U, delta, phase, Fz=None, Fx=None):
        if Fz is None:
            Fz, Fx = self.reaction(U)
        ri = self.ring_info(U)
        fc, fg = self.force_parts(U)
        rec = dict(phase=phase, delta_mm=float(delta), force_n=Fz, force_x_n=Fx,
                   n_contact=ri["n_contact"], ring_closed=int(ri["closed"]),
                   ring_closed_nodes=int(ri["closed_nodes"]), n_patches=ri["n_patches"],
                   contact_fz_n=fc, suction_fz_n=fg,
                   rim_all=int(ri["rim_all"]), frac_cols=ri["frac_cols"],
                   seal_R_min_mm=float(np.nanmin(ri["seal_R"])) if np.any(np.isfinite(ri["seal_R"])) else float("nan"),
                   seal_R_max_mm=float(np.nanmax(ri["seal_R"])) if np.any(np.isfinite(ri["seal_R"])) else float("nan"))
        if self.gas is not None and self.gas.get("active"):
            rec["volume_mm3"] = 2 * self.volume(U)
            rec["p_cav_kpa"] = 1e3 * (P_AMB - self.gas["dp"])
            rec["dp_kpa"] = 1e3 * self.gas["dp"]
        elif self.gas is not None:
            V = self.volume(U)
            rec["volume_mm3"] = 2 * V
            rec["p_cav_kpa"] = 1e3 * self.gas["C"] / (V + self.gas["Vd"])
        else:
            rec["volume_mm3"] = float("nan")
            rec["p_cav_kpa"] = 1e3 * P_AMB
        return rec, ri


# --------------------------------------------------------------------------
# resumable driver
# --------------------------------------------------------------------------
TRACE_KEYS = ["phase", "delta_mm", "force_n", "force_x_n", "p_cav_kpa", "volume_mm3", "ring_closed_nodes",
              "n_contact", "ring_closed", "rim_all", "frac_cols", "seal_R_min_mm", "seal_R_max_mm",
              "n_patches", "contact_fz_n", "suction_fz_n"]


class Runner:
    """State machine press -> (seal check) -> pull, checkpointed after every
    committed step. Phases: press, probe (optional: keep pressing to find the
    ring-closing preload), pull, done."""

    def __init__(self, cup, preload, case_dir, n_press=40, n_pull=60, max_pull_factor=4.0,
                 probe=False, probe_max_factor=10.0, n_evac=6):
        self.cup = cup
        self.dir = case_dir
        os.makedirs(case_dir, exist_ok=True)
        self.ck = os.path.join(case_dir, "checkpoint.npz")
        self.dU = None
        self.U_peak = None
        h = cup.geom["h_inner"]
        self.h = h
        self.s = dict(phase="press", delta=0.0, step=h / n_press, n_press=n_press, n_pull=n_pull,
                      max_pull_factor=max_pull_factor, preload_target=preload, preload=0.0,
                      probe=probe, probe_max_factor=probe_max_factor,
                      n_steps=0, n_chunks=0, runtime_s=0.0, status="running",
                      peak=-1e300, peak_rec=None, seal=None, delta_press=None,
                      closing_preload=None, end=None, hist=[],
                      counters=dict(newton=0, iters=0, fallback=0, t_factor=0.0, t_assemble=0.0))
        if cup.active_dp is not None:
            # active vacuum: evacuation ramp (phase "evac") between press and pull
            self.s["n_evac"] = n_evac
            self.s["evac"] = None

    # ---- predictor ----
    def remember(self, Un):
        """Store the committed increment (for the linear-extrapolation predictor)."""
        self.dU = Un - self.cup.U
        self.s["last_step"] = self.s["step"]
        self.s["last_phase"] = self.s["phase"]

    def predict(self):
        s = self.s
        if self.dU is None or s.get("last_phase") != s["phase"] or not s.get("last_step"):
            return None
        return self.cup.U + self.dU * (s["step"] / s["last_step"])

    # ---- persistence ----
    def save(self, path=None, status=True):
        c = self.cup
        s = dict(self.s)
        s["counters"] = dict(newton=c.n_newton, iters=c.n_iter, fallback=c.n_fallback,
                             t_factor=c.t_factor, t_assemble=c.t_assemble)
        meta = dict(version=CKPT_VERSION, params=c.p, state=s,
                    gas=c.gas, mask=c.mask.tolist())
        path = path or self.ck
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, U=c.U, anchor=c.anchor, x_prev=c.x_prev,
                     dU=self.dU if self.dU is not None else np.zeros(0),
                     U_peak=self.U_peak if self.U_peak is not None else np.zeros(0),
                     meta=np.array(json.dumps(meta, default=float)))
        os.replace(tmp, path)
        if status:
            self.write_status()

    # parameters that do not affect the press phase (the cavity is open and
    # the seal test is only evaluated at its end): a preload snapshot may be
    # shared between cases that differ only in these
    PRESS_INDEPENDENT = ("seal_tol", "active_dp")

    def load(self, path=None, from_preload=False):
        c = self.cup
        z = np.load(path or self.ck, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        mine = json.loads(json.dumps(c.p))
        if from_preload:
            a = {k: v for k, v in meta["params"].items() if k not in self.PRESS_INDEPENDENT}
            b = {k: v for k, v in mine.items() if k not in self.PRESS_INDEPENDENT}
            if a != b:
                raise SystemExit(f"preload snapshot parameters differ:\n{meta['params']}\n{c.p}")
            if meta["state"]["phase"] != "press" or meta["gas"] is not None:
                raise SystemExit("not a preload snapshot (phase must be 'press', cavity open)")
        elif meta["params"] != mine:
            raise SystemExit(f"checkpoint parameters differ from command line:\n{meta['params']}\n{c.p}")
        c.U = z["U"].copy()
        c.anchor = z["anchor"].copy()
        c.x_prev = z["x_prev"].copy()
        self.dU = z["dU"].copy() if "dU" in z.files and z["dU"].size else None
        self.U_peak = z["U_peak"].copy() if "U_peak" in z.files and z["U_peak"].size else None
        c.gas = meta["gas"]
        c.set_mask(np.array(meta["mask"], dtype=np.int64))
        self.s = meta["state"]
        k = self.s["counters"]
        c.n_newton, c.n_iter, c.n_fallback = k["newton"], k["iters"], k["fallback"]
        c.t_factor, c.t_assemble = k["t_factor"], k["t_assemble"]
        if from_preload:
            # continue as this case: reset the case-specific entries of the state
            pre = self.s
            self.s = dict(pre)
            if c.active_dp is not None:
                self.s.setdefault("n_evac", 6)
                self.s["evac"] = None
            self.s["preload_from"] = os.path.dirname(os.path.abspath(path))
            self.s["preload_runtime_s"] = pre["runtime_s"]  # runtime_s stays inclusive
            self.s["n_chunks"] = 0

    def write_status(self, final=False):
        c, s = self.cup, self.s
        st = dict(case=os.path.basename(self.dir), status=s["status"], phase=s["phase"],
                  end=s["end"], params=c.p, ndof=c.ndof, n_free=len(c.free), nelem=len(c.E),
                  preload_target_n=s["preload_target"], preload_n=s["preload"],
                  delta_press_mm=s["delta_press"], seal=s["seal"],
                  closing_preload_n=s["closing_preload"],
                  # pull-off = peak tensile stalk force while sealed (0 if the
                  # stalk force never became tensile before the seal opened)
                  pulloff_n=(max(s["peak"], 0.0) if s["peak"] > -1e299 else None),
                  peak_stalk_force_n=(s["peak"] if s["peak"] > -1e299 else None),
                  pulloff_is_lower_bound=(s["status"] != "finished" or s["end"] not in ("seal_lost", "no_seal")),
                  at_peak=s["peak_rec"], delta_mm=s["delta"], step_mm=s["step"],
                  n_steps=s["n_steps"], n_chunks=s["n_chunks"], runtime_s=s["runtime_s"],
                  newton_solves=c.n_newton, newton_iters=c.n_iter, fallbacks=c.n_fallback,
                  t_factor_s=c.t_factor, t_assemble_s=c.t_assemble,
                  seal_tol_mm=c.seal_tol,
                  **({} if c.active_dp is None else dict(
                      active_dp_kpa=1e3 * c.active_dp, evac=s.get("evac"),
                      bound_dp_n=c.active_dp * math.pi * c.p["d"] ** 2 / 4,
                      preload_from=s.get("preload_from"),
                      preload_runtime_s=s.get("preload_runtime_s"))),
                  solver="pardiso" if c.lin.use_pardiso else "superlu",
                  updated=time.strftime("%Y-%m-%d %H:%M:%S"))
        if s["end"] == "no_seal":
            st["pulloff_n"] = 0.0
            st["pulloff_is_lower_bound"] = False
        tmp = os.path.join(self.dir, "status.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(st, fh, indent=1, default=float)
        os.replace(tmp, os.path.join(self.dir, "status.json"))
        with open(os.path.join(self.dir, "trace.csv"), "w", newline="") as fh:
            keys = TRACE_KEYS if c.active_dp is None else TRACE_KEYS + ["dp_kpa"]
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            for r in s["hist"]:
                wr.writerow({k: r.get(k, "") for k in keys})
        return st

    def log(self, msg):
        if self.cup.verbose:
            print(msg, flush=True)
        with open(os.path.join(self.dir, "run.log"), "a") as fh:
            fh.write(msg + "\n")

    # ---- one load-step attempt ----
    def _press_attempt(self):
        c, s, h = self.cup, self.s, self.h
        probe = s["phase"] == "probe"
        if s["step"] <= 1e-5 * h:
            if probe:
                self._finish_no_seal("probe_no_convergence")
            else:
                self._end_press()
            return
        Un = c.solve_step(s["delta"] - s["step"], c.U, self.predict())
        if Un is None:
            s["step"] *= 0.5
            return
        Fz, Fx = c.reaction(Un)
        Fn = -Fz
        if not probe and Fn > 1.05 * s["preload_target"] and s["step"] > 2e-4 * h:
            s["step"] *= 0.5
            return
        self.remember(Un)
        c.U = Un
        s["delta"] -= s["step"]
        c.commit(Un)
        rec, ri = c.record(Un, s["delta"], s["phase"], Fz, Fx)
        s["hist"].append(rec)
        s["n_steps"] += 1
        self.log(f"  {s['phase']} d={s['delta']:+.4f} F={Fz:+.4f} Fx={Fx:+.4f} nc={ri['n_contact']} "
                 f"cols={ri['frac_cols']:.2f} ring={int(ri['closed'])} step={s['step']:.2e}")
        if probe:
            if ri["closed"]:
                s["closing_preload"] = Fn
                self._finish_no_seal("no_seal")
            elif Fn > s["probe_max_factor"] * s["preload_target"] or s["delta"] < -3 * h:
                s["closing_preload"] = None
                self._finish_no_seal("no_seal")
            else:
                s["step"] = min(s["step"] * 1.5, h / s["n_press"])
            return
        s["preload"] = Fn
        if Fn >= s["preload_target"]:
            self._end_press()
        elif Fn < 0.8 * s["preload_target"]:
            s["step"] = min(s["step"] * 1.5, h / s["n_press"])

    def _end_press(self):
        c, s = self.cup, self.s
        if s["phase"] == "press" and c.gas is None:
            # snapshot of the end of the press (open cavity) for --from-preload
            self.save(os.path.join(self.dir, "preload.npz"), status=False)
        s["delta_press"] = s["delta"]
        ri = c.ring_info(c.U)
        s["seal"] = dict(ring_closed=ri["closed"], rim_all=ri["rim_all"],
                         frac_cols=ri["frac_cols"], n_contact=ri["n_contact"],
                         preload_reached=s["preload"] >= s["preload_target"])
        if not ri["closed"]:
            self.log(f"  ring NOT closed at preload {s['preload']:.4f} N "
                     f"(columns with contact {ri['frac_cols']:.2f})")
            if s["probe"]:
                s["phase"] = "probe"
                s["step"] = self.h / s["n_press"]
            else:
                self._finish_no_seal("no_seal")
            return
        c.set_mask(ri["mask"])
        V0 = c.volume(c.U)
        Vd = c.p["vd_frac"] * c.geom["V_cav0"] / 2.0  # half model
        if c.active_dp is not None:
            c.gas = dict(active=True, dp=0.0, V0=V0, Vd=Vd)
            s["seal"].update(V0_mm3=2 * V0, mask=c.mask.tolist())
            self.log(f"  sealed: V0={2 * V0:.4f} mm^3 mask={c.mask.tolist()}; "
                     f"evacuating to dp={1e3 * c.active_dp:g} kPa at fixed stalk")
            s["phase"] = "evac"
            n = s.get("n_evac", 6)
            s["evac"] = dict(dp_target=c.active_dp, dp=0.0, inc=c.active_dp / n, n_steps=0,
                             completed=False, force_end_n=None)
            s["step"] = c.active_dp / n
            return
        c.gas = dict(V0=V0, Vd=Vd, Vt0=V0 + Vd, C=P_AMB * (V0 + Vd))
        s["seal"].update(V0_mm3=2 * V0, Vd_mm3=2 * Vd, mask=c.mask.tolist())
        self.log(f"  sealed: V0={2 * V0:.4f} mm^3 mask={c.mask.tolist()}")
        s["phase"] = "pull"
        s["step"] = self.h / s["n_pull"]

    def _evac_attempt(self):
        """Active vacuum: one increment of the pump pressure difference at the
        held preload stalk position (the predictor works on dp increments)."""
        c, s = self.cup, self.s
        e = s["evac"]
        tgt = e["dp_target"]
        if e["inc"] < 1e-3 * tgt:
            return self._finish("no_convergence")
        dp_new = min(e["dp"] + e["inc"], tgt)
        s["step"] = dp_new - e["dp"]
        saved = c.mask.copy()
        c.gas["dp"] = dp_new
        Un = c.solve_step(s["delta"], c.U, self.predict())
        if Un is None:
            c.gas["dp"] = e["dp"]
            c.set_mask(saved)
            e["inc"] *= 0.5
            return
        rec, ri = c.record(Un, s["delta"], "evac")
        detached = not ri["closed"]
        if detached and e["inc"] > tgt / 64:
            c.gas["dp"] = e["dp"]
            c.set_mask(saved)
            e["inc"] *= 0.5
            return
        self.remember(Un)
        c.U = Un
        c.commit(Un)
        e["dp"] = dp_new
        e["n_steps"] += 1
        s["hist"].append(rec)
        s["n_steps"] += 1
        self.log(f"  evac dp={1e3 * dp_new:.2f}kPa F={rec['force_n']:+.4f} Fx={rec['force_x_n']:+.4f} "
                 f"Rs=[{rec['seal_R_min_mm']:.3f},{rec['seal_R_max_mm']:.3f}] nc={rec['n_contact']} "
                 f"ring={rec['ring_closed']} inc={1e3 * s['step']:.2f}kPa")
        if detached:
            e["force_end_n"] = rec["force_n"]
            return self._finish("seal_lost")
        if rec["force_n"] > s["peak"]:
            s["peak"] = rec["force_n"]
            self.U_peak = c.U.copy()
            s["peak_rec"] = rec
        if dp_new >= tgt * (1 - 1e-12):
            e["completed"] = True
            e["force_end_n"] = rec["force_n"]
            s["phase"] = "pull"
            s["step"] = self.h / s["n_pull"]
            return
        e["inc"] = min(e["inc"] * 1.5, tgt / s.get("n_evac", 6))

    def _finish_no_seal(self, end):
        s = self.s
        s["phase"] = "done"
        s["status"] = "finished"
        s["end"] = "no_seal"
        s["peak"] = 0.0
        s["probe_end"] = end

    def _pull_attempt(self):
        c, s, h = self.cup, self.s, self.h
        dmax = s["delta_press"] + s["max_pull_factor"] * h
        if s["delta"] >= dmax:
            return self._finish("max_displacement")
        if s["step"] < 1e-4 * h:
            return self._finish("no_convergence")
        saved = c.mask.copy()
        Un = c.solve_step(s["delta"] + s["step"], c.U, self.predict())
        if Un is None:
            c.set_mask(saved)
            s["step"] *= 0.5
            return
        rec, ri = c.record(Un, s["delta"] + s["step"], "pull")
        detached = not ri["closed"]
        if detached and s["step"] > 2e-3 * h:
            c.set_mask(saved)
            s["step"] *= 0.5
            return
        self.remember(Un)
        c.U = Un
        s["delta"] += s["step"]
        c.commit(Un)
        s["hist"].append(rec)
        s["n_steps"] += 1
        self.log(f"  pull d={s['delta']:+.4f} F={rec['force_n']:+.4f} Fx={rec['force_x_n']:+.4f} "
                 f"p={rec['p_cav_kpa']:.2f}kPa Rs=[{rec['seal_R_min_mm']:.3f},{rec['seal_R_max_mm']:.3f}] "
                 f"nc={rec['n_contact']} ring={rec['ring_closed']} step={s['step']:.2e}")
        if detached:
            return self._finish("seal_lost")
        if rec["force_n"] > s["peak"]:
            s["peak"] = rec["force_n"]
            self.U_peak = c.U.copy()
            s["peak_rec"] = rec
        s["step"] = min(s["step"] * 1.5, h / s["n_pull"])

    def _finish(self, end):
        self.s["phase"] = "done"
        self.s["status"] = "finished"
        self.s["end"] = end

    def run(self, budget_s):
        t_start = time.time()
        rt0 = self.s["runtime_s"]
        self.s["n_chunks"] += 1
        self.s["status"] = "running"
        while self.s["phase"] != "done":
            if time.time() - t_start > budget_s:
                self.s["status"] = "paused"
                break
            if self.s["phase"] in ("press", "probe"):
                self._press_attempt()
            elif self.s["phase"] == "evac":
                self._evac_attempt()
            else:
                self._pull_attempt()
            self.s["runtime_s"] = rt0 + time.time() - t_start
            self.save()
        self.s["runtime_s"] = rt0 + time.time() - t_start
        self.save()
        st = self.write_status()
        if self.s["phase"] == "done":
            with open(os.path.join(self.dir, "summary.json"), "w") as fh:
                json.dump(st, fh, indent=1, default=float)
        return st


# --------------------------------------------------------------------------
# self-test of the cavity volume
# --------------------------------------------------------------------------
def selftest(args):
    cup = SuctionCup3D(d=8.0, theta_deg=0.0, ns=args.ns, nt=args.nt, nph=args.nph, verbose=False)
    g = cup.geom
    a = math.radians(g["cone_deg"])
    U0 = np.zeros(cup.ndof)
    out = {}
    # full mask: half cone volume
    cup.set_mask(np.full(cup.p["nph"], cup.nrows))
    out["full_mask_half_V"] = cup.volume(U0)
    out["analytic_half_cone"] = g["V_cav0"] / 2
    # partial mask: m rows from the axis -> region inside R_m at height Z_m
    m = cup.p["ns"] // 2
    cup.set_mask(np.full(cup.p["nph"], m))
    node = cup.sn[2 * m, 0]
    Rm = np.hypot(*cup.X[node, :2])
    out["partial_half_V"] = cup.volume(U0)
    out["analytic_partial_half"] = 0.5 * 2 * math.pi * math.tan(a) * (g["r_i"] * Rm ** 2 / 2 - Rm ** 3 / 3)
    # staircase mask + invariance with respect to p0 along the plane
    mm = np.array([(m + (k % 3)) for k in range(cup.p["nph"])])
    for th in (0.0, 20.0):
        c2 = SuctionCup3D(d=8.0, theta_deg=th, ns=args.ns, nt=args.nt, nph=args.nph, verbose=False)
        c2.set_mask(mm)
        rng = np.random.default_rng(0)
        U = np.zeros(c2.ndof)
        U[c2.free] = 0.05 * rng.standard_normal(len(c2.free))
        V1 = c2.volume(U)
        shift = np.cross(c2.n, [0, 1, 0])  # in-plane direction within y = 0
        c2.p0 = c2.p0 + 1.7 * shift
        c2.jp0 = jnp.asarray(c2.p0)
        V2 = c2.volume(U)
        # gradient check
        V, dV, _ = c2.volume_gh(U, need_H=False)
        dd = rng.standard_normal(c2.ndof) * 1e-6
        fd = c2.volume(U + dd) - c2.volume(U - dd)
        out[f"theta{th:g}_V_p0a"], out[f"theta{th:g}_V_p0b"] = V1, V2
        out[f"theta{th:g}_grad_check"] = [float(2 * dV @ dd), float(fd)]
    print(json.dumps(out, indent=1))
    return out


# --------------------------------------------------------------------------
# collect results
# --------------------------------------------------------------------------
def collect(out, csv_path, primary_mesh="16x6x8", active_only=None):
    """Write <out>/cases.csv (every case) and the calibration CSV with the
    primary set only: finished cases with the default seal tolerance, the
    baseline preload factor 0.2 and the primary mesh (one row per angle, so
    that calibration.py's per-angle averaging is not mixed with
    sensitivity runs)."""
    rows = []
    for name in sorted(os.listdir(out)):
        fn = os.path.join(out, name, "status.json")
        if not os.path.isfile(fn):
            continue
        st = json.load(open(fn))
        p = st["params"]
        seal = st.get("seal") or {}
        mesh = f"{p['ns']}x{p['nt']}x{p['nph']}"
        rows.append(dict(
            case=name, d_mm=p["d"], theta_deg=p["theta_deg"], mesh=mesh, ndof=st["ndof"],
            seal_tol_um=1e3 * st.get("seal_tol_mm", 0.0) if st.get("seal_tol_mm") is not None else "",
            seal_tol_default=int(p.get("seal_tol") is None),
            preload_target_n=st["preload_target_n"], preload_n=st["preload_n"],
            ring_closed_at_preload=seal.get("ring_closed"), rim_all_in_contact=seal.get("rim_all"),
            status=st["status"], end=st["end"], pulloff_n=st["pulloff_n"],
            peak_stalk_force_n=st.get("peak_stalk_force_n"),
            lower_bound=int(bool(st["pulloff_is_lower_bound"])),
            delta_at_peak_mm=(st.get("at_peak") or {}).get("delta_mm"),
            p_cav_peak_kpa=(st.get("at_peak") or {}).get("p_cav_kpa"),
            runtime_s=round(st["runtime_s"]), chunks=st["n_chunks"], steps=st["n_steps"],
            newton_iters=st["newton_iters"], note=st.get("note", ""),
            active_dp_kpa=st.get("active_dp_kpa", ""),
            bound_dp_n=st.get("bound_dp_n", ""),
            ratio_to_bound=(st["pulloff_n"] / st["bound_dp_n"]
                            if st.get("bound_dp_n") and st["pulloff_n"] is not None else ""),
            preload_from=os.path.basename(st.get("preload_from") or "")))
    if not rows:
        print("no cases found")
        return
    if all(r["active_dp_kpa"] == "" for r in rows):  # passive-only directory: original columns
        for r in rows:
            for k in ("active_dp_kpa", "bound_dp_n", "ratio_to_bound", "preload_from"):
                del r[k]
    with open(os.path.join(out, "cases.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    cal = []
    for r in rows:
        if not (r["status"] == "finished" and r["seal_tol_default"] and r["mesh"] == primary_mesh
                and abs(r["preload_target_n"] - 0.2 * P_AMB * math.pi * r["d_mm"] ** 2 / 4) < 1e-9):
            continue
        if r["end"] == "no_seal":
            what = (f"rim contact ring not closed at preload {r['preload_n']:.3g} N -> cannot seal, "
                    f"pull-off 0")
        elif r["pulloff_n"] == 0.0:
            what = "sealed but stalk force never tensile before seal loss -> 0"
        else:
            what = f"end={r['end']}" + (" LOWER BOUND" if r["lower_bound"] else "")
        if r.get("active_dp_kpa", "") != "":
            if active_only is not None and abs(r["active_dp_kpa"] - active_only) > 1e-9:
                continue
            if r["end"] == "no_seal":
                what = what.replace("cannot seal", "pump cannot evacuate (no_seal)")
            note = (f"FEM custom 3D half-model 27-node hex {r['mesh']} ({r['ndof']} dof), "
                    f"tilted rigid plane, pull along cup axis, ACTIVE vacuum dp={r['active_dp_kpa']:g}kPa "
                    f"(ideal pump, constant cavity pressure, no leakage), mu=0.2MPa nu=0.45 t/d=0.1 "
                    f"cone=30deg mu_f=0.5, preload factor 0.2, seal tol {r['seal_tol_um']:.2g}um; {what}")
        elif active_only is not None:
            continue
        else:
            note = (f"FEM custom 3D half-model 27-node hex {r['mesh']} ({r['ndof']} dof), "
                    f"tilted rigid plane, pull along cup axis, mu=0.2MPa nu=0.45 t/d=0.1 cone=30deg "
                    f"mu_f=0.5 Vd=0.01Vcav, seal tol {r['seal_tol_um']:.2g}um, no leakage; {what}")
        cal.append(dict(diameter_mm=f"{r['d_mm']:g}", angle_deg=f"{r['theta_deg']:g}",
                        surface_radius_mm="", pulloff_n=f"{r['pulloff_n']:.4f}", notes=note))
    with open(csv_path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["diameter_mm", "angle_deg", "surface_radius_mm",
                                            "pulloff_n", "notes"])
        wr.writeheader()
        wr.writerows(sorted(cal, key=lambda r: (float(r["diameter_mm"]), float(r["angle_deg"]))))
    for r in rows:
        print(f"{r['case']:40s} {r['status']:9s} {str(r['end']):17s} F={r['pulloff_n']} "
              f"ring@pre={r['ring_closed_at_preload']} t={r['runtime_s']}s chunks={r['chunks']}")
    print(f"wrote {os.path.join(out, 'cases.csv')} and {csv_path} ({len(cal)} rows)")


# --------------------------------------------------------------------------
def case_name(args, preload):
    tag = f"pf{args.preload_factor:g}" if args.preload is None else f"pre{args.preload:g}N"
    tol = "" if args.seal_tol is None else f"_tol{args.seal_tol:g}"
    act = "" if args.active_dp is None else f"_dp{args.active_dp:g}kPa"
    return f"d{args.d:g}_th{args.theta:g}_{tag}_m{args.ns}x{args.nt}x{args.nph}{tol}{act}" + (args.tag or "")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=float, default=8.0, help="rim outer diameter [mm]")
    ap.add_argument("--theta", type=float, default=0.0, help="substrate tilt [deg]")
    ap.add_argument("--td", type=float, default=0.1)
    ap.add_argument("--mu", type=float, default=0.2, help="shear modulus [MPa]")
    ap.add_argument("--nu", type=float, default=0.45)
    ap.add_argument("--cone", type=float, default=30.0, help="wall angle to the cup base plane [deg]")
    ap.add_argument("--preload", type=float, default=None, help="preload [N] (overrides factor)")
    ap.add_argument("--preload-factor", type=float, default=0.2,
                    help="preload = factor * p_amb * pi d^2/4 (default 0.2, as axisym)")
    ap.add_argument("--mu-f", type=float, default=0.5)
    ap.add_argument("--vd-frac", type=float, default=0.01)
    ap.add_argument("--stalk", type=float, default=0.15, help="stalk radius / d")
    ap.add_argument("--ns", type=int, default=20, help="elements along the wall")
    ap.add_argument("--nt", type=int, default=4, help="elements through the thickness")
    ap.add_argument("--nph", type=int, default=8, help="elements around the half circumference")
    ap.add_argument("--kpen", type=float, default=1e3)
    ap.add_argument("--tol-rel", type=float, default=1e-8, help="residual tol / (mu (d/2)^2)")
    ap.add_argument("--seal-tol", type=float, default=None,
                    help="gap [mm] below which the interpolated surface counts as sealed "
                         "(default p_amb/k = penalty penetration at ambient pressure; 0 = strict)")
    ap.add_argument("--n-press", type=int, default=40)
    ap.add_argument("--n-pull", type=int, default=60)
    ap.add_argument("--max-pull-factor", type=float, default=4.0)
    ap.add_argument("--probe", action="store_true",
                    help="if the ring is open at the preload, keep pressing to find the closing preload")
    ap.add_argument("--probe-max-factor", type=float, default=10.0)
    ap.add_argument("--out", default="results/tilt3d", help="output directory")
    ap.add_argument("--tag", default="", help="suffix for the case directory name")
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    ap.add_argument("--time-budget-min", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=None, help="MKL/XLA threads (set before import)")
    ap.add_argument("--selftest", action="store_true", help="check the cavity volume and exit")
    ap.add_argument("--collect", default=None, metavar="CSV",
                    help="collect all cases in --out into <out>/cases.csv and the calibration CSV, then exit")
    ap.add_argument("--active-dp", type=float, default=None, metavar="KPA",
                    help="ACTIVE vacuum: after sealing at the preload, ramp the cavity pressure to "
                         "p_amb - dp at the held stalk position (pump), then pull at constant "
                         "cavity pressure (default off = passive cup)")
    ap.add_argument("--n-evac", type=int, default=6, help="load steps of the dp ramp (active only)")
    ap.add_argument("--from-preload", default=None, metavar="CASE_DIR",
                    help="start a NEW case from <CASE_DIR>/preload.npz (end of the press of a case "
                         "that differs only in --seal-tol / --active-dp) instead of pressing again")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        selftest(args)
        return 0
    if args.collect:
        collect(args.out, args.collect, active_only=args.active_dp)
        return 0
    preload = args.preload if args.preload is not None else \
        args.preload_factor * P_AMB * math.pi * args.d ** 2 / 4
    case_dir = os.path.join(args.out, case_name(args, preload))
    t0 = time.time()
    cup = SuctionCup3D(d=args.d, theta_deg=args.theta, td=args.td, mu=args.mu, nu=args.nu,
                       cone_deg=args.cone, mu_f=args.mu_f, ns=args.ns, nt=args.nt, nph=args.nph,
                       kpen=args.kpen, vd_frac=args.vd_frac, r_stalk_frac=args.stalk,
                       tol_rel=args.tol_rel, seal_tol=args.seal_tol,
                       verbose=not args.quiet,
                       active_dp=None if args.active_dp is None else 1e-3 * args.active_dp)
    run = Runner(cup, preload, case_dir, n_press=args.n_press, n_pull=args.n_pull,
                 max_pull_factor=args.max_pull_factor, probe=args.probe,
                 probe_max_factor=args.probe_max_factor, n_evac=args.n_evac)
    if os.path.exists(run.ck):
        if not args.resume:
            raise SystemExit(f"{run.ck} exists; use --resume (or delete the case directory)")
        run.load()
        if run.s["phase"] == "done":
            print(json.dumps(run.write_status(), indent=1, default=float))
            return 0
        run.log(f"== resume chunk {run.s['n_chunks'] + 1}: phase={run.s['phase']} "
                f"delta={run.s['delta']:+.4f} steps={run.s['n_steps']}")
    elif args.from_preload:
        src = os.path.join(args.from_preload, "preload.npz")
        run.load(src, from_preload=True)
        if abs(run.s["preload_target"] - preload) > 1e-12 * max(preload, 1.0) or run.s["probe"] != args.probe:
            raise SystemExit("preload snapshot has a different preload target / probe setting")
        run.log(f"== new case {case_dir} from preload snapshot {src}: ndof={cup.ndof} "
                f"preload={run.s['preload']:.4f} N (target {preload:.4f} N), "
                f"press steps={run.s['n_steps']}, press runtime={run.s['runtime_s']:.0f} s")
        run._end_press()
        run.save()
    else:
        run.log(f"== new case {case_dir}: ndof={cup.ndof} free={len(cup.free)} "
                f"elems={len(cup.E)} preload={preload:.4f} N solver="
                f"{'pardiso' if cup.lin.use_pardiso else 'superlu'}")
    budget = args.time_budget_min * 60.0 - (time.time() - t0)
    st = run.run(budget)
    print(f"RESULT case={st['case']} status={st['status']} end={st['end']} phase={st['phase']} "
          f"pulloff={st['pulloff_n']} preload={st['preload_n']:.4f} seal={st['seal']} "
          f"steps={st['n_steps']} chunks={st['n_chunks']} runtime={st['runtime_s']:.0f}s "
          f"ndof={st['ndof']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
