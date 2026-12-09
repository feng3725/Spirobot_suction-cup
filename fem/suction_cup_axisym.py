#!/usr/bin/env python3
"""
Axisymmetric finite-element model of a single passive suction cup on a rigid,
flat, aligned substrate: preload (air expelled) -> seal -> displacement-
controlled pull -> pull-off force.

Option --sphere-radius R replaces the plane by a rigid CONVEX sphere on the
cup axis (top at z = 0, centre (0, -R)): gap g = |x - c| - R, normal
(x - c)/|x - c|, friction along the meridional tangent (arc coordinate
s = R atan2(r, z + R)), cavity closed by the spherical cap out to the seal
(see _cav_volume_sphere). R = inf (default) runs the original flat code path.

Model (see README.md for the full list of assumptions):
  * Geometry: conical elastomer shell, apex on the axis. Rim outer diameter d,
    wall thickness t = td * d (measured normal to the wall), cone angle alpha
    between wall and substrate. The rim is cut flat (horizontal) so the cup
    stands on a flat annulus of width t / sin(alpha).
  * Stalk: rigid, bonded to the outer (top) surface for r <= r_stalk; its
    vertical displacement is prescribed (displacement control), radial
    displacement of the bonded nodes is zero.
  * Material: compressible neo-Hookean,
        W = mu/2 (I1 - 3) - mu ln J + lam/2 (ln J)^2,  lam = 2 mu nu / (1 - 2 nu)
  * Discretisation: total-Lagrangian, axisymmetric, 6-node (quadratic)
    triangles, 6-point Gauss rule, full Newton with exact (autodiff) tangent.
  * Contact: rigid plane z = 0, node-to-plane penalty with consistent
    (Simpson) tributary areas. Regularised Coulomb friction in the radial
    direction with coefficient mu_f (0 = frictionless, inf = no slip):
    tangential penalty spring to an anchor + return map (stick/slip), solved
    inside a semi-smooth Newton iteration with the non-symmetric tangent.
  * Cavity air: open (ambient) during preload. Sealed at maximum preload with
    V0 = cavity volume (+ optional dead volume Vd). During the pull:
        p = p_amb (V0 + Vd) / (V + Vd)     (isothermal ideal gas)
    The cavity is bounded by the substrate and the inner cup surface out to
    the outermost contact node (= seal). Pressure acts as a conservative
    follower load through the gas energy  G(V) = -int (p - p_amb) dV.
  * Detachment: no node of the inner surface/rim remains in contact (seal
    lost), or p < p_min, or Newton fails to converge at the snap.
Units: mm, N, MPa (= N/mm^2), mm^3.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)

P_AMB = 0.101325  # MPa


# --------------------------------------------------------------------------
# mesh
# --------------------------------------------------------------------------
def build_mesh(d, td, cone_deg, ns, nt, grade=2.0, r_stalk_frac=0.15):
    """Structured P2 triangle mesh of the conical wall in the (r, z) plane."""
    a = math.radians(cone_deg)
    t = td * d
    w = t / math.sin(a)  # width of the flat rim annulus
    r_o = d / 2.0
    r_i = r_o - w
    if r_i <= 0.05 * r_o:
        raise ValueError(
            f"rim annulus width t/sin(alpha)={w:.3g} mm leaves no cavity for d={d}; "
            "use a larger cone angle or thinner wall")
    S, T = 2 * ns + 1, 2 * nt + 1
    xi = np.linspace(0.0, 1.0, S)
    s = xi ** grade  # finer near the rim (s = 0)
    tau = np.linspace(0.0, 1.0, T)  # 0 = inner surface, 1 = outer surface
    ss, tt = np.meshgrid(s, tau, indexing="ij")
    rr = r_i + tt * (r_o - r_i)
    X = np.stack([(1.0 - ss) * rr, ss * math.tan(a) * rr], axis=-1).reshape(-1, 2)
    X[np.abs(X[:, 0]) < 1e-14, 0] = 0.0

    def nid(i, j):
        return i * T + j

    elems = []
    for ia in range(ns):
        for jb in range(nt):
            i0, j0 = 2 * ia, 2 * jb
            c00, c20, c22, c02 = nid(i0, j0), nid(i0 + 2, j0), nid(i0 + 2, j0 + 2), nid(i0, j0 + 2)
            elems.append([c00, c20, c22, nid(i0 + 1, j0), nid(i0 + 2, j0 + 1), nid(i0 + 1, j0 + 1)])
            elems.append([c00, c22, c02, nid(i0 + 1, j0 + 1), nid(i0 + 1, j0 + 2), nid(i0, j0 + 1)])
    E = np.array(elems, dtype=np.int64)
    # orientation
    for e in range(len(E)):
        p = X[E[e, :3]]
        a1, a2 = p[1] - p[0], p[2] - p[0]
        if a1[0] * a2[1] - a1[1] * a2[0] < 0:
            E[e] = E[e][[0, 2, 1, 5, 4, 3]]

    inner = [nid(i, 0) for i in range(S - 1, -1, -1)]  # axis -> rim inner corner
    bottom = [nid(0, j) for j in range(1, T)]  # rim inner corner -> outer corner
    curve = np.array(inner + bottom, dtype=np.int64)  # cavity/contact curve
    outer = np.array([nid(i, T - 1) for i in range(S)], dtype=np.int64)
    axis = np.array([nid(S - 1, j) for j in range(T)], dtype=np.int64)
    r_stalk = r_stalk_frac * d
    stalk = outer[X[outer, 0] <= r_stalk + 1e-12]
    geom = dict(d=d, t=t, w=w, r_i=r_i, r_o=r_o, h_inner=r_i * math.tan(a),
                cone_deg=cone_deg, r_stalk=r_stalk,
                V_cav0=math.pi * r_i ** 2 * r_i * math.tan(a) / 3.0)
    return X, E, curve, stalk, axis, geom


# T6 shape functions and 6-point (degree 4) Dunavant rule
_A, _B = 0.445948490915965, 0.091576213509771
QP = np.array([[_A, _A], [1 - 2 * _A, _A], [_A, 1 - 2 * _A],
               [_B, _B], [1 - 2 * _B, _B], [_B, 1 - 2 * _B]])
QW = 0.5 * np.array([0.223381589678011] * 3 + [0.109951743655322] * 3)


def t6(xi, eta):
    L1, L2, L3 = 1 - xi - eta, xi, eta
    N = np.array([L1 * (2 * L1 - 1), L2 * (2 * L2 - 1), L3 * (2 * L3 - 1),
                  4 * L1 * L2, 4 * L2 * L3, 4 * L3 * L1])
    dL = np.array([[-1, -1], [1, 0], [0, 1]], float)
    L = [L1, L2, L3]
    dN = np.zeros((6, 2))
    for i in range(3):
        dN[i] = (4 * L[i] - 1) * dL[i]
    for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 0)]):
        dN[3 + k] = 4 * (L[i] * dL[j] + L[j] * dL[i])
    return N, dN


def precompute(X, E):
    Nq = np.zeros((len(QP), 6))
    dNq = np.zeros((len(QP), 6, 2))
    for q, (a, b) in enumerate(QP):
        Nq[q], dNq[q] = t6(a, b)
    Xe = X[E]  # (ne,6,2)
    J = np.einsum("eia,qib->eqab", Xe, dNq)  # dX_a/dxi_b
    detJ = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    if np.any(detJ <= 0):
        raise RuntimeError("inverted element in reference mesh")
    Jinv = np.linalg.inv(J)
    dNdX = np.einsum("qib,eqba->eqia", dNq, Jinv)
    Rq = np.einsum("qi,ei->eq", Nq, Xe[..., 0])
    wq = QW[None, :] * detJ * 2 * np.pi * Rq
    return Nq, dNdX, Rq, wq


def curve_weights(X, curve):
    """Simpson tributary areas (2 pi r ds) of the P2 curve nodes."""
    A = np.zeros(len(curve))
    for k in range(0, len(curve) - 2, 2):
        idx = curve[k:k + 3]
        L = np.linalg.norm(X[idx[2]] - X[idx[0]])
        A[k:k + 3] += np.array([1, 4, 1]) / 6.0 * L * 2 * np.pi * X[idx, 0]
    return np.maximum(A, 1e-12 * A.max())


# --------------------------------------------------------------------------
# energies (JAX)
# --------------------------------------------------------------------------
def _elem_W(ue, Nq, dNdX, Rq, wq, mu, lam):
    H = jnp.einsum("ia,qib->qab", ue, dNdX)
    ur = Nq @ ue[:, 0]
    F11, F12, F21, F22 = 1 + H[:, 0, 0], H[:, 0, 1], H[:, 1, 0], 1 + H[:, 1, 1]
    F33 = 1 + ur / Rq
    J = (F11 * F22 - F12 * F21) * F33
    I1 = F11 ** 2 + F12 ** 2 + F21 ** 2 + F22 ** 2 + F33 ** 2
    lnJ = jnp.log(J)
    W = 0.5 * mu * (I1 - 3) - mu * lnJ + 0.5 * lam * lnJ ** 2
    return jnp.sum(W * wq)


_elem_W_v = jax.vmap(_elem_W, in_axes=(0, None, 0, 0, 0, None, None))
_elem_g_v = jax.vmap(jax.grad(_elem_W), in_axes=(0, None, 0, 0, 0, None, None))
_elem_H_v = jax.vmap(jax.hessian(_elem_W), in_axes=(0, None, 0, 0, 0, None, None))


@jax.jit
def elastic_energy(ue, Nq, dNdX, Rq, wq, mu, lam):
    return jnp.sum(_elem_W_v(ue, Nq, dNdX, Rq, wq, mu, lam))


@jax.jit
def elastic_grad(ue, Nq, dNdX, Rq, wq, mu, lam):
    return _elem_g_v(ue, Nq, dNdX, Rq, wq, mu, lam)


@jax.jit
def elastic_grad_hess(ue, Nq, dNdX, Rq, wq, mu, lam):
    return (_elem_g_v(ue, Nq, dNdX, Rq, wq, mu, lam),
            _elem_H_v(ue, Nq, dNdX, Rq, wq, mu, lam))


def _cav_volume(xc, segmask, endmask):
    r = xc[:, 0]
    # raw z (no clamping): penetrating nodes keep the suction load, which the
    # penalty then balances. Clamping makes the load discontinuous at z = 0 and
    # the contact active set chatters.
    z = xc[:, 1]
    ra, rb, za, zb = r[:-1], r[1:], z[:-1], z[1:]
    # closed contour: axis -> inner surface -> seal node k, then straight down
    # to the substrate (pi r_k^2 z_k) and back along z = 0 to the axis.
    V_curve = jnp.sum(segmask * jnp.pi / 3.0 * (ra * ra + ra * rb + rb * rb) * (za - zb))
    return V_curve + jnp.sum(endmask * jnp.pi * r * r * z)


cav_volume = jax.jit(_cav_volume)
cav_vgh = jax.jit(lambda xc, m, e: (_cav_volume(xc, m, e), jax.grad(_cav_volume)(xc, m, e),
                                    jax.hessian(_cav_volume)(xc, m, e)))


def _cav_volume_sphere(xc, segmask, endmask, R):
    """Cavity volume on a rigid convex sphere (centre (0, -R), top at z = 0).

    Closed contour: axis -> inner surface -> seal node k = (r_k, z_k), straight
    down to the sphere at (r_k, z_s), z_s = -h, h = R - sqrt(R^2 - r_k^2), then
    along the sphere back to the axis. Volume of revolution:
        V = V_curve(z from z_k up)            (region r < r(z), z >= z_k)
          + pi r_k^2 (z_k - z_s)              (cylinder between z_s and z_k)
          - V_cap(h) = pi h^2 (3R - h) / 3    (sphere cap above z = z_s,
                                               which bulges INTO the cavity)
    R -> inf recovers the flat formula (h -> 0, V_cap -> 0).
    h is written as r^2 / (R + sqrt(R^2 - r^2)) to avoid cancellation at large R.
    """
    r = xc[:, 0]
    z = xc[:, 1]
    ra, rb, za, zb = r[:-1], r[1:], z[:-1], z[1:]
    V_curve = jnp.sum(segmask * jnp.pi / 3.0 * (ra * ra + ra * rb + rb * rb) * (za - zb))
    rk = jnp.sum(endmask * r)
    zk = jnp.sum(endmask * z)
    rk2 = rk * rk
    h = rk2 / (R + jnp.sqrt(jnp.maximum(R * R - rk2, 1e-12 * R * R)))
    V_cap = jnp.pi * h * h * (3.0 * R - h) / 3.0
    return V_curve + jnp.pi * rk2 * (zk + h) - V_cap


cav_volume_sphere = jax.jit(_cav_volume_sphere)
cav_vgh_sphere = jax.jit(lambda xc, m, e, R: (_cav_volume_sphere(xc, m, e, R),
                                              jax.grad(_cav_volume_sphere)(xc, m, e, R),
                                              jax.hessian(_cav_volume_sphere)(xc, m, e, R)))


def sphere_kin(r, z, R):
    """Kinematics of the rigid sphere (centre (0, -R)) at points (r, z).
    Returns gap g = |x - c| - R, its gradient (nr, nz) = outward normal and
    second derivatives (g_rr, g_rz, g_zz); the meridional arc coordinate
    s = R * atan2(r, z + R) (= r on a plane), its gradient (s_r, s_z) (parallel
    to the meridional tangent) and second derivatives (s_rr, s_rz, s_zz)."""
    w = z + R
    rho2 = r * r + w * w
    rho = np.sqrt(rho2)
    g = (r * r + z * z + 2.0 * z * R) / (rho + R)  # = rho - R, without cancellation
    nr, nz = r / rho, w / rho
    rho3 = rho2 * rho
    grr, grz, gzz = w * w / rho3, -r * w / rho3, r * r / rho3
    s = R * np.arctan2(r, w)
    sr, sz = R * w / rho2, -R * r / rho2
    rho4 = rho2 * rho2
    srr, srz, szz = -2 * R * r * w / rho4, R * (r * r - w * w) / rho4, 2 * R * r * w / rho4
    return dict(g=g, nr=nr, nz=nz, grr=grr, grz=grz, gzz=gzz,
                s=s, sr=sr, sz=sz, srr=srr, srz=srz, szz=szz)


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class SuctionCup:
    def __init__(self, d=8.0, td=0.1, mu=0.2, nu=0.45, cone_deg=30.0,
                 mu_f=0.5, ns=60, nt=12, kpen=1e3, vd_frac=0.01,
                 r_stalk_frac=0.15, p_min=0.0, sphere_radius=math.inf, verbose=False,
                 active_dp=None):
        self.p = dict(d=d, td=td, mu=mu, nu=nu, cone_deg=cone_deg, mu_f=mu_f,
                      ns=ns, nt=nt, kpen=kpen, vd_frac=vd_frac,
                      r_stalk_frac=r_stalk_frac, p_min=p_min, sphere_radius=sphere_radius)
        # ACTIVE vacuum (pump-regulated cavity pressure p_amb - dp, MPa).
        # None = passive cup (original behaviour, code path unchanged).
        if active_dp is not None:
            if not 0 < active_dp < P_AMB:
                raise ValueError("active dp must be in (0, p_amb)")
            self.p["active_dp"] = float(active_dp)
        self.active_dp = active_dp
        # substrate: flat plane z = 0 (R = inf, original code path, unchanged)
        # or rigid convex sphere, top at z = 0 on the axis, centre (0, -R)
        if not sphere_radius > 0:
            raise ValueError("sphere radius must be > 0 (inf = flat)")
        self.R = float(sphere_radius)
        self.sphere = math.isfinite(self.R)
        self.verbose = verbose
        X, E, curve, stalk, axis, geom = build_mesh(d, td, cone_deg, ns, nt,
                                                    r_stalk_frac=r_stalk_frac)
        self.X, self.E, self.curve, self.stalk, self.geom = X, E, curve, stalk, geom
        T = 2 * nt + 1
        outer = np.arange(2 * ns + 1) * T + (T - 1)
        self.outline = np.concatenate([curve, outer[1:]])  # closed section outline
        self.nn = len(X)
        self.ndof = 2 * self.nn
        self.mu, self.lam = mu, 2 * mu * nu / (1 - 2 * nu)
        Nq, dNdX, Rq, wq = precompute(X, E)
        self.Nq, self.dNdX, self.Rq, self.wq = map(jnp.asarray, (Nq, dNdX, Rq, wq))
        self.Ac = curve_weights(X, curve)
        self.k = kpen * mu / geom["t"]  # penalty stiffness, MPa/mm
        self.mu_f = mu_f
        self.friction = mu_f > 0
        # committed friction anchors in the tangential coordinate s
        # (s = r on the plane, meridional arc length on the sphere)
        self.anchor = np.full(len(curve), np.nan)
        self.r_prev = self.tcoord(np.zeros(2 * len(X)))
        # element dof map and sparse pattern
        ed = np.stack([2 * E, 2 * E + 1], axis=-1).reshape(len(E), 12)
        self.edofs = ed
        self.rows = np.repeat(ed, 12, axis=1).ravel()
        self.cols = np.tile(ed, (1, 12)).ravel()
        cd = np.stack([2 * curve, 2 * curve + 1], axis=-1).ravel()
        self.cdofs = cd
        self.crows = np.repeat(cd, len(cd))
        self.ccols = np.tile(cd, len(cd))
        # Dirichlet
        fixed = np.zeros(self.ndof, bool)
        fixed[2 * axis] = True
        fixed[2 * stalk] = True
        fixed[2 * stalk + 1] = True
        self.fixed = fixed
        self.free = np.where(~fixed)[0]
        self.stalk_z = 2 * stalk + 1
        self.U = np.zeros(self.ndof)
        self.n_newton = self.n_iter = self.n_fallback = 0
        self.frozen = False
        self.gas = None  # dict(C, Vd) once sealed
        self.segmask = np.zeros(len(curve) - 1)
        self.endmask = np.zeros(len(curve))
        self.force_scale = mu * (d / 2) ** 2

    # ---- helpers -------------------------------------------------------
    def zc(self, U):
        return self.X[self.curve, 1] + U[2 * self.curve + 1]

    def rc(self, U):
        return self.X[self.curve, 0] + U[2 * self.curve]

    def kin(self, U):
        return sphere_kin(self.rc(U), self.zc(U), self.R)

    def gap(self, U):
        """Signed normal gap of the curve nodes (< 0 = contact)."""
        return self.kin(U)["g"] if self.sphere else self.zc(U)

    def tcoord(self, U):
        """Tangential (friction) coordinate of the curve nodes."""
        return self.kin(U)["s"] if self.sphere else self.rc(U)

    def outermost_contact(self, U):
        idx = np.where(self.gap(U) < 0.0)[0]
        return int(idx.max()) if len(idx) else -1

    def set_seal_index(self, k):
        self.kseal = k
        self.segmask = (np.arange(len(self.curve) - 1) < k).astype(float)
        self.endmask = (np.arange(len(self.curve)) == k).astype(float)

    def volume(self, U):
        xc = self.X[self.curve] + U.reshape(-1, 2)[self.curve]
        if self.sphere:
            return float(cav_volume_sphere(jnp.asarray(xc), jnp.asarray(self.segmask),
                                           jnp.asarray(self.endmask), self.R))
        return float(cav_volume(jnp.asarray(xc), jnp.asarray(self.segmask),
                                jnp.asarray(self.endmask)))

    def volume_vgh(self, U):
        xc = jnp.asarray(self.X[self.curve] + U.reshape(-1, 2)[self.curve])
        m, e = jnp.asarray(self.segmask), jnp.asarray(self.endmask)
        if self.sphere:
            return cav_vgh_sphere(xc, m, e, self.R)
        return cav_vgh(xc, m, e)

    # ---- energy, gradient, Hessian --------------------------------------
    def energy(self, U):
        """Conservative part: elasticity + normal penalty + gas."""
        ue = jnp.asarray(U.reshape(-1, 2)[self.E])
        Ee = float(elastic_energy(ue, self.Nq, self.dNdX, self.Rq, self.wq, self.mu, self.lam))
        if not np.isfinite(Ee):
            return np.inf
        pen = np.minimum(self.gap(U), 0.0)
        Ec = 0.5 * self.k * np.sum(self.Ac * pen ** 2)
        if self.frozen:
            a = np.isfinite(self.anchor)
            dr = np.where(a, self.tcoord(U) - np.nan_to_num(self.anchor), 0.0)
            Ec += 0.5 * self.k * np.sum(self.Ac * dr ** 2)
        Eg = 0.0
        if self.gas is not None and self.gas.get("active"):
            # pump-regulated: G(V) = dp (V - V0), dp = current pressure difference
            Eg = self.gas["dp"] * (self.volume(U) - self.gas["V0"])
        elif self.gas is not None:
            V = self.volume(U)
            Vt = V + self.gas["Vd"]
            if Vt <= 0:
                return np.inf
            C = self.gas["C"]
            Eg = -(C * math.log(Vt / self.gas["Vt0"]) - P_AMB * (V - self.gas["V0"]))
        return Ee + Ec + Eg

    def trial_anchor(self):
        return np.where(np.isfinite(self.anchor), self.anchor, self.r_prev)

    def friction_state(self, U):
        """Return (in_contact, stick, ft, fn, sign) for the curve nodes using
        the elastic-predictor / return-map of regularised Coulomb friction."""
        z, r = self.gap(U), self.tcoord(U)  # normal gap, tangential coordinate
        kA = self.k * self.Ac
        act = z < 0
        ftr = kA * (r - self.trial_anchor())
        fn = kA * np.maximum(-z, 0.0)
        stick = act & (np.abs(ftr) <= self.mu_f * fn) if np.isfinite(self.mu_f) else act.copy()
        sgn = np.sign(ftr)
        ft = np.where(stick, ftr, np.where(act, self.mu_f * fn * sgn if np.isfinite(self.mu_f) else 0, 0.0))
        return act, stick, ft, fn, sgn

    def _contact_sphere(self, U, g, rows, cols, vals, need_K):
        """Normal penalty + Coulomb friction on the rigid sphere. Normal along
        (x - c)/|x - c|, friction along the meridional tangent through the arc
        coordinate s. Adds gradient to g and (exact) tangent blocks."""
        q = self.kin(U)
        zd = 2 * self.curve + 1
        rd = 2 * self.curve
        kA = self.k * self.Ac

        def block(mask, a_rr, a_rz, a_zr, a_zz):
            if not np.any(mask):
                return
            m = mask
            for (ri, ci, v) in ((rd, rd, a_rr), (rd, zd, a_rz), (zd, rd, a_zr), (zd, zd, a_zz)):
                rows.append(ri[m]); cols.append(ci[m]); vals.append(np.broadcast_to(v, m.shape)[m])

        gap = q["g"]
        act = gap < 0
        fpen = kA * np.minimum(gap, 0.0)  # d(E_pen)/d(gap)
        g[rd] += fpen * q["nr"]
        g[zd] += fpen * q["nz"]
        if need_K:
            block(act, kA * q["nr"] ** 2 + fpen * q["grr"], kA * q["nr"] * q["nz"] + fpen * q["grz"],
                  kA * q["nr"] * q["nz"] + fpen * q["grz"], kA * q["nz"] ** 2 + fpen * q["gzz"])
        if self.frozen:
            a = np.isfinite(self.anchor)
            ft = np.where(a, kA * (q["s"] - np.nan_to_num(self.anchor)), 0.0)
            g[rd] += ft * q["sr"]
            g[zd] += ft * q["sz"]
            if need_K:
                block(a, kA * q["sr"] ** 2 + ft * q["srr"], kA * q["sr"] * q["sz"] + ft * q["srz"],
                      kA * q["sr"] * q["sz"] + ft * q["srz"], kA * q["sz"] ** 2 + ft * q["szz"])
        elif self.friction:
            act, stick, ft, fn, sgn = self.friction_state(U)
            g[rd] += ft * q["sr"]
            g[zd] += ft * q["sz"]
            if need_K:
                # stick: ft = kA (s - a)
                block(stick, kA * q["sr"] ** 2 + ft * q["srr"], kA * q["sr"] * q["sz"] + ft * q["srz"],
                      kA * q["sr"] * q["sz"] + ft * q["srz"], kA * q["sz"] ** 2 + ft * q["szz"])
                slip = act & ~stick
                if np.isfinite(self.mu_f) and slip.any():
                    # slip: ft = mu kA (-gap) sgn -> d ft/dx = -mu kA sgn n  (non-symmetric)
                    c = -self.mu_f * kA * sgn
                    block(slip, c * q["sr"] * q["nr"] + ft * q["srr"], c * q["sr"] * q["nz"] + ft * q["srz"],
                          c * q["sz"] * q["nr"] + ft * q["srz"], c * q["sz"] * q["nz"] + ft * q["szz"])

    def tangential_force(self, U, frozen=False):
        """Tangential contact force per curve node under the friction law
        actually used: Coulomb return map, or frozen anchor springs."""
        kA = self.k * self.Ac
        if frozen:
            a = np.isfinite(self.anchor)
            return np.where(a, kA * (self.tcoord(U) - np.nan_to_num(self.anchor)), 0.0)
        if self.friction:
            return self.friction_state(U)[2]
        return np.zeros(len(self.curve))

    def contact_force_z(self, U, frozen=False):
        """Vertical force of the substrate on the cup (normal + friction), N.
        (+ve = substrate pushes the cup up, i.e. reduces the measured pull.)"""
        kA = self.k * self.Ac
        ft = self.tangential_force(U, frozen)
        if self.sphere:
            q = self.kin(U)
            gz = kA * np.minimum(q["g"], 0.0) * q["nz"] + ft * q["sz"]
        else:
            gz = kA * np.minimum(self.zc(U), 0.0)  # radial friction has no z part
        return float(-np.sum(gz))

    def friction_excess(self, U, frozen=False):
        """Sum over nodes of max(|f_t| - mu_f f_n, 0) [N]: tangential force
        above the Coulomb limit (non-zero only for frozen fallback states)."""
        if not np.isfinite(self.mu_f):
            return 0.0
        kA = self.k * self.Ac
        fn = kA * np.maximum(-self.gap(U), 0.0)
        ft = self.tangential_force(U, frozen)
        return float(np.sum(np.maximum(np.abs(ft) - self.mu_f * fn, 0.0)))

    def grad_hess(self, U, need_K=True):
        ue = jnp.asarray(U.reshape(-1, 2)[self.E])
        if need_K:
            ge, He = elastic_grad_hess(ue, self.Nq, self.dNdX, self.Rq, self.wq, self.mu, self.lam)
            He = np.asarray(He).reshape(len(self.E), 12, 12)
        else:
            ge = elastic_grad(ue, self.Nq, self.dNdX, self.Rq, self.wq, self.mu, self.lam)
        ge = np.asarray(ge).reshape(len(self.E), 12)
        g = np.zeros(self.ndof)
        np.add.at(g, self.edofs.ravel(), ge.ravel())
        rows, cols, vals = ([self.rows], [self.cols], [He.ravel()]) if need_K else ([], [], [])
        if self.sphere:
            self._contact_sphere(U, g, rows, cols, vals, need_K)
        else:
            # normal contact (penalty)
            z = self.zc(U)
            act = z < 0
            zd = 2 * self.curve + 1
            rd = 2 * self.curve
            kA = self.k * self.Ac
            g[zd] += kA * np.minimum(z, 0.0)
            if need_K:
                rows.append(zd[act]); cols.append(zd[act]); vals.append(kA[act])
            # frozen anchors (conservative fallback): plain springs
            if self.frozen:
                a = np.isfinite(self.anchor)
                g[rd] += np.where(a, kA * (self.rc(U) - np.nan_to_num(self.anchor)), 0.0)
                if need_K:
                    rows.append(rd[a]); cols.append(rd[a]); vals.append(kA[a])
            # Coulomb friction (radial direction)
            elif self.friction:
                act, stick, ft, fn, sgn = self.friction_state(U)
                g[rd] += ft
                if need_K:
                    rows.append(rd[stick]); cols.append(rd[stick]); vals.append(kA[stick])
                    slip = act & ~stick
                    if np.isfinite(self.mu_f) and slip.any():
                        # d(mu fn sgn)/dz = -mu kA sgn  (non-symmetric)
                        rows.append(rd[slip]); cols.append(zd[slip])
                        vals.append(-self.mu_f * kA[slip] * sgn[slip])
        # gas
        if self.gas is not None and self.gas.get("active"):
            # constant pressure difference: gradient dp dV, Hessian dp d2V
            _, dV, d2V = self.volume_vgh(U)
            dV = np.asarray(dV).ravel()
            dp = self.gas["dp"]
            g[self.cdofs] += dp * dV
            if need_K:
                d2V = np.asarray(d2V).reshape(len(dV), len(dV))
                rows.append(self.crows); cols.append(self.ccols); vals.append((dp * d2V).ravel())
        elif self.gas is not None:
            V, dV, d2V = self.volume_vgh(U)
            V = float(V)
            dV = np.asarray(dV).ravel()
            Vt = V + self.gas["Vd"]
            if Vt <= 0:
                g[:] = np.nan
            C = self.gas["C"]
            G1 = P_AMB - C / Vt
            G2 = C / Vt ** 2
            g[self.cdofs] += G1 * dV
            if need_K:
                d2V = np.asarray(d2V).reshape(len(dV), len(dV))
                Hg = G2 * np.outer(dV, dV) + G1 * d2V
                rows.append(self.crows); cols.append(self.ccols); vals.append(Hg.ravel())
        if not need_K:
            return g, None
        K = sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(self.ndof, self.ndof)).tocsr()
        return g, K

    # ---- Newton ----------------------------------------------------------
    def _solve_lin(self, Kff, gf, need_descent):
        dscale = np.mean(np.abs(Kff.diagonal()))
        shift = 0.0
        for _ in range(8):
            A = Kff if shift == 0 else Kff + shift * sp.identity(Kff.shape[0], format="csr")
            try:
                du = spla.spsolve(A.tocsc(), -gf)
            except Exception:
                du = np.full(len(gf), np.nan)
            if np.all(np.isfinite(du)) and (not need_descent or gf @ du < 0):
                return du
            shift = dscale * 1e-4 if shift == 0 else shift * 10
        return None

    def newton(self, U, maxit=40):
        """Frictionless: Newton on the total potential with energy line search.
        With friction (non-conservative): semi-smooth Newton with a residual-
        norm line search."""
        f = self.free
        self.n_newton += 1
        tol = 1e-8 * self.force_scale
        if self.friction and not self.frozen:
            g, K = self.grad_hess(U)
            phi = np.sum(g[f] ** 2)
            if not np.isfinite(phi):
                return None
            for it in range(maxit):
                self.n_iter += 1
                gf = g[f]
                if np.max(np.abs(gf)) < tol:
                    return U
                du = self._solve_lin(K[f][:, f], gf, need_descent=False)
                if du is None:
                    return None
                alpha, ok = 1.0, False
                for _ in range(20):
                    Un = U.copy()
                    Un[f] += alpha * du
                    gn_, _ = self.grad_hess(Un, need_K=False)
                    phin = np.sum(gn_[f] ** 2)
                    if np.isfinite(phin) and phin <= (1 - 1e-4 * alpha) * phi:
                        ok = True
                        break
                    alpha *= 0.5
                if not ok:
                    return U if np.max(np.abs(gf)) < 1e3 * tol else None
                U = Un
                g, K = self.grad_hess(U)
                phi = np.sum(g[f] ** 2)
            return U if np.max(np.abs(g[f])) < 1e3 * tol else None
        E0 = self.energy(U)
        if not np.isfinite(E0):
            return None
        for it in range(maxit):
            self.n_iter += 1
            g, K = self.grad_hess(U)
            gf = g[f]
            gn = np.max(np.abs(gf))
            if gn < tol:
                return U
            du = self._solve_lin(K[f][:, f], gf, need_descent=True)
            if du is None:
                return None
            alpha, slope = 1.0, gf @ du
            accepted = False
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
        g, _ = self.grad_hess(U, need_K=False)
        return U if np.max(np.abs(g[f])) < 1e3 * tol else None

    def solve_step(self, delta, U_guess):
        """Equilibrium with stalk displacement delta. Re-solves if the seal
        node (outermost contact) changes. Returns U or None. Friction anchors
        are only committed by commit()."""
        U = U_guess.copy()
        U[self.stalk_z] = delta
        U[2 * self.stalk] = 0.0
        self.last_fallback = False
        for _ in range(8):
            U0 = U
            U = self.newton(U0)
            self.last_fallback = False
            if U is None and self.friction:
                # fallback: energy minimisation with frozen anchors (lets the
                # solver jump branches at snap-through), then retry Coulomb
                self.frozen = True
                Uf = self.newton(U0)
                self.frozen = False
                if Uf is not None:
                    self.n_fallback += 1
                    U = self.newton(Uf)
                    if U is None:
                        # accepted state is an equilibrium with frozen
                        # tangential springs, not a Coulomb-admissible one
                        U = Uf
                        self.last_fallback = True
            if U is None:
                return None
            if self.gas is None:
                break
            k = self.outermost_contact(U)
            if k == self.kseal or k < 0:
                break
            self.set_seal_index(k)
        return U

    def commit(self, U):
        """Accept a converged step: update friction anchors (return map)."""
        if self.friction:
            act, stick, ft, fn, sgn = self.friction_state(U)
            r = self.tcoord(U)
            kA = self.k * self.Ac
            a = self.trial_anchor()
            slip = act & ~stick
            newa = np.where(stick, a, np.nan)
            if np.isfinite(self.mu_f):
                newa = np.where(slip, r - sgn * self.mu_f * fn / kA, newa)
            self.anchor = newa
            self.r_prev = r.copy()

    def reaction(self, U):
        g, _ = self.grad_hess(U, need_K=False)
        return float(np.sum(g[self.stalk_z]))  # +ve = pulling up

    def state(self, U, delta, phase):
        k = self.outermost_contact(U)
        rec = dict(phase=phase, delta_mm=delta, force_n=self.reaction(U),
                   n_contact=int(np.sum(self.gap(U) < 0)),
                   seal_radius_mm=float(self.rc(U)[k]) if k >= 0 else 0.0,
                   seal_z_mm=float(self.zc(U)[k]) if k >= 0 else float("nan"),
                   contact_rmin_mm=float(self.rc(U)[self.gap(U) < 0].min()) if k >= 0 else float("nan"),
                   n_contact_groups=int(np.sum(np.diff(np.concatenate([[0], (self.gap(U) < 0).astype(int)])) == 1)))
        if self.gas is not None and self.gas.get("active"):
            rec["volume_mm3"] = self.volume(U)
            rec["p_cav_kpa"] = 1e3 * (P_AMB - self.gas["dp"])
        elif self.gas is not None:
            V = self.volume(U)
            rec["volume_mm3"] = V
            rec["p_cav_kpa"] = 1e3 * self.gas["C"] / (V + self.gas["Vd"])
        else:
            rec["volume_mm3"] = float("nan")
            rec["p_cav_kpa"] = 1e3 * P_AMB
        # force balance: suction on the projected sealed area pi r_k^2 (k = seal
        # node of the gas model) and the vertical substrate force on the cup
        ks = getattr(self, "kseal", -1)
        rk = float(self.rc(U)[ks]) if (self.gas is not None and ks >= 0) else 0.0
        rec["suction_force_n"] = (P_AMB - 1e-3 * rec["p_cav_kpa"]) * math.pi * rk ** 2
        fb = bool(getattr(self, "last_fallback", False))
        rec["frozen_fallback"] = int(fb)
        rec["contact_fz_n"] = self.contact_force_z(U, frozen=fb)
        rec["friction_excess_n"] = self.friction_excess(U, frozen=fb)
        return rec

    # ---- procedure ---------------------------------------------------------
    def run(self, preload, n_press=40, n_pull=60, max_pull_factor=4.0, n_evac=6):
        h = self.geom["h_inner"]
        hist = []
        t0 = time.time()
        # ---- preload (air escapes freely) ----
        U, delta, step = self.U.copy(), 0.0, h / n_press
        if self.sphere:
            # rigid shift of the stress-free cup down to first touch (no force
            # before contact, so this only saves load steps)
            r0, z0 = self.X[self.curve, 0], self.X[self.curve, 1]
            zs = -r0 ** 2 / (self.R + np.sqrt(np.maximum(self.R ** 2 - r0 ** 2, 0.0)))
            dz0 = float(np.min(z0 - zs))
            U[1::2] -= dz0
            delta = -dz0
            self.r_prev = self.tcoord(U)
        self.delta_touch = delta
        Fp = 0.0
        while step > 1e-5 * h:
            Un = self.solve_step(delta - step, U)
            if Un is None:
                step *= 0.5
                continue
            Fn = -self.reaction(Un)
            if Fn > 1.05 * preload and step > 2e-4 * h:
                step *= 0.5
                continue
            U, delta, Fp = Un, delta - step, Fn
            self.commit(U)
            hist.append(self.state(U, delta, "press"))
            if self.verbose:
                print(f"  press d={delta:+.4f} F={-Fp:+.4f}", flush=True)
            if Fp >= preload:
                break
        preload_reached = Fp >= preload
        # ---- seal ----
        k = self.outermost_contact(U)
        if k < 0:
            if self.active_dp is None:
                raise RuntimeError("no contact after preload")
            # active: no closed contact ring -> the pump cannot evacuate
            return dict(pulloff_n=0.0, status="no_seal", preload_n=Fp, preload_target_n=preload,
                        preload_reached=preload_reached, delta_press_mm=delta,
                        delta_touch_mm=self.delta_touch, sphere_radius_mm=self.R,
                        V0_mm3=float("nan"), Vd_mm3=float("nan"), at_peak=None,
                        shape_seal=None, shape_peak=None, runtime_s=time.time() - t0,
                        history=hist, geom=self.geom, params=self.p, ndof=self.ndof,
                        nelem=len(self.E), n_newton_solves=self.n_newton,
                        n_newton_iters=self.n_iter, n_fallback=self.n_fallback,
                        active_dp_mpa=self.active_dp, evac=None)
        self.set_seal_index(k)
        V0 = self.volume(U)
        Vd = self.p["vd_frac"] * self.geom["V_cav0"]
        if self.active_dp is None:
            self.gas = dict(V0=V0, Vd=Vd, Vt0=V0 + Vd, C=P_AMB * (V0 + Vd))
        else:
            # pump: cavity pressure p_amb - dp, dp ramped below at fixed stalk
            self.gas = dict(active=True, dp=0.0, V0=V0, Vd=Vd)
        delta_press = delta
        shape_seal = (self.X + U.reshape(-1, 2))[self.outline].tolist()
        shape_peak = None
        peak, status = -np.inf, "max_displacement"
        evac = None
        # ---- evacuation (active only): ramp dp 0 -> active_dp, stalk held ----
        if self.active_dp is not None:
            dpt = self.active_dp
            inc = dpt / n_evac
            dp_cur = 0.0
            evac = dict(n_target=n_evac, n_steps=0, completed=False)
            while dp_cur < dpt * (1 - 1e-12):
                if inc < 1e-3 * dpt:
                    status = "no_convergence"
                    break
                dp_new = min(dp_cur + inc, dpt)
                saved = (self.kseal, self.segmask.copy())
                self.gas["dp"] = dp_new
                Un = self.solve_step(delta, U)
                if Un is None:
                    self.set_seal_index(saved[0])
                    self.gas["dp"] = dp_cur
                    inc *= 0.5
                    continue
                U, dp_cur = Un, dp_new
                self.commit(U)
                rec = self.state(U, delta, "evac")
                rec["dp_kpa"] = 1e3 * dp_cur
                hist.append(rec)
                evac["n_steps"] += 1
                if self.verbose:
                    print(f"  evac dp={1e3 * dp_cur:.2f}kPa F={rec['force_n']:+.4f} "
                          f"rs={rec['seal_radius_mm']:.3f} nc={rec['n_contact']}", flush=True)
                if rec["n_contact"] == 0:
                    status = "seal_lost"
                    break
                if rec["force_n"] > peak:
                    peak = rec["force_n"]
                    shape_peak = (self.X + U.reshape(-1, 2))[self.outline].tolist()
            evac["completed"] = bool(dp_cur >= dpt * (1 - 1e-12))
            evac["force_end_n"] = hist[-1]["force_n"] if evac["n_steps"] else float("nan")
            if not evac["completed"] and status == "max_displacement":
                status = "no_convergence"
        # ---- pull ----
        step = h / n_pull
        delta_max = delta_press + max_pull_factor * h
        while delta < delta_max and (evac is None or (evac["completed"] and status == "max_displacement")):
            if step < 1e-4 * h:
                status = "no_convergence"
                break
            saved = (self.kseal, self.segmask.copy())
            Un = self.solve_step(delta + step, U)
            if Un is None:
                self.set_seal_index(saved[0])
                step *= 0.5
                continue
            rec = self.state(Un, delta + step, "pull")
            detached = rec["n_contact"] == 0
            low_p = rec["p_cav_kpa"] < 1e3 * self.p["p_min"]
            if (detached or low_p) and step > 2e-3 * h:
                # refine the detachment point
                self.set_seal_index(saved[0])
                step *= 0.5
                continue
            U, delta = Un, delta + step
            self.commit(U)
            hist.append(rec)
            if self.verbose:
                print(f"  pull d={delta:+.4f} F={rec['force_n']:+.4f} p={rec['p_cav_kpa']:.1f}kPa "
                      f"rs={rec['seal_radius_mm']:.3f} nc={rec['n_contact']}", flush=True)
            if detached or low_p:
                status = "seal_lost" if detached else "p_below_min"
                break
            if rec["force_n"] > peak:
                peak = rec["force_n"]
                shape_peak = (self.X + U.reshape(-1, 2))[self.outline].tolist()
            step = min(step * 1.5, h / n_pull)
        pulls = [r for r in hist if r["phase"] in ("pull", "evac") and r["n_contact"] > 0]
        best = max(pulls, key=lambda r: r["force_n"]) if pulls else None
        extra = {} if self.active_dp is None else dict(active_dp_mpa=self.active_dp, evac=evac)
        return extra | dict(pulloff_n=peak if np.isfinite(peak) else float("nan"),
                    status=status, preload_n=Fp, preload_target_n=preload,
                    preload_reached=preload_reached, delta_press_mm=delta_press,
                    delta_touch_mm=self.delta_touch, sphere_radius_mm=self.R,
                    V0_mm3=V0, Vd_mm3=Vd,
                    at_peak=best, shape_seal=shape_seal, shape_peak=shape_peak,
                    runtime_s=time.time() - t0, history=hist,
                    geom=self.geom, params=self.p, ndof=self.ndof, nelem=len(self.E),
                    n_newton_solves=self.n_newton, n_newton_iters=self.n_iter, n_fallback=self.n_fallback)


def default_preload(d, factor):
    return factor * P_AMB * math.pi * d ** 2 / 4


def run_case(args, case):
    d, R = case
    cup = SuctionCup(d=d, td=args.td, mu=args.mu, nu=args.nu, cone_deg=args.cone,
                     mu_f=args.mu_f, ns=args.ns, nt=args.nt, kpen=args.kpen,
                     vd_frac=args.vd_frac, r_stalk_frac=args.stalk, p_min=args.p_min,
                     sphere_radius=R, verbose=args.verbose,
                     active_dp=None if args.active_dp is None else 1e-3 * args.active_dp)
    pre = args.preload if args.preload is not None else default_preload(d, args.preload_factor)
    kw = {} if args.active_dp is None else dict(n_evac=args.n_evac)
    res = cup.run(pre, max_pull_factor=args.max_pull_factor, **kw)
    return res


def case_tag(d, R, mu_f, active_dp=None, mu=None):
    tag = f"d{d:g}_muf{mu_f:g}" if math.isinf(R) else f"d{d:g}_R{R:g}_muf{mu_f:g}"
    if active_dp is not None:
        tag += f"_dp{active_dp:g}kPa" + ("" if mu is None or mu == 0.2 else f"_mu{mu:g}")
    return tag


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=float, nargs="+", default=[8.0], help="rim outer diameter(s) [mm]")
    ap.add_argument("--sphere-radius", type=float, nargs="+", default=[math.inf],
                    help="radius R of a rigid convex sphere on the cup axis [mm] "
                         "(default inf = flat plane). Several values: all (d, R) combinations")
    ap.add_argument("--case", action="append", default=None, metavar="D,R",
                    help="explicit (diameter, sphere radius) pair, repeatable; R = inf for flat. "
                         "Overrides --d/--sphere-radius")
    ap.add_argument("--max-pull-factor", type=float, default=4.0,
                    help="maximum pull displacement after preload, in units of the inner cup height")
    ap.add_argument("--td", type=float, default=0.1, help="wall thickness / diameter")
    ap.add_argument("--mu", type=float, default=0.2, help="shear modulus [MPa]")
    ap.add_argument("--nu", type=float, default=0.45, help="Poisson ratio (compressible NH)")
    ap.add_argument("--cone", type=float, default=30.0, help="cone angle wall-to-substrate [deg]")
    ap.add_argument("--preload", type=float, default=None, help="preload force [N] (overrides factor)")
    ap.add_argument("--preload-factor", type=float, default=0.2,
                    help="preload = factor * p_amb * pi d^2/4 (default 0.2)")
    ap.add_argument("--mu-f", type=float, default=0.5,
                    help="Coulomb friction coefficient rim/substrate (0 = frictionless, inf = no slip)")
    ap.add_argument("--vd-frac", type=float, default=0.01,
                    help="dead air volume as fraction of undeformed cavity volume")
    ap.add_argument("--p-min", type=float, default=0.0, help="cavity pressure limit [MPa abs]")
    ap.add_argument("--stalk", type=float, default=0.15, help="stalk radius / d")
    ap.add_argument("--ns", type=int, default=60, help="elements along the wall")
    ap.add_argument("--nt", type=int, default=12, help="elements through the thickness")
    ap.add_argument("--kpen", type=float, default=1e3, help="penalty factor (k = kpen*mu/t)")
    ap.add_argument("--csv", default=None, help="write sweep CSV (calibration format)")
    ap.add_argument("--traces", default=None, help="directory for per-case force traces")
    ap.add_argument("--summary", default=None, help="write JSON summary")
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes for several cases")
    ap.add_argument("--active-dp", type=float, default=None, metavar="KPA",
                    help="ACTIVE vacuum: after sealing at the preload, ramp the cavity pressure to "
                         "p_amb - dp (pump, stalk held), then pull at constant cavity pressure "
                         "(default off = passive cup)")
    ap.add_argument("--n-evac", type=int, default=6,
                    help="load steps of the dp ramp at the held preload position (active only)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.case:
        cases = [tuple(float(v) for v in c.split(",")) for c in args.case]
    else:
        cases = [(d, R) for d in args.d for R in args.sphere_radius]
    rows, summ = [], []

    def report(case, res):
        if args.active_dp is not None:
            return report_active(case, res)
        d, R = case
        ub = P_AMB * math.pi * d ** 2 / 4
        ap_ = res["at_peak"] or {}
        fb = ap_.get("suction_force_n", float("nan"))
        print(f"d={d:5.1f} mm  R={R:g} mm  F={res['pulloff_n']:.4f} N  (bound p_amb*pi*d^2/4={ub:.4f} N, "
              f"ratio {res['pulloff_n'] / ub:.3f})  status={res['status']}  "
              f"preload={res['preload_n']:.3f} N  p_peak={ap_.get('p_cav_kpa', float('nan')):.2f} kPa  "
              f"r_seal_peak={ap_.get('seal_radius_mm', float('nan')):.3f} mm  "
              f"dp*pi*rs^2={fb:.4f} N  contact_fz={ap_.get('contact_fz_n', float('nan')):+.4f} N  "
              f"frozen_fallback_at_peak={ap_.get('frozen_fallback')}  "
              f"friction_excess={ap_.get('friction_excess_n', float('nan')):.4f} N  "
              f"runtime={res['runtime_s']:.1f} s  ndof={res['ndof']}  "
              f"newton solves/iters={res['n_newton_solves']}/{res['n_newton_iters']}", flush=True)
        surf = "flat plane" if math.isinf(R) else f"rigid convex sphere R={R:g}mm on axis"
        note = (f"FEM custom axisymmetric P2 (JAX+SciPy), {surf}, mu={args.mu}MPa, nu={args.nu}, "
                f"t/d={args.td}, cone={args.cone}deg, mu_f={args.mu_f}, "
                f"preload={res['preload_n']:.3g}N, Vd={args.vd_frac}Vcav, no leakage, "
                f"end={res['status']}" + ("" if res["status"] in ("seal_lost", "p_below_min")
                                          else " (lower bound)"))
        rows.append(dict(diameter_mm=f"{d:g}", angle_deg="0",
                         surface_radius_mm="" if math.isinf(R) else f"{R:g}",
                         pulloff_n=f"{res['pulloff_n']:.4f}", notes=note))
        summ.append({k: v for k, v in res.items() if k != "history"} | dict(upper_bound_n=ub))
        if args.traces:
            os.makedirs(args.traces, exist_ok=True)
            fn = os.path.join(args.traces, f"trace_{case_tag(d, R, args.mu_f)}.csv")
            keys = ["phase", "delta_mm", "force_n", "p_cav_kpa", "volume_mm3",
                    "seal_radius_mm", "seal_z_mm", "contact_rmin_mm", "n_contact", "n_contact_groups",
                    "frozen_fallback", "friction_excess_n", "suction_force_n", "contact_fz_n"]
            with open(fn, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=keys)
                wr.writeheader()
                for r in res["history"]:
                    wr.writerow({k: r[k] for k in keys})
        # write outputs after every case so partial sweeps survive interruption
        if args.csv:
            with open(args.csv, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=["diameter_mm", "angle_deg", "surface_radius_mm",
                                                    "pulloff_n", "notes"])
                wr.writeheader()
                wr.writerows(rows)
        if args.summary:
            with open(args.summary, "w") as fh:
                json.dump(summ, fh, indent=1, default=float)

    def report_active(case, res):
        d, R = case
        dpk = args.active_dp
        ub = 1e-3 * dpk * math.pi * d ** 2 / 4  # dp * pi d^2 / 4
        ap_ = res["at_peak"] or {}
        F = res["pulloff_n"]
        if res["status"] == "no_seal":
            F = 0.0
        elif np.isfinite(F):
            F = max(F, 0.0)
        fs = ap_.get("suction_force_n", float("nan"))
        fc = ap_.get("contact_fz_n", float("nan"))
        ev = res.get("evac") or {}
        print(f"ACTIVE dp={dpk:g} kPa d={d:5.1f} mm R={R:g} mm F={F:.4f} N (bound dp*pi*d^2/4={ub:.4f} N, "
              f"ratio {F / ub:.3f}) status={res['status']} phase_at_peak={ap_.get('phase')} "
              f"preload={res['preload_n']:.3f} N evac_steps={ev.get('n_steps')} "
              f"F_end_evac={ev.get('force_end_n', float('nan')):+.4f} N "
              f"r_seal_peak={ap_.get('seal_radius_mm', float('nan')):.3f} mm "
              f"delta_peak={ap_.get('delta_mm', float('nan')):+.4f} mm "
              f"dp*pi*rs^2={fs:.4f} N contact_fz={fc:+.4f} N balance_err={F - (fs - fc):+.2e} N "
              f"frozen_fallback_at_peak={ap_.get('frozen_fallback')} "
              f"friction_excess={ap_.get('friction_excess_n', float('nan')):.4f} N "
              f"runtime={res['runtime_s']:.1f} s ndof={res['ndof']} "
              f"newton solves/iters={res['n_newton_solves']}/{res['n_newton_iters']}", flush=True)
        surf = "flat plane" if math.isinf(R) else f"rigid convex sphere R={R:g}mm on axis"
        lb = res["status"] not in ("seal_lost", "no_seal")
        note = (f"FEM custom axisymmetric P2 (JAX+SciPy), ACTIVE vacuum dp={dpk:g}kPa (ideal pump, "
                f"constant cavity pressure, no leakage), {surf}, mu={args.mu}MPa, nu={args.nu}, "
                f"t/d={args.td}, cone={args.cone}deg, mu_f={args.mu_f}, "
                f"preload={res['preload_n']:.3g}N, seal=outermost contact node, "
                f"end={res['status']}" + (" (LOWER BOUND)" if lb else ""))
        rows.append(dict(diameter_mm=f"{d:g}", angle_deg="0",
                         surface_radius_mm="" if math.isinf(R) else f"{R:g}",
                         pulloff_n=f"{F:.4f}", notes=note))
        summ.append({k: v for k, v in res.items() if k != "history"} |
                    dict(pulloff_reported_n=F, bound_dp_n=ub, ratio_to_bound=F / ub,
                         lower_bound=lb, active_dp_kpa=dpk))
        if args.traces:
            os.makedirs(args.traces, exist_ok=True)
            fn = os.path.join(args.traces, f"trace_{case_tag(d, R, args.mu_f, dpk, args.mu)}.csv")
            keys = ["phase", "delta_mm", "dp_kpa", "force_n", "p_cav_kpa", "volume_mm3",
                    "seal_radius_mm", "seal_z_mm", "contact_rmin_mm", "n_contact", "n_contact_groups",
                    "frozen_fallback", "friction_excess_n", "suction_force_n", "contact_fz_n"]
            with open(fn, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=keys)
                wr.writeheader()
                for r in res["history"]:
                    rr = dict(r)
                    if "dp_kpa" not in rr:
                        rr["dp_kpa"] = dpk if r["phase"] == "pull" else 0.0
                    wr.writerow({k: rr[k] for k in keys})
        if args.csv:
            with open(args.csv, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=["diameter_mm", "angle_deg", "surface_radius_mm",
                                                    "pulloff_n", "notes"])
                wr.writeheader()
                wr.writerows(sorted(rows, key=lambda r: float(r["diameter_mm"])))
        if args.summary:
            with open(args.summary, "w") as fh:
                json.dump(summ, fh, indent=1, default=float)

    if args.jobs > 1 and len(cases) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(cases)),
                                 mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(run_case, args, c): c for c in cases}
            for f in as_completed(futs):
                report(futs[f], f.result())
    else:
        for c in cases:
            report(c, run_case(args, c))


if __name__ == "__main__":
    sys.exit(main())
