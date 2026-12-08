#!/usr/bin/env python3
"""
Axisymmetric finite-element model of a single passive suction cup on a rigid,
flat, aligned substrate: preload (air expelled) -> seal -> displacement-
controlled pull -> pull-off force.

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


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------
class SuctionCup:
    def __init__(self, d=8.0, td=0.1, mu=0.2, nu=0.45, cone_deg=30.0,
                 mu_f=0.5, ns=60, nt=12, kpen=1e3, vd_frac=0.01,
                 r_stalk_frac=0.15, p_min=0.0, verbose=False):
        self.p = dict(d=d, td=td, mu=mu, nu=nu, cone_deg=cone_deg, mu_f=mu_f,
                      ns=ns, nt=nt, kpen=kpen, vd_frac=vd_frac,
                      r_stalk_frac=r_stalk_frac, p_min=p_min)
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
        self.anchor = np.full(len(curve), np.nan)  # committed friction anchors (r)
        self.r_prev = X[curve, 0].copy()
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

    def outermost_contact(self, U):
        idx = np.where(self.zc(U) < 0.0)[0]
        return int(idx.max()) if len(idx) else -1

    def set_seal_index(self, k):
        self.kseal = k
        self.segmask = (np.arange(len(self.curve) - 1) < k).astype(float)
        self.endmask = (np.arange(len(self.curve)) == k).astype(float)

    def volume(self, U):
        xc = self.X[self.curve] + U.reshape(-1, 2)[self.curve]
        return float(cav_volume(jnp.asarray(xc), jnp.asarray(self.segmask),
                                jnp.asarray(self.endmask)))

    # ---- energy, gradient, Hessian --------------------------------------
    def energy(self, U):
        """Conservative part: elasticity + normal penalty + gas."""
        ue = jnp.asarray(U.reshape(-1, 2)[self.E])
        Ee = float(elastic_energy(ue, self.Nq, self.dNdX, self.Rq, self.wq, self.mu, self.lam))
        if not np.isfinite(Ee):
            return np.inf
        pen = np.minimum(self.zc(U), 0.0)
        Ec = 0.5 * self.k * np.sum(self.Ac * pen ** 2)
        if self.frozen:
            a = np.isfinite(self.anchor)
            dr = np.where(a, self.rc(U) - np.nan_to_num(self.anchor), 0.0)
            Ec += 0.5 * self.k * np.sum(self.Ac * dr ** 2)
        Eg = 0.0
        if self.gas is not None:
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
        z, r = self.zc(U), self.rc(U)
        kA = self.k * self.Ac
        act = z < 0
        ftr = kA * (r - self.trial_anchor())
        fn = kA * np.maximum(-z, 0.0)
        stick = act & (np.abs(ftr) <= self.mu_f * fn) if np.isfinite(self.mu_f) else act.copy()
        sgn = np.sign(ftr)
        ft = np.where(stick, ftr, np.where(act, self.mu_f * fn * sgn if np.isfinite(self.mu_f) else 0, 0.0))
        return act, stick, ft, fn, sgn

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
        if self.gas is not None:
            xc = self.X[self.curve] + U.reshape(-1, 2)[self.curve]
            V, dV, d2V = cav_vgh(jnp.asarray(xc), jnp.asarray(self.segmask),
                                 jnp.asarray(self.endmask))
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
        for _ in range(8):
            U0 = U
            U = self.newton(U0)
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
                        U = Uf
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
            r = self.rc(U)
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
                   n_contact=int(np.sum(self.zc(U) < 0)),
                   seal_radius_mm=float(self.rc(U)[k]) if k >= 0 else 0.0)
        if self.gas is not None:
            V = self.volume(U)
            rec["volume_mm3"] = V
            rec["p_cav_kpa"] = 1e3 * self.gas["C"] / (V + self.gas["Vd"])
        else:
            rec["volume_mm3"] = float("nan")
            rec["p_cav_kpa"] = 1e3 * P_AMB
        return rec

    # ---- procedure ---------------------------------------------------------
    def run(self, preload, n_press=40, n_pull=60, max_pull_factor=4.0):
        h = self.geom["h_inner"]
        hist = []
        t0 = time.time()
        # ---- preload (air escapes freely) ----
        U, delta, step = self.U.copy(), 0.0, h / n_press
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
            raise RuntimeError("no contact after preload")
        self.set_seal_index(k)
        V0 = self.volume(U)
        Vd = self.p["vd_frac"] * self.geom["V_cav0"]
        self.gas = dict(V0=V0, Vd=Vd, Vt0=V0 + Vd, C=P_AMB * (V0 + Vd))
        delta_press = delta
        shape_seal = (self.X + U.reshape(-1, 2))[self.outline].tolist()
        shape_peak = None
        # ---- pull ----
        step = h / n_pull
        peak, status = -np.inf, "max_displacement"
        delta_max = delta_press + max_pull_factor * h
        while delta < delta_max:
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
        pulls = [r for r in hist if r["phase"] == "pull" and r["n_contact"] > 0]
        best = max(pulls, key=lambda r: r["force_n"]) if pulls else None
        return dict(pulloff_n=peak if np.isfinite(peak) else float("nan"),
                    status=status, preload_n=Fp, preload_target_n=preload,
                    preload_reached=preload_reached, delta_press_mm=delta_press,
                    V0_mm3=V0, Vd_mm3=Vd,
                    at_peak=best, shape_seal=shape_seal, shape_peak=shape_peak,
                    runtime_s=time.time() - t0, history=hist,
                    geom=self.geom, params=self.p, ndof=self.ndof, nelem=len(self.E),
                    n_newton_solves=self.n_newton, n_newton_iters=self.n_iter, n_fallback=self.n_fallback)


def default_preload(d, factor):
    return factor * P_AMB * math.pi * d ** 2 / 4


def run_case(args, d):
    cup = SuctionCup(d=d, td=args.td, mu=args.mu, nu=args.nu, cone_deg=args.cone,
                     mu_f=args.mu_f, ns=args.ns, nt=args.nt, kpen=args.kpen,
                     vd_frac=args.vd_frac, r_stalk_frac=args.stalk, p_min=args.p_min,
                     verbose=args.verbose)
    pre = args.preload if args.preload is not None else default_preload(d, args.preload_factor)
    res = cup.run(pre)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=float, nargs="+", default=[8.0], help="rim outer diameter(s) [mm]")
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
    ap.add_argument("--jobs", type=int, default=1, help="parallel processes for several diameters")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    if args.jobs > 1 and len(args.d) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(args.d)),
                                 mp_context=mp.get_context("spawn")) as ex:
            results = list(ex.map(run_case, [args] * len(args.d), args.d))
    else:
        results = [run_case(args, d) for d in args.d]
    rows, summ = [], []
    for d, res in zip(args.d, results):
        ub = P_AMB * math.pi * d ** 2 / 4
        ap_ = res["at_peak"] or {}
        print(f"d={d:5.1f} mm  F0={res['pulloff_n']:.4f} N  (bound p_amb*pi*d^2/4={ub:.4f} N, "
              f"ratio {res['pulloff_n'] / ub:.3f})  status={res['status']}  "
              f"preload={res['preload_n']:.3f} N  p_peak={ap_.get('p_cav_kpa', float('nan')):.1f} kPa  "
              f"r_seal_peak={ap_.get('seal_radius_mm', float('nan')):.3f} mm  "
              f"runtime={res['runtime_s']:.1f} s  ndof={res['ndof']}  "
              f"newton solves/iters={res['n_newton_solves']}/{res['n_newton_iters']}", flush=True)
        note = (f"FEM custom axisymmetric P2 (JAX+SciPy), mu={args.mu}MPa, nu={args.nu}, "
                f"t/d={args.td}, cone={args.cone}deg, mu_f={args.mu_f}, "
                f"preload={res['preload_n']:.3g}N, Vd={args.vd_frac}Vcav, no leakage, "
                f"end={res['status']}")
        rows.append(dict(diameter_mm=f"{d:g}", angle_deg="0", surface_radius_mm="",
                         pulloff_n=f"{res['pulloff_n']:.4f}", notes=note))
        summ.append({k: v for k, v in res.items() if k != "history"} | dict(upper_bound_n=ub))
        if args.traces:
            os.makedirs(args.traces, exist_ok=True)
            fn = os.path.join(args.traces, f"trace_d{d:g}_muf{args.mu_f:g}.csv")
            keys = ["phase", "delta_mm", "force_n", "p_cav_kpa", "volume_mm3",
                    "seal_radius_mm", "n_contact"]
            with open(fn, "w", newline="") as fh:
                wr = csv.DictWriter(fh, fieldnames=keys)
                wr.writeheader()
                for r in res["history"]:
                    wr.writerow({k: r[k] for k in keys})
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=["diameter_mm", "angle_deg", "surface_radius_mm",
                                                "pulloff_n", "notes"])
            wr.writeheader()
            wr.writerows(rows)
    if args.summary:
        with open(args.summary, "w") as fh:
            json.dump(summ, fh, indent=1, default=float)


if __name__ == "__main__":
    sys.exit(main())
