"""Unit checks of the sphere-contact extension (not part of the model).
1. flat path: new grad/Hessian identical to the original script
2. sphere: gradient vs finite difference of energy (frictionless/frozen) and
   Hessian vs finite difference of gradient (with friction)
3. sphere cavity volume vs direct numerical integration
"""
import importlib.util
import math
import sys

import numpy as np

sys.path.insert(0, "..")
import suction_cup_axisym as new  # noqa: E402

spec = importlib.util.spec_from_file_location("old", "suction_cup_axisym_flat_orig.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)

rng = np.random.default_rng(0)

# ---- 1. flat path unchanged -------------------------------------------------
a = new.SuctionCup(d=8.0, ns=20, nt=4)
b = old.SuctionCup(d=8.0, ns=20, nt=4)
U = np.zeros(a.ndof); U[0::2] = 1e-2 * a.X[:, 0] * np.sin(3 * a.X[:, 1]); U[1::2] = 1e-2 * np.cos(a.X[:, 0])
U[1::2] -= 0.01
U[a.fixed] = 0.0
for cup in (a, b):
    cup.anchor = cup.X[cup.curve, 0] + 1e-3 * rng.standard_normal(len(cup.curve)) * 0
    k = cup.outermost_contact(U)
    cup.set_seal_index(max(k, 5))
    cup.gas = dict(V0=1.0, Vd=0.1, Vt0=1.1, C=new.P_AMB * 1.1)
ga, Ka = a.grad_hess(U)
gb, Kb = b.grad_hess(U)
print("flat: max|g_new-g_old| =", np.max(np.abs(ga - gb)), " max|K diff| =", abs(Ka - Kb).max(),
      " E diff =", a.energy(U) - b.energy(U))

# ---- 2. sphere derivatives --------------------------------------------------
R = 10.0
c = new.SuctionCup(d=8.0, ns=20, nt=4, sphere_radius=R)
X = c.X
r0, z0 = X[c.curve, 0], X[c.curve, 1]
zs = -r0 ** 2 / (R + np.sqrt(R ** 2 - r0 ** 2))
U = np.zeros(c.ndof); U[0::2] = 2e-3 * X[:, 0] * np.sin(3 * X[:, 1] + 1); U[1::2] = 2e-3 * np.cos(2 * X[:, 0])
U[1::2] -= np.min(z0 - zs) + 0.01  # push the rim a bit into the sphere
U[c.fixed] = 0.0
print("sphere: nodes in contact:", int(np.sum(c.gap(U) < 0)))
k = c.outermost_contact(U)
c.set_seal_index(k)
c.gas = dict(V0=c.volume(U), Vd=0.1, Vt0=c.volume(U) + 0.1, C=new.P_AMB * (c.volume(U) + 0.1) * 1.3)
f = c.free
# (a) frozen anchors: conservative; gradient = dE/dU
c.anchor = c.tcoord(U) + 1e-3 * rng.standard_normal(len(c.curve))
c.frozen = True
g, K = c.grad_hess(U)
v = np.zeros(c.ndof); v[0::2] = X[:, 0] * np.cos(X[:, 1]); v[1::2] = np.sin(X[:, 0]); v[~np.isin(np.arange(c.ndof), f)] = 0
eps = 1e-6
dE = (c.energy(U + eps * v) - c.energy(U - eps * v)) / (2 * eps)
print(f"frozen: dE/dv fd={dE:.10e} analytic={g @ v:.10e} rel={abs(dE - g @ v) / abs(dE):.2e}")
gp, _ = c.grad_hess(U + eps * v, need_K=False)
gm, _ = c.grad_hess(U - eps * v, need_K=False)
Kv = (gp - gm) / (2 * eps)
print("frozen: |K v - fd| / |K v| =", np.linalg.norm((K @ v - Kv)[f]) / np.linalg.norm(Kv[f]))
# (b) Coulomb friction, mix of stick and slip
c.frozen = False
c.anchor = c.tcoord(U) + np.where(rng.random(len(c.curve)) < 0.5, 1e-6, 5e-3)
act, stick, *_ = c.friction_state(U)
print("friction: active", int(act.sum()), "stick", int(stick.sum()), "slip", int((act & ~stick).sum()))
g, K = c.grad_hess(U)
gp, _ = c.grad_hess(U + eps * v, need_K=False)
gm, _ = c.grad_hess(U - eps * v, need_K=False)
Kv = (gp - gm) / (2 * eps)
print("friction: |K v - fd| / |K v| =", np.linalg.norm((K @ v - Kv)[f]) / np.linalg.norm(Kv[f]))

# ---- 3. cavity volume on the sphere ----------------------------------------
# cup profile: straight cone from apex (0, H) to seal (rk, zk) with zk on the sphere
for R in (8.0, 20.0, 1e4):
    rk = 3.0
    zk = math.sqrt(R * R - rk * rk) - R
    H = 1.5
    n = 401
    rr = np.linspace(0, rk, n)
    zz = H + (zk - H) * rr / rk
    xc = np.stack([rr, zz], 1)
    seg = np.ones(n - 1)
    end = np.zeros(n); end[-1] = 1
    V = float(new.cav_volume_sphere(xc, seg, end, R))
    # direct: int_0^rk 2 pi r (z_cup(r) - z_sphere(r)) dr
    rq = np.linspace(0, rk, 200001)
    zc = H + (zk - H) * rq / rk
    zsph = np.sqrt(R * R - rq ** 2) - R
    Vd = np.trapezoid(2 * np.pi * rq * (zc - zsph), rq)
    Vflat = float(new.cav_volume(xc, seg, end))
    print(f"R={R:g}: V_model={V:.6f}  V_direct={Vd:.6f}  rel={abs(V - Vd) / Vd:.1e}   "
          f"(flat-formula value {Vflat:.6f})")
