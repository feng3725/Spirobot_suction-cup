"""Checks of the active-vacuum term in suction_cup_axisym.py:
1. gradient/tangent of the active gas energy vs finite differences;
2. passive code path bit-identical to the pre-active script (_work/suction_cup_axisym_preactive.py).
Run from fem/:  /projects/sandbox/.venv-fem/bin/python _work/test_active_axisym.py
"""
import importlib.util
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
import suction_cup_axisym as A  # noqa: E402

spec = importlib.util.spec_from_file_location("orig", "_work/suction_cup_axisym_preactive.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)

rng = np.random.default_rng(1)
out = {}
# --- 1. active gas term: FD check (frictionless, so the gradient is that of energy())
c = A.SuctionCup(d=8, ns=20, nt=4, mu_f=0.0, active_dp=0.06)
U = np.zeros(c.ndof)
U[0::2] = 0.02 * c.X[:, 0] * np.sin(c.X[:, 1])
U[1::2] = 0.03 * np.sin(c.X[:, 0]) - 0.05  # smooth field, part of the curve below the plane
k = c.outermost_contact(U)
c.set_seal_index(max(k, len(c.curve) // 2))
c.gas = dict(active=True, dp=0.06, V0=c.volume(U), Vd=0.0)
g, K = c.grad_hess(U)
dd = np.zeros(c.ndof)
dd[c.free] = 1e-6 * rng.standard_normal(len(c.free))
fd = (c.energy(U + dd) - c.energy(U - dd)) / 2
out["grad_dir"] = [float(g @ dd), float(fd)]
g2, _ = c.grad_hess(U + dd, need_K=False)
g1, _ = c.grad_hess(U - dd, need_K=False)
lhs = (g2 - g1)[c.free] / 2
rhs = (K @ dd)[c.free]
out["hess_dir_relerr"] = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))
# gas part alone: rigid lift dz of all nodes -> dE_gas = dp * pi r_k^2 dz (flat plane)
Ulift = U.copy()
Ulift[1::2] += 1e-6
dV = (c.volume(Ulift) - c.volume(U)) / 1e-6
rk = c.rc(U)[c.kseal]
out["dV_dlift_vs_pi_rk2"] = [float(dV), float(math.pi * rk ** 2)]

# --- 2. passive path identical to the pre-active script
for mu_f in (0.5, 0.0):
    cn = A.SuctionCup(d=8, ns=20, nt=4, mu_f=mu_f)
    co = O.SuctionCup(d=8, ns=20, nt=4, mu_f=mu_f)
    for cc in (cn, co):
        cc.set_seal_index(len(cc.curve) // 2)
        V0 = cc.volume(U)
        cc.gas = dict(V0=V0, Vd=0.01, Vt0=V0 + 0.01, C=A.P_AMB * (V0 + 0.01))
        cc.anchor = cc.rc(U) + 1e-3
    gn, Kn = cn.grad_hess(U)
    go, Ko = co.grad_hess(U)
    out[f"passive_muf{mu_f}_grad_maxdiff"] = float(np.max(np.abs(gn - go)))
    out[f"passive_muf{mu_f}_K_maxdiff"] = float(abs(Kn - Ko).max())
    out[f"passive_muf{mu_f}_E_diff"] = float(cn.energy(U) - co.energy(U))
for kk, v in out.items():
    print(kk, v)
