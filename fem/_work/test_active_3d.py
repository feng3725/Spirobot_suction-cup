"""Checks of the active-vacuum term in suction_cup_3d.py (coarse mesh):
1. gradient / tangent of the active gas energy vs finite differences (frictionless);
2. rigid lift of all nodes: dV/dz = projected sealed area;
3. passive code path bit-identical to the pre-active script (_work/suction_cup_3d_preactive.py).
Run from fem/:  /projects/sandbox/.venv-fem/bin/python _work/test_active_3d.py
"""
import importlib.util
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
import suction_cup_3d as A  # noqa: E402

spec = importlib.util.spec_from_file_location("orig3d", "_work/suction_cup_3d_preactive.py")
O = importlib.util.module_from_spec(spec)
spec.loader.exec_module(O)

out = {}
kw = dict(d=8.0, theta_deg=15.0, ns=6, nt=2, nph=4, verbose=False)


def smooth_U(c):
    X = c.X
    U = np.zeros((c.nn, 3))
    U[:, 0] = 0.01 * X[:, 0] * np.sin(X[:, 2])
    U[:, 1] = 0.01 * X[:, 1] * np.cos(X[:, 2])
    U[:, 2] = 0.03 * np.sin(X[:, 0]) - 0.05
    U = U.ravel()
    U[c.fixed] = 0.0
    return U


c = A.SuctionCup3D(mu_f=0.0, active_dp=0.06, **kw)
U = smooth_U(c)
m = np.array([c.nrows - 1, c.nrows, c.nrows - 2, c.nrows])
c.set_mask(m)
c.gas = dict(active=True, dp=0.06, V0=c.volume(U), Vd=0.0)
g, K, r1 = c.grad_hess(U)
rng = np.random.default_rng(0)
dd = np.zeros(c.ndof)
dd[c.free] = 1e-6 * rng.standard_normal(len(c.free))
out["grad_dir"] = [float(g @ dd), float((c.energy(U + dd) - c.energy(U - dd)) / 2)]
gp, _, _ = c.grad_hess(U + dd, need_K=False)
gm, _, _ = c.grad_hess(U - dd, need_K=False)
lhs = (gp - gm)[c.free] / 2
rhs = K @ dd[c.free]
out["hess_dir_relerr"] = float(np.linalg.norm(lhs - rhs) / np.linalg.norm(rhs))
out["rank1_is_None"] = r1 is None
# gas force = dp * dV; dV/d(lift along z) vs finite difference
V0 = c.volume(U)
Ul = U.copy(); Ul[2::3] += 1e-6
_, dV, _ = c.volume_gh(U, need_H=False)
out["dVdz_fd_vs_grad"] = [float((c.volume(Ul) - V0) / 1e-6), float(np.sum(dV[2::3]))]

for mu_f in (0.5, 0.0):
    cn = A.SuctionCup3D(mu_f=mu_f, **kw)
    co = O.SuctionCup3D(mu_f=mu_f, **kw)
    for cc in (cn, co):
        cc.set_mask(m)
        V0 = cc.volume(U)
        cc.gas = dict(V0=V0, Vd=0.01, Vt0=V0 + 0.01, C=A.P_AMB * (V0 + 0.01))
        cc.anchor = cc.xc(U) + 1e-3
    gn, Kn, rn = cn.grad_hess(U)
    go, Ko, ro = co.grad_hess(U)
    out[f"passive_muf{mu_f}_grad_maxdiff"] = float(np.max(np.abs(gn - go)))
    out[f"passive_muf{mu_f}_K_maxdiff"] = float(abs(Kn - Ko).max())
    out[f"passive_muf{mu_f}_rank1_diff"] = float(abs(rn[0] - ro[0]) + np.max(np.abs(rn[1] - ro[1])))
    out[f"passive_muf{mu_f}_E_diff"] = float(cn.energy(U) - co.energy(U))
    out[f"passive_muf{mu_f}_force_parts"] = [cn.force_parts(U), co.force_parts(U)]
    out[f"passive_params_equal"] = cn.p == co.p
for k, v in out.items():
    print(k, v)
