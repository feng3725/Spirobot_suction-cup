import sys, time, numpy as np
import suction_cup_3d as m
c = m.SuctionCup3D()
h = c.geom["h_inner"]
U = np.zeros(c.ndof); U[c.stalk_z] = -h/40
c.friction=False
g,K,r1 = c.grad_hess(U)
gf=g[c.free]
print(K.shape, K.dtype, K.has_sorted_indices, np.isfinite(K.data).all(), K.diagonal().min())
try:
    c.lin.factor(K); x=c.lin.solve(-gf); print("ok", np.abs(x).max(), gf@x)
except Exception as e:
    import traceback; traceback.print_exc()
import scipy.sparse.linalg as spla
t=time.time(); x=spla.spsolve(K.tocsc(), -gf); print("superlu", time.time()-t, np.abs(x).max(), gf@x)
