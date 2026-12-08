import sys, time, numpy as np
sys.argv += ["--threads","4"]
import suction_cup_3d as m
c = m.SuctionCup3D(theta_deg=float(sys.argv[1]) if len(sys.argv)>1 and sys.argv[1][0]!='-' else 0.0)
h = c.geom["h_inner"]
U = np.zeros(c.ndof); U[c.stalk_z] = -h/40
c.friction=False
t=time.time()
g,K,r1 = c.grad_hess(U); print("assemble", time.time()-t, "nnz", K.nnz)
t=time.time(); g,K,r1 = c.grad_hess(U); print("assemble2", time.time()-t)
gf=g[c.free]; print("res", np.abs(gf).max(), "tol", c.tol)
t=time.time(); du=c._solve_lin(K,r1,gf,True); print("solve", time.time()-t, None if du is None else np.abs(du).max())
Un=c.newton(U); print("newton frictionless", Un is not None, c.n_iter)
c.friction=True
Un2=c.newton(U); print("newton friction", Un2 is not None, c.n_iter)
if Un is not None: print("F", c.reaction(Un))
