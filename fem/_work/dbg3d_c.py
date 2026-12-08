import sys, time, numpy as np
import suction_cup_3d as m
import jax.numpy as jnp
c = m.SuctionCup3D()
h = c.geom["h_inner"]
U = np.zeros(c.ndof); U[c.stalk_z] = -h/40
ue = jnp.asarray(U.reshape(-1,3)[c.E])
for f in ("elastic_grad_hess","elastic_grad"):
    fn=getattr(m,f); r=fn(ue,c.dNdX,c.wq,c.mu,c.lam); 
    t=time.time(); r=fn(ue,c.dNdX,c.wq,c.mu,c.lam); [x.block_until_ready() for x in (r if isinstance(r,tuple) else (r,))]; print(f, time.time()-t)
He=np.asarray(r[1]) if False else None
t=time.time(); g,K,r1=c.grad_hess(U); print("grad_hess total", time.time()-t)
# Newton residual history at press step with friction
f=c.free
orig=c.grad_hess
for it in range(15):
    g,K,r1=c.grad_hess(U)
    print(it, np.abs(g[f]).max())
    if np.abs(g[f]).max()<c.tol: break
    du=c._solve_lin(K,r1,g[f],False)
    U[f]+=du
