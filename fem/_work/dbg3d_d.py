import time, numpy as np, jax.numpy as jnp
import suction_cup_3d as m
c = m.SuctionCup3D()
rng=np.random.default_rng(1); U=np.zeros(c.ndof); U[c.free]=1e-5*rng.standard_normal(len(c.free))
ue=jnp.asarray(U.reshape(-1,3)[c.E])
g1,H1=m.elastic_grad_hess(ue,c.dNdX,c.wq,c.mu,c.lam)
t=time.time(); g1,H1=m.elastic_grad_hess(ue,c.dNdX,c.wq,c.mu,c.lam); H1.block_until_ready(); print("new", time.time()-t)
H2=m._eH(ue[:20],c.dNdX[:20],c.wq[:20],c.mu,c.lam); g2=m._eG(ue[:20],c.dNdX[:20],c.wq[:20],c.mu,c.lam)
print(np.abs(np.asarray(H1[:20])-np.asarray(H2)).max(), np.abs(np.asarray(H2)).max(), np.abs(np.asarray(g1[:20])-np.asarray(g2)).max())
import jax
F = jnp.eye(3)[None, None] + jnp.einsum("eia,eqib->eqab", ue, c.dNdX)
f1=jax.jit(lambda F: m._A_point(F,c.mu,c.lam)); f1(F); t=time.time(); f1(F).block_until_ready(); print("A", time.time()-t)
A=f1(F); dw=c.dNdX*c.wq[:,:,None,None]
f2=jax.jit(lambda dw,A: jnp.einsum("eqiA,eqaAbB->eqiabB", dw, A)); T=f2(dw,A); t=time.time(); f2(dw,A).block_until_ready(); print("T", time.time()-t)
f3=jax.jit(lambda T,d: jnp.einsum("eqiabB,eqjB->eiajb", T, d)); f3(T,c.dNdX); t=time.time(); f3(T,c.dNdX).block_until_ready(); print("H", time.time()-t)
t=time.time(); np.asarray(H1).reshape(-1); print("to numpy", time.time()-t)
print("nan H1", np.isnan(np.asarray(H1)).any(), "nan H2", np.isnan(np.asarray(H2)).any(), np.isnan(np.asarray(g2)).any())
def hk(dw, A, d):
    e,q = d.shape[:2]
    M = jnp.einsum("eqaAbB,eqjB->eqAiabj".replace("i",""), A, d)  # (e,q,A,a,b,j)
    M = M.reshape(e, q*3, 3*3*27)
    D = dw.transpose(0,2,1,3).reshape(e, 27, q*3)  # (e,i,(q,A))
    K = jnp.matmul(D, M).reshape(e,27,3,3,27)  # e,i,a,b,j
    return K.transpose(0,1,2,4,3)
f4=jax.jit(hk); K4=f4(dw,A,c.dNdX); t=time.time(); K4=f4(dw,A,c.dNdX); K4.block_until_ready(); print("H matmul", time.time()-t)
print(np.abs(np.asarray(K4)-np.asarray(H1)).max(), np.abs(np.asarray(H1)).max())
