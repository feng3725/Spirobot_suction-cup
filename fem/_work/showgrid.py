import sys, json, numpy as np
import suction_cup_3d as m
ck=sys.argv[1]; th=float(sys.argv[2])
c=m.SuctionCup3D(theta_deg=th, verbose=False)
z=np.load(ck); U=z["U"]
g=c.gaps(U)[c.sidx]
act=g<0
print("rows c (0=axis .. %d rim inner corner .. %d outer corner), cols k=phi 0..180"%(c.geom['c_rim_inner'], c.Nc-1))
for ci in range(c.Nc):
    print("%2d "%ci + "".join("#" if a else ("." if gg<1e-3 else " ") for a,gg in zip(act[ci],g[ci])))
ri=c.ring_info(U); print(ri["kmax"], ri["closed"])
print("closed fine", ri["closed"], "closed nodes", ri["closed_nodes"])
G=c.fine_gap_grid(U)
for r in range(G.shape[0]):
    if (G[r]<0).any(): print("%3d "%r + "".join("#" if v<0 else "." for v in G[r]))
