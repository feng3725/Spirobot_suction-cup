import sys, numpy as np, suction_cup_3d as m
ck, th, nph = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
key = sys.argv[4] if len(sys.argv) > 4 else "U"
c=m.SuctionCup3D(theta_deg=th, ns=16, nt=6, nph=nph, verbose=False)
U=np.load(ck)[key]
G=c.fine_gap_grid(U)
ri=c.ring_info(U); print("closed", ri["closed"], "nodes", ri["closed_nodes"], "patches", ri["n_patches"], "mask", ri["mask"])
print("legend: # g<0, + g<1e-4, - g<1e-3, . g<1e-2 (mm); columns phi 0 (near/high side) .. 180")
for r in range(G.shape[0]):
    if (G[r]<1e-2).any():
        print("%3d "%r + "".join("#" if v<0 else "+" if v<1e-4 else "-" if v<1e-3 else "." if v<1e-2 else " " for v in G[r]))
