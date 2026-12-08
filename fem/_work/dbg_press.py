import sys; sys.path.insert(0,'.')
import numpy as np
import suction_cup_axisym as m
mu_f=float(sys.argv[1])
cup = m.SuctionCup(d=8, ns=30, nt=4, mu_f=mu_f)
h=cup.geom['h_inner']; U=cup.U.copy(); delta=0; step=h/40
while step>1e-4*h and delta>-1.2*h:
    Un=cup.solve_step(delta-step,U)
    if Un is None:
        print("fail at", delta-step, "step", step); step/=2; continue
    U=Un; delta-=step; cup.commit(U)
    act, stick, ft, fn, sgn = cup.friction_state(U)
    print(f"d={delta:.4f} F={cup.reaction(U):.4f} nc={act.sum()} nstick={stick.sum()} its={cup.n_iter}")
