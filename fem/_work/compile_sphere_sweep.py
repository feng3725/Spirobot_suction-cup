"""Merge the sphere batch summaries into the sweep CSV + summary table.
Run from spirob-suckers/fem:  python _work/compile_sphere_sweep.py
"""
import csv
import json
import math

P_AMB = 0.101325
D = "results/sphere"
cases = {}
for b in ("batch1", "batch2", "batch3"):  # later batches (with diagnostics) win
    for s in json.load(open(f"{D}/{b}_summary.json")):
        key = (s["geom"]["d"], round(s["sphere_radius_mm"], 6) if math.isfinite(s["sphere_radius_mm"]) else math.inf)
        cases[key] = s


def trace_name(d, R):
    return f"{D}/traces/trace_d{d:g}_muf0.5.csv" if math.isinf(R) else f"{D}/traces/trace_d{d:g}_R{R:g}_muf0.5.csv"


F_flat = cases[(8.0, math.inf)]["pulloff_n"]
out, rows = [], []
order = sorted(cases, key=lambda k: (k[0] != 8.0, 0 if math.isinf(k[1]) else 1, -k[1] if math.isfinite(k[1]) else 0))
for d, R in order:
    s = cases[(d, R)]
    ap = s["at_peak"]
    tr = [r for r in csv.DictReader(open(trace_name(d, R))) if r["phase"] == "pull"]
    ok = [r for r in tr if r["frozen_fallback"] == "0" and int(r["n_contact"]) > 0]
    r_ok = max(ok, key=lambda r: float(r["force_n"]))
    n_fb = sum(r["frozen_fallback"] == "1" for r in tr)
    F = s["pulloff_n"]
    Fs = ap["suction_force_n"]
    Fflat_d = F_flat * (d / 8.0) ** 2  # exact d^2 scaling of the flat case
    rec = dict(d_mm=d, R_mm=R, d_over_R=0.0 if math.isinf(R) else d / R,
               F_n=F, F_over_Fflat=F / Fflat_d, status=s["status"],
               r_seal_mm=ap["seal_radius_mm"], r_seal_over_rim=ap["seal_radius_mm"] / (d / 2),
               p_cav_kpa=ap["p_cav_kpa"], delta_peak_mm=ap["delta_mm"],
               n_contact_at_peak=ap["n_contact"], contact_rmin_mm=ap["contact_rmin_mm"],
               suction_dp_pi_rs2_n=Fs, contact_fz_n=ap["contact_fz_n"],
               fb_suction_only_rel=(F - Fs) / F,
               fb_full_residual_n=F - (Fs - ap["contact_fz_n"]),
               peak_is_frozen_fallback=bool(ap["frozen_fallback"]),
               friction_excess_at_peak_n=ap["friction_excess_n"],
               n_fallback_steps=n_fb, n_pull_steps=len(tr),
               F_max_coulomb_admissible_n=float(r_ok["force_n"]),
               F_max_coulomb_admissible_over_flat=float(r_ok["force_n"]) / Fflat_d,
               runtime_s=s["runtime_s"], preload_n=s["preload_n"])
    out.append(rec)
    note = (f"FEM custom axisymmetric P2 (JAX+SciPy), "
            f"{'flat plane' if math.isinf(R) else f'rigid convex sphere R={R:g}mm on axis'}, "
            f"mu=0.2MPa, nu=0.45, t/d=0.1, cone=30.0deg, mu_f=0.5, preload={s['preload_n']:.3g}N, "
            f"Vd=0.01Vcav, no leakage, end={s['status']}"
            + ("; peak state is a frozen-friction fallback (see README)" if ap["frozen_fallback"] else ""))
    rows.append(dict(diameter_mm=f"{d:g}", angle_deg="0",
                     surface_radius_mm="" if math.isinf(R) else f"{R:.6g}",
                     pulloff_n=f"{F:.4f}", notes=note))

with open("fem_sphere_curvature_sweep.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=["diameter_mm", "angle_deg", "surface_radius_mm", "pulloff_n", "notes"])
    wr.writeheader()
    wr.writerows(rows)
json.dump(dict(F_flat_d8_n=F_flat, cases=out,
               regression=dict(flat_ref_sweep_summary_n=1.7815690668875777, flat_now_n=F_flat,
                               R1e4_n=cases[(8.0, 10000.0)]["pulloff_n"]),
               scaling_check=dict(d8_R20_n=cases[(8.0, 20.0)]["pulloff_n"],
                                  d4_R10_n=cases[(4.0, 10.0)]["pulloff_n"],
                                  ratio=cases[(8.0, 20.0)]["pulloff_n"] / cases[(4.0, 10.0)]["pulloff_n"])),
          open(f"{D}/sphere_sweep_summary.json", "w"), indent=1, default=float)

hdr = ["d", "R", "d/R", "F", "F/Ff", "status", "rs/rim", "p_kPa", "dpPIrs2", "Fc_z", "(F-dpPIrs2)/F",
       "resid", "frozen", "exc", "fb/steps", "F_coul", "F_coul/Ff", "t_s"]
print(" ".join(f"{h:>9s}" for h in hdr))
for r in out:
    print(" ".join(f"{v:>9}" for v in [
        f"{r['d_mm']:g}", f"{r['R_mm']:.4g}", f"{r['d_over_R']:.3f}", f"{r['F_n']:.4f}", f"{r['F_over_Fflat']:.4f}",
        r["status"], f"{r['r_seal_over_rim']:.3f}", f"{r['p_cav_kpa']:.2f}", f"{r['suction_dp_pi_rs2_n']:.4f}",
        f"{r['contact_fz_n']:+.4f}", f"{r['fb_suction_only_rel']:+.4f}", f"{r['fb_full_residual_n']:.1e}",
        int(r["peak_is_frozen_fallback"]), f"{r['friction_excess_at_peak_n']:.3f}",
        f"{r['n_fallback_steps']}/{r['n_pull_steps']}", f"{r['F_max_coulomb_admissible_n']:.4f}",
        f"{r['F_max_coulomb_admissible_over_flat']:.4f}", f"{r['runtime_s']:.0f}"]))
sc = cases[(8.0, 20.0)]["pulloff_n"] / cases[(4.0, 10.0)]["pulloff_n"]
print(f"regression: flat {F_flat:.6f} vs 1.781569 ({(F_flat / 1.7815690668875777 - 1) * 100:+.4f} %); "
      f"R=1e4 {cases[(8.0, 10000.0)]['pulloff_n']:.6f} ({(cases[(8.0, 10000.0)]['pulloff_n'] / F_flat - 1) * 100:+.4f} %)")
print(f"scaling: F(8,20)/F(4,10) = {sc:.6f}")
