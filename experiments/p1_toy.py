"""P1: toy check in 2-D with known eta (see PLAN.md).
Methods: DIP-style evidence (S = N p(z), p = 1), cells at balanced M, cells undersmoothed (x3),
cells + bias margin (L_hat = true Lipschitz bound). Records coverage, width and the variance ratio.
Run: python experiments/p1_toy.py --reps 200"""
import argparse, json, pathlib
import numpy as np
from scipy.stats import beta as beta_dist
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from cellsdir import CellsDirichlet, choose_M, sqrt_rule_M, RegionConformal
from cellsdir.synthetic import toy2d, batches

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--Ns", type=int, nargs="+", default=[2000, 8000, 32000])
ap.add_argument("--level", type=float, default=0.90)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--n_regions", type=int, default=5)
ap.add_argument("--M_rule", choices=["choose_M", "sqrt"], default="choose_M",
                help="choose_M (data-driven) or sqrt: M_balanced = round(m_scale * sqrt(N))")
ap.add_argument("--m_scale", type=float, default=1.0,
                help="fixed constant for --M_rule sqrt: M_balanced = round(m_scale * sqrt(N))")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
L_TRUE = 2.8                                    # Lipschitz bound of eta in toy2d
Zq = rng.uniform(0.15, 0.85, (100, 2)); _, _, etaq = toy2d(1, rng)
p1 = 0.5 + 0.4 * np.sin(2 * np.pi * Zq[:, 0]) * np.cos(np.pi * (Zq[:, 1] - 0.5))
q = (1 - args.level) / 2
results = {}
for N in args.Ns:
    Ze, _, _ = toy2d(20000, rng)
    Zc0, yc0, _ = toy2d(N, rng)
    if args.M_rule == "sqrt":
        M_bal = sqrt_rule_M(N, args.m_scale)
    else:
        M_bal, _ = choose_M(Ze, lambda: batches(Zc0, yc0), [int(N / k) for k in (400, 200, 100, 50, 25)], 2, undersmooth=1.0)
    M_us = min(3 * M_bal, N // 10)
    cov = {k: [] for k in ["DIP-style", "cells balanced", "cells undersmoothed", "cells + margin"]}
    wid = {k: [] for k in cov}; means = []; sds = []; means_us = []; sds_us = []
    base_bal = CellsDirichlet(2, level=args.level).fit_centres(Ze, M_bal, args.seed)
    base_us = CellsDirichlet(2, level=args.level).fit_centres(Ze, M_us, args.seed)
    rc = RegionConformal(n_regions=args.n_regions, seed=args.seed).fit_regions(base_bal.centres)
    reg_q = rc.cell_to_region[base_bal.nearest(Zq)[0]]           # region of each query point
    for _ in range(args.reps):
        Zc, yc, _ = toy2d(N, rng)
        outs = {}
        for name, base in [("bal", base_bal), ("us", base_us)]:
            mdl = CellsDirichlet(2, level=args.level); mdl.centres = base.centres
            mdl.counts = np.zeros_like(base.counts); mdl._rsum = np.zeros(len(base.centres)); mdl._dist_sample = []
            mdl.count_stream(batches(Zc, yc)); outs[name] = mdl
        o = outs["bal"].predict(Zq)
        m = o["mean"][:, 1]
        a1 = 1 + N * m; a0 = 1 + N * (1 - m)                     # DIP-style: strength N p(z), p = 1
        ivs = {"DIP-style": (beta_dist.ppf(q, a1, a0), beta_dist.ppf(1 - q, a1, a0)),
               "cells balanced": (o["lower"][:, 1], o["upper"][:, 1])}
        ou = outs["us"].predict(Zq); ivs["cells undersmoothed"] = (ou["lower"][:, 1], ou["upper"][:, 1])
        om = outs["bal"].predict(Zq, L_hat=L_TRUE); ivs["cells + margin"] = (om["lower"][:, 1], om["upper"][:, 1])
        for k, (lo, hi) in ivs.items():
            cov[k].append((lo <= p1) & (p1 <= hi)); wid[k].append(hi - lo)
        means.append(m); sds.append(np.sqrt(m * (1 - m) / (o["alpha"].sum(1) + 1)))
        mu = ou["mean"][:, 1]; means_us.append(mu); sds_us.append(np.sqrt(mu * (1 - mu) / (ou["alpha"].sum(1) + 1)))
        mem = {"bal": outs["bal"].memory_floats(), "us": outs["us"].memory_floats()}
    vr = float(np.median(np.std(means, 0) / np.mean(sds, 0)))
    vr_us = float(np.median(np.std(means_us, 0) / np.mean(sds_us, 0)))
    R = args.reps; regs = np.unique(reg_q)
    def summ(k):
        C = np.array(cov[k])                                       # reps x query points
        c = float(C.mean()); cr = [float(C[:, reg_q == r].mean()) for r in regs]
        return dict(coverage=c, mcse=float(np.sqrt(c * (1 - c) / R)), worst_region=min(cr),
                    mcse_worst=float(np.sqrt(min(cr) * (1 - min(cr)) / R)),
                    region_coverage=cr, worst_point=float(C.mean(0).min()), width=float(np.mean(wid[k])))
    results[N] = dict(M_balanced=M_bal, M_undersmoothed=M_us, variance_ratio=vr, variance_ratio_us=vr_us,
                      memory_floats=dict(DIP_style_density="n/a (not modelled)", balanced=mem["bal"],
                                         undersmoothed=mem["us"]),
                      **{k: summ(k) for k in cov})
    print(f"N={N} M_bal={M_bal} M_us={M_us} var.ratio bal={vr:.2f} us={vr_us:.2f} "
          f"memory floats bal={mem['bal']} us={mem['us']}")
    print(f"   {'method':20s} {'cov':>6s} {'+-se':>6s} {'worst reg':>9s} {'worst pt':>8s} {'width':>7s}")
    for k in cov:
        r_ = results[N][k]
        print(f"   {k:20s} {r_['coverage']:6.3f} {r_['mcse']:6.3f} {r_['worst_region']:9.3f} "
              f"{r_['worst_point']:8.3f} {r_['width']:7.4f}")
slopes = {k: float(np.polyfit(np.log(args.Ns), np.log([results[N][k]["width"] for N in args.Ns]), 1)[0])
          for k in ["DIP-style", "cells balanced", "cells undersmoothed", "cells + margin"]} if len(args.Ns) > 1 else {}
print("log-log width slope vs N:", {k: round(v, 3) for k, v in slopes.items()})
tag = "p1_toy" if args.M_rule == "choose_M" else f"p1_toy_sqrt_m{args.m_scale:g}"
out = pathlib.Path("results"); (out / "figs").mkdir(parents=True, exist_ok=True)
json.dump(dict(args=vars(args), results=results, width_slopes=slopes), open(out / f"{tag}.json", "w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for k in ["DIP-style", "cells balanced", "cells undersmoothed", "cells + margin"]:
    ax[0].plot(args.Ns, [results[N][k]["coverage"] for N in args.Ns], "o-", label=k)
    ax[1].loglog(args.Ns, [results[N][k]["width"] for N in args.Ns], "o-", label=k)
ax[0].axhline(args.level, ls=":", c="k"); ax[0].set_xscale("log"); ax[0].set_xlabel("N"); ax[0].set_ylabel("coverage of eta")
ax[1].set_xlabel("N"); ax[1].set_ylabel("width"); ax[0].legend(fontsize=7)
plt.tight_layout(); ax[0].set_title(tag, fontsize=8); plt.savefig(out / "figs" / f"{tag}.pdf")
