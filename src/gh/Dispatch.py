"""Unit commitment and hourly dispatch of the RTS-GMLC test system.

The system has 73 buses in three areas, 120 branches, 73 thermal units, hydro, wind
and solar, and hourly day-ahead series for one year (Barrows et al. 2020).  It is used
as a grid whose true emission response is known.

commit(day)     least-cost schedule of one day: binary commitment with minimum output,
                minimum up and down times, start costs, a spinning reserve of 3% of load
                and DC power-flow limits.  The day is cyclic, so the state after hour 24
                is the state before hour 1.
Hour(...)       least-cost dispatch of one hour for a given commitment and any amount of
                extra load.  Combustion turbines start within the hour, all other units
                keep their commitment.

No unit needs more than an hour to cross its operating range (checked on loading), so
with a fixed commitment the hours do not interact and the emissions of an hour are a
function of the extra load of that hour alone.  The storage unit and the solar-thermal
plant are left out.  Rooftop solar is subtracted from load, all other renewable output
can be curtailed at no cost.
"""
import csv
import os

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, vstack

from . import Milp

LB_PER_TONNE = 2204.62262
SHED = 5000.0                       # $/MWh for load that cannot be served
RESERVE = 0.03
T = 24


def _read(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


class RTS:
    """`stage` picks the load and renewable series: DayAhead forecasts or RealTime
    values (hourly means)."""

    def __init__(self, folder, stage="DayAhead"):
        bus = _read(os.path.join(folder, "Buses.csv"))
        self.bus = [r["Bus ID"] for r in bus]
        ix = {b: k for k, b in enumerate(self.bus)}
        area = np.array([int(r["Area"]) for r in bus])
        w = np.array([float(r["MW Load"]) for r in bus])
        self.nb = len(bus)
        self.part = np.zeros((3, self.nb))          # load participation of each area
        for a in (1, 2, 3):
            self.part[a - 1] = np.where(area == a, w, 0.0) / w[area == a].sum()
        # one datacenter site per area: its largest load bus
        self.sites = [int(np.argmax(np.where(area == a, w, -1))) for a in (1, 2, 3)]

        br = _read(os.path.join(folder, "Branches.csv"))
        self.fmax = np.array([float(r["Cont Rating"]) for r in br])
        f = np.array([ix[r["From Bus"]] for r in br])
        t = np.array([ix[r["To Bus"]] for r in br])
        x = np.array([float(r["X"]) for r in br])
        nl = len(br)
        A = csr_matrix((np.r_[np.ones(nl), -np.ones(nl)],
                        (np.r_[np.arange(nl)] .tolist() * 2, np.r_[f, t])),
                       shape=(nl, self.nb)).toarray()
        Bf = A / x[:, None]
        Bb = A.T @ Bf
        self.ptdf = np.zeros((nl, self.nb))
        self.ptdf[:, 1:] = Bf[:, 1:] @ np.linalg.inv(Bb[1:, 1:])

        G = []
        for r in _read(os.path.join(folder, "Generators.csv")):
            if r["Unit Type"] not in ("CC", "CT", "STEAM", "NUCLEAR"):
                continue
            pmax, price = float(r["PMax MW"]), float(r["Fuel Price $/MMBTU"])
            pct = [float(r[f"Output_pct_{k}"]) for k in range(4)]
            hr = [float(r["HR_avg_0"])] + [float(r[f"HR_incr_{k}"]) for k in (1, 2, 3)]
            if r["Unit Type"] == "NUCLEAR":         # one block at full output
                pct, hr = [1.0, 1.0, 1.0, 1.0], [hr[0], 0.0, 0.0, 0.0]
            pmin = pct[0] * pmax
            seg = np.diff(pct) * pmax
            inc = np.array(hr[1:]) / 1000.0         # MMBtu per MWh
            if np.any(np.diff(inc) < -1e-9):
                raise ValueError(f"{r['GEN UID']}: incremental heat rate falls")
            if r["Unit Type"] != "NUCLEAR" and \
                    60.0 * float(r["Ramp Rate MW/Min"]) < pmax - pmin - 1e-9:
                raise ValueError(f"{r['GEN UID']}: ramp limit could bind")
            co2 = float(r["Emissions CO2 Lbs/MMBTU"]) / LB_PER_TONNE
            heat0 = hr[0] * pmin / 1000.0           # MMBtu per hour at minimum output
            G.append(dict(uid=r["GEN UID"], bus=ix[r["Bus ID"]], kind=r["Unit Type"],
                          pmin=pmin, pmax=pmax, seg=seg,
                          c0=heat0 * price, c=inc * price, e0=heat0 * co2, e=inc * co2,
                          start=float(r["Start Heat Hot MBTU"]) * price
                          + float(r["Non Fuel Start Cost $"]),
                          up=int(np.ceil(float(r["Min Up Time Hr"]))),
                          down=int(np.ceil(float(r["Min Down Time Hr"])))))
        self.gen = G
        self.quick = np.array([g["kind"] == "CT" for g in G])

        def series(name):
            rows = _read(os.path.join(folder, f"{stage}{name}.csv"))
            cols = [c for c in rows[0] if c not in ("Year", "Month", "Day", "Period")]
            v = np.array([[float(r[c]) for c in cols] for r in rows])
            return cols, v, rows

        cols, v, rows = series("Load")
        self.days = len(v) // T
        self.month = np.array([int(r["Month"]) for r in rows])[::T]
        self.load = (v @ self.part).reshape(self.days, T, self.nb)
        self.avail = np.zeros((self.days, T, self.nb))
        self.vre = np.zeros((self.days, T, self.nb))
        for name in ("Wind", "Pv", "Hydro", "RooftopPv"):
            cols, v, _ = series(name)
            B = np.zeros((len(cols), self.nb))
            for k, c in enumerate(cols):
                B[k, ix[c.split("_")[0]]] = 1.0
            v = (v @ B).reshape(self.days, T, self.nb)
            if name == "RooftopPv":
                self.rooftop = v
            else:
                self.avail += v
                if name != "Hydro":
                    self.vre += v
        self.net = self.load - self.rooftop         # what the grid has to serve

    # ------------------------------------------------------------------ one day
    def commit(self, day, lines=(), gap=2e-3, limit=40.0, relax=False, extra=None,
               fixed=None):
        """Least-cost commitment of one day.  Returns (u, lines, status).

        `lines` are the branches whose limits are in the model.  Violated ones are
        added until none is left.  `extra` is a T-vector of load at the sites."""
        G, ng = self.gen, len(self.gen)
        load = self.net[day].copy()
        if extra is not None:
            for s in self.sites:
                load[:, s] += np.asarray(extra) / len(self.sites)
        rb = np.flatnonzero(self.avail[day].max(0) > 0)
        lb = np.flatnonzero(self.net[day].max(0) > 0)
        # variables per hour: u, v, 3 segments, renewables, shedding
        nu, nv, ns, nr, nd = ng, ng, 3 * ng, len(rb), len(lb)
        per = nu + nv + ns + nr + nd
        N = per * T
        U = lambda g, t: per * t + g
        V = lambda g, t: per * t + nu + g
        S = lambda g, k, t: per * t + nu + nv + 3 * g + k
        R = lambda j, t: per * t + nu + nv + ns + j
        D = lambda j, t: per * t + nu + nv + ns + nr + j
        c, lo, hi = np.zeros(N), np.zeros(N), np.ones(N)
        integ = np.zeros(N)
        for t in range(T):
            for g, q in enumerate(G):
                c[U(g, t)], c[V(g, t)] = q["c0"], q["start"]
                integ[U(g, t)] = 0 if relax else 1
                if q["kind"] == "NUCLEAR":
                    lo[U(g, t)] = 1.0
                for k in range(3):
                    c[S(g, k, t)], hi[S(g, k, t)] = q["c"][k], q["seg"][k]
            for j, b in enumerate(rb):
                hi[R(j, t)] = self.avail[day, t, b]
            for j, b in enumerate(lb):
                c[D(j, t)], hi[D(j, t)] = SHED, max(load[t, b], 0.0)
        rows, cols, vals, rl, ru = [], [], [], [], []
        m = 0

        def add(pairs, a, b):
            nonlocal m
            for j, v in pairs:
                rows.append(m); cols.append(j); vals.append(v)
            rl.append(a); ru.append(b); m += 1

        for t in range(T):
            tot = load[t].sum()
            add([(U(g, t), q["pmin"]) for g, q in enumerate(G)]
                + [(S(g, k, t), 1.0) for g in range(ng) for k in range(3)]
                + [(R(j, t), 1.0) for j in range(nr)]
                + [(D(j, t), 1.0) for j in range(nd)], tot, tot)
            add([(U(g, t), q["pmax"] - q["pmin"]) for g, q in enumerate(G)]
                + [(S(g, k, t), -1.0) for g in range(ng) for k in range(3)],
                RESERVE * tot, np.inf)
            for g, q in enumerate(G):
                for k in range(3):
                    if q["seg"][k] > 0:
                        add([(S(g, k, t), 1.0), (U(g, t), -q["seg"][k])], -np.inf, 0.0)
                if q["kind"] == "NUCLEAR":
                    continue
                if q["up"] + q["down"] >= T:        # cannot cycle within a day
                    if t:
                        add([(U(g, t), 1.0), (U(g, 0), -1.0)], 0.0, 0.0)
                    continue
                add([(U(g, t), 1.0), (U(g, (t - 1) % T), -1.0), (V(g, t), -1.0)],
                    -np.inf, 0.0)
                if q["up"] > 1:
                    add([(V(g, (t - s) % T), 1.0) for s in range(q["up"])]
                        + [(U(g, t), -1.0)], -np.inf, 0.0)
                if q["down"] > 1:
                    add([(V(g, (t - s) % T), 1.0) for s in range(q["down"])]
                        + [(U(g, (t - q["down"]) % T), 1.0)], -np.inf, 1.0)
        if fixed is not None:
            for t in range(T):
                for g in range(ng):
                    if not self.quick[g]:
                        lo[U(g, t)] = hi[U(g, t)] = fixed[g, t]
        lines = set(lines)

        def line_rows(ls):
            rr, cc, vv, a, b = [], [], [], [], []
            k = 0
            for l in ls:
                H = self.ptdf[l]
                for t in range(T):
                    base = float(H @ load[t])
                    for g, q in enumerate(G):
                        h = H[q["bus"]]
                        if abs(h) > 1e-6:
                            rr += [k] * 4
                            cc += [U(g, t)] + [S(g, s, t) for s in range(3)]
                            vv += [h * q["pmin"], h, h, h]
                    for j, bb in enumerate(rb):
                        rr.append(k); cc.append(R(j, t)); vv.append(H[bb])
                    for j, bb in enumerate(lb):
                        rr.append(k); cc.append(D(j, t)); vv.append(H[bb])
                    a.append(base - self.fmax[l]); b.append(base + self.fmax[l])
                    k += 1
            return csr_matrix((vv, (rr, cc)), shape=(k, N)), np.array(a), np.array(b)

        A0 = csr_matrix((vals, (rows, cols)), shape=(m, N))
        for _ in range(8):
            A, a, b = A0, np.array(rl), np.array(ru)
            if lines:
                L, la, lb_ = line_rows(sorted(lines))
                A, a, b = vstack([A0, L]).tocsr(), np.r_[a, la], np.r_[b, lb_]
            r = Milp.solve(c, A, a, b, lo, hi, integ, gap, limit)
            if r.x is None:
                raise RuntimeError(f"day {day}: {r.message}")
            z = r.x.reshape(T, per)
            inj = -load.copy()
            for g, q in enumerate(G):
                inj[:, q["bus"]] += z[:, g] * q["pmin"] \
                    + z[:, nu + nv + 3 * g: nu + nv + 3 * g + 3].sum(1)
            inj[:, rb] += z[:, nu + nv + ns: nu + nv + ns + nr]
            inj[:, lb] += z[:, nu + nv + ns + nr:]
            viol = np.abs(inj @ self.ptdf.T).max(0) - self.fmax
            new = set(np.flatnonzero(viol > 1e-3)) - lines
            if not new:
                break
            lines |= new
        else:
            raise RuntimeError(f"day {day}: line limits still violated")
        u = z[:, :ng].T
        em = sum(float((z[:, g] * q["e0"]).sum()
                       + (z[:, nu + nv + 3 * g: nu + nv + 3 * g + 3] @ q["e"]).sum())
                 for g, q in enumerate(G))
        em += 0.0
        return dict(u=u if relax else np.round(u), lines=sorted(int(l) for l in lines),
                    cost=float(r.fun), gap=float(r.gap),
                    emissions=em, shed=float(z[:, nu + nv + ns + nr:].sum()))


class Hour:
    """Dispatch of one hour with a fixed commitment of the slow units."""

    def __init__(self, sys_, day, t, u):
        self.s, G = sys_, sys_.gen
        s = sys_
        on = [g for g in range(len(G)) if s.quick[g] or u[g] > 0.5]
        self.rb = np.flatnonzero(s.avail[day, t] > 0)
        self.lb = np.flatnonzero(s.net[day, t] > 0)
        c, hi, em, bus = [], [], [], []
        base_inj = -s.net[day, t].copy()
        self.e_base = 0.0
        link = []                                   # turbine segments <= commitment
        for g in on:
            q = G[g]
            if s.quick[g]:
                j0 = len(c)
                c.append(q["c0"]); hi.append(1.0); em.append(q["e0"])
                bus.append((q["bus"], q["pmin"]))
                for k in range(3):
                    link.append((len(c), j0, q["seg"][k]))
                    c.append(q["c"][k]); hi.append(q["seg"][k]); em.append(q["e"][k])
                    bus.append((q["bus"], 1.0))
            else:
                base_inj[q["bus"]] += q["pmin"]
                self.e_base += q["e0"]
                for k in range(3):
                    if q["seg"][k] > 0:
                        c.append(q["c"][k]); hi.append(q["seg"][k]); em.append(q["e"][k])
                        bus.append((q["bus"], 1.0))
        self.n_fossil = len(c)
        for b in self.rb:
            c.append(0.0); hi.append(s.avail[day, t, b]); em.append(0.0)
            bus.append((b, 1.0))
        for b in self.lb:
            c.append(SHED); hi.append(s.net[day, t, b]); em.append(0.0)
            bus.append((b, 1.0))
        # committed minimum output can exceed what the grid takes: spill at a price
        for b in sorted({G[g]["bus"] for g in on if not s.quick[g]}):
            c.append(SHED); hi.append(np.inf); em.append(0.0); bus.append((b, -1.0))
        self.c, self.hi, self.em = map(np.array, (c, hi, em))
        n = len(c)
        self.inc = coo_matrix(([w for _, w in bus], ([b for b, _ in bus], range(n))),
                              shape=(s.nb, n)).tocsr()
        self.base = base_inj
        if link:
            r = np.repeat(np.arange(len(link)), 2)
            self.Alink = csr_matrix(
                (np.array([[1.0, -w] for _, _, w in link]).ravel(),
                 (r, np.array([[a, b] for a, b, _ in link]).ravel())),
                shape=(len(link), n))
        self.n = n
        self.lines = []

    def solve(self, y=0.0):
        """(emissions in tonnes, curtailed renewables, shed load) with y MW at the
        datacenter sites."""
        s = self.s
        inj0 = self.base.copy()
        for b in s.sites:
            inj0[b] -= y / len(s.sites)
        Aeq = csr_matrix(self.inc.sum(0))
        for _ in range(12):
            A, b = self.Alink, np.zeros(self.Alink.shape[0])
            if self.lines:
                H = s.ptdf[self.lines]
                P = csr_matrix(H @ self.inc.toarray())
                f0 = H @ inj0
                F = s.fmax[self.lines]
                A = vstack([A, P, -P]).tocsr()
                b = np.r_[b, F - f0, F + f0]
            r = linprog(self.c, A_ub=A, b_ub=b, A_eq=Aeq, b_eq=[-inj0.sum()],
                        bounds=np.c_[np.zeros(self.n), self.hi], method="highs")
            if r.x is None:
                raise RuntimeError(r.message)
            flow = s.ptdf @ (inj0 + self.inc @ r.x)
            new = [int(l) for l in np.flatnonzero(np.abs(flow) - s.fmax > 1e-3)
                   if l not in self.lines]
            if not new:
                break
            self.lines += new
        nf, nr = self.n_fossil, len(self.rb)
        used = r.x[nf:nf + nr].sum()
        return (self.e_base + float(self.em @ r.x),
                float(self.hi[nf:nf + nr].sum() - used),
                float(r.x[nf + nr:].sum()))
