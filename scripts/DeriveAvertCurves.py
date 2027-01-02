"""EPA's record of how fossil plants respond to load, reduced to what N14 needs.

AVERT is EPA's model of avoided emissions.  Its regional data files say how much every
fossil unit of a region produces and emits at each level of the region's fossil load,
estimated from the hourly record of the units.  Summed over the units this gives total
CO2 as a function of fossil load, a cost curve that owes nothing to our regressions.

FOLDER holds the downloads under their original names, in subfolders if you like.  All
are public and need no account (addresses and checksums in data/README.md):
  regional data files 2022 (unpacked) and 2023 for California, Texas and Mid-Atlantic;
  2023 is the last year that EPA has published
  avert_emission_rates_*.xlsx, the yearly avoided emission rates
  EIA930_BALANCE_2023_Jul_Dec.csv, to repeat the regression of E1 on the same months

Output: data/AvertCurves.json, for each balancing authority
  2022, 2023  load        fossil load at the edges of EPA's bins, within the loads of
                          the year (MW)
              co2_summer  emissions at these loads, May to September (short tons/h)
              co2_winter  the same for the other months
              hourly      fossil load, July to December, one row per day, by clock hour
  yearly      EPA's avoided CO2 rates for 2023 (lb/MWh): onshore wind, utility solar
  rebuilt     the same rates computed from the regional files, as a check on our reading
  aef, mef, beta, demand, wind, solar    E1's estimates on EIA-930 for July to December
                          2023 (g/kWh, g/kWh per MW) and mean demand and output (MW)
  days        average factor, net load and demand of the same months, one row per day, by
              clock hour, null where an hour is missing

EPA counts hours in standard time, EIA in clock time.  The hour that the change to
winter time repeats is dropped.

Run:  python scripts/DeriveAvertCurves.py FOLDER
"""
import datetime as dt
import glob
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))
OUT = os.path.join(HERE, "..", "data", "AvertCurves.json")
REGION = {"CISO": "California", "ERCO": "Texas", "PJM": "Mid-Atlantic"}
SUMMER_TIME = {2022: dt.date(2022, 3, 13), 2023: dt.date(2023, 3, 12)}
WINTER_TIME = {2022: dt.date(2022, 11, 6), 2023: dt.date(2023, 11, 5)}
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
FIRST = 15                                      # first column of the load bins


def find(folder, pattern):
    """The one file below `folder` whose name matches."""
    hit = [f for f in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
           if re.search(pattern, os.path.basename(f), re.I)]
    if len(hit) != 1:
        raise SystemExit(f"{pattern}: found {len(hit)} files, need one")
    return hit[0]


def column(ref):
    n = 0
    for ch in re.match("[A-Z]+", ref).group():
        n = 26 * n + ord(ch) - 64
    return n - 1


def rows(path, sheet):
    """(row number, {column: value}) of one sheet of a workbook."""
    z = zipfile.ZipFile(path)
    text = ["".join(t.text or "" for t in s.iter(NS + "t"))
            for s in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(NS + "si")]
    with z.open(f"xl/worksheets/sheet{sheet}.xml") as f:
        for _, el in ET.iterparse(f):
            if el.tag != NS + "row":
                continue
            d = {}
            for c in el:
                v = c.find(NS + "v")
                if v is not None:
                    kind = c.get("t")
                    d[column(c.get("r"))] = (text[int(v.text)] if kind == "s" else
                                             v.text if kind in ("str", "e") else
                                             float(v.text))
            yield int(el.get("r")), d
            el.clear()


def rate_by_hour(hours, load, summer, winter, year):
    """CO2 avoided per MWh (lb) when every hour of the year has 0.5% less fossil load,
    the change behind EPA's published rates.  Mean by clock hour."""
    v = [[] for _ in range(24)]
    for (day, h), L in hours.items():
        e = summer if 5 <= day.month <= 9 else winter
        less = np.interp(L, load, e) - np.interp(0.995 * L, load, e)
        clock = h + (SUMMER_TIME[year] <= day < WINTER_TIME[year])
        v[clock % 24].append(2000.0 * less / (0.005 * L))
    return np.array([np.mean(x) for x in v])


def curves(path, year):
    """Emissions by load bin, summed over the units, and the hourly fossil load."""
    total, block, load, hours = {}, None, None, {}
    for r, d in rows(path, 2):
        if str(d.get(7, "")).startswith("Data:"):
            block = d[7]
            total[block] = 0.0
        if r == 4:
            load = np.array([d[c] for c in sorted(d) if c >= FIRST])
        elif block and d.get(7) != "State" and isinstance(d.get(12), (float, str)):
            total[block] = total[block] + np.array(
                [d.get(c, 0.0) for c in range(FIRST, FIRST + load.size)])
        if isinstance(d.get(0), float):
            hours[dt.date(*(int(d[c]) for c in (1, 2, 3))), int(d[4])] = int(d[5])
    day, by_day = dt.date(year, 7, 1), []
    while day.year == year:
        start = dt.datetime(day.year, day.month, day.day)
        start -= dt.timedelta(hours=1 if day < WINTER_TIME[year] else 0)
        v = [start + dt.timedelta(hours=h) for h in range(24)]
        by_day.append([hours[s.date(), s.hour] for s in v])
        day += dt.timedelta(1)
    v = np.array(list(hours.values()))
    k = (load >= v.min()) & (load <= v.max())   # EPA extrapolates the other bins
    gen = total["Data: Generation (MW)"]        # the units together follow the load
    assert len(hours) == 8760 and np.abs(gen / load - 1)[k].max() < 0.02
    summer, winter = (total[f"Data: CO2 {s}Ozone Season (Tons)"] for s in ("", "Not "))
    return dict(load=load[k].tolist(), hourly=by_day,
                co2_summer=summer[k].round(3).tolist(),
                co2_winter=winter[k].round(3).tolist()), rate_by_hour(
                    hours, load, summer, winter, year)


def yearly(path, name):
    """EPA's avoided CO2 rates for 2023.  Column B holds wind and D utility solar."""
    table = False
    for _, d in rows(path, 3):
        table = table or str(d.get(0, "")).startswith("Avoided CO2 Rate (lb/MWh)")
        if table and d.get(0) == name:
            return dict(wind=round(d[1], 2), solar=round(d[3], 2))


def grid(path):
    """E1's estimates on the 2023 file, whose fuel columns are coarser than in 2024."""
    import E1_calibrate as E1
    E1.FUEL_COL = dict(coal=34, gas=35, nuc=36, oil=37, hyd=38, sol_nb=39, wnd_nb=40,
                       oth=41, unk=42)
    E1.VRE_KEYS = ["sol_nb", "wnd_nb"]
    E1.factors = lambda gas: dict(coal=1000.0, gas=gas, nuc=0, oil=700.0, hyd=0,
                                  sol_nb=0, wnd_nb=0, oth=500.0, unk=500.0)
    store = E1.load(path)
    late = store["hod"] > 24                    # the repeated hour carries number 25
    out = {}
    for ba in REGION:
        s = store["ba"][ba]
        s["dem"][late] = np.nan
        c = E1.calibrate(store, ba, nboot=1)
        by_hour = lambda v: [round(float(np.nanmean(v[store["hod"] == h])), 1)
                             for h in range(1, 25)]
        out[ba] = dict(aef=np.round(c["aef_h"], 3).tolist(),
                       mef=np.round(c["mef_h"], 3).tolist(),
                       beta=[float(f"{b:.6g}") for b in c["beta_h"]],
                       demand=by_hour(s["dem"]),
                       solar=by_hour(np.maximum(s["gen"][:, 5], 0)),
                       wind=by_hour(np.maximum(s["gen"][:, 6], 0)),
                       days={k: [[None if np.isnan(x) else round(float(x), 1) for x in r]
                                 for r in v] for k, v in E1.daily(store, ba, 2023).items()})
    return out


def main(folder):
    out = grid(find(folder, "EIA930_BALANCE_2023_Jul_Dec.csv"))
    rates = find(folder, r"avert_emission_rates.*xlsx")
    for ba, name in REGION.items():
        out[ba].update(region=name, yearly=yearly(rates, name))
        for year in WINTER_TIME:
            r, rate = curves(find(folder, f"rdf[ -]{year}.*{name}"), year)
            out[ba][str(year)] = r
            print(ba, year, len(r["load"]), "bins", len(r["hourly"]), "days, fossil load",
                  np.min(r["hourly"]), "to", np.max(r["hourly"]), "MW")
        out[ba]["rebuilt"] = {k: round(float(rate @ out[ba][k] / np.sum(out[ba][k])), 2)
                              for k in ("wind", "solar")}
        print(ba, "EPA's rates", out[ba]["yearly"], "rebuilt", out[ba]["rebuilt"])
    json.dump(out, open(OUT, "w"), separators=(",", ":"))
    print("wrote", os.path.relpath(OUT), os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main(sys.argv[1])
