"""Extract the 2025 month-hour Cambium rates used by R16 into a small JSON.

Provenance: written with AI assistance for the IJCAI-27 revision.

Input:  Cambium24_allScenarios_month-hour_gea.zip from the NLR (formerly
        NREL) Scenario Viewer, project "Cambium 2024", file 69143 ("GEA
        Regions", "Month-Hour"); see data/README.md for the download.
Output: data/cambium2024_2025_monthhour.json -- for every scenario and for the
        GEA regions CAISO, ERCOT, PJM_East and PJM_West, year 2025, the
        month x hour values of srmer_co2_c, lrmer_co2_c, aer_load_co2_c
        (kg CO2/MWh, combustion only) and busbar_load (MWh).

Run:  python -I scripts/derive_cambium.py ZIP [OUT_JSON]
"""
import csv
import datetime
import hashlib
import io
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "cambium2024_2025_monthhour.json")
REGIONS = ("CAISO", "ERCOT", "PJM_East", "PJM_West")
FIELDS = ("srmer_co2_c", "lrmer_co2_c", "aer_load_co2_c", "busbar_load")
YEAR = "2025"
SOURCE = ("https://scenarioviewer.nlr.gov/ (project Cambium 2024, "
          "uuid 5c7bef16-7e38-4094-92ce-8b03dfa93380, file 69143: "
          "Cambium24_allScenarios_month-hour_gea.zip)")


def main():
    zpath = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else OUT
    sha = hashlib.sha256(open(zpath, "rb").read()).hexdigest()
    z = zipfile.ZipFile(zpath)
    name = z.namelist()[0]
    f = io.TextIOWrapper(z.open(name), encoding="utf-8", errors="strict")
    meta = [next(f) for _ in range(5)]
    cols = next(f).strip().split(",")
    units = meta[4].strip().split(",")
    idx = {c: cols.index(c) for c in ("scenario", "gea", "t", "hour",
                                      "month") + FIELDS}
    for c in FIELDS:
        want = "MWh" if c == "busbar_load" else "kg/MWh"
        if units[idx[c]] != want:
            raise RuntimeError(f"{c} is in {units[idx[c]]}, not {want}")
    data = {}
    for row in csv.reader(f):
        if row[idx["t"]] != YEAR or row[idx["gea"]] not in REGIONS:
            continue
        sc, g = row[idx["scenario"]], row[idx["gea"]]
        h, mo = int(row[idx["hour"]]), int(row[idx["month"]])
        d = data.setdefault(sc, {}).setdefault(g, {
            c: [[None] * 24 for _ in range(12)] for c in FIELDS})
        for c in FIELDS:
            d[c][mo - 1][h] = float(row[idx[c]])
    for sc, gs in data.items():
        for g, d in gs.items():
            for c in FIELDS:
                if any(v is None for r in d[c] for v in r):
                    raise RuntimeError(f"missing cells: {sc} {g} {c}")
    json.dump(dict(source=SOURCE, source_sha256=sha,
                   source_bytes=os.path.getsize(zpath), member=name,
                   retrieved=datetime.date.today().isoformat(),
                   header=meta[0].strip() + " | " + meta[1].strip(),
                   year=int(YEAR), regions=list(REGIONS), fields=list(FIELDS),
                   note=("hour = Cambium's hour index 0-23 in the region's "
                         "local time zone (Cambium's 'tz' column); values "
                         "are month-hour means; kg CO2 per MWh, combustion "
                         "(_c) only"),
                   data=data), open(out, "w"), indent=0)
    print(f"wrote {out}: {len(data)} scenarios x {len(REGIONS)} regions; "
          f"sha256 {sha}")


if __name__ == "__main__":
    main()
