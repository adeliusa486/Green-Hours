"""Hourly CAISO curtailment from CAISO's "Production and Curtailments Data" workbook.

Usage:
    python scripts/derive_caiso_curtailment.py WORKBOOK [OUT_JSON] [SOURCE_URL]

Without OUT_JSON it writes data/caiso_curtailment_hourly.json, the 2024 file that R11
reads.  R14 reads data/caiso_curtailment_hourly_2025.json.  Each record is one
(date, hour ending) with curtailment, split by CAISO's reason code: "System" for
oversupply of the whole system, "Local" for areas behind a transmission limit.

The workbooks are not included.  data/README.md has their addresses, sizes and
checksums, and the JSON records the checksum of the copy that was read
("source_sha256").

The "Curtailments" sheet lists solar and wind curtailment in MW per five-minute
interval, with the date, the hour ending (1 to 24, local time) and the interval (1
to 12).  Intervals without curtailment are missing.  The energy of an hour is the
sum over its intervals divided by 12.  CAISO notes that the data are raw and not of
settlement quality, and that curtailed energy is not part of production.

Check: the 2024 file sums to 3.42 TWh (0.27 TWh system, 3.15 TWh local).  EIA
reports 3.4 million MWh of curtailed wind and solar output in CAISO for 2024.

The parser needs only the standard library (zipfile and regular expressions on the
XML of the sheet).
"""
import datetime
import hashlib
import json
import os
import re
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "data", "caiso_curtailment_hourly.json")
URL = ("https://www.caiso.com/documents/"
       "production-and-curtailments-data-2024.xlsx")


def _sheet_path(z, name):
    wb = z.read("xl/workbook.xml").decode("utf-8")
    rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8")
    rid = dict(re.findall(r'<sheet [^>]*name="([^"]+)"[^>]*r:id="([^"]+)"',
                          wb))[name]
    target = {}
    for tag in re.findall(r"<Relationship [^>]*/>", rels):
        i = re.search(r'Id="([^"]+)"', tag).group(1)
        t = re.search(r'Target="([^"]+)"', tag).group(1)
        target[i] = t
    return "xl/" + target[rid].lstrip("/").replace("xl/", "")


def parse(path):
    z = zipfile.ZipFile(path)
    ss = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
    strs = [re.sub(r"<[^>]+>", "", s)
            for s in re.findall(r"<si>(.*?)</si>", ss, re.S)]
    raw = z.read(_sheet_path(z, "Curtailments")).decode("utf-8", "replace")
    cell = re.compile(r'<c r="([A-Z]+)\d+"([^>]*?)(?:/>|>(?:<f>.*?</f>)?'
                      r'(?:<v>([^<]*)</v>)?</c>)')
    head = None
    acc = {}
    n_int = 0
    for r in re.finditer(r"<row [^>]*>(.*?)</row>", raw, re.S):
        d = {}
        for col, attrs, v in cell.findall(r.group(1)):
            if v is None or v == "":
                continue
            if 't="s"' in attrs:
                v = strs[int(v)]
            d[col] = v
        if head is None:
            head = d
            want = {"A": "Date", "B": "Hour", "C": "Interval",
                    "D": "Wind Curtailment", "E": "Solar Curtailment",
                    "F": "Reason"}
            if head != want:
                raise RuntimeError(f"unexpected header {head!r}")
            continue
        if "A" not in d:
            continue
        day = (datetime.date(1899, 12, 30)
               + datetime.timedelta(days=int(float(d["A"]) + 1e-6)))
        hr = int(float(d["B"]))
        mw = float(d.get("D", 0) or 0) + float(d.get("E", 0) or 0)
        reason = d.get("F", "")
        if reason not in ("System", "Local"):
            raise RuntimeError(f"unknown reason {reason!r} on {day} HE{hr}")
        a = acc.setdefault((day.isoformat(), hr), {"System": 0.0, "Local": 0.0})
        a[reason] += mw / 12.0
        n_int += 1
    return acc, n_int


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv[1]
    out_path = sys.argv[2] if len(sys.argv) > 2 else OUT
    url = sys.argv[3] if len(sys.argv) > 3 else URL
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    acc, n_int = parse(path)
    recs = [dict(date=k[0], hour=k[1], system_MWh=v["System"],
                 local_MWh=v["Local"]) for k, v in sorted(acc.items())]
    tot_s = sum(r["system_MWh"] for r in recs) / 1e6
    tot_l = sum(r["local_MWh"] for r in recs) / 1e6
    out = dict(
        source=url, source_sha256=sha, source_bytes=os.path.getsize(path),
        retrieved="2026-12-24",
        note=("Hourly MWh = sum of five-minute MW / 12, solar plus wind. "
              "hour = hour ending, local prevailing time. Hours without "
              "curtailment are omitted."),
        n_intervals=n_int, n_hours=len(recs),
        total_TWh=dict(system=tot_s, local=tot_l),
        records=recs)
    json.dump(out, open(out_path, "w"), indent=0)
    print(f"{n_int} intervals, {len(recs)} hours; totals: system "
          f"{tot_s:.3f} TWh, local {tot_l:.3f} TWh; sha256 {sha}")
    print(f"wrote {os.path.relpath(out_path)}")


if __name__ == "__main__":
    main()
