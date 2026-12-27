"""Hourly CAISO curtailment from CAISO's "Production and Curtailments Data" workbook.

Usage:
    python scripts/derive_caiso_curtailment.py data/production-and-curtailments-data-2024.xlsx
    python scripts/derive_caiso_curtailment.py WORKBOOK OUT_JSON [SOURCE_URL]

The optional second argument writes somewhere other than the default (the
2025 workbook for R11's out-of-sample run goes to
data/caiso_curtailment_hourly_2025.json).

Writes data/caiso_curtailment_hourly.json: one record per (date, hour ending)
with any curtailment, split by CAISO's reason code ("System" for system-wide
oversupply, "Local" for transmission-constrained pockets).  R11 reads it.

Source.  CAISO, Production and Curtailments Data - 2024, posted 22 January
2025 on https://www.caiso.com/library/production-curtailments-data (direct
link: https://www.caiso.com/documents/production-and-curtailments-data-2024.xlsx).
The workbook itself is not committed: it is 22.6 MB and CAISO's.  Retrieved on
24 December 2026, 22,596,818 bytes, SHA-256
82ee1deb136bbd63e36a0771db377e8ba298d676dcf301ea8a7b032af17578a4.  The script
records the hash of whatever copy it reads in the JSON ("source_sha256").
CAISO has posted more than one file under the 2024 name: an older copy at
.../productionandcurtailmentsdata-2024.xlsx stops on 30 April 2024.

What the workbook holds.  The "Curtailments" sheet lists solar and wind
curtailment in MW per five-minute interval, with the date, the hour ending
(1 to 24, local prevailing time) and the interval (1 to 12).  Only intervals
with a curtailment are listed.  An hour's energy is the sum of its intervals'
MW divided by 12.  CAISO's read-me says the data are raw, not settlement
quality, and that curtailed energy is not counted in production.

Check.  Summed over 2024 the file gives 3.42 TWh (0.27 TWh system, 3.15 TWh
local).  EIA reports 3.4 million MWh of CAISO wind and solar curtailment in
2024 (Today in Energy, 2025).

The parser uses only the standard library (zipfile and regular expressions on
the sheet XML), so no spreadsheet package is needed.

Provenance: written with AI assistance for the IJCAI-27 revision.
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
