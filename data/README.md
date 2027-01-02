# Data

Small derived files are included.  The large public source files are not, and this page
lists where to get them.  Checksums are those of the copies that the stored results were
computed from.

| File in this folder | Included | Read by |
|---|---|---|
| `EIA930_BALANCE_2024_Jul_Dec.csv` | no, 48 MB | the scripts that start from the grid data (list in `../README.md`) |
| `EIA930_BALANCE_2025_Jan_Jun.csv` | no, 48 MB | N2, N7, R14, V18 |
| `caiso_curtailment_hourly.json` | yes | N7, N10, R11, R13, R13b, R15, V23 |
| `caiso_curtailment_hourly_2025.json` | yes | N7, R14, V23 |
| `cambium2024_2025_monthhour.json` | yes | R16 |
| `AvertCurves.json` | yes | N14, N15 |
| `RtsGmlc/*.csv` | yes | N8 |
| `azure2019/derived_workload.json` | yes | E11, N5 |
| `azure2019/azure2019_data_*.txt`, `schema.csv` | yes | derive_azure_workload |
| `azure2019/vmtable.csv.gz` | no, 437 MB | derive_azure_workload |

## Grid: EIA-930

The Hourly Electric Grid Monitor of the U.S. Energy Information Administration gives
hourly demand, generation by fuel and interchange for every balancing authority.  It is
public and needs no account (<https://www.eia.gov/electricity/gridmonitor/about>).

```bash
curl -o data/EIA930_BALANCE_2024_Jul_Dec.csv \
  https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2024_Jul_Dec.csv
curl -o data/EIA930_BALANCE_2025_Jan_Jun.csv \
  https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2025_Jan_Jun.csv
```

| File | Bytes | SHA-256 |
|---|---|---|
| 2024 Jul-Dec | 47,928,993 | `a602a8e577cfdd2fa3083413eaa4dd8ba7f0d2b26a2986f8f6d22917465ea49f` |
| 2025 Jan-Jun | 47,565,054 | `fac4bb991dfa1dab3b4b35300ccab54ac99be13a40ce91954db8ddafb2816242` |

The 2024 file was retrieved on 2 September 2026.  EIA revises past hours, so a later
download can differ and move the estimates slightly.

`experiments/E1_calibrate.py` uses the "Adjusted" series for demand (column 13) and for
the sixteen fuel columns (48 to 63).  `Hour Number` (column 2) is the hour ending in local
clock time.  Its header explains the emission factors, the accounting boundary, the
regressor and the assumption behind the marginal factor.  The estimates are associations
under that assumption and not the outcome of a dispatch model or an experiment.

## Curtailment: CAISO

The two JSON files hold the hourly wind and solar curtailment in MWh, split by CAISO's
reason code (System or Local).  They come from the workbooks "Production and Curtailments
Data", listed at <https://www.caiso.com/library/production-curtailments-data>.

```bash
curl -O https://www.caiso.com/documents/production-and-curtailments-data-2024.xlsx
curl -O https://www.caiso.com/documents/production-and-curtailments-data-2025.xlsx
python scripts/derive_caiso_curtailment.py production-and-curtailments-data-2024.xlsx
python scripts/derive_caiso_curtailment.py production-and-curtailments-data-2025.xlsx \
  data/caiso_curtailment_hourly_2025.json \
  https://www.caiso.com/documents/production-and-curtailments-data-2025.xlsx
```

| Workbook | Bytes | SHA-256 |
|---|---|---|
| 2024 | 22,596,818 | `82ee1deb136bbd63e36a0771db377e8ba298d676dcf301ea8a7b032af17578a4` |
| 2025 | 21,271,763 | `dbaaf8a3ca69bd56c64f91c421febd57ace6ec0897780730e207730c02a96c46` |

Both were retrieved on 24 December 2026.  The 2025 workbook ends on 31 May 2025.  CAISO
also hosts an older 2024 file (`productionandcurtailmentsdata-2024.xlsx`) that ends on 30
April 2024.  Curtailment sums to 0.27 TWh (System) and 3.15 TWh (Local) in 2024 and to
0.55 and 2.19 TWh in January to May 2025.  CAISO describes the data as raw and not of
settlement quality.

## Marginal factors: Cambium 2024

`cambium2024_2025_monthhour.json` holds, for every Cambium 2024 scenario, the year 2025 and
the regions CAISO, ERCOT, PJM_East and PJM_West, the month-by-hour values of
`srmer_co2_c`, `lrmer_co2_c` and `aer_load_co2_c` (kg CO2 per MWh, combustion only) and
`busbar_load` (MWh).  Cambium is a model of the U.S. grid by the National Laboratory of the
Rockies (formerly NREL).  The Scenario Viewer needs no account:

```bash
# project "Cambium 2024", file 69143: GEA Regions, Month-Hour, all scenarios
curl -s -X POST https://scenarioviewer.nlr.gov/api/download/ \
  -H 'Content-Type: application/json' \
  -d '{"project_uuid":"5c7bef16-7e38-4094-92ce-8b03dfa93380","file_ids":[69143]}' \
  -D - -o /dev/null | grep -i '^location:'
curl -o cambium2024_gea_monthhour.zip '<the address printed above>'
python -I scripts/derive_cambium.py cambium2024_gea_monthhour.zip
```

The archive has 26,498,137 bytes and the SHA-256
`2633dbbcf235f24c9ac12d12cfb8e6f1281084589a55c7a930386da838cb7ddd`, retrieved on 27
December 2026.  Cambium counts hours in local standard time and EIA-930 in local clock
time.  R16 therefore shifts Cambium by one hour from July to October and also reports the
result without the shift.

## Fossil plants: EPA AVERT

`AvertCurves.json` holds, for California (CISO), Texas (ERCO) and the Mid-Atlantic (PJM), the
CO2 emissions of all fossil units as a function of the region's fossil load and the hourly
fossil load of July to December, both for 2022 and 2023.  They come from the regional data
files of AVERT 4.3, the model that the U.S. Environmental Protection Agency builds from the
hourly reports of fossil units.  2023 is the most recent year available.  The file also has
EPA's published avoided emission rates and, from EIA-930 for the same months, the average
factor, net load and demand of every hour and our regression.  All downloads are public
(<https://www.epa.gov/avert/download-avert>):

```bash
mkdir avert && cd avert
D=https://www.epa.gov/system/files/documents/2024-04
curl -O $D/avert-rdf-2023-epa_netgen_pmvocnh3-california-20240223-1159.xlsx
curl -O $D/avert-rdf-2023-epa_netgen_pmvocnh3-texas-20240223-2023.xlsx
curl -O $D/avert-rdf-2023-epa_netgen_pmvocnh3-mid-atlantic-20240223-1454.xlsx
curl -O $D/avert_emission_rates_04-11-24_0.xlsx
curl -O https://www.epa.gov/system/files/other-files/2024-04/avert_regional_data_files_2022_03-26-24.zip
unzip avert_regional_data_files_2022_03-26-24.zip
curl -O https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_2023_Jul_Dec.csv
cd .. && python scripts/DeriveAvertCurves.py avert
```

| File | Bytes | SHA-256 |
|---|---|---|
| 2023 California | 1,380,953 | `aabc619611f8f09e729b033ab1269ec958135edaab0f6855dd6aa44fc7ce55fe` |
| 2023 Texas | 1,983,033 | `02037e8f1202d8bc53d076a7b9284cea0c53264c815e0076036eecb269584204` |
| 2023 Mid-Atlantic | 3,677,156 | `f1e3232e4ffe1c3b3e277b0fa16203a503cfb0c596bff6c59aa11ae8cf641c24` |
| emission rates | 262,160 | `79a6039a5a2f69e75ffbd8281aac1f9d2dfc538663ce48021a39f6d2295f385e` |
| 2022, all regions | 22,118,111 | `f355f67eb56c62520d823cfef438ac95f4ee845507b1254b5d27fcc2e3ba8a59` |
| EIA-930, 2023 Jul-Dec | 42,574,041 | `c719fc1b513eec8982ce209b6e3173fc64b2d0d243f83d3bf0d8d1adf6222de2` |

All were retrieved on 31 December 2026.  EPA counts hours in standard time, and the script
moves them to clock time.  It prints EPA's published rates next to the same rates computed
from the regional files, which agree within 2%.

## Test system: RTS-GMLC

`RtsGmlc/` holds the buses, branches and generators of the RTS-GMLC test system and its
hourly load, wind, solar and hydro series, day ahead and in real time.  The day-ahead
files are unchanged copies from <https://github.com/GridMod/RTS-GMLC> (commit
`3ece0d3725c844056132393ee252b3083dd4eab4`, retrieved on 30 December 2026).  The real-time
files are hourly means of the five-minute series:

```bash
git clone https://github.com/GridMod/RTS-GMLC.git
python scripts/DeriveRtsRealtime.py RTS-GMLC/RTS_Data/timeseries_data_files
```

`RtsGmlc/DataUseNotice.md` has the terms of use and must stay with the data.  Credit:
DOE/NREL/ALLIANCE.

## Workload: Azure 2019 trace

`azure2019/derived_workload.json` is what E11 needs from the virtual-machine trace of the
Azure Public Dataset V2: operator sizes, arrival shapes and hourly peaks of the
delay-insensitive class.  The trace is licensed under CC BY 4.0
(<https://github.com/Azure/AzurePublicDataset>, Hadary et al., Protean, OSDI 2020).  To
derive the file again:

```bash
bash scripts/fetch_azure.sh
python experiments/derive_azure_workload.py
```

`vmtable.csv.gz` has 437,594,496 bytes and the SHA-256
`e8c9a0ab0e06b4322747147b49f8b44c07cf017327a150a92b6fb95aab8de3e5`, retrieved on 7
September 2026.  It has eleven columns without a header, described in `schema.csv`.

What the trace gives: 5,248 subscriptions run delay-insensitive machines, and the largest
holds 4.5% of their core-hours.  As a check of the parser, 64.0% of all machines live at
most one hour, against 63.6% in the file that Microsoft publishes with the trace.

What it does not give:

* Deadlines.  The end of a machine is not the time when its work was due.  E11 sweeps the
  horizon from 2 to 24 hours.
* The time of day.  Timestamps have no time zone and no date, so E11 runs all 24
  alignments with the grid's clock.
* Power.  Core-hours times mean utilization are a relative weight, and the total is set by
  the share of flexible load in demand.

Most delay-insensitive machines are not short batch jobs.  75.4% of them span the whole 30
days, and the median lifetime of the other 8,399 is 267 hours.  By number of machines
5.9% are delay-insensitive, 2.9% interactive and 91.1% have no label.  By core-hours the
shares are 58.8%, 32.2% and 9.0%.
