"""
scripts/l12_fetch_ps.py -- L12 / D1: surface pressure (NASA POWER hourly PS, kPa) for the analog-ensemble forecaster.

O2's hashed weather files have no pressure column, so PS is fetched into a SEPARATE file set (data/weather_supp_ps/), with its
own inventory and SHA-256 per file; O2's files are never touched. Same API, point coordinates (O1 climate_signature) and UTC
time standard as O2's weather download. Points / years: the four medoids for every year with an O3 role (2006-2010,
2016-2025) and the member points for 2016-2019 (the only years O2 holds for them). Only downloads and hashes; never inspects a
value of a test or report year.
Usage: python scripts/l12_fetch_ps.py
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from o3c import roles                       # noqa: E402

OUT = ROOT / "data" / "weather_supp_ps"
SIG = ROOT / "o2_frozen" / "data" / "objective1" / "climate_signature_uttarakhand.csv"
BASE = "https://power.larc.nasa.gov/api/temporal/hourly/point"


def targets():
    t = [(k, p, y) for k, p in roles.MEDOIDS.items() for y in list(range(2006, 2011)) + list(range(2016, 2026))]
    t += [(k, p, y) for k in roles.MEDOIDS for p in roles.member_points(k) for y in range(2016, 2020)]
    return t


def main():
    (OUT / "raw").mkdir(parents=True, exist_ok=True)
    sig = pd.read_csv(SIG).set_index("point_id")
    s = requests.Session()
    inv = []
    for k, pid, y in targets():
        f = OUT / "raw" / f"ps_{pid}_{y}.json"
        if not (f.exists() and f.stat().st_size > 10_000):
            q = {"start": f"{y}0101", "end": f"{y}1231", "latitude": float(sig.loc[pid, "lat"]),
                 "longitude": float(sig.loc[pid, "lon"]), "community": "RE", "parameters": "PS", "format": "JSON",
                 "time-standard": "UTC"}
            for attempt in range(1, 4):
                try:
                    r = s.get(BASE, params=q, timeout=120)
                    r.raise_for_status()
                    d = r.json()
                    if not d.get("properties", {}).get("parameter", {}).get("PS"):
                        raise ValueError("empty PS block")
                    f.write_bytes(r.content)
                    break
                except Exception as e:                       # noqa: BLE001
                    print("fail", attempt, f.name, repr(e)[:150], flush=True)
                    time.sleep(15)
            else:
                print("GIVING UP", f.name, flush=True)
                inv.append({"cluster_id": k, "point_id": pid, "year": y, "file": f.name, "ok": False})
                continue
            time.sleep(0.5)
        d = json.loads(f.read_text())["properties"]["parameter"]["PS"]
        inv.append({"cluster_id": k, "point_id": pid, "year": y, "file": f.name, "ok": True, "n_hours": len(d),
                    "n_missing": int(sum(1 for v in d.values() if v is None or v <= -900)),
                    "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
        print("ok", f.name, flush=True)
    pd.DataFrame(inv).to_csv(OUT / "ps_inventory.csv", index=False)
    print(sum(r["ok"] for r in inv), "/", len(inv), "files")


if __name__ == "__main__":
    main()
