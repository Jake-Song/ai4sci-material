"""Rebuild the compact benchmark CSVs from Zhao et al., Supplementary Data 1–2."""
import argparse
import csv
import hashlib
import io
import math
import statistics
from pathlib import Path
from urllib.request import urlopen

import openpyxl

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC8044090.1/"
FILES = {
    "drop": (3, "0f39bb13f2076615ef7af8ed5dde5cf7e2c3d686df8277a5fdaf4272db3ed66d", (85, 100, 140)),
    "spin": (4, "71dd319db7e3940e92ed419158bfef69eedab7a3ccc27e7ed9115db4f4c032b9", (85, 140)),
}


def aggregate(sheet, temperature):
    header, *rows = sheet.values
    if header[2:9] != ("K", "Rb", "Cs", "MA", "FA", "Pb", "I") or header[12:] != ("T80 (hours)",) + ("T80",) * 17:
        raise ValueError(f"Unexpected columns in {sheet.title}")
    result = {}
    for row in rows:
        i = row[0]
        if i in result or row[9:12] != (temperature, 0, 0.1):
            raise ValueError(f"Invalid ID or test conditions at {sheet.title}/{i}")
        times = [v for v in row[12:] if v not in (None, "--")]
        if not times or not all(math.isfinite(v) and v > 0 for v in times):
            raise ValueError(f"Invalid T80 at {sheet.title}/{i}")
        result[i] = (row[:9], statistics.mean(times), len(times))
    if set(result) != set(range(1, 65)):
        raise ValueError("Expected IDs 1–64")
    return result


def prepare(dest, cache):
    dest.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    for name, (index, sha, temps) in FILES.items():
        path = cache / f"41467_2021_22472_MOESM{index}_ESM.xlsx"
        if not path.exists():
            with urlopen(BASE + path.name, timeout=60) as response:
                raw = response.read()
        else:
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Checksum mismatch for {path.name}")
        if not path.exists():
            path.write_bytes(raw)
        book = openpyxl.load_workbook(io.BytesIO(raw), data_only=True, read_only=True)
        sheets = [aggregate(book[f"{t}.c"], t) for t in temps]
        book.close()
        rows = []
        for i in range(1, 65):
            recipe = sheets[0][i][0]
            if any(s[i][0] != recipe for s in sheets):
                raise ValueError(f"Composition mismatch at {i}")
            rows.append([*recipe, *(v for s in sheets for v in (f"{s[i][1]:.8f}", s[i][2]))])
        with (dest / f"{name}.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["id", "standard", "K", "Rb", "Cs", "MA", "FA", "Pb", "I",
                             *(f"{field}_{t}" for t in temps for field in ("hours", "n"))])
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("outputs/real_sdl/raw"))
    parser.add_argument("--dest", type=Path, default=Path(__file__).parent / "data")
    args = parser.parse_args()
    prepare(args.dest, args.cache)
