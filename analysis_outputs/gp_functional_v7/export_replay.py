"""Export only the synthetic observations and columns used by the eight V7 tests.

Run from an original V7 output folder into a separate checkout. No model or
solver is consulted. Requires pandas and pyarrow for the archived Parquet files.
"""
from pathlib import Path
import argparse
import gzip
import json
import pandas as pd

FIELDS = {
    "meta": "i G GP_P blockno H",
    "roots": ("i k gap count zu extraU pair zb extraB stepU stepB residual "
              "internal connection allocation order nullu nullb"),
    "steps": ("i j k B1 B4 unique nn_same m nnlen d2 rel density start home "
              "x y sx sy radius taken"),
    "behavior": "i k view tier block side variant kind M reg opt H",
    "matches": "i ci kind control same",
}
for model in ("P", "L"):
    FIELDS["edits_" + model] = ("i k side block kind tier opt random_M same_projection_M "
                                 "other_head_M other_real_M swap_M g_target_reg g_equal_reg")


def export(archive, destination):
    if archive.resolve() == destination.resolve():
        raise ValueError("Choose a different output directory to preserve the archive.")
    cfg = json.loads((archive / "run/dev/localize.json").read_text())
    target = destination / "run/dev"
    target.mkdir(parents=True, exist_ok=True)
    scales = {m + "_scale": cfg[m + "_scale"] for m in ("L", "P")}
    (target / "localize.json").write_text(json.dumps(scales, indent=2) + "\n")
    for phase in ("confirm", "replica"):
        src, dst = archive / "run" / phase, destination / "run" / phase
        dst.mkdir(parents=True, exist_ok=True)
        pd.read_csv(src / "swap_index.csv", usecols=["i", "block"]).to_csv(
            dst / "swap_index.csv", index=False)
        for key, fields in FIELDS.items():
            frame = pd.read_parquet(src / (key + ".parquet"), columns=fields.split())
            if key == "steps":
                frame = frame[(frame.k == "L") & (frame.B1 | frame.B4) &
                              frame.unique & frame.nn_same & (frame.m >= 2)]
            elif key == "behavior":
                frame = frame[(frame.view == "0") & (frame.tier == "C1") &
                              frame.kind.isin(["E1", "M1", "M3"]) &
                              frame.variant.isin(["original", "treatment"])]
            elif key.startswith("edits_"):
                frame = frame[(frame.kind == "E1") & (frame.tier == "C1")]
            elif key == "matches":
                frame = frame[frame.kind == "E1"]
            # Preserve the exact values after promotion in the original estimator.
            for name in frame.select_dtypes(include=["float32"]):
                frame[name] = frame[name].astype("float64")
            raw = frame.to_csv(index=False, lineterminator="\n").encode()
            (dst / (key + ".csv.gz")).write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))
            print(phase, key, len(frame))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.archive, args.destination)
