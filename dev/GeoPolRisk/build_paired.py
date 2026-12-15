"""Rebuild the Edges paired method and its independent global controls."""

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "edges" / "data"
SOURCE = ROOT / "results_nonbilateral.xlsx"
COPPER = 0.409412948


def source_rows():
    from openpyxl import load_workbook

    book = load_workbook(SOURCE, read_only=True, data_only=True)
    try:
        rows = book["Sheet1"].values
        columns = next(rows)
        for row in rows:
            if row[0] == 2022:
                yield dict(zip(columns, row))
    finally:
        book.close()


def reconcile(rows):
    """Check the source before dropping any unaddressable trade partners."""
    groups = defaultdict(list)
    for row in rows:
        key = row["Resource Name"], row["Importing Country"]
        row["cf"] = row["GeoPolRisk Characterization Factor Normalized to copper [-]"]
        total = row["Total Imports"]
        risk = row["Import Risk"]
        if not total > 0 or not math.isclose(
            row["cf"], row["HHI"] * risk * row["Country Price"] / COPPER, rel_tol=1e-10
        ):
            raise ValueError(f"Invalid import total or factor for {key}")
        if row["Exporting Country"] != "Global" and not math.isclose(
            risk, row["Specific Imports"] / (total + row["National Production"])
        ):
            raise ValueError(f"Inconsistent supplier contribution for {key}")
        groups[key].append(row)

    for key, group in groups.items():
        totals = [r for r in group if r["Exporting Country"] == "Global"]
        parts = [r for r in group if r["Exporting Country"] != "Global"]
        if len(totals) != 1 or not parts:
            raise ValueError(f"Expected one importer total and contributions for {key}")
        for field in ("cf", "Import Risk"):
            if not math.isclose(totals[0][field], math.fsum(r[field] for r in parts)):
                raise ValueError(f"Unreconciled {field} for {key}")
    return groups


def build(rows):
    selectors = json.loads((ROOT / "selectors.json").read_text())
    locations = json.loads((ROOT / "locations.json").read_text())
    groups = reconcile(rows)
    mapped = selectors["suppliers"]
    if {k[0] for k in groups} != set(mapped) | {"Diatomite", "Coking Coal"}:
        raise ValueError("Review commodity coverage")
    records = {}
    totals = defaultdict(list)
    for (resource, buyer), group in groups.items():
        if resource not in mapped:
            continue
        for row in group:
            seller = row["Exporting Country"]
            subtotal = seller == "Global"
            if subtotal:
                totals[resource].append(row)
            # These labels were previously aliased to GLO, colliding with
            # actual importer totals. Keep their contributions in the checks.
            if buyer == "Other Asia, nes" or seller in {"Unknown", "Other Asia, nes"}:
                continue
            src = "GLO" if subtotal else locations[seller]
            dst = locations[buyer]
            key = resource, src, dst
            if key in records or src == dst:
                raise ValueError(f"Duplicate or domestic pair {key}")
            rule = mapped[resource]
            records[key] = {
                "supplier": {
                    "name": rule["name"],
                    "reference product": rule["reference product"],
                    "location": src,
                    **rule,
                },
                "consumer": {"location": dst, "matrix": "technosphere"},
                "value": row["cf"],
                "weight": row["Total Imports" if subtotal else "Specific Imports"],
            }
    # Keep the historical workbook ordering for reviewable method diffs.
    names = {code: name for name, code in locations.items()}
    names["GLO"] = "Global"
    pairs = sorted(records, key=lambda k: (k[0], names[k[1]], names[k[2]]))
    method = {
        "name": "GeoPolRisk - country pairs",
        "unit": "kg copper-eq.",
        "version": "1.4",
        "domestic_pairs": "zero",
        "global_aggregation": "importer_totals",
        "strategies": [
            "map_exchanges",
            "map_aggregate_locations",
            "map_dynamic_locations",
            "map_contained_locations",
            "map_remaining_locations_to_global",
        ],
        "exchanges": [records[k] for k in pairs] + selectors["defaults"],
    }
    return method, totals


def controls(totals):
    def mean(rows):
        return math.fsum(r["cf"] * r["Total Imports"] for r in rows) / math.fsum(
            r["Total Imports"] for r in rows
        )

    for resource, rows in sorted(totals.items()):
        mapped = [r for r in rows if r["Importing Country"] != "Other Asia, nes"]
        yield resource, rows[0]["Resource HS"], len(mapped), mean(mapped), mean(rows)


def main():
    method, totals = build(source_rows())
    path = DATA / "GeoPolRisk_paired_2024.json"
    path.write_text(json.dumps(method, indent=2))
    with (ROOT / "global_checks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["resource", "hs", "importers", "mapped_cf", "all_reporters_cf"]
        )
        writer.writerows(controls(totals))
    print(f"Wrote {len(method['exchanges'])} rules and {len(totals)} controls")


if __name__ == "__main__":
    main()
