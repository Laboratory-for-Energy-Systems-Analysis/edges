"""Additional 2024 evidence tests for gold and dry caustic soda. No method writes."""

import csv
import math
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
builder = run_path(str(HERE.parent / "build_production.py"))


def load(name):
    with (HERE / name).open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


CU = builder["indices"](load("../production_2024.csv"))["Cu"]
W = {r["iso3"]: float(r["instability"]) for r in load("instability_2024.csv")}
REGIONS = {
    "China": "CHN",
    "Germany": "DEU",
    "Japan": "JPN",
    "Switzerland": "CHE",
    "Asia & Australia": "AUS IND KAZ KOR IDN",
    "Europe & Africa": "ZAF ITA BEL ESP SWE TUR",
    "Americas": "USA CAN BRA MEX",
}


def allocate_pool(weights, total, anchors):
    """Replace anchored countries and distribute only the remainder."""
    rest = total - math.fsum(anchors.values())
    free = {c: q for c, q in weights.items() if c not in anchors}
    assert rest > 0 and min(free.values()) > 0
    allocated = anchors | {
        c: rest * q / math.fsum(free.values()) for c, q in free.items()
    }
    assert math.isclose(math.fsum(allocated.values()), total, abs_tol=1e-8)
    return allocated


def gold_tests():
    rows = load("gold_receipts_t.csv")
    assert [r["destination"] for r in rows[:-1]] == list(REGIONS)
    for k in ("asm", "lsm", "unprocessed", "melted", "industrial", "mixed", "stocks"):
        assert abs(sum(float(r[k]) for r in rows[:-1]) - float(rows[-1][k])) < 0.001
    primary, recovery = {}, {}
    for row in rows[:-1]:
        countries = REGIONS[row["destination"]].split()
        for values, cols in [
            (primary, ("asm", "lsm")),
            (recovery, ("unprocessed", "melted", "industrial", "mixed")),
        ]:
            amount = sum(float(row[k]) for k in cols)
            for c in countries:
                assert c not in values
                values[c] = amount / len(countries)
    runs = [
        ("previous", {}, {}),
        ("US primary", {"USA": 180}, {}),
        ("US full scrap", {"USA": 180}, {"USA": 89}),
        ("US and Chinese old scrap", {"USA": 180}, {"USA": 89, "CHN": 265}),
        (
            "domestic Russian refining",
            {"USA": 180, "RUS": 330},
            {"USA": 89, "CHN": 265},
        ),
        (
            "Russia plus recovered metal",
            {"USA": 180, "RUS": 330},
            {"USA": 89, "CHN": 265, "RUS": 30},
        ),
    ]
    data, checks = [], []
    for key, pa, ra in runs:
        p = allocate_pool(primary, 3650.4, {"CHN": 534.106, **pa})
        r = allocate_pool(recovery, 1365.3, ra)
        combined = {c: p.get(c, 0) + r.get(c, 0) for c in sorted(p.keys() | r.keys())}
        for c, mass in combined.items():
            data.append(
                dict(
                    case=key,
                    iso3=c,
                    primary_t=p.get(c, 0),
                    recovery_t=r.get(c, 0),
                    total_t=mass,
                )
            )
        score = builder["production_score"]({c: (q, W[c]) for c, q in combined.items()})
        checks.append(
            dict(
                case=key,
                countries=len(combined),
                china_t=combined["CHN"],
                us_t=combined["USA"],
                kg_Cu_eq_per_kg=score * (2388 / 0.0311034768) / CU,
            )
        )
    assert math.isclose(checks[0]["kg_Cu_eq_per_kg"], 3649.700448297, rel_tol=1e-10)
    save("gold_tests.csv", checks)
    save("gold_pools.csv", data)


def caustic_tests():
    eu = {r["iso3"]: float(r["kg_NaOH"]) / 1000 for r in load("caustic_eu_2024.csv")}
    assert len(eu) == 12 and math.isclose(sum(eu.values()), 5526733.009)
    eu_other = 6939183.926 - math.fsum(eu.values())
    # EU liquid series replaces Romania's broader figure. Do not add dry flakes.
    known = eu | dict(
        CHN=43657100, JPN=3565897 * 0.97, BRA=1208000, EGY=230000, RUS=1259000
    )
    assert len(known) == 17
    price = 827.94 / 0.32 / 1000 / 7.1957
    data = []
    for world in (84800000, 95000000):
        for scenario, india in [
            ("calendar", 0),
            ("Indian reporting plants", (0.25 * 3618 + 0.75 * 3926.6) * 1000),
            ("AMAI fiscal", 5020000),
        ]:
            selected = known | ({"IND": india} if india else {})
            observed = math.fsum(selected.values())
            external = world - observed - eu_other
            assert 0 < eu_other < external
            h = math.fsum((q / world) ** 2 for q in selected.values())
            i = math.fsum(q * W[c] / world for c, q in selected.items())
            # Conditional on stated country quantities. EU and non-EU residual
            # groups cannot be the same country, even in the concentration test.
            h_max = h + (external / world) ** 2 + (eu_other / world) ** 2
            i_max = i + (external + eu_other) / world
            data.append(
                dict(
                    case=scenario,
                    world_t=world,
                    observed_t=observed,
                    located_share=observed / world,
                    undisclosed_eu_t=eu_other,
                    other_t=external,
                    usd_per_kg_dry=price,
                    outer_low=h * i * price / CU,
                    outer_high=h_max * i_max * price / CU,
                )
            )
    save("caustic_bounds.csv", data)


if __name__ == "__main__":
    gold_tests()
    caustic_tests()
