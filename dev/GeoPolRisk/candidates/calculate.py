"""Reproduce exploratory 2024 production CFs. Never modify a packaged method."""

import csv
from collections import defaultdict
from math import fsum, isclose, isfinite
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
builder = run_path(str(HERE.parent / "build_production.py"))
with (HERE.parent / "production_2024.csv").open() as stream:
    CU = builder["indices"](csv.DictReader(stream))["Cu"]
with (HERE / "instability_2024.csv").open() as stream:
    W = {r["iso3"]: float(r["instability"]) for r in csv.DictReader(stream)}
FX = 7.1957
results = []
allocations = []


def case(product, label, weights, total, price, fraction=1, status="comparison"):
    """Price is per kg contained element. Apply mass fraction only once."""
    assert isclose(fsum(weights.values()), total, rel_tol=1e-10), (product, label)
    assert all(q > 0 and 0 <= W[c] <= 1 for c, q in weights.items())
    shares = {c: q / total for c, q in weights.items()}
    hhi = fsum(s * s for s in shares.values())
    risk = fsum(W[c] * s for c, s in shares.items())
    index = builder["production_score"]({c: (q, W[c]) for c, q in weights.items()})
    assert isclose(index, hhi * risk, rel_tol=1e-10)
    cf = index * price / CU
    assert 0 < fraction <= 1 and isfinite(cf) and cf > 0
    results.append(
        dict(
            product=product,
            case=label,
            status=status,
            hhi=hhi,
            weighted_instability=risk,
            usd_per_kg_element=price,
            element_fraction=fraction,
            cf_per_kg_element=cf,
            cf_per_kg_product=cf * fraction,
        )
    )
    allocations.extend(
        dict(product=product, case=label, iso3=c, share=s)
        for c, s in sorted(shares.items())
    )


# 2024 LBMA refinery destination scenarios. All use the same 5,015.7 t supply.
gold = defaultdict(dict)
with (HERE / "gold_2024.csv").open() as f:
    for row in csv.DictReader(f):
        pool = gold[row["case"]]
        assert row["country"] not in pool
        pool[row["country"]] = float(row["tonnes"])
for label, weights in gold.items():
    case(
        "gold",
        label,
        weights,
        5015.7,
        2388 / 0.0311034768,
        status="proxy" if label == "Au_anchor" else "comparison",
    )

# IMnI high-carbon alloy. Allocate the unreported 6 percentage points separately.
mn = {
    "CHN": 38,
    "IND": 26,
    "JPN": 8,
    "MYS": 7,
    "RUS": 4,
    "NOR": 3,
    "KOR": 2,
    "IRN": 2,
    "BRA": 2,
    "FRA": 2,
}
price = (
    fsum([1205, 1225, 1225, 1286.25, 1420, 1562.5, 1575, 1570, 1555, 1538, 1365, 1157])
    / 12
    / 1016.0469088
)
for label, rest in [
    ("equal", {"AUS": 2, "VNM": 2, "ZAF": 2}),
    ("Australia", {"AUS": 6}),
    ("Vietnam", {"VNM": 6}),
    ("South Africa", {"ZAF": 6}),
]:
    case(
        "ferromanganese, high-coal, 74.5% Mn",
        label,
        mn | rest,
        100,
        price,
        0.745,
        "candidate" if label == "equal" else "comparison",
    )

# SMM quote per tonne of 32% Mn material. The inventory uses anhydrous MnSO4.
quotes = [5740.41, 6037.4]
for label, q in [("mid", sum(quotes) / 2), ("low", quotes[0]), ("high", quotes[1])]:
    for bel in [2.5, 0, 5]:
        share = {k: v for k, v in dict(CHN=95, BEL=bel, JPN=5 - bel).items() if v}
        case(
            "manganese sulfate",
            f"{label}_BEL{bel}",
            share,
            100,
            q / FX / 1000 / 0.32,
            0.3638422718783528,
            "NMC only" if label == "mid" and bel == 2.5 else "comparison",
        )

# USGS country report, tonnes ferrochromium of all grades.
cr = dict(
    ALB=55000,
    BRA=201372,
    CHN=8560000,
    FIN=389000,
    DEU=22963,
    IND=1179000,
    IDN=600000,
    IRN=13000,
    JPN=12000,
    KAZ=1856504,
    OMN=50000,
    RUS=238500,
    ZAF=2844505,
    SWE=111000,
    TUR=75000,
    ZWE=400000,
)
regions = [
    (51.18, ["CHN"]),
    (21.59, ["ZAF", "ZWE"]),
    (10.81, ["KAZ", "RUS", "OMN", "IRN"]),
    (7.57, ["IND"]),
    (5.4, ["BRA", "JPN", "IDN"]),
    (3.46, ["ALB", "FIN", "DEU", "SWE", "TUR"]),
]
regional = {
    c: p * cr[c] / sum(cr[i] for i in group) for p, group in regions for c in group
}
assert regional.keys() == cr.keys()
for grade in (55, 68):
    prod = f"ferrochromium, high-carbon, {grade}% Cr"
    case(
        prod, "ICDA regional", regional, 100.01, 1.76 / 0.45359237, grade / 100, "proxy"
    )
    case(prod, "USGS countries", cr, sum(cr.values()), 1.76 / 0.45359237, grade / 100)

# Only sponge. Never use these shares or prices for TiO2 pigment or TiCl4.
for label, russia, japan, kazakhstan, saudi, total in [
    ("USGS summary", 33, 57, 19, 14, 379.3),
    ("USGS country chapters plus India", 35, 57, 19, 14, 381.3),
    ("China industry report", 40, 55, 14, 15, 380.3),
]:
    case(
        "titanium sponge",
        label,
        dict(CHN=256, IND=0.3, JPN=japan, KAZ=kazakhstan, RUS=russia, SAU=saudi),
        total,
        13.30,
        status="candidate" if label == "USGS summary" else "comparison",
    )

# Concentration diagnostic only. No observed country split is implied.
ho = 0.8729757553783574
case("holmium oxide", "China only", {"CHN": 1}, 1, 67 / ho, ho, "stress only")


def save(name, rows):
    with (HERE / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


assert len(set((r["product"], r["case"]) for r in results)) == len(results) == 26
save("cases.csv", results)
save("shares.csv", allocations)

# Bound missing producer shares instead of treating the observed subtotal as the world.
# Given residual r, its HHI term is in [0,r^2] and its instability term in [0,r].
bounds = []


def bound(product, label, known, total, price):
    shares = {c: q / total for c, q in known.items()}
    rest = 1 - fsum(shares.values())
    assert 0 < rest < 1
    h = fsum(s * s for s in shares.values())
    i = fsum(s * W[c] for c, s in shares.items())
    bounds.append(
        dict(
            product=product,
            case=label,
            missing_share=rest,
            usd_per_kg_product=price,
            outer_low=h * i * price / CU,
            outer_high=(h + rest**2) * (i + rest) * price / CU,
        )
    )


for total in [84800000, 95000000]:
    bound(
        "sodium hydroxide, without water, in 50% solution state",
        str(total),
        dict(CHN=43657100, EGY=230000, ROU=170945, RUS=1259000),
        total,
        827.94 / FX / 1000 / 0.32,
    )
# Country output of soda ash, both natural and synthetic. USGS price is for natural soda only.
bound(
    "soda ash",
    "all routes",
    dict(
        CHN=38186100,
        USA=11700000,
        TUR=6100000,
        IND=3206192,
        RUS=3134000,
        DEU=2500000,
        PAK=787031,
        UZB=200000,
        UKR=100000,
        BWA=298417,
        ETH=18000,
        KEN=264921,
    ),
    70600000,
    169.35 / 1000,
)
save("partial_coverage.csv", bounds)
