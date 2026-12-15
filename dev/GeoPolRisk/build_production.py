"""Build a separate global production scenario. No bilateral trade is inferred."""

import argparse
import csv
import json
import math
from pathlib import Path
from runpy import run_path

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "edges" / "data"
# USD/kg of product. The ferroniobium quote is already per gross kg of alloy.
PRICES = {
    "Cu": 9.142,
    "Mg": 2850 / 1000,
    "Si": 1.7034 / 0.45359237,
    "Nb": 26.0,
    "Co": 11.84 / 0.45359237,
    "Al": 2.419,
    "Sn": 30.066,
    "Pb": 2.069,
    "Zn": 2.776,
}
# ILZSG total refined output and European subtotal in tonnes.
CONTROLS = {"Pb": (13_013_000, 1_823_000), "Zn": (13_545_000, 2_122_000)}
OUTPUTS = {
    "Cu": (
        "copper, cathode",
        [
            "electrorefining of copper, anode",
            "copper production, cathode, solvent extraction and electrowinning process",
        ],
    ),
    "Mg": (
        "magnesium",
        [
            "magnesium production, electrolysis",
            "magnesium production, pidgeon process",
        ],
    ),
    "Nb": (
        "ferroniobium, 66% Nb",
        ["ferroniobium production, from pyrochlore concentrate, 66% Nb"],
    ),
    "Si": (
        "silicon, metallurgical grade",
        [
            "silicon production, metallurgical grade",
            "silicon production, metallurgical grade, photovoltaic supply chain",
        ],
    ),
    "Co": (
        "cobalt",
        [
            "cobalt production",
            "cobalt metal production, from copper mining, via electrolysis, economic allocation",
            "cobalt metal production, from copper mining, via electrolysis, mass allocation",
            "primary zinc production from concentrate",
            "treatment of used Li-ion battery, hydrometallurgical treatment",
            "treatment of used Li-ion battery, pyrometallurgical treatment",
        ],
    ),
    # Liquid metal feeds both ingots and cast slabs. Count the upstream output once.
    "Al": (
        "aluminium, primary, liquid",
        [
            "aluminium production, primary, liquid, prebake",
            "aluminium production, primary, liquid, Söderberg",
        ],
    ),
    "Sn": ("tin", ["tin production"]),
    "Pb": (
        "lead",
        [
            "primary lead production from concentrate",
            "primary zinc production from concentrate",
            "gold mine operation and refining",
            "treatment of electronics scrap, metals recovery in copper smelter",
            "treatment of scrap lead acid battery, remelting",
        ],
    ),
    "Zn": (
        "zinc",
        [
            "primary zinc production from concentrate",
            "gold mine operation and refining",
        ],
    ),
}


def country_mix(rows):
    """Hold named producers fixed and allocate residual tonnes within each pool."""
    by_element = {element: {} for element in PRICES if element != "Al"}
    pools = {element: {"Europe": [], "other": []} for element in CONTROLS}
    for row in rows:
        element, country = row["element"], row["iso3"]
        tonnes, risk = float(row["tonnes"]), float(row["instability"])
        countries = by_element[element]
        if (
            country in countries
            or not 0 <= risk <= 1
            or not math.isfinite(tonnes)
            or tonnes <= 0
        ):
            raise ValueError(f"Invalid producer observation for {element}, {country}")
        countries[country] = tonnes, risk
        group = row.get("allocation", "fixed")
        if group != "fixed":
            if group not in pools.get(element, {}):
                raise ValueError(f"Invalid allocation for {element}, {country}")
            pools[element][group].append(country)

    for element, (world, europe) in CONTROLS.items():
        countries = by_element[element]
        groups = pools[element]
        fixed = countries.keys() - set(groups["Europe"]) - set(groups["other"])
        residual = world - europe - math.fsum(countries[c][0] for c in fixed)
        for group, target in [("Europe", europe), ("other", residual)]:
            weight = math.fsum(countries[c][0] for c in groups[group])
            if weight <= 0 or target <= 0:
                raise ValueError(f"Invalid {element} balance for {group}")
            for c in groups[group]:
                t, risk = countries[c]
                countries[c] = t / weight * target, risk
    return by_element


def minimum_squares(amounts, remaining):
    """Spread remaining tonnes to equalize the smallest feasible country totals."""
    ordered = sorted(amounts)
    for count, level in enumerate(ordered, start=1):
        if count == len(ordered) or remaining <= count * (ordered[count] - level):
            return count * (level + remaining / count) ** 2 + math.fsum(
                t**2 for t in ordered[count:]
            )
        remaining -= count * (ordered[count] - level)


def aluminium_bounds(regions, observations):
    """Bound concentration and political exposure separately within IAI regions."""
    groups = {}
    for row in regions:
        name = row["region"]
        primary, recycled = float(row["primary_t"]), float(row["recycled_t"])
        if name in groups or not (0 <= primary < math.inf and 0 <= recycled < math.inf):
            raise ValueError(f"Invalid aluminium region {name}")
        groups[name] = primary, recycled, []

    seen = set()
    for row in observations:
        code, region = row["iso3"], row["region"]
        primary = float(row["primary_t"])
        held = float(row["held_recycled_t"])
        risk = float(row["instability"])
        if (
            code in seen
            or region not in groups
            or not 0 <= risk <= 1
            or not 0 <= primary < math.inf
            or not 0 <= held < math.inf
        ):
            raise ValueError(f"Invalid aluminium observation for {code}")
        seen.add(code)
        groups[region][2].append((primary, held, risk))

    total = low_h = high_h = low_risk = high_risk = 0.0
    for region, (primary, recycled, countries) in groups.items():
        base = math.fsum(p for p, _, _ in countries)
        if not countries or (primary > 0 and not base):
            raise ValueError(f"Missing aluminium allocation for {region}")
        scale = primary / base if base else 0
        amounts = [p * scale + held for p, held, _ in countries]
        risks = [risk for _, _, risk in countries]
        remaining = recycled - math.fsum(held for _, held, _ in countries)
        if remaining < 0:
            raise ValueError(f"Recycling exceeds regional total for {region}")
        total += primary + recycled
        squares = math.fsum(t**2 for t in amounts)
        weighted = math.fsum(t * r for t, r in zip(amounts, risks))
        # IAI's open-ended group can include countries beyond the named set.
        if region == "Non Producers":
            low_h += squares
            lo, hi = 0.0, 1.0
        else:
            low_h += minimum_squares(amounts, remaining)
            lo, hi = min(risks), max(risks)
        high_h += squares + 2 * max(amounts) * remaining + remaining**2
        low_risk += weighted + remaining * lo
        high_risk += weighted + remaining * hi
    if not total:
        raise ValueError("No aluminium production")
    return tuple(
        h / total**2 * (r / total) * PRICES["Al"]
        for h, r in [(low_h, low_risk), (high_h, high_risk)]
    )


def production_score(countries):
    """Concentration times production-weighted instability, in consistent mass units."""
    total = math.fsum(t for t, _ in countries.values())
    if not total:
        raise ValueError("Missing production")
    hhi = math.fsum((t / total) ** 2 for t, _ in countries.values())
    exposure = math.fsum(t / total * r for t, r in countries.values())
    return hhi * exposure


def indices(rows):
    return {
        e: production_score(countries) * PRICES[e]
        for e, countries in country_mix(rows).items()
    }


# Factors for these routes are computed per kg of element and then converted
# to the specific product delivered by the supplier.
LI_CARBONATE = 2 * 6.94 / (2 * 6.94 + 12.011 + 3 * 15.999)
LI_MONOHYDRATE = 6.94 / (6.94 + 3 * 1.008 + 2 * 15.999)
NI_SULFATE = 58.693 / (58.693 + 32.06 + 4 * 15.999)
OXIDES = {
    # USD/kg oxide, contained element mass fraction
    "Nd": (56, 0.8574),
    "Pr": (56, 6 * 140.91 / (6 * 140.91 + 11 * 15.999)),
    "Dy": (257, 2 * 162.50 / (2 * 162.50 + 3 * 15.999)),
    "Tb": (812, 4 * 158.93 / (4 * 158.93 + 7 * 15.999)),
}


def magnet_oxide_totals(rows):
    """Sum monthly ore-derived and recovered oxide output once."""
    totals = dict.fromkeys(("NdPr", "Dy", "Tb"), 0.0)
    missing = {f"2024-{month:02d}" for month in range(1, 13)}
    for row in rows:
        month = row["month"]
        if month not in missing:
            raise ValueError(f"Invalid or duplicate oxide month {month}")
        missing.remove(month)
        for product in totals:
            for feed in ("ore", "recycled"):
                amount = float(row[f"{product}_{feed}_t"])
                if not 0 <= amount < math.inf:
                    raise ValueError(f"Invalid {product} production in {month}")
                totals[product] += amount
    if missing or min(totals.values()) <= 0:
        raise ValueError("Incomplete Chinese oxide series")
    return totals


def refining_indices(rows, oxides):
    """Return USD indices per kg of contained element and nickel allocation limits."""
    routes = {
        k: {}
        for k in ("Li2CO3", "LiOH.H2O", "Ni metal", "Ni in chemicals", "NdPr oxide")
    }
    risk = {}
    for row in rows:
        code, route = row["iso3"], row["route"]
        tonnes, instability = float(row["tonnes"]), float(row["instability"])
        if (
            route not in routes
            or code in routes[route]
            or not 0 < tonnes < math.inf
            or not 0 <= instability <= 1
            or risk.get(code, instability) != instability
        ):
            raise ValueError(f"Invalid refining input for {code}, {route}")
        routes[route][code] = tonnes
        risk[code] = instability
    if any(not v for v in routes.values()) or "CHN" not in routes["Ni in chemicals"]:
        raise ValueError("Missing refining route or Chinese chemical balance")

    def score(mix):
        total = math.fsum(mix.values())
        hhi = math.fsum((q / total) ** 2 for q in mix.values())
        return hhi * math.fsum(q / total * risk[c] for c, q in mix.items())

    # Pool routes before squaring the country shares.
    lithium = {c: q * LI_CARBONATE for c, q in routes["Li2CO3"].items()}
    for c, q in routes["LiOH.H2O"].items():
        lithium[c] = lithium.get(c, 0) + q * LI_MONOHYDRATE
    raw = {"Li": score(lithium) * 12.50 / LI_CARBONATE}

    metal, chemicals = routes["Ni metal"], routes["Ni in chemicals"]
    world_chemicals = chemicals["CHN"] / 0.60
    residual = world_chemicals - math.fsum(chemicals.values())
    if residual < 0 or not (metal.keys() - {"CHN"}):
        raise ValueError("Invalid nickel allocation")
    nickel = metal.copy()
    for c, q in chemicals.items():
        nickel[c] = nickel.get(c, 0) + q
    total = math.fsum(metal.values()) + world_chemicals
    # Unassigned chemicals are outside China. Maximize concentration and
    # instability independently, allowing overlap with existing producers.
    largest = max(q for c, q in nickel.items() if c != "CHN")
    h = math.fsum((q / total) ** 2 for q in nickel.values())
    i = math.fsum(q / total * risk[c] for c, q in nickel.items())
    h_max = h + residual * (2 * largest + residual) / total**2
    bounds = (16.814 * h * i, 16.814 * h_max * (i + residual / total))
    raw["Ni"] = sum(bounds) / 2

    # A constant NdPr assay gives the same geographical shares for both oxides.
    light = routes["NdPr oxide"]
    if "CHN" in light:
        raise ValueError("Chinese NdPr already supplied by monthly observations")
    light_score = score({**light, "CHN": oxides["NdPr"]})
    # The heavy oxide proxy uses the midpoints of HHI and instability
    # separately. Output volume cancels at a fixed Chinese share.
    china = 0.99
    other = 1 - china
    heavy_score = (china**2 + other**2 / 2) * (china * risk["CHN"] + other / 2)
    for element, (price, fraction) in OXIDES.items():
        exposure = light_score if element in ("Nd", "Pr") else heavy_score
        raw[element] = exposure * price / fraction
    return raw, bounds


def refining_outputs():
    """Yield element, product, contained fraction and exact first-stage suppliers."""
    yield "Li", "lithium carbonate", LI_CARBONATE, [
        "lithium carbonate production, from concentrated brine",
        "lithium carbonate production, from spodumene",
        "treatment of used Li-ion battery, hydrometallurgical treatment",
    ]
    # Both the source and lowercased place names occur in inventories.
    sites = [
        "Chaerhan salt lake",
        "Salar de Atacama",
        "Salar de Cauchari-Olaroz",
        "Salar de Olaroz",
        "Salar del Hombre Muerto",
    ]
    yield "Li", "lithium carbonate, battery grade", LI_CARBONATE, [
        f"lithium carbonate production, from {name}"
        for site in sites
        for name in (site, site.lower())
    ]
    yield "Ni", "nickel, class 1", 1.0, [
        "cobalt production",
        "platinum group metal mine operation, ore with high palladium content",
        "platinum group metal, extraction and refinery operations",
        "processing of nickel-rich materials",
        "smelting and refining of nickel concentrate, 16% Ni",
        "smelting and refining of nickel concentrate, 7% Ni",
        "treatment of metal part of electronics scrap, in copper, anode, by electrolytic refining",
    ]
    # The separate nickel sulfate production activity consumes class 1 nickel.
    yield "Ni", "nickel sulfate", NI_SULFATE, ["cobalt production"]
    for element, product in [
        ("Nd", "neodymium oxide"),
        ("Pr", "praseodymium oxide"),
        ("Dy", "dysprosium oxide"),
        ("Tb", "terbium oxide"),
    ]:
        names = ["rare earth oxides production, from rare earth carbonate concentrate"]
        if element in ("Nd", "Pr"):
            names.append(
                "rare earth oxides production, from rare earth oxide concentrate, 50% REO"
            )
        yield element, product, OXIDES[element][1], names


# USD per troy ounce of unfabricated metal (USGS 2024 annual averages).
PGM_PRICES = {"Pt": 960.70, "Pd": 994.90, "Rh": 4660.44, "Ir": 4810.40, "Ru": 451.02}
KG_PER_TROY_OUNCE = 0.0311034768
PGM_LIMITATIONS = {
    "Pt": (
        "moderate-high",
        "The refinery subtotal agrees with market supply, but gross Swiss and German "
        "output cannot separate toll processing, owner returns and resale. About 27% "
        "of market tonnage is allocated using proxy weights.",
    ),
    "Pd": (
        "moderate",
        "The seven-country refinery subtotal falls 19.2% short of market supply. "
        "About 40% of market tonnage uses proxy weights that mix refinery throughput "
        "and recovery for resale.",
    ),
    "Rh": (
        "moderate",
        "Regional automotive recovery is allocated to assumed refining countries. "
        "The South African refinery estimate exceeds the routed primary allocation "
        "and Japanese secondary estimates disagree.",
    ),
    "Ir": (
        "low-moderate",
        "No comparable country refinery series is available. The Northam finishing "
        "split is undisclosed. South Africa receives the residual and open-loop "
        "recovery is assumed negligible.",
    ),
    "Ru": (
        "low-moderate",
        "No separate country refinery series or global secondary total is available. "
        "South Africa receives 88.4% by residual allocation. Sales can include stock "
        "releases and open-loop recovery is assumed negligible.",
    ),
}

PGM_REFINERY = "platinum group metal, extraction and refinery operations"
PGM_MINE = "platinum group metal mine operation, ore with high palladium content"
PGM_CATALYST = "treatment of automobile catalyst"
PGM_OUTPUTS = {
    "Pt": ("platinum", [PGM_REFINERY, PGM_MINE, PGM_CATALYST]),
    "Pd": (
        "palladium",
        [
            PGM_REFINERY,
            PGM_MINE,
            PGM_CATALYST,
            "treatment of precious metal from electronics scrap, in anode slime, precious metal extraction",
        ],
    ),
    "Rh": ("rhodium", [PGM_REFINERY, PGM_MINE, PGM_CATALYST]),
    "Ir": ("iridium", [PGM_REFINERY, "iridium production, economic allocation, proxy"]),
    "Ru": ("ruthenium", [PGM_REFINERY]),
}


def supply_cases(rows, controls, copper, prices, label):
    """Reconcile country masses and calculate each case at fixed USD/kg prices."""
    mixes = {}
    risks = {}
    for row in rows:
        key = row["element"], row["case"]
        code = row["iso3"]
        mass, risk = float(row["contained_kg"]), float(row["instability"])
        countries = mixes.setdefault(key, {})
        if (
            not code
            or code in countries
            or not 0 < mass < math.inf
            or not 0 <= risk <= 1
            or risks.get(code, risk) != risk
        ):
            raise ValueError(f"Invalid {label} allocation for {key}, {code}")
        countries[code] = mass, risk
        risks[code] = risk

    scenarios = {e: {} for e in prices}
    for row in controls:
        e, case = row["element"], row["case"]
        countries = mixes.pop((e, case), None)
        if e not in scenarios or not countries or not row["assumption"].strip():
            raise ValueError(f"Missing or duplicate {label} case for {e}, {case}")
        total = math.fsum(q for q, _ in countries.values())
        if not math.isclose(total, float(row["total_kg"]), rel_tol=1e-10):
            raise ValueError(f"Unreconciled {label} mass for {e}, {case}")
        price = prices[e]
        scenarios[e][case] = {
            "cf": production_score(countries) * price / copper,
            "supply_kg": float(row["total_kg"]),
            "assumption": row["assumption"],
        }
    if mixes:
        raise ValueError(
            f"{label} allocation without a case control: {next(iter(mixes))}"
        )

    return scenarios


def sensitivity_range(cases):
    low = min(cases, key=lambda key: cases[key]["cf"])
    high = max(cases, key=lambda key: cases[key]["cf"])
    return {
        "low": cases[low]["cf"],
        "high": cases[high]["cf"],
        "low_case": low,
        "high_case": high,
    }


def pgm_factors(rows, controls, copper):
    prices = {e: price / KG_PER_TROY_OUNCE for e, price in PGM_PRICES.items()}
    scenarios = supply_cases(rows, controls, copper, prices, "PGM")
    metals = {}
    for e, cases in scenarios.items():
        market = cases.pop("market", None)
        if not market or not cases:
            raise ValueError(f"Incomplete PGM scenarios for {e}")
        confidence, limitations = PGM_LIMITATIONS[e]
        metals[e] = {
            "product": PGM_OUTPUTS[e][0],
            "price_usd_per_troy_oz": PGM_PRICES[e],
            "market": market,
            "evidence_confidence": confidence,
            "evidence_limitations": limitations,
            "sensitivity_range": sensitivity_range(cases),
            "sensitivity_cases": cases,
        }
    return metals


ADDITIONAL_OUTPUTS = {
    "In": {
        "indium": ["indium production"],
        "indium, refined": [
            "recovery of indium from zinc production, in canada",
            "indium production and refining, hydrometallurgical",
            "indium production and refining",
        ],
    },
    "Ag": {
        "silver": [
            "gold mine operation and refining",
            "gold-silver mine operation with refinery",
            "primary zinc production from concentrate",
            "processing of anode slime from electrorefining of copper, anode",
            "silver-gold mine operation with refinery",
            "treatment of crust from Parkes process for lead production",
            "treatment of precious metal from electronics scrap, in anode slime, precious metal extraction",
            "treatment of waste x-ray film",
        ],
        "silver, refined": [
            "silver production and refining",
            "mining, concentration, production and refining of silver",
            "silver production and refining, pyrometallurgical",
        ],
    },
    "Ga": {
        "gallium, low-grade": ["low-grade gallium production, from spent Bayer liquor"]
    },
    "Ge": {"germanium, refined": ["germanium production and refining"]},
}

ADDITIONAL_PRICES = {"In": 311, "Ag": 28.27 / KG_PER_TROY_OUNCE, "Ga": 220, "Ge": 1991}
# The first case sets the exchange CF. Include it in the range, especially for Ge.
ADDITIONAL_CASES = {
    "In": ("Korea_MCS", "MCS_no_Belgium", "MYB"),
    "Ag": ("two_pools", "receipts", "China_SMM"),
    "Ga": ("low_MCS", "low_BGS", "low_MYB"),
    "Ge": ("BGS", "US_half", "US_excluded"),
}
ADDITIONAL_EVIDENCE = {
    "In": (
        "moderate",
        "Korean estimates differ in coverage of secondary supply. Japanese recycled "
        "consumption cannot be added as refinery output. Owner returns of spent "
        "indium tin oxide targets are unresolved.",
        "Retained comparison of USGS country estimates for China and Korea, excluding intermediate hydroxide.",
    ),
    "Ag": (
        "low-moderate",
        "LBMA refinery receipts include intermediates and remelting. Reporting periods "
        "differ, regional destinations require proxies and resale is unverified. "
        "Gross Chinese production may count intermediate processing more than once.",
        "Retained comparison of proportional receipts and fixed Chinese production at the same global supply.",
    ),
    "Ga": (
        "low-moderate",
        "Low-grade primary output only. Secondary supply and captive upgrading are "
        "unresolved. BGS coverage may combine grades or processing stages.",
        "Exploratory source comparison of USGS summary, yearbook and BGS production. Excludes high-grade price and recovery scenarios.",
    ),
    "Ge": (
        "low",
        "Reported refined metal omits potential production in Belgium, Canada, Germany, "
        "Japan and Ukraine, possibly overstating concentration. The US resale share "
        "of secondary production is unknown. Concentrate and compounds are excluded.",
        "Exploratory test of 100%, 50% or 0% of US output reaching buyers. This does not bound missing producer geography.",
    ),
}


def additional_factors(rows, controls, copper):
    scenarios = supply_cases(
        rows, controls, copper, ADDITIONAL_PRICES, "additional metal"
    )
    metals = {}
    for e, cases in scenarios.items():
        expected = ADDITIONAL_CASES[e]
        if cases.keys() != set(expected):
            raise ValueError(f"Unexpected set of supply cases for {e}")
        confidence, limitations, basis = ADDITIONAL_EVIDENCE[e]
        metals[e] = {
            "products": list(ADDITIONAL_OUTPUTS[e]),
            "price_usd_per_kg": ADDITIONAL_PRICES[e],
            "market": {"case": expected[0], **cases[expected[0]]},
            "evidence_confidence": confidence,
            "evidence_limitations": limitations,
            "range_basis": basis,
            "sensitivity_range": sensitivity_range(cases),
            "sensitivity_cases": cases,
        }
    return metals


FEMN = "ferromanganese, high-coal, 74.5% Mn"
SULFATE = "manganese sulfate"
SPONGE = "titanium sponge"
PRODUCT_SUPPLIERS = {
    FEMN: ["ferromanganese production, high-coal, 74.5% Mn"],
    SULFATE: [
        "market for manganese sulfate",
        "manganese sulfate production",
        "manganese dioxide production",
    ],
    SPONGE: ["titanium sponge production, from titanium tetrachloride"],
    **{
        f"ferrochromium, high-carbon, {grade}% Cr": [
            f"ferrochromium production, high-carbon, {grade}% Cr"
        ]
        for grade in (55, 68)
    },
}


def nmc_consumers():
    """Include allocated coproducts, always on the input side of the same process."""
    for grade in ("111", "532", "622", "811"):
        hydroxide = f"NMC{grade} hydroxide"
        for product in (hydroxide, "sodium sulfate, anhydrite"):
            yield hydroxide + " production, for Li-ion battery", product
    for grade in ("111", "811", "955"):
        hydroxide = f"NMC{grade} hydroxide"
        yield hydroxide, hydroxide


# Element, assay, central case, number of cases, evidence and limits.
PRODUCT_SPECS = {
    FEMN: (
        "Mn",
        0.745,
        "equal",
        4,
        "moderate",
        "IMnI high-carbon alloy shares and USGS 76% alloy price per contained Mn.",
        "Allocate the remaining 6% equally or entirely to Australia, Vietnam or South Africa. Price differences between alloy grades are unknown. Exclude downstream manganese metal.",
    ),
    SULFATE: (
        "Mn",
        0.3638422718783528,
        "mid_BEL2.5",
        9,
        "conditional",
        "IEA high-purity supply and SMM 32% Mn quote converted to anhydrous MnSO4 for specified NMC hydroxide inputs.",
        "Battery grade is inferred from use. Vary the SMM quote and split the 5% outside China between Belgium and Japan. Hydration, tax basis and secondary supply are uncertain.",
    ),
    SPONGE: (
        "Ti",
        1.0,
        "USGS summary",
        3,
        "moderate",
        "USGS sponge output and US import unit value.",
        "Compare the USGS summary, country chapters and Chinese industry report. US output is undisclosed. The price may differ by grade. Exclude pigment, tetrachloride, scrap and remelting.",
    ),
    **{
        f"ferrochromium, high-carbon, {grade}% Cr": (
            "Cr",
            grade / 100,
            "ICDA regional",
            2,
            "provisional",
            "ICDA regional shares weighted by USGS country output and USGS price per contained Cr.",
            "Compare regional calibration with country figures alone. Both pool grades and assume identical average assays across countries. The range omits grade-specific geography and captive use.",
        )
        for grade in (55, 68)
    },
}


def product_factors(copper):
    """Recalculate selected cases from frozen weights and check the price and mass basis."""
    folder = ROOT / "candidates"
    with (folder / "instability_2024.csv").open() as stream:
        risks = {r["iso3"]: float(r["instability"]) for r in csv.DictReader(stream)}
    mixes = {}
    with (folder / "shares.csv").open() as stream:
        for row in csv.DictReader(stream):
            product = row["product"]
            if product not in PRODUCT_SPECS:
                continue
            countries = mixes.setdefault((product, row["case"]), {})
            code, share = row["iso3"], float(row["share"])
            if (
                code in countries
                or not 0 < share <= 1
                or not 0 <= risks.get(code, -1) <= 1
            ):
                raise ValueError(f"Invalid country allocation for {product}, {code}")
            countries[code] = share, risks[code]
    scenarios = {p: {} for p in PRODUCT_SPECS}
    with (folder / "cases.csv").open() as stream:
        for row in csv.DictReader(stream):
            product, key = row["product"], row["case"]
            if product not in PRODUCT_SPECS:
                continue
            mix = mixes.pop((product, key), {})
            price = float(row["usd_per_kg_element"])
            fraction = PRODUCT_SPECS[product][1]
            if (
                not key
                or not math.isclose(
                    math.fsum(s for s, _ in mix.values()), 1, rel_tol=1e-10
                )
                or fraction != float(row["element_fraction"])
                or not 0 < price < math.inf
            ):
                raise ValueError(f"Invalid product case for {product}, {key}")
            cf = production_score(mix) * price / copper
            if not math.isclose(
                cf * fraction, float(row["cf_per_kg_product"]), rel_tol=1e-10
            ):
                raise ValueError(f"Unreconciled product factor for {product}, {key}")
            scenarios[product][key] = {
                "cf": cf * fraction,
                "cf_per_kg_element": cf,
                "usd_per_kg_element": price,
            }
    if mixes:
        raise ValueError("Product allocations without case controls")
    results = {}
    for product, (
        symbol,
        fraction,
        key,
        count,
        confidence,
        basis,
        limits,
    ) in PRODUCT_SPECS.items():
        cases = scenarios[product]
        if key not in cases or len(cases) != count:
            raise ValueError(f"Incomplete product cases for {product}")
        results[product] = {
            "element": symbol,
            "element_fraction": fraction,
            "market": {"case": key, **cases[key]},
            "evidence_confidence": confidence,
            "basis": basis,
            "evidence_limitations": limits,
            "sensitivity_range": sensitivity_range(cases),
            "sensitivity_cases": cases,
        }
    return results


def product_rules(products):
    for product, names in PRODUCT_SUPPLIERS.items():
        for name in names:
            for consumer in (nmc_consumers() if product == SULFATE else (None,)):
                buyer = {"location": "__ANY__", "matrix": "technosphere"}
                if consumer:
                    buyer.update(
                        {
                            "name": consumer[0],
                            "reference product": consumer[1],
                            "operator": "equals",
                            "unit": "kilogram",
                        }
                    )
                yield {
                    "supplier": {
                        "name": name,
                        "reference product": product,
                        "unit": "kilogram",
                        "operator": "equals",
                        "location": "__ANY__",
                        "matrix": "technosphere",
                    },
                    "consumer": buyer,
                    "value": products[product]["market"]["cf"],
                    "weight": 1,
                }


def base_method():
    with (ROOT / "production_2024.csv").open() as f:
        raw = indices(csv.DictReader(f))
    if not raw["Cu"] > 0:
        raise ValueError("Copper reference must be positive")
    with (
        (ROOT / "aluminium_regions_2024.csv").open() as regions,
        (ROOT / "aluminium_countries_2024.csv").open() as observations,
    ):
        bounds = aluminium_bounds(csv.DictReader(regions), csv.DictReader(observations))
    raw["Al"] = sum(bounds) / 2
    with (ROOT / "magnet_oxides_china_2024.csv").open() as monthly:
        oxides = magnet_oxide_totals(csv.DictReader(monthly))
    with (ROOT / "refining_2024.csv").open() as stream:
        refined, nickel_bounds = refining_indices(csv.DictReader(stream), oxides)
    raw.update(refined)
    outputs = [(e, product, 1.0, names) for e, (product, names) in OUTPUTS.items()]
    outputs.extend(refining_outputs())
    with (
        (ROOT / "pgm_2024.csv").open() as allocations,
        (ROOT / "pgm_cases_2024.csv").open() as controls,
    ):
        pgms = pgm_factors(
            csv.DictReader(allocations), csv.DictReader(controls), raw["Cu"]
        )
    factors = {e: value / raw["Cu"] for e, value in raw.items()}
    factors.update({e: metal["market"]["cf"] for e, metal in pgms.items()})
    outputs.extend(
        (e, product, 1.0, names) for e, (product, names) in PGM_OUTPUTS.items()
    )
    with (
        (ROOT / "additional_metals_2024.csv").open() as allocations,
        (ROOT / "additional_metals_cases_2024.csv").open() as controls,
    ):
        additional = additional_factors(
            csv.DictReader(allocations), csv.DictReader(controls), raw["Cu"]
        )
    factors.update({e: metal["market"]["cf"] for e, metal in additional.items()})
    outputs.extend(
        (e, product, 1.0, names)
        for e, products in ADDITIONAL_OUTPUTS.items()
        for product, names in products.items()
    )
    exchanges = []
    for element, product, fraction, names in outputs:
        for name in names:
            exchanges.append(
                {
                    "supplier": {
                        "name": name,
                        "reference product": product,
                        "unit": "kilogram",
                        "operator": "equals",
                        "location": "__ANY__",
                        "matrix": "technosphere",
                    },
                    "consumer": {"location": "__ANY__", "matrix": "technosphere"},
                    "value": factors[element] * fraction,
                    "weight": 1,
                }
            )
    products = product_factors(raw["Cu"])
    exchanges.extend(product_rules(products))
    return {
        "name": "GeoPolRisk - global production proxy (experimental)",
        "unit": "kg copper-eq.",
        "version": "0.6",
        "product_factors": {
            "unit": "kg Cu-eq per kg product",
            "range_basis": "Selected source, price and allocation cases including the central value. These are not confidence intervals.",
            "products": products,
        },
        "additional_metals": {
            "unit": "kg Cu-eq per kg metal",
            "range_basis": "Minimum and maximum across the central case and selected alternatives at fixed prices. No probabilities or confidence intervals are implied.",
            "metals": additional,
        },
        "platinum_group_metals": {
            "unit": "kg Cu-eq per kg metal",
            "basis": "2024 primary sales plus open-loop recovery for resale. Excludes owner returns.",
            "range_basis": "Minimum and maximum of selected supply scenarios at fixed prices. No probabilities or confidence intervals are implied.",
            "metals": pgms,
        },
        "refining_factors_kg_cu_eq_per_kg_element": {
            e: value / raw["Cu"] for e, value in refined.items()
        },
        "nickel_allocation_bounds_kg_cu_eq_per_kg": [
            value / raw["Cu"] for value in nickel_bounds
        ],
        "aluminium_allocation_bounds_kg_cu_eq_per_kg": [
            value / raw["Cu"] for value in bounds
        ],
        "copper_reference_usd_per_kg": raw["Cu"],
        "strategies": ["map_exchanges"],
        "exchanges": exchanges,
    }


MILESTONES = run_path(str(ROOT / "milestones.py"))


LATEST = "0.11"


def build(version=LATEST, *, include_gold=False):
    if version == LATEST:
        revise = run_path(str(ROOT / "sulfates.py"))["revise"]
        risk = MILESTONES["weights"](
            MILESTONES["read_csv"](ROOT / "candidates/instability_2024.csv"),
            "instability",
        )
        return revise(
            build("0.10", include_gold=include_gold),
            MILESTONES["read_csv"](ROOT / "refining_2024.csv"),
            risk,
            NI_SULFATE,
            sensitivity_range,
        )
    return MILESTONES["extend"](
        base_method(),
        version,
        include_gold,
        production_score,
        sensitivity_range,
        nmc_consumers,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--version", choices=(*MILESTONES["VERSIONS"], LATEST), default=LATEST
    )
    parser.add_argument("--gold-proxy", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    target = DATA / "GeoPolRisk_production_2024.json"
    path = args.output or target
    if (
        args.version != LATEST or args.gold_proxy
    ) and path.resolve() == target.resolve():
        parser.error("Use a separate --output for historical methods or optional gold")
    path.write_text(
        json.dumps(build(args.version, include_gold=args.gold_proxy), indent=2) + "\n"
    )
