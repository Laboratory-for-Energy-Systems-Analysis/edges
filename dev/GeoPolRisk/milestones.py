"""Cumulative 2024 production method changes. No bilateral or fallback factors."""

import csv
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CANDIDATES = ROOT / "candidates"
VERSIONS = ("0.6", "0.7", "0.8", "0.9", "0.10")


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def weights(rows, value):
    result = {}
    for row in rows:
        country = row.get("iso3") or row["country"]
        if not country or country in result:
            raise ValueError(f"Missing or duplicate country {country}")
        result[country] = float(row[value])
    return result


def grouped(path, value):
    groups = defaultdict(list)
    for row in read_csv(path):
        groups[row["case"]].append(row)
    return {label: weights(rows, value) for label, rows in groups.items()}


def scenario(masses, risk, price, copper, score, fraction=1.0):
    """The quote is per kg of output unless a contained fraction is supplied."""
    if not (
        masses and 0 < price < math.inf and 0 < fraction <= 1 and 0 < copper < math.inf
    ):
        raise ValueError("Invalid production case")
    if not all(
        0 < q < math.inf and 0 <= risk.get(c, -1) <= 1 for c, q in masses.items()
    ):
        raise ValueError("Invalid production weights or missing instability")
    total = math.fsum(masses.values())
    allocation = {c: (q, risk[c]) for c, q in masses.items()}
    return {
        "cf": score(allocation) * price * fraction / copper,
        "usd_per_kg_product": price * fraction,
        "price_mass_fraction": fraction,
        "country_shares": {c: q / total for c, q in sorted(masses.items())},
    }


def selector(name, product):
    return {
        "name": name,
        "reference product": product,
        "unit": "kilogram",
        "operator": "equals",
        "location": "__ANY__",
        "matrix": "technosphere",
    }


def extend(method, version, include_gold, score, bounds, nmc):
    if version not in VERSIONS:
        raise ValueError(f"Unknown production method version {version}")
    level = VERSIONS.index(version)
    if include_gold and level < 2:
        raise ValueError("The optional gold allocation starts in 0.8")
    if level == 0:
        return method
    method["version"] = version
    risk = weights(read_csv(CANDIDATES / "instability_2024.csv"), "instability")
    copper = method["copper_reference_usd_per_kg"]
    records = {}
    diagnostics = {}
    method["production_extensions"] = {
        "unit": "kg Cu-eq per kg of stated product",
        "range_basis": "Selected geography, grade or price cases including the central estimate. No probabilities are implied.",
        "gold_proxy_enabled": include_gold,
        "products": records,
        "research_only": {},
        "research_cases": diagnostics,
    }

    def calc(masses, price, fraction=1.0):
        return scenario(masses, risk, price, copper, score, fraction)

    def add(
        since,
        product,
        names,
        cases,
        key,
        confidence,
        basis,
        limitations,
        consumers=None,
        active=True,
    ):
        if product in records or not cases or key not in cases:
            raise ValueError(f"Invalid product definition for {product}")
        records[product] = {
            "since": since,
            "active": active,
            "evidence_confidence": confidence,
            "basis": basis,
            "evidence_limitations": limitations,
            "market": {"case": key, "cf": cases[key]["cf"]},
            "sensitivity_cases": cases,
            "sensitivity_range": bounds(cases) if len(cases) > 1 else None,
        }
        if not active:
            return
        for name in names:
            for buyer in consumers or [None]:
                method["exchanges"].append(
                    {
                        "supplier": selector(name, product),
                        "consumer": (
                            selector(*buyer)
                            if buyer
                            else {"location": "__ANY__", "matrix": "technosphere"}
                        ),
                        "value": cases[key]["cf"],
                        "weight": 1,
                    }
                )

    # 0.7. Reuse Cu's own normalization for additional saleable cathodes.
    add(
        "0.7",
        "copper, cathode",
        [
            "treatment of copper scrap by electrolytic refining",
            "treatment of copper cake",
            "treatment of metal part of electronics scrap, in copper, anode, by electrolytic refining",
            "treatment of non-Fe-Co-metals, from used Li-ion battery, hydrometallurgical processing",
            "treatment of non-Fe-Co-metals, from used Li-ion battery, pyrometallurgical processing",
            "treatment of used cable",
            "cobalt production",
            "gold mine operation and refining",
            "platinum group metal mine operation, ore with high palladium content",
            "platinum group metal, extraction and refinery operations",
            "primary zinc production from concentrate",
        ],
        {"pooled cathode": {"cf": 1.0}},
        "pooled cathode",
        "reference",
        "Same refined copper basket as the existing cathode rules. Copper is one by definition.",
        "No route-specific risk is inferred. Scrap inputs, alloy manufacturing and other coproducts do not qualify.",
    )

    # The supplier can be a market or direct. Only the input to the precursor qualifies.
    co = weights(
        [r for r in read_csv(ROOT / "production_2024.csv") if r["element"] == "Co"],
        "tonnes",
    )
    if sum(co.values()) != 213849:
        raise ValueError("Unexpected refined cobalt subtotal")
    co_screen = dict(
        AUS=2800,
        BEL=600,
        CAN=5285,
        CHN=183200,
        FIN=12025,
        FRA=101,
        IDN=2900,
        JPN=3700,
        MDG=2600,
        MEX=300,
        MAR=1286,
        NOR=3000,
        RUS=1000,
        ZAF=500,
    )
    if sum(co_screen.values()) != 219297:
        raise ValueError("Unexpected alternative cobalt subtotal")
    sulfate = {
        "refined mix": calc(co, 18.61, 0.38),
        "USGS refined mix": calc(co_screen, 18.61, 0.38),
        "lower quote": calc(co, 16.27, 0.38),
        "upper quote": calc(co, 20.61, 0.38),
    }
    add(
        "0.7",
        "cobalt sulfate",
        [
            "market for cobalt sulfate",
            "cobalt sulfate production",
            "cobalt sulfate production, from copper mining, economic allocation",
            "cobalt sulfate production, from copper mining, mass allocation",
        ],
        sulfate,
        "refined mix",
        "conditional",
        "2024 China EXW sulfate quote estimated from Cobalt Institute figure 43 at USD 18.61 per kg contained Co. Use 0.38 kg Co per kg anhydrous sulfate at listed NMC and NCA inputs.",
        "Broad refined cobalt geography is a proxy. Sulfate-only country output, captive conversion, recovery and price variation outside China remain unresolved. Price cases use chart extremes.",
        consumers=[
            *nmc(),
            ("NCA hydroxide production, for Li-ion battery", "NCA hydroxide"),
            (
                "NCA hydroxide production, for Li-ion battery",
                "sodium sulfate, anhydrite",
            ),
        ],
    )

    # Gross alloy tonnes only. NPI and contained-Ni rows stay out.
    feni = dict(
        BRA=311797, MMR=620, COL=154000, IDN=101000, JPN=59757, KOR=235000, NCL=168552
    )
    alternative = feni | dict(COL=120000, IDN=100515, RUS=20000, VEN=1200)
    brazil = 580583470 / 173748000
    colombia = 542146630 / 151520000
    pooled = (580583470 + 542146630) / (173748000 + 151520000)
    add(
        "0.7",
        "ferronickel",
        ["ferronickel production", "cobalt production"],
        {
            "conventional alloy": calc(feni, pooled),
            "Brazil price": calc(feni, brazil),
            "Colombia price": calc(feni, colombia),
            "BGS substitution": calc(alternative, pooled),
            "without Korean estimate": calc(
                {c: q for c, q in feni.items() if c != "KOR"}, pooled
            ),
        },
        "conventional alloy",
        "provisional",
        "USGS 2024 gross ferronickel output excluding explicit nickel pig iron. Brazil and Colombia export values set a gross kg price only.",
        "Alloy assays and merchant shares vary. Excludes mixed Austrian production and Kosovo without a matched political score. Excludes steel, nickel pig iron and contained nickel conversions.",
    )

    if level >= 2:
        # Only the pool cases are constrained to the global tonnage. Other
        # gold allocations are proportional weights for sensitivity analysis.
        gold = {
            k: calc(w, 2388 / 0.0311034768)
            for k, w in grouped(CANDIDATES / "gold_2024.csv", "tonnes").items()
        }
        for k, w in grouped(CANDIDATES / "gold_pools.csv", "total_t").items():
            if not math.isclose(math.fsum(w.values()), 5015.7, rel_tol=1e-10):
                raise ValueError("Unreconciled gold pool")
            if k != "previous":
                gold[k] = calc(w, 2388 / 0.0311034768)
        add(
            "0.8",
            "gold",
            [
                "gold mine operation and refining",
                "gold production",
                "gold refinery operation",
                "gold-silver mine operation with refinery",
                "platinum group metal, extraction and refinery operations",
                "primary zinc production from concentrate",
                "processing of anode slime from electrorefining of copper, anode",
                "silver-gold mine operation with refinery",
                "treatment of precious metal from electronics scrap, in anode slime, precious metal extraction",
            ],
            gold,
            "US primary",
            "low",
            "Optional proxy. Gold refinery receipts scaled separately to primary and recycled pools. Hold primary output in China and the US at 534.106 t and 180 t.",
            "Receipts can include remelting and owner returns. Regional destination shares and non-accredited refining are unresolved. Disabled by default.",
            active=include_gold,
        )
        method["production_extensions"]["research_only"].update(
            {
                "tantalum powder, capacitor-grade": "No matched powder production distribution and grade price. Mixed unwrought and powder exports excluded.",
                "molybdenum": "Incomplete coverage. Chinese powder includes captive intermediate processing.",
                "molybdenum trioxide": "Roaster throughput is not a country series for chemical-grade output.",
                "antimony": "Metal-only output is incomplete. Combined trioxide and metal statistics excluded.",
            }
        )

        # Isolated, incomplete production screens. Never emit matching rules.
        diagnostics.update(
            {
                "molybdenum": {
                    "powder, refinery and sales sample": calc(
                        dict(CHN=22400, JPN=750, DEU=762), 48 / 1.68 / 0.45359237
                    ),
                    "half Chinese powder sold": calc(
                        dict(CHN=11200, JPN=750, DEU=762), 48 / 1.68 / 0.45359237
                    ),
                },
                "molybdenum trioxide": {
                    "selected roaster feed, nominal oxide": calc(
                        dict(CHL=32613, MEX=10750, BEL=10206, USA=4610),
                        47.72,
                        0.66656478,
                    ),
                    "selected roaster feed, technical grade": calc(
                        dict(CHL=32613, MEX=10750, BEL=10206, USA=4610), 47.72, 0.57
                    ),
                },
                "antimony": {
                    "two reported metal rows": calc(
                        dict(CHN=182000, JPN=3800), 10.24 / 0.45359237
                    )
                },
            }
        )

    if level >= 3:
        # Country chapters report gross alloy. Include India and Norway
        # from the MCS content table using the same 75% grade assumption.
        fesi = dict(
            ARG=12000,
            BTN=151495,
            BIH=300,
            BRA=240000,
            CAN=35000,
            CHN=5438000,
            EGY=60000,
            FRA=32000,
            ISL=138448,
            KAZ=166516,
            KOR=28000,
            MYS=190517,
            PRK=36000,
            POL=41000,
            RUS=607100,
            SVK=12347,
            ZAF=76000,
            ESP=63000,
            UKR=120,
        )
        mcs = dict(
            BTN=98,
            BRA=160,
            CAN=23,
            CHN=3100,
            FRA=21,
            ISL=90,
            IND=59,
            KAZ=120,
            MYS=120,
            NOR=160,
            RUS=420,
            ZAF=36,
            ESP=41,
        )
        silicon = 1.3196 / 0.45359237
        add(
            "0.9",
            "ferrosilicon",
            ["ferrosilicon production"],
            {
                "75 percent": calc(mcs, silicon, 0.75),
                "gross alloy": calc(
                    fesi | dict(IND=59000 / 0.75, NOR=160000 / 0.75), silicon, 0.75
                ),
                "50 percent assay": calc(mcs, silicon, 0.50),
            },
            "75 percent",
            "provisional",
            "USGS named country shares on contained Si and 75% ferrosilicon quote per lb Si. Apply the assumed alloy fraction once.",
            "Generic alloy grade is not specified. Country shares pool grades. US production withheld. Lower assay case holds the per-Si price fixed.",
        )
        method["production_extensions"]["research_only"].update(
            {
                "magnesium oxide": "Grade, feed and calcination mix unresolved. Exclude mine and magnesium metal statistics.",
                "titanium dioxide": "Country capacity, upstream oxide and finished pigment cannot be pooled.",
            }
        )

        diagnostics["titanium dioxide"] = {
            "China and US output, pigment price": calc(dict(CHN=4760, USA=940), 3.17)
        }

    if level >= 4:
        cd = dict(
            USA=180,
            AUS=601,
            BGR=379,
            CAN=1300,
            CHN=8900,
            DEU=130,
            JPN=1580,
            KAZ=1100,
            KOR=4300,
            MEX=1190,
            NLD=592,
            NOR=350,
            PER=664,
            POL=382,
            RUS=1000,
            UZB=170,
        )
        cd_bgs = dict(
            MEX=1187,
            PER=317,
            CHN=9300,
            KAZ=1000,
            BGR=379,
            CAN=1800,
            JPN=1800,
            NLD=700,
            NOR=400,
            PRK=150,
            KOR=4500,
            UZB=500,
            USA=300,
            RUS=1600,
            DEU=350,
            BRA=20,
        )
        add(
            "0.10",
            "cadmium",
            ["cadmium production, primary", "primary zinc production from concentrate"],
            {
                "USGS refinery": calc(cd, 4.12),
                "BGS": calc(cd_bgs, 4.12),
                "without Canadian secondary": calc(
                    {c: q for c, q in cd.items() if c != "CAN"}, 4.12
                ),
            },
            "USGS refinery",
            "moderate",
            "2024 USGS refinery output, including Canadian secondary output, and bulk metal price. Count before high-purity conversion.",
            "Other secondary output and returns cannot be isolated. No additional CF on semiconductor-grade Cd or CdTe.",
        )
        add(
            "0.10",
            "tellurium, semiconductor-grade",
            ["tellurium production, semiconductor-grade"],
            {
                "refinery": calc(
                    dict(BGR=1.652, CAN=27, CHN=750, JPN=70, RUS=64, UZB=18.58), 81.54
                ),
                "US warehouse": calc(
                    dict(BGR=1.652, CAN=27, CHN=750, JPN=70, RUS=64, UZB=18.58), 74.77
                ),
                "BGS adjusted": calc(
                    dict(CHN=750, BGR=2, CAN=28, JPN=75, UZB=13, RUS=70), 81.54
                ),
            },
            "refinery",
            "provisional",
            "Bulk 99.99% Te price and refinery country shares applied to metal production from copper telluride cement.",
            "Semiconductor finishing geography and premium are unresolved. No extra CF on CdTe, concentrate or cement.",
        )
        method["production_extensions"]["research_only"].update(
            {
                "holmium oxide": "US import origin is not a country series for separated oxide.",
                "cerium oxide": "No complete separation split. Exclude mixed rare earth baskets.",
                "lanthanum oxide": "No complete separation split. Exclude mixed rare earth baskets.",
                "yttrium oxide": "No complete separation split at the quoted purity.",
                "zirconium oxide": "No matching oxide output and price. Zircon ore, metal sponge and nuclear-grade conversion differ.",
            }
        )
        for oxide, quote in [
            ("holmium oxide", 67),
            ("cerium oxide", 1.21),
            ("lanthanum oxide", 0.97),
            ("yttrium oxide", 6),
        ]:
            diagnostics[oxide] = {"China only, oxide price": calc({"CHN": 1}, quote)}
    if (
        not diagnostics.keys()
        <= method["production_extensions"]["research_only"].keys()
    ):
        raise ValueError("Research cases require an explicit limitation")
    return method
