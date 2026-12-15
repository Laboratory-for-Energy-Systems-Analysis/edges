"""Exercise both bundled methods through the normal Edges strategy stack."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from edges import EdgeLCIA
from edges.matrix_builders import build_technosphere_edges_matrix

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "dev" / "GeoPolRisk"
DATA = ROOT / "edges" / "data"


def characterize(method, links, buyers=None):
    """One kg per isolated supplier/consumer pair, with no licensed database."""
    n = len(links)
    matrix = sparse.eye(2 * n, format="lil")
    nodes = {}
    for i, (name, product, supplier, consumer, unit) in enumerate(links):
        nodes[i] = {
            "name": name,
            "reference product": product,
            "location": supplier,
            "unit": unit,
        }
        buyer, output, buyer_unit = (
            buyers[i]
            if buyers is not None
            else (f"consumer {i}", f"output {i}", "unit")
        )
        nodes[i + n] = {
            "name": buyer,
            "reference product": output,
            "location": consumer,
            "unit": buyer_unit,
        }
        matrix[i, i + n] = -1.0
    matrix = matrix.tocsr()
    state = SimpleNamespace(
        technosphere_matrix=matrix, inventory=sparse.csr_matrix((1, 2 * n))
    )
    engine = EdgeLCIA(demand={}, method=method, lca=state)
    engine.technosphere_edges = {(i, i + n) for i in range(n)}
    engine.technosphere_flow_matrix = build_technosphere_edges_matrix(
        matrix, np.ones(2 * n)
    )
    engine.biosphere_edges = set()
    engine.biosphere_flows = []
    engine.technosphere_flows = [dict(node, position=i) for i, node in nodes.items()]
    engine.position_to_technosphere_flows_lookup = nodes
    engine.reversed_activity = {i: i for i in nodes}
    engine.reversed_biosphere = {}
    engine._preprocess_lookups(
        restrict_supplier_positions_bio=set(),
        restrict_supplier_positions_tech=set(range(n)),
        restrict_consumer_positions=set(range(n, 2 * n)),
    )
    engine.apply_strategies()
    engine.evaluate_cfs()
    engine.lcia()
    coeff = engine.characterization_matrices["technosphere"].tocsr()
    return [float(coeff[i, i + n]) for i in range(n)]


def test_paired_global_and_direct():
    selectors = json.loads((DEV / "selectors.json").read_text())["suppliers"]
    with (DEV / "global_checks.csv").open() as f:
        expected = {r["resource"]: float(r["mapped_cf"]) for r in csv.DictReader(f)}
    assert len(expected) == 50
    assert expected.keys() == selectors.keys()
    links = []
    for key in expected:
        s = selectors[key]
        name = s["name"].replace("__ANY__", "production")
        product = s["reference product"].replace("__ANY__", "metal")
        links.append((name, product, "GLO", "GLO", "kilogram"))
    al = ("aluminium production, primary", "aluminium, primary")
    links.extend(
        [
            (*al, "AL", "BA", "kilogram"),
            (*al, "AL", "AL", "kilogram"),
            (
                "magnesium production, electrolysis",
                "magnesium",
                "GLO",
                "GLO",
                "kilogram",
            ),
            (
                "silicon production, metallurgical grade",
                "silicon, metallurgical grade",
                "GLO",
                "GLO",
                "kilogram",
            ),
        ]
    )
    result = characterize(("GeoPolRisk", "paired", "2024"), links)
    for resource, value in zip(expected, result):
        assert value == pytest.approx(expected[resource], rel=1e-10), resource
    assert result[-4:] == pytest.approx([0.0001192271411315043, 0, 0, 11.85781223])


def test_paired_control_excludes_bilateral_contributions():
    method = json.loads((DATA / "GeoPolRisk_paired_2024.json").read_text())
    pairs = set()
    totals = {}
    for row in method["exchanges"]:
        s = row["supplier"]
        src, dst = s["location"], row["consumer"]["location"]
        key = s["reference product"], src, dst
        assert key not in pairs
        pairs.add(key)
        assert dst != "GLO"
        if src == "GLO" and s["reference product"] == "gold":
            totals[dst] = (row["value"], row["weight"])
    assert len(totals) == 151
    assert sum(w for _, w in totals.values()) == pytest.approx(950363.546)
    assert sum(v * w for v, w in totals.values()) / sum(
        w for _, w in totals.values()
    ) == pytest.approx(18.551702123463198)


def test_production_boundaries():
    mg = ("magnesium production, electrolysis", "magnesium")
    si = ("silicon production, metallurgical grade", "silicon, metallurgical grade")
    links = [
        (*mg, "CN", "CN", "kilogram"),
        (*mg, "CN", "CH", "kilogram"),
        (*mg, "CN", "CH", "gram"),
        (mg[0], "chlorine, liquid", "GLO", "GLO", "kilogram"),
        ("market for magnesium", "magnesium", "GLO", "GLO", "kilogram"),
        (*si, "GLO", "GLO", "kilogram"),
        (
            "silicon production, solar grade",
            "silicon, solar grade",
            "GLO",
            "GLO",
            "kilogram",
        ),
        (
            "electrorefining of copper, anode",
            "copper, cathode",
            "GLO",
            "GLO",
            "kilogram",
        ),
        ("copper mine operation", "copper concentrate", "GLO", "GLO", "kilogram"),
        (
            "ferroniobium production, from pyrochlore concentrate, 66% Nb",
            "ferroniobium, 66% Nb",
            "BR",
            "GLO",
            "kilogram",
        ),
    ]
    result = characterize(("GeoPolRisk", "production", "2024"), links)
    assert result == pytest.approx(
        [
            1.06642909564,
            1.06642909564,
            0,
            0,
            0,
            1.355446813913,
            0,
            1,
            0,
            17.0636297563 * 0.66,
        ]
    )


def test_rebuild_and_reject_duplicate_producer():
    import runpy

    production = runpy.run_path(str(DEV / "build_production.py"))
    assert production["build"]() == json.loads(
        (DATA / "GeoPolRisk_production_2024.json").read_text()
    )
    row = {"element": "Cu", "iso3": "CL", "tonnes": 1, "instability": 0.4}
    with pytest.raises(ValueError, match="Invalid producer"):
        production["indices"]([row, row])


def test_importer_sum_and_weight():
    import runpy

    paired = runpy.run_path(str(DEV / "build_paired.py"))

    def row(exporter, risk, specific):
        return {
            "Resource Name": "Gold",
            "Importing Country": "Canada",
            "Exporting Country": exporter,
            "Total Imports": 10,
            "National Production": 10,
            "Specific Imports": specific,
            "Import Risk": risk,
            "Country Price": paired["COPPER"],
            "HHI": 0.5,
            "GeoPolRisk Characterization Factor Normalized to copper [-]": risk * 0.5,
        }

    rows = [row("Japan", 0.1, 2), row("Mexico", 0.2, 4), row("Global", 0.3, 4)]
    paired["reconcile"](rows)
    with pytest.raises(ValueError, match="Unreconciled"):
        paired["reconcile"](rows[:-1] + [row("Global", 0.2, 4)])
    with pytest.raises(ValueError, match="Expected one importer"):
        paired["reconcile"](rows + rows[-1:])


def test_reject_unsupported_aggregation():
    from edges.utils import format_data

    with pytest.raises(ValueError, match="global_aggregation"):
        format_data({"global_aggregation": "unknown", "exchanges": []}, "population")


def test_refined_metal_outputs_and_exclusions():
    zinc = "primary zinc production from concentrate"
    battery = "treatment of used Li-ion battery, hydrometallurgical treatment"
    aluminium = "aluminium production, primary, liquid"
    co, al, sn, pb, zn = (
        7.93120732164,
        0.329714280027,
        4.66848189073,
        0.178695794767,
        0.317144850100,
    )
    # One activity name can supply distinct product outputs.
    cases = [
        (zinc, "zinc", zn),
        (zinc, "lead", pb),
        (zinc, "cobalt", co),
        (zinc, "zinc oxide", 0),
        ("gold mine operation and refining", "lead", pb),
        ("gold mine operation and refining", "zinc", zn),
        ("gold mine operation and refining", "gold", 0),
        ("cobalt production", "cobalt", co),
        ("cobalt production", "cobalt sulfate", 0),
        (battery, "cobalt", co),
        (battery, "used Li-ion battery", 0),
        ("treatment of scrap lead acid battery, remelting", "lead", pb),
        ("primary lead production from concentrate", "lead concentrate", 0),
        ("tin production", "tin", sn),
        ("tin production", "tin dioxide", 0),
        ("market for tin", "tin", 0),
        (aluminium + ", prebake", "aluminium, primary, liquid", al),
        (aluminium + ", Söderberg", "aluminium, primary, liquid", al),
        ("aluminium production, primary, ingot", "aluminium, primary, ingot", 0),
        ("market for aluminium, primary, liquid", "aluminium, primary, liquid", 0),
        ("treatment of aluminium scrap, new, at refiner", "aluminium, cast alloy", 0),
    ]
    links = [(name, product, "CN", "GLO", "kilogram") for name, product, _ in cases]
    result = characterize(("GeoPolRisk", "production", "2024"), links)
    for (name, product, factor), value in zip(cases, result, strict=True):
        assert value == pytest.approx(factor, rel=1e-10), (name, product)


def test_refinery_totals_and_allocations():
    import runpy

    production = runpy.run_path(str(DEV / "build_production.py"))
    with (DEV / "production_2024.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    mix = production["country_mix"](rows)
    for element, count, total in [
        ("Co", 14, 213849),
        ("Sn", 17, 362938),
        ("Pb", 73, 13013000),
        ("Zn", 28, 13545000),
    ]:
        assert len(mix[element]) == count
        assert sum(t for t, _ in mix[element].values()) == pytest.approx(total)
    for element, china, europe in [("Pb", 5277000, 1823000), ("Zn", 6620000, 2122000)]:
        assert mix[element]["CHN"][0] == china
        assert sum(
            mix[element][row["iso3"]][0]
            for row in rows
            if row["element"] == element and row["allocation"] == "Europe"
        ) == pytest.approx(europe)
    assert mix["Co"]["BEL"][0] + mix["Co"]["CHN"][0] == 176000
    assert not {"SGP", "USA"} & mix["Sn"].keys()
    with pytest.raises(ValueError, match="Invalid Pb balance"):
        production["country_mix"](
            [r for r in rows if r["element"] != "Pb" or r["allocation"] != "Europe"]
        )


def test_aluminium_bounds():
    import runpy

    production = runpy.run_path(str(DEV / "build_production.py"))
    bounds = production["aluminium_bounds"]
    # Starting at 2 and 8 t, distribute 6 t. Equal shares minimize the HHI.
    regions = [dict(region="test", primary_t=10, recycled_t=6)]
    observations = [
        dict(region="test", iso3="A", primary_t=1, held_recycled_t=0, instability=0.5),
        dict(region="test", iso3="B", primary_t=4, held_recycled_t=0, instability=0.5),
    ]
    assert bounds(regions, observations) == pytest.approx(
        [0.5 * 0.5 * 2.419, ((2 / 16) ** 2 + (14 / 16) ** 2) * 0.5 * 2.419]
    )
    observations[0]["held_recycled_t"] = 7
    with pytest.raises(ValueError, match="Recycling exceeds"):
        bounds(regions, observations)
    method = production["build"]()
    assert method["aluminium_allocation_bounds_kg_cu_eq_per_kg"] == pytest.approx(
        [0.299493602700, 0.359934957354], rel=1e-10
    )


def test_refining_mass_basis_and_downstream_exclusions():
    path = DATA / "GeoPolRisk_production_2024.json"
    method = json.loads(path.read_text())
    expected = {
        "Li": 18.0111672953,
        "Ni": 1.10909882485,
        "Nd": 26.0146109719,
        "Pr": 26.9478696049,
        "Dy": 135.038606733,
        "Tb": 437.248102345,
    }
    assert method["refining_factors_kg_cu_eq_per_kg_element"] == pytest.approx(
        expected, rel=1e-10
    )
    assert method["production_extensions"]["nickel_0_10"][
        "allocation_bounds_per_kg_Ni"
    ] == pytest.approx([1.29271543852, 1.82627744234], rel=1e-10)

    # Independent product fractions applied to the retained elemental results.
    product_cfs = {
        "lithium carbonate": expected["Li"] * 13.88 / 73.888,
        "lithium carbonate, battery grade": expected["Li"] * 13.88 / 73.888,
        "nickel, class 1": expected["Ni"],
        "nickel sulfate": 1.22896926338,
        "neodymium oxide": expected["Nd"] * 0.8574,
        "praseodymium oxide": expected["Pr"] * 0.827706522793,
        "dysprosium oxide": expected["Dy"] * 0.871320680863,
        "terbium oxide": expected["Tb"] * 0.850219268623,
    }
    suppliers = [
        (s["name"], s["reference product"])
        for row in method["exchanges"]
        if (s := row["supplier"])["reference product"] in product_cfs
    ]
    assert len(set(suppliers)) == len(suppliers) == 27
    assert {p for _, p in suppliers} == product_cfs.keys()
    assert ("cobalt production", "nickel sulfate") in suppliers
    assert (
        "lithium carbonate production, from salar de atacama",
        "lithium carbonate, battery grade",
    ) in suppliers
    assert (
        "treatment of used Li-ion battery, hydrometallurgical treatment",
        "lithium carbonate",
    ) in suppliers
    exclude = [
        ("lithium hydroxide production", "lithium hydroxide"),
        (
            "lithium hydroxide production, battery grade",
            "lithium hydroxide, battery grade",
        ),
        ("lithium carbonate precipitation 1", "lithium carbonate, precipitated"),
        ("market for lithium carbonate", "lithium carbonate"),
        ("nickel sulfate production", "nickel sulfate"),
        ("nickel carbonate production", "nickel carbonate, anhydrous, at plant"),
        ("market for ferronickel", "ferronickel"),
        (
            "rare earth oxides production, from rare earth oxide concentrate, 70% REO",
            "praseodymium-neodymium oxide",
        ),
        (
            "rare earth oxides production, from rare earth carbonate concentrate",
            "yttrium oxide",
        ),
        ("neodymium production, molten salt electrolysis", "neodymium"),
        ("market for terbium oxide", "terbium oxide"),
    ]
    links = [(n, p, "CN", "GLO", "kilogram") for n, p in suppliers + exclude]
    actual = characterize(("GeoPolRisk", "production", "2024"), links)
    assert actual == pytest.approx(
        [product_cfs[p] for _, p in suppliers] + [0] * len(exclude), rel=1e-10
    )


def test_refining_source_balances():
    import runpy

    model = runpy.run_path(str(DEV / "build_production.py"))
    with (DEV / "magnet_oxides_china_2024.csv").open() as f:
        months = list(csv.DictReader(f))
    totals = model["magnet_oxide_totals"](months)
    assert totals == pytest.approx({"NdPr": 95046.5, "Dy": 2909.8, "Tb": 704.95})
    for bad in (months[:-1], months + [months[0]]):
        with pytest.raises(ValueError, match="oxide"):
            model["magnet_oxide_totals"](bad)

    with (DEV / "refining_2024.csv").open() as f:
        rows = list(csv.DictReader(f))

    def tonnes(route):
        return sum(float(r["tonnes"]) for r in rows if r["route"] == route)

    assert tonnes("Li2CO3") * 13.88 / 73.888 + tonnes(
        "LiOH.H2O"
    ) * 6.94 / 41.962 == pytest.approx(243374.069451)
    assert tonnes("Ni metal") == 1019398
    assert 535000 - tonnes("Ni in chemicals") == 158130
    assert tonnes("NdPr oxide") + totals["NdPr"] == 102537.5
    with pytest.raises(ValueError, match="Invalid refining input"):
        model["refining_indices"](rows + [rows[0]], totals)
    with pytest.raises(ValueError, match="Invalid nickel allocation"):
        model["refining_indices"](
            rows
            + [
                dict(
                    route="Ni in chemicals",
                    iso3="CAN",
                    tonnes=160000,
                    instability=0.38030462,
                )
            ],
            totals,
        )


def test_pgm_metadata_and_fixed_price_cases():
    # Exercise the public loader, not just the JSON on disk.
    engine = EdgeLCIA(
        demand={},
        method=("GeoPolRisk", "production", "2024"),
        lca=SimpleNamespace(
            technosphere_matrix=sparse.eye(1), inventory=sparse.csr_matrix((1, 1))
        ),
    )
    pgm = engine.method_metadata["platinum_group_metals"]
    assert pgm["unit"] == "kg Cu-eq per kg metal"
    assert "fixed prices" in pgm["range_basis"]
    expected = {
        "Pt": (
            6340.89879701,
            6306.23608708,
            7046.53107850,
            10,
            "extra_hubs",
            "sfa_volume",
        ),
        "Pd": (
            3131.96403603,
            2935.16387318,
            3488.35297605,
            10,
            "extra_hubs",
            "sfa_volume",
        ),
        "Rh": (
            25595.7180763,
            25286.8533235,
            27257.0661152,
            14,
            "na_overseas",
            "usgs_za",
        ),
        "Ir": (
            58102.2598057,
            44573.9269150,
            67129.5735354,
            7,
            "heraeus_open_JPN",
            "half_germany",
        ),
        "Ru": (
            6149.76304777,
            5131.75320428,
            6360.29039334,
            11,
            "sfa_open_JPN",
            "own_fraction",
        ),
    }
    assert pgm["metals"].keys() == expected.keys()
    assert len({m["evidence_limitations"] for m in pgm["metals"].values()}) == 5
    for symbol, (central, low, high, count, left, right) in expected.items():
        metal = pgm["metals"][symbol]
        assert metal["market"]["cf"] == pytest.approx(central, rel=1e-10)
        assert metal["evidence_limitations"] and metal["evidence_confidence"]
        cases = metal["sensitivity_cases"]
        assert len(cases) == count
        assert all(c["assumption"] and c["supply_kg"] > 0 for c in cases.values())
        values = [c["cf"] for c in cases.values()]
        limits = metal["sensitivity_range"]
        assert limits["low"] == min(values) == cases[left]["cf"]
        assert limits["high"] == max(values) == cases[right]["cf"]
        assert (limits["low"], limits["high"]) == pytest.approx((low, high), rel=1e-10)
        assert (limits["low_case"], limits["high_case"]) == (left, right)


def test_pgm_primary_and_recovered_outputs():
    refinery = "platinum group metal, extraction and refinery operations"
    mine = "platinum group metal mine operation, ore with high palladium content"
    catalyst = "treatment of automobile catalyst"
    scrap = "treatment of precious metal from electronics scrap, in anode slime, precious metal extraction"
    proxy = "iridium production, economic allocation, proxy"
    pt, pd, rh, ir, ru = (
        6340.89879701,
        3131.96403603,
        25595.7180763,
        58102.2598057,
        6149.76304777,
    )
    cases = [
        (refinery, "platinum", pt),
        (refinery, "palladium", pd),
        (refinery, "rhodium", rh),
        (refinery, "iridium", ir),
        (refinery, "ruthenium", ru),
        (mine, "platinum", pt),
        (mine, "palladium", pd),
        (mine, "rhodium", rh),
        (catalyst, "platinum", pt),
        (catalyst, "palladium", pd),
        (catalyst, "rhodium", rh),
        (scrap, "palladium", pd),
        (proxy, "iridium", ir),
        (refinery, "gold", 0),
        (refinery, "platinum concentrate", 0),
        (refinery, "ruthenium oxide", 0),
        (catalyst, "automobile catalyst", 0),
        (scrap, "silver", 75.9934349932),
        ("market for iridium", "iridium", 0),
        ("market for platinum", "platinum", 0),
    ]
    links = [(n, p, "ZA", "ZA", "kilogram") for n, p, _ in cases]
    links.append((refinery, "platinum", "ZA", "GLO", "gram"))
    result = characterize(("GeoPolRisk", "production", "2024"), links)
    assert result == pytest.approx([v for _, _, v in cases] + [0], rel=1e-10)


def test_pgm_rejects_duplicates_and_incomplete_allocations():
    import runpy

    calculate = runpy.run_path(str(DEV / "build_production.py"))["pgm_factors"]
    with (DEV / "pgm_2024.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (DEV / "pgm_cases_2024.csv").open() as stream:
        controls = list(csv.DictReader(stream))
    with pytest.raises(ValueError, match="Invalid PGM allocation"):
        calculate(rows + rows[:1], controls, 1)
    with pytest.raises(ValueError, match="Unreconciled PGM mass"):
        calculate(rows[1:], controls, 1)
    with pytest.raises(ValueError, match="without a case control"):
        calculate(rows, controls[1:], 1)


def test_additional_metal_evidence_and_ranges():
    engine = EdgeLCIA(
        demand={},
        method=("GeoPolRisk", "production", "2024"),
        lca=SimpleNamespace(
            technosphere_matrix=sparse.eye(1), inventory=sparse.csr_matrix((1, 1))
        ),
    )
    group = engine.method_metadata["additional_metals"]
    assert group["unit"] == "kg Cu-eq per kg metal"
    assert "fixed prices" in group["range_basis"]
    expected = {
        "In": (
            "Korea_MCS",
            1194000,
            76.8225418504,
            71.0722709677,
            90.5320911824,
            "MCS_no_Belgium",
            "MYB",
        ),
        "Ag": (
            "two_pools",
            31666000,
            75.9934349932,
            53.7773672349,
            128.923802376,
            "receipts",
            "China_SMM",
        ),
        "Ga": (
            "low_MCS",
            848000,
            100.685491416,
            98.1846944672,
            100.69296034,
            "low_BGS",
            "low_MYB",
        ),
        "Ge": (
            "BGS",
            212000,
            834.634514781,
            834.634514781,
            892.359549472,
            "BGS",
            "US_excluded",
        ),
    }
    metals = group["metals"]
    assert metals.keys() == expected.keys()
    assert len({m["evidence_limitations"] for m in metals.values()}) == 4
    for e, (key, mass, central, low, high, left, right) in expected.items():
        m = metals[e]
        assert m["evidence_confidence"] and m["evidence_limitations"]
        assert m["range_basis"].startswith(
            "Retained" if e in {"In", "Ag"} else "Exploratory"
        )
        cases = m["sensitivity_cases"]
        assert len(cases) == 3 and all(c["assumption"] for c in cases.values())
        assert m["market"] == {"case": key, **cases[key]}
        assert cases[key]["supply_kg"] == mass
        assert cases[key]["cf"] == pytest.approx(central, rel=1e-10)
        limits = m["sensitivity_range"]
        assert (limits["low_case"], limits["high_case"]) == (left, right)
        assert (limits["low"], limits["high"]) == pytest.approx((low, high), rel=1e-10)
        assert (
            limits["low"] == cases[left]["cf"] <= min(c["cf"] for c in cases.values())
        )
        assert (
            limits["high"] == cases[right]["cf"] >= max(c["cf"] for c in cases.values())
        )
    assert metals["Ge"]["sensitivity_cases"]["US_half"]["supply_kg"] == 208500


def test_additional_metal_producers_and_downstream_exclusions():
    cases = [
        ("indium production", "indium", 76.8225418504),
        (
            "recovery of indium from zinc production, in canada",
            "indium, refined",
            76.8225418504,
        ),
        ("gold mine operation and refining", "silver", 75.9934349932),
        ("treatment of waste x-ray film", "silver", 75.9934349932),
        ("silver production and refining", "silver, refined", 75.9934349932),
        (
            "low-grade gallium production, from spent Bayer liquor",
            "gallium, low-grade",
            100.685491416,
        ),
        ("germanium production and refining", "germanium, refined", 834.634514781),
        ("zinc mine operation", "germanium, concentrate", 0),
        ("germanium production and refining", "germanium, concentrate", 0),
        (
            "ge production, lead, zinc, in peru, chile, in canada, in the united states",
            "germanium, refined",
            0,
        ),
        (
            "high-grade gallium production, from low-grade gallium",
            "gallium, high-grade",
            0,
        ),
        ("recycling of indium from lead and zinc production", "indium, refined", 0),
        ("recycling of silver from lead and zinc production", "silver, refined", 0),
        ("market for silver", "silver", 0),
        ("market for germanium, refined, 2023 supply mix", "germanium, refined", 0),
    ]
    links = [(n, p, "GLO", "GLO", "kilogram") for n, p, _ in cases]
    links.append(("indium production", "indium", "CN", "US", "gram"))
    assert characterize(("GeoPolRisk", "production", "2024"), links) == pytest.approx(
        [v for _, _, v in cases] + [0], rel=1e-10
    )


def test_additional_metal_requires_all_cases():
    import runpy

    calculate = runpy.run_path(str(DEV / "build_production.py"))["additional_factors"]
    with (DEV / "additional_metals_2024.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    with (DEV / "additional_metals_cases_2024.csv").open() as stream:
        controls = list(csv.DictReader(stream))
    with pytest.raises(ValueError, match="Unexpected set of supply cases for Ge"):
        calculate(
            [r for r in rows if r["case"] != "US_half"],
            [r for r in controls if r["case"] != "US_half"],
            1,
        )
    with pytest.raises(ValueError, match="Unreconciled additional metal mass"):
        calculate(rows[1:], controls, 1)


def test_product_factor_metadata_and_production_stages():
    method = ("GeoPolRisk", "production", "2024")
    engine = EdgeLCIA(
        demand={},
        method=method,
        lca=SimpleNamespace(
            technosphere_matrix=sparse.eye(1), inventory=sparse.csr_matrix((1, 1))
        ),
    )
    group = engine.method_metadata["product_factors"]
    assert group["unit"] == "kg Cu-eq per kg product"
    products = group["products"]
    expected = {
        "ferromanganese, high-coal, 74.5% Mn": (0.110190, 0.109523, 0.113033, 4),
        "ferrochromium, high-carbon, 55% Cr": (0.335497, 0.333994, 0.335497, 2),
        "ferrochromium, high-carbon, 68% Cr": (0.414797, 0.412938, 0.414797, 2),
        "manganese sulfate": (0.387252, 0.374347, 0.401417, 9),
        "titanium sponge": (2.899528, 2.879950, 2.912123, 3),
    }
    assert products.keys() == expected.keys()
    for product, (central, low, high, n) in expected.items():
        m = products[product]
        assert m["evidence_limitations"] and m["basis"] and m["evidence_confidence"]
        cases = m["sensitivity_cases"]
        assert len(cases) == n
        assert cases[m["market"]["case"]]["cf"] == m["market"]["cf"]
        bounds = m["sensitivity_range"]
        assert (m["market"]["cf"], bounds["low"], bounds["high"]) == pytest.approx(
            (central, low, high), abs=5.1e-7
        )
        assert (
            bounds["low"]
            == min(c["cf"] for c in cases.values())
            == cases[bounds["low_case"]]["cf"]
        )
        assert (
            bounds["high"]
            == max(c["cf"] for c in cases.values())
            == cases[bounds["high_case"]]["cf"]
        )
        for c in cases.values():
            assert c["cf"] == pytest.approx(
                c["cf_per_kg_element"] * m["element_fraction"]
            )
    alloy = "ferromanganese, high-coal, 74.5% Mn"
    cases = [
        ("ferromanganese production, high-coal, 74.5% Mn", alloy, 0.110190),
        (
            "ferrochromium production, high-carbon, 55% Cr",
            "ferrochromium, high-carbon, 55% Cr",
            0.335497,
        ),
        (
            "ferrochromium production, high-carbon, 68% Cr",
            "ferrochromium, high-carbon, 68% Cr",
            0.414797,
        ),
        (
            "titanium sponge production, from titanium tetrachloride",
            "titanium sponge",
            2.899528,
        ),
        ("market for " + alloy, alloy, 0),
        ("manganese production", "manganese", 0),
        ("chromium production", "chromium", 0),
        (
            "ferrochromium production, high-carbon, 55% Cr",
            "ferrochromium, high-carbon, 68% Cr",
            0,
        ),
        ("titanium production", "titanium", 0),
        ("titanium dioxide production, chloride process", "titanium dioxide", 0),
        ("gold production", "gold", 0),
        ("magnesium oxide production", "magnesium oxide", 0),
        (
            "chlor-alkali electrolysis, membrane cell",
            "sodium hydroxide, without water, in 50% solution state",
            0,
        ),
    ]
    assert characterize(
        method, [(n, p, "GLO", "GLO", "kilogram") for n, p, _ in cases]
    ) == pytest.approx([x for _, _, x in cases], abs=5.1e-7)


def test_manganese_sulfate_restricted_to_nmc_input():
    nmc = "NMC622 hydroxide production, for Li-ion battery"
    market = "market for manganese sulfate"
    product = "manganese sulfate"
    primary = "NMC622 hydroxide"
    rule = 0.38725169580052476
    cases = [
        (market, nmc, primary, rule),
        (market, nmc, "sodium sulfate, anhydrite", rule),
        ("manganese sulfate production", "NMC955 hydroxide", "NMC955 hydroxide", rule),
        ("manganese dioxide production", "NMC111 hydroxide", "NMC111 hydroxide", rule),
        ("manganese sulfate production", market, product, 0),
        (market, "coffee green bean production, arabica", "coffee, green bean", 0),
        (market, "manganese carbonate production", "manganese carbonate", 0),
        (market, nmc, "unrelated", 0),
        (market, "unrelated", primary, 0),
        ("unrelated", nmc, primary, 0),
    ]
    links = [(s, product, "CN", "CN", "kilogram") for s, _, _, _ in cases]
    buyers = [(n, p, "kilogram") for _, n, p, _ in cases]
    links.extend(
        [
            (market, product, "GLO", "CH", "gram"),
            (market, product, "GLO", "CH", "kilogram"),
        ]
    )
    buyers.extend([(nmc, primary, "kilogram"), (nmc, primary, "gram")])
    assert characterize(
        ("GeoPolRisk", "production", "2024"), links, buyers
    ) == pytest.approx([x for *_, x in cases] + [0, 0])


def test_product_allocations_are_complete_and_reproducible(tmp_path):
    import runpy
    import shutil

    directory = tmp_path / "candidates"
    shutil.copytree(DEV / "candidates", directory)
    for filename in ("production_2024.csv", "build_production.py", "milestones.py"):
        shutil.copy(DEV / filename, tmp_path / filename)
    for script, files in [
        ("calculate.py", ["shares.csv", "cases.csv", "partial_coverage.csv"]),
        ("reconcile.py", ["gold_tests.csv", "gold_pools.csv", "caustic_bounds.csv"]),
    ]:
        for filename in files:
            (directory / filename).unlink()
        runpy.run_path(str(directory / script), run_name="__main__")
        for filename in files:
            with (
                (directory / filename).open() as generated,
                (DEV / "candidates" / filename).open() as expected,
            ):
                actual = list(csv.DictReader(generated))
                frozen = list(csv.DictReader(expected))
            assert len(actual) == len(frozen) > 0
            for a, b in zip(actual, frozen):
                assert a.keys() == b.keys()
                for key, value in b.items():
                    try:
                        number = float(value)
                    except ValueError:
                        assert a[key] == value
                    else:
                        assert float(a[key]) == pytest.approx(number, rel=1e-11)
    calc = runpy.run_path(str(tmp_path / "build_production.py"))["product_factors"]
    copper = 1.1354315458390352
    assert len(calc(copper)) == 5
    path = directory / "shares.csv"
    lines = path.read_text().splitlines(keepends=True)
    allocation = next(line for line in lines if line.startswith("titanium sponge,"))
    path.write_text("".join(lines) + allocation)
    with pytest.raises(ValueError, match="Invalid country allocation"):
        calc(copper)
    lines.remove(allocation)
    path.write_text("".join(lines))
    with pytest.raises(ValueError, match="Invalid product case"):
        calc(copper)


def test_cumulative_production_versions():
    import hashlib
    import runpy

    build = runpy.run_path(str(DEV / "build_production.py"))["build"]
    prior = build("0.6")
    digest = hashlib.sha256((json.dumps(prior, indent=2) + "\n").encode()).hexdigest()
    assert digest == "12987cabb09b401fbafa540eee7769048ff5cd9588f74af2e3160f5bfca4c705"
    for version, size in [("0.7", 182), ("0.8", 182), ("0.9", 183), ("0.10", 186)]:
        current = build(version)
        rules = current["exchanges"]
        assert current["version"] == version
        assert rules[: len(prior["exchanges"])] == prior["exchanges"]
        assert (
            len(
                {
                    json.dumps((r["supplier"], r["consumer"]), sort_keys=True)
                    for r in rules
                }
            )
            == len(rules)
            == size
        )
        extension = current["production_extensions"]
        assert not extension["gold_proxy_enabled"]
        assert not set(extension["research_only"]).intersection(
            r["supplier"]["reference product"] for r in rules
        )
        for product, meta in extension["products"].items():
            assert meta["basis"] and meta["evidence_limitations"]
            assert meta["active"] == (product != "gold")
            for case in meta["sensitivity_cases"].values():
                if product == "copper, cathode":
                    assert case["cf"] == 1
                    continue
                shares = case["country_shares"]
                assert sum(shares.values()) == pytest.approx(1)
                assert min(shares.values()) > 0
                assert (
                    meta["sensitivity_range"]["low"]
                    <= case["cf"]
                    <= meta["sensitivity_range"]["high"]
                )
        prior = current
    assert (
        hashlib.sha256((json.dumps(current, indent=2) + "\n").encode()).hexdigest()
        == "429c9e4c32deb6cb521438940ef4481a3a9f7dabcd5f59020d9331e004288e56"
    )
    with pytest.raises(ValueError):
        build("0.7", include_gold=True)
    with pytest.raises(ValueError):
        build("0.12")


def test_production_extended_routes_and_grade_exclusions():
    import runpy

    build = runpy.run_path(str(DEV / "build_production.py"))["build"]
    pairs = [
        ("cobalt production", "copper, cathode", 1),
        ("treatment of used cable", "copper, cathode", 1),
        ("treatment of copper scrap by electrolytic refining", "copper, cathode", 1),
        ("market for copper, cathode", "copper, cathode", 0),
        ("treatment of used cable", "copper scrap", 0),
        ("cobalt production", "ferronickel", 0.3089434622),
        ("ferronickel production", "ferronickel", 0.3089434622),
        ("ferronickel production", "nickel pig iron", 0),
        ("ferrosilicon production", "ferrosilicon", 0.5062969802),
        ("market for ferrosilicon", "ferrosilicon", 0),
        ("cadmium production, primary", "cadmium", 0.3557125134),
        ("primary zinc production from concentrate", "cadmium", 0.3557125134),
        ("cadmium production, semiconductor-grade", "cadmium, semiconductor-grade", 0),
        (
            "tellurium production, semiconductor-grade",
            "tellurium, semiconductor-grade",
            24.4990655992,
        ),
        ("tellurium production, semiconductor-grade", "tellurium", 0),
        (
            "cadmium telluride production, semiconductor-grade",
            "cadmium telluride, semiconductor-grade",
            0,
        ),
        ("gold production", "gold", 0),
        ("market for gold", "gold", 0),
    ]
    links = [(n, p, "GLO", "GLO", "kilogram") for n, p, _ in pairs]
    expected = [c for _, _, c in pairs]
    result = characterize(("GeoPolRisk", "production", "2024"), links)
    assert result == pytest.approx(expected)
    alternate = build("0.8", include_gold=True)
    assert characterize(alternate, [links[0], *links[-2:]]) == pytest.approx(
        [1, 3655.4843091, 0]
    )


def test_cobalt_sulfate_is_only_counted_at_precursor_inputs():
    nmc = (
        "NMC811 hydroxide production, for Li-ion battery",
        "NMC811 hydroxide",
        "kilogram",
    )
    nca = ("NCA hydroxide production, for Li-ion battery", "NCA hydroxide", "kilogram")
    buyers = [
        nmc,
        nca,
        ("NMC111 hydroxide", "NMC111 hydroxide", "kilogram"),
        (nca[0], "sodium sulfate, anhydrite", "kilogram"),
        ("cobalt production", "cobalt", "kilogram"),
        ("market for cobalt sulfate", "cobalt sulfate", "kilogram"),
        (nmc[0], "other", "kilogram"),
        nca,
        nmc,
    ]
    names = ["market for cobalt sulfate", "cobalt sulfate production"] * 4 + [
        "other sulfate production"
    ]
    links = [
        (name, "cobalt sulfate", "CN", "CN", "kilogram" if i != 7 else "gram")
        for i, name in enumerate(names)
    ]
    assert characterize(
        ("GeoPolRisk", "production", "2024"), links, buyers
    ) == pytest.approx([2.223858335] * 4 + [0] * 5)


def test_production_mass_conversions_and_non_operational_cases():
    import runpy

    build = runpy.run_path(str(DEV / "build_production.py"))["build"]
    m = build()
    ext = m["production_extensions"]
    details = ext["products"]
    assert details["cobalt sulfate"]["sensitivity_cases"]["refined mix"][
        "usd_per_kg_product"
    ] == pytest.approx(18.61 * 0.38)
    assert details["ferrosilicon"]["sensitivity_cases"]["75 percent"][
        "usd_per_kg_product"
    ] == pytest.approx(1.3196 / 0.45359237 * 0.75)
    assert details["ferronickel"]["sensitivity_cases"]["conventional alloy"][
        "usd_per_kg_product"
    ] == pytest.approx(1122730100 / 325268000)
    diagnostics = ext["research_cases"]
    assert diagnostics["holmium oxide"]["China only, oxide price"][
        "cf"
    ] == pytest.approx(31.3138276722)
    assert diagnostics["molybdenum trioxide"]["selected roaster feed, technical grade"][
        "usd_per_kg_product"
    ] == pytest.approx(47.72 * 0.57)
    assert set(diagnostics) == set(ext["research_only"]) - {
        "zirconium oxide",
        "magnesium oxide",
        "tantalum powder, capacitor-grade",
    }
    assert not any(
        r["supplier"]["reference product"] in diagnostics for r in m["exchanges"]
    )


def test_sulfate_revision_preserves_matching_and_gold_opt_in():
    import runpy

    build = runpy.run_path(str(DEV / "build_production.py"))["build"]
    for include in (False, True):
        old = build("0.10", include_gold=include)
        new = build("0.11", include_gold=include)
        meta = new["production_extensions"]["products"]
        assert new["version"] == "0.11"
        assert meta["gold"]["active"] == include
        assert (
            len(new["exchanges"]) == len(old["exchanges"]) == (195 if include else 186)
        )
        changed = set()
        for before, after in zip(old["exchanges"], new["exchanges"]):
            if before == after:
                continue
            p = after["supplier"]["reference product"]
            assert before == dict(after, value=meta[p]["previous_cf"])
            assert after["value"] == meta[p]["market"]["cf"]
            changed.add(p)
        assert changed == {"nickel, class 1", "nickel sulfate", "cobalt sulfate"}
        assert "nickel_allocation_bounds_kg_cu_eq_per_kg" not in new
        assert new["production_extensions"]["nickel_0_10"][
            "pooled_cf_per_kg_Ni"
        ] == pytest.approx(1.55949644043)
        assert new["copper_reference_usd_per_kg"] == old["copper_reference_usd_per_kg"]


def test_sulfate_country_bounds_and_anhydrous_conversion():
    d = json.loads((DATA / "GeoPolRisk_production_2024.json").read_text())
    products = d["production_extensions"]["products"]
    ni = products["nickel sulfate"]
    co = products["cobalt sulfate"]
    assert ni["allocation"]["unassigned_shares"]["outside China"] == pytest.approx(
        158130 / 535000
    )
    h = (321000**2 + 38622**2 + 17248**2) / 535000**2
    high = (321000**2 + (38622 + 158130) ** 2 + 17248**2) / 535000**2
    i = (321000 * 0.53066728 + 38622 * 0.6218255 + 17248 * 0.27313544) / 535000
    assert ni["allocation"]["hhi_bounds"] == pytest.approx([h, high])
    expected = (
        (h * i + high * (i + 158130 / 535000))
        / 2
        * 15.735
        * 58.693
        / 154.749
        / 1.135431545839
    )
    assert ni["market"]["cf"] == pytest.approx(expected)
    assert co["allocation"]["known_country_shares"]["CHN"] == pytest.approx(
        0.8224, abs=0.0001
    )
    assert set(co["allocation"]["unassigned_shares"]) == {
        "Europe",
        "North America",
        "Other",
    }
    for details, fraction, price in [(ni, 58.693 / 154.749, 15.735), (co, 0.38, 18.61)]:
        cases = details["sensitivity_cases"]
        assert cases["midpoint"]["usd_per_kg_product"] == pytest.approx(
            price * fraction
        )
        assert details["market"]["cf"] == pytest.approx(
            (cases["low"]["cf"] + cases["high"]["cf"]) / 2
        )
        assert cases["low"]["cf"] < cases["high"]["cf"]


def test_sulfate_invalid_shares():
    import runpy

    allocate = runpy.run_path(str(DEV / "sulfates.py"))["allocation"]
    for shares, remainder, eligible in [
        ({"CN": 0.8}, {"other": 0.25}, ()),
        ({"CN": 1.1}, {"other": -0.1}, ()),
        ({"CN": 0.7}, {"other": 0.3}, ("JP",)),
        ({"CN": 0.7}, {"EU": 0.2, "NA": 0.1}, ("CN",)),
        ({"CN": 0.7}, {"CN": 0.3}, ()),
        ({"XX": 1}, {}, ()),
    ]:
        with pytest.raises(ValueError):
            allocate(shares, remainder, {"CN": 0.5}, eligible=eligible)
