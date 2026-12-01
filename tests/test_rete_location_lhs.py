"""Location predicates live on the rule LHS; loc_reject keeps its meaning (edges issue #36)."""

import pytest

pytest.importorskip("clips")

from edges.rete.engine import ClipsEngine, ReteExecutionInput


def _bio(i, location, name="Water"):
    return {
        "id": i,
        "name": name,
        "location": location,
        "unit": "kg",
        "_categories_path": "water",
        "bio_suppliers": [],
        "tech_suppliers": [],
    }


def _tech(i, location, bio_suppliers=()):
    return {
        "id": i,
        "name": "proc",
        "location": location,
        "unit": "kg",
        "bio_suppliers": list(bio_suppliers),
        "tech_suppliers": [],
    }


def _rule(rid, consumer_loc=None, supplier_loc=None, **consumer_extra):
    consumer = {"matrix": "technosphere"}
    if consumer_loc is not None:
        consumer["location"] = consumer_loc
    consumer.update(consumer_extra)
    supplier = {"matrix": "biosphere", "name": "Water"}
    if supplier_loc is not None:
        supplier["location"] = supplier_loc
    return {"id": rid, "supplier": supplier, "consumer": consumer, "value": 1.0}


def _run(rules, bio, tech):
    seen = []
    out = ClipsEngine().run(
        ReteExecutionInput(rules=rules, bio_nodes=bio, tech_nodes=tech, edges=[]),
        rules_signature="t",
        on_match=lambda r, s, c: seen.append((r, s, c)),
    )
    return seen, sorted(out)


def test_matching_variant_fires_and_other_variants_still_reject():
    # R0 matches the FR consumer, R1 (DE) does not: add_result for R0 only, and the
    # pair is still reported in loc_reject because one variant of the pattern rejected it.
    seen, rejects = _run(
        [_rule(0, "FR"), _rule(1, "DE")], [_bio(0, None)], [_tech(10, "FR", [0])]
    )
    assert seen == [(0, 0, 10)]
    assert rejects == [("bio", 0, 10)]


def test_single_variant_that_matches_does_not_reject():
    seen, rejects = _run([_rule(0, "FR")], [_bio(0, None)], [_tech(10, "FR", [0])])
    assert seen == [(0, 0, 10)]
    assert rejects == []


def test_location_miss_rejects_without_firing():
    seen, rejects = _run(
        [_rule(0, "FR"), _rule(1, "DE")], [_bio(0, None)], [_tech(10, "US", [0])]
    )
    assert seen == []
    assert rejects == [("bio", 0, 10)]


def test_rule_without_location_condition_never_rejects():
    seen, rejects = _run([_rule(0)], [_bio(0, None)], [_tech(10, "US", [0])])
    assert seen == [(0, 0, 10)]
    assert rejects == []


def test_non_location_mismatch_neither_fires_nor_rejects():
    seen, rejects = _run(
        [_rule(0, "FR", unit="m3")], [_bio(0, None)], [_tech(10, "FR", [0])]
    )
    assert seen == []
    assert rejects == []


def test_supplier_and_consumer_location_and_operators():
    rules = [
        _rule(0, "FR", supplier_loc="DE"),
        _rule(1, "FR", operator="startswith"),
        _rule(2, "ZZ", operator="contains", excludes=["Q"]),
    ]
    bio = [_bio(0, "DE"), _bio(1, "US"), _bio(2, None)]
    tech = [_tech(10, "FR-IDF", [0, 1, 2]), _tech(11, "FR", [0, 1])]
    seen, rejects = _run(rules, bio, tech)
    assert sorted(seen) == [
        (0, 0, 11),
        (1, 0, 10),
        (1, 0, 11),
        (1, 1, 10),
        (1, 1, 11),
        (1, 2, 10),
    ]
    # R2 (contains "ZZ") rejects every pair that matches on the other fields.
    assert rejects == [
        ("bio", 0, 10),
        ("bio", 0, 11),
        ("bio", 1, 10),
        ("bio", 1, 11),
        ("bio", 2, 10),
    ]


def test_location_constraint_is_on_the_lhs():
    engine = ClipsEngine.__new__(ClipsEngine)
    txt = engine._build_rule(_rule(0, "FR"))[0]
    lhs = txt.split("=>")[0]
    assert '(location "FR")' in lhs and "loc_reject" not in txt
