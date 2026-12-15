"""Production 0.11. The sulfate factors are per kg of anhydrous inventory product."""

import math


def allocation(shares, unassigned, risk, *, eligible=()):
    """Bound HHI and weighted instability without inventing country assignments.

    Each unassigned group is disjoint from the others. A single residual
    group may overlap the named producers in eligible (non-China nickel).
    """
    if not shares or not math.isclose(
        math.fsum(shares.values()) + math.fsum(unassigned.values()),
        1,
        abs_tol=1e-12,
        rel_tol=0,
    ):
        raise ValueError("Unbalanced production shares")
    if (
        not all(0 < q <= 1 for q in [*shares.values(), *unassigned.values()])
        or not all(0 <= risk.get(c, -1) <= 1 for c in shares)
        or set(shares).intersection(unassigned)
        or (eligible and (len(unassigned) != 1 or not set(eligible) <= shares.keys()))
    ):
        raise ValueError("Invalid allocation")
    h = math.fsum(s * s for s in shares.values())
    i = math.fsum(s * risk[c] for c, s in shares.items())
    largest = max((shares[c] for c in eligible), default=0)
    h_max = h + math.fsum(r * (2 * largest + r) for r in unassigned.values())
    i_max = i + math.fsum(unassigned.values())
    low, high = h * i, h_max * i_max
    return dict(
        known_country_shares=shares,
        unassigned_shares=unassigned,
        overlap_allowed=list(eligible),
        hhi_bounds=[h, h_max],
        weighted_instability_bounds=[i, i_max],
        score_bounds=[low, high],
    )


def revise(method, rows, risk, ni_fraction, bounds):
    """Update values in place, keeping the exact 0.10 supplier and buyer rules."""
    copper = method["copper_reference_usd_per_kg"]
    ext = method["production_extensions"]
    products = ext["products"]
    risk = risk.copy()
    metal, chemical = {}, {}
    for row in rows:
        route = row["route"]
        if route not in {"Ni metal", "Ni in chemicals"}:
            continue
        dest = metal if route == "Ni metal" else chemical
        code = row["iso3"]
        instability = float(row["instability"])
        if code in dest or (
            code in risk and not math.isclose(risk[code], instability, abs_tol=1e-9)
        ):
            raise ValueError("Inconsistent nickel input")
        risk.setdefault(code, instability)
        dest[code] = float(row["tonnes"])
    qty = math.fsum(metal.values())
    world = chemical["CHN"] / 0.6
    residual = world - math.fsum(chemical.values())
    if (qty, world, residual) != (1019398, 535000, 158130):
        raise ValueError("Check 2024 nickel metal and chemical totals")

    ni = allocation({c: q / qty for c, q in metal.items()}, {}, risk)
    sulfate = allocation(
        {c: q / world for c, q in chemical.items()},
        {"outside China": residual / world},
        risk,
        eligible=("IDN", "JPN"),
    )
    # 2024 column of IEA Global Critical Minerals Outlook 2025, PDF p. 148.
    # Normalize vector heights in PDF points. Regions remain disjoint pools.
    bars = dict(
        CHN=129.169,
        Europe=12.369,
        IDN=4.201,
        KOR=6.651,
        **{"North America": 3.501, "Other": 1.167},
    )
    height = math.fsum(bars.values())
    countries = ("CHN", "IDN", "KOR")
    co = allocation(
        {c: bars[c] / height for c in countries},
        {k: v / height for k, v in bars.items() if k not in countries},
        risk,
    )

    def quote(geo, price, fraction, point="midpoint"):
        low, high = geo["score_bounds"]
        score = {"low": low, "high": high, "midpoint": (low + high) / 2}[point]
        return dict(
            cf=score * price * fraction / copper,
            usd_per_kg_product=price * fraction,
            usd_per_kg_element=price,
            price_mass_fraction=fraction,
            score=score,
            allocation_point=point,
        )

    def cases(geo, price, fraction):
        return {
            key: quote(geo, price, fraction, key) for key in ("midpoint", "low", "high")
        }

    def update(product, geo, alternatives, key, confidence, basis, limitations):
        rules = [
            r
            for r in method["exchanges"]
            if r["supplier"]["reference product"] == product
        ]
        old = {r["value"] for r in rules}
        if len(old) != 1:
            raise ValueError(f"Unexpected 0.10 rules for {product}")
        cf = alternatives[key]["cf"]
        products[product] = dict(
            since="0.7" if product == "cobalt sulfate" else "0.3",
            revised="0.11",
            active=True,
            evidence_confidence=confidence,
            basis=basis,
            evidence_limitations=limitations,
            allocation=geo,
            market=dict(case=key, cf=cf),
            previous_cf=old.pop(),
            sensitivity_cases=alternatives,
            sensitivity_range=bounds(alternatives),
        )
        for rule in rules:
            rule["value"] = cf
        return cf

    # The old pooled scalar cannot describe two separate products.
    ext["nickel_0_10"] = {
        "pooled_cf_per_kg_Ni": method["refining_factors_kg_cu_eq_per_kg_element"]["Ni"],
        "allocation_bounds_per_kg_Ni": method.pop(
            "nickel_allocation_bounds_kg_cu_eq_per_kg"
        ),
    }
    ext["allocation_basis"] = (
        "Known shares use the full denominator. Lower and upper scores bound unassigned production independently for concentration and instability. Midpoint is a screening convention, not an observed allocation."
    )
    metal_cases = {"metal": quote(ni, 16.814, 1)}
    for name, change in [
        ("alternative Chinese output", dict(CHN=334531)),
        ("exclude Indonesian estimate", dict(IDN=0)),
    ]:
        w = {c: q for c, q in (metal | change).items() if q}
        alt = allocation({c: q / math.fsum(w.values()) for c, q in w.items()}, {}, risk)
        metal_cases[name] = dict(quote(alt, 16.814, 1), allocation=alt)
    metal_cf = update(
        "nickel, class 1",
        ni,
        metal_cases,
        "metal",
        "provisional",
        "12-country 2024 metal basket, 1,019,398 t. USD 16.814/kg Ni. The elemental Ni field now applies only to class 1 metal.",
        "Assays and Indonesian metal output are approximate. Count this metal once even when converted into sulfate.",
    )
    method["refining_factors_kg_cu_eq_per_kg_element"]["Ni"] = metal_cf

    ni_cases = cases(sulfate, 15.735, ni_fraction)
    ni_cases["metal price"] = quote(sulfate, 16.814, ni_fraction)
    china_only = allocation({"CHN": 0.6}, {"outside China": 0.4}, risk)
    ni_cases["unassign Indonesia and Japan"] = dict(
        quote(china_only, 15.735, ni_fraction), allocation=china_only
    )
    update(
        "nickel sulfate",
        sulfate,
        ni_cases,
        "midpoint",
        "conditional",
        "Direct sulfate coproduct only. Final chemicals proxy, 535,000 t Ni including 321,000 t in China after deducting plate conversion. China spot USD 15,735/t interpreted per contained Ni. Apply 58.693/154.749 once.",
        "158,130 t unallocated outside China. The chemical mix is broader than sulfate. Indonesian sales, Japanese assay, price basis, metal redissolution and secondary supply are uncertain. No additional factor on standalone sulfate production.",
    )
    co_cases = cases(co, 18.61, 0.38)
    co_cases["lower quote"] = quote(co, 16.27, 0.38)
    co_cases["upper quote"] = quote(co, 20.61, 0.38)
    prior = products["cobalt sulfate"]["sensitivity_cases"]
    for name in ("refined mix", "USGS refined mix"):
        co_cases[name] = prior[name]
    update(
        "cobalt sulfate",
        co,
        co_cases,
        "midpoint",
        "conditional",
        "IEA 2024 sulfate refining shares. Only NMC and NCA precursor inputs. Cobalt Institute figure 43, USD 18.61/kg contained Co times 0.38 kg Co/kg product.",
        "Regional splits are unresolved. Chart shares may include captive conversion. Recovered feed is not independently quantified. Price cases reflect China EXW chart extremes.",
    )
    products["gold"][
        "evidence_limitations"
    ] += " The LBMA 2024 origin survey does not identify unique country output for eligible primary and recycled supply. Opt-in only."
    method["version"] = "0.11"
    return method
