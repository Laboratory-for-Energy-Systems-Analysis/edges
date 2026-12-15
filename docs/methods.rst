
Available Methods
=================

This section describes the built-in LCIA methods available in `edges`, including their purpose, implementation, citation, minimal example, and a JSON schema excerpt showing how exchanges are matched.

Some built-in methods, such as the IBIF ``all pressures`` variants, mix
``biosphere-technosphere`` and ``technosphere-technosphere`` CF rows in one
method file. The standard ``EdgeLCIA`` workflow is unchanged for these methods;
``generate_cf_table()`` reports the contribution family via the
``supplier matrix`` and ``direction`` columns.

---

AWARE 2.0
---------

**Name**: `AWARE 2.0` (and variants)

**Impact Category**:

- ``("AWARE 2.0", "Country", "all", "yearly")``
- ``("AWARE 2.0", "Country", "irri", "yearly")``
- ``("AWARE 2.0", "Country", "non_irri", "yearly")``
- ``("AWARE 2.0", "Country", "unspecified", "yearly")``
- ``("AWARE 2.0 prospective", "Country", "all", "yearly")``
- ``("AWARE 2.0 prospective", "Country", "irri", "yearly")``
- ``("AWARE 2.0 prospective", "Country", "non_irri", "yearly")``
- ``("AWARE 2.0 prospective", "Country", "unspecified", "yearly")``

These four methods present different scopes:

- ``all``: applies consumption type-specific CFs depending on the agricultural, non-agrilcultural and unspecified nature of the consumer. Uses CPC codes.
- ``irri``: applies CFs considering that all consumers are agricultural activities. Uses CPC codes.
- ``non_irri``: applies CF considering that all consumers are non-agricultural activities. Uses CPC codes.
- ``unspecified``: applies CF to all consumers, without distinction based on consumption pattern. Does not use CPC codes.


**Description**: AWARE estimates water deprivation potential by measuring the availability of water after human and ecosystem needs are met.

**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("AWARE 2.0", "Country", "all", "yearly")
    )

    lcia.lci()

    # you can use .apply_strategies() since the strategies are listed in the LCIA JSON
    lcia.apply_strategies()
    # if not, use the following mapping methods:
    #lcia.map_exchanges() # finds direct matches
    #lcia.map_aggregate_locations() # finds matches for aggregate regions ("RER", "US" etc.)
    #lcia.map_dynamic_locations() # finds matches for dynamic regions ("RoW", "RoW", etc.)
    #lcia.map_contained_locations() # finds matches for contained regions ("CA" for "CA-QC" if factor of "CA-QC" is not available)
    #lcia.map_remaining_locations_to_global() # applies global factors to remaining locations
    lcia.evaluate_cfs()
    lcia.lcia()

**Sample CF JSON**:

.. code-block:: json

    {
      "supplier": {
        "name": "Water, lake",
        "categories": ["natural resource", "in water"],
        "matrix": "biosphere"
      },
      "consumer": {
        "location": "AM",
        "matrix": "technosphere",
        "classifications": {"CPC": ["01"]}
      },
      "value": 88.6,
      "weight": 799882000,
      "uncertainty": {
        "distribution": "discrete_empirical",
        "parameters": {
          "values": [84.5, 87.9],
          "weights": [0.031, 0.969]
        }
      }
    }

Here `"classifications": {"CPC": ["01"]}` ensures that this CF only applies
to agriclutural processes.

**Reference**:
Seitfudem, G., Berger, M., Schmied, H. M., & Boulay, A.-M. (2025).
The updated and improved method for water scarcity impact assessment in LCA, AWARE2.0.
Journal of Industrial Ecology, 1–17.
https://doi.org/10.1111/jiec.70023

Prospective AWARE 2.0
^^^^^^^^^^^^^^^^^^^^^

The prospective variants provide country-average annual CFs for ``SSP126``,
``SSP370``, and ``SSP585`` in five-year steps from 2019 to 2049. They use the
same four scopes as the static AWARE 2.0 methods; the ``all`` variant uses CPC
classification to distinguish agricultural and non-agricultural consumers.
Rows keep numeric ``value`` and ``weight`` fields for the baseline
``SSP126``/``2019`` case, while ``value_expression`` and
``weight_expression`` select the requested scenario/year during evaluation.
This keeps the files close to the static AWARE 2.0 structure while allowing
scenario-dependent country averages and aggregate fallback weights.
Because the prospective AWARE method files declare the supported interpolation
policy, requested years between five-year data points are linearly
interpolated. Requested years outside 2019-2049 use the closest available
endpoint by default. The method files document this policy with explicit
metadata:

.. code-block:: json

    {
      "interpolation": {
        "axis": "scenario_idx",
        "axis_type": "year",
        "method": "linear",
        "extrapolation": "nearest",
        "source_years": ["2019", "2024", "2029", "2034", "2039", "2044", "2049"]
      }
    }

Evaluate a specific scenario/year with:

.. code-block:: python

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("AWARE 2.0 prospective", "Country", "all", "yearly"),
        scenario="SSP585",
    )
    lcia.lci()
    lcia.apply_strategies()
    lcia.evaluate_cfs(scenario_idx="2049")
    lcia.lcia()

The prospective methods include country-level weights for aggregate fallback.
When ``use_distributions=True``, country/category CFs with basin geometry
coverage sample basin-specific CFs using basin weights allocated to countries
from the AWARE basin GeoPackage.

In deterministic mode, the exchange mapping can be performed once and the same
``EdgeLCIA`` object can be re-evaluated for each scenario/year pair. Years do
not need to be limited to the five-year source grid:

.. code-block:: python

    for scenario in ["SSP126", "SSP370", "SSP585"]:
        for year in ["2019", "2026", "2031", "2049", "2055"]:
            lcia.evaluate_cfs(scenario=scenario, scenario_idx=year)
            lcia.lcia()
            print(scenario, year, lcia.score)

For stochastic runs, pass ``use_distributions=True`` and ``iterations=...`` to
``EdgeLCIA``. Scenario/year-specific ``values_by_scenario`` and
``weights_by_scenario`` arrays are selected during ``evaluate_cfs``. The
prospective AWARE distributions include basin IDs, so intermediate years are
interpolated by aligning basin-specific values and weights before sampling.

---

GeoPolRisk
----------

``("GeoPolRisk", "paired", "2024")`` selects version 1.4 of the paired
method. The 2024 method uses 2022 trade observations. Domestic country
pairs have zero import exposure. For GLO to GLO, the aggregate strategy
averages each importer's summed supplier contributions using total imports
as weights. The method opts into this calculation through
``"global_aggregation": "importer_totals"``. The magnesite factor applies
only to the mineral. Magnesium metal has no paired factor.

``("GeoPolRisk", "production", "2024")`` selects the experimental
production method. It applies one global factor to listed kilogram outputs
of copper cathode, magnesium metal, metallurgical silicon, ferroniobium
with 66% Nb, cobalt, liquid aluminium, tin, lead, zinc, lithium carbonate, class 1
nickel, direct nickel sulfate, the separated oxides of Nd, Pr, Dy and Tb,
platinum, palladium, rhodium, iridium, ruthenium, indium, silver,
low-grade gallium, refined germanium, high-carbon ferromanganese and
ferrochromium, titanium sponge and manganese sulfate supplied to specific
NMC hydroxide processes. Version 0.11 also includes additional cathode
routes, cobalt sulfate at NMC and NCA precursor inputs, ferronickel,
ferrosilicon, cadmium and semiconductor-grade tellurium. It covers
domestic exchanges. The method uses 2024 producer
shares, political instability and prices, normalized to 2024 refined copper. The pooled
aluminium factor is applied only at primary liquid metal production to
avoid counting the same metal again in ingots. Check the reported bounds
for uncertainty in recycled production geography.

For compounds, the exchange factor is per kg of product. No additional
elemental conversion is needed. The method counts lithium carbonate
before conversion to hydroxide and class 1 nickel before conversion to
sulfate. Only nickel sulfate supplied directly by cobalt production gets
its own sulfate factor. Version 0.11 distinguishes class 1 metal from
the proxy for final nickel chemicals. The elemental Ni field now refers
to metal only. The previous pooled bounds moved to
``production_extensions["nickel_0_10"]["allocation_bounds_per_kg_Ni"]``.
Cobalt sulfate uses a separate 2024 sulfate refining mix. For both
sulfates the central CF is the midpoint of bounds for unallocated
production at the reference price. Mixed rare earth oxides remain uncovered.

Manganese sulfate is characterized only on inputs to the listed NMC
hydroxide processes, including allocated coproducts. The rule assumes
anhydrous inventory mass and infers battery grade from use. Titanium
sponge and ferroalloys are counted at production. Their factors do not
apply to downstream remelting, titanium pigment or other alloy grades.
Read the individual assumptions and product CFs with

.. code-block:: python

    products = lcia.method_metadata["product_factors"]["products"]
    sulfate = products["manganese sulfate"]
    print(sulfate["market"]["cf"], sulfate["sensitivity_range"])
    print(sulfate["basis"], sulfate["evidence_limitations"])

For versions 0.7 through 0.11, use the following metadata. Gold is
disabled by default. Research cases have no matching exchanges. Cadmium
is characterized before semiconductor purification. Tellurium uses a
bulk price proxy at the first metal output. CdTe receives no further CF.

.. code-block:: python

    extension = lcia.method_metadata["production_extensions"]
    cobalt = extension["products"]["cobalt sulfate"]
    print(cobalt["market"], cobalt["sensitivity_range"])
    print(extension["research_only"])

For platinum group metals, the central CF represents purchases of refined
metal, including recovery sold to other buyers. Each metal has a separate
sensitivity range at fixed prices. The cases describe alternative supply
allocations and carry no probabilities. To inspect the evidence for platinum
after loading the production method, use

.. code-block:: python

    pt = lcia.method_metadata["platinum_group_metals"]["metals"]["Pt"]
    print(pt["market"]["cf"], pt["sensitivity_range"])
    print(pt["evidence_confidence"], pt["evidence_limitations"])

For indium, silver, low-grade gallium and refined germanium, the
``additional_metals`` metadata includes the central case in each range.
Gallium compares production sources. Germanium varies the share of US
output sold to other buyers. Neither comparison covers all missing
production. Inventories with only germanium concentrate have no refined
germanium match. Inspect the individual assumptions with

.. code-block:: python

    ge = lcia.method_metadata["additional_metals"]["metals"]["Ge"]
    print(ge["products"], ge["market"], ge["evidence_limitations"])
    print(ge["range_basis"], ge["sensitivity_range"], ge["sensitivity_cases"])

Run these methods separately. They use different exposure definitions
and copper references. See the
`comparison and rebuild instructions <https://github.com/Laboratory-for-Energy-Systems-Analysis/edges/tree/main/dev/GeoPolRisk>`_
for coverage, data sources and limitations.

**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("GeoPolRisk", "paired", "2024")
    )

    lcia.lci()
    lcia.apply_strategies()
    lcia.evaluate_cfs()
    lcia.lcia()

**Reference**:  
Anish Koyamparambath, Philippe Loubet, Steven B. Young, Guido Sonnemann (2024)
Spatially and temporally differentiated characterization factors for supply risk of abiotic resources in life cycle assessment,
Resources, Conservation and Recycling,
https://doi.org/10.1016/j.resconrec.2024.107801.

---

Swiss Ecological Scarcity 2021 (UBP)
-------------------------------------

**Name**: ``Ecological Scarcity 2021_<category>_UBP.json``

The Swiss Ecological Scarcity method (also called the ecological scarcity
method, eco-factor method, or UBP method) expresses environmental pressures in
eco-points (``UBP``). The bundled implementation is generated from the reviewed
SimaPro 10.4 export of method version 1.06 and targets the elementary-flow and
transport-service vocabularies of ecoinvent cutoff 3.10 through 3.12. Ecoinvent
3.12 is the primary validation target.

The following methods are available. Each category and the total use ``UBP`` as
their result unit:

- ``("Ecological Scarcity 2021", "total", "UBP")``
- ``("Ecological Scarcity 2021", "Water resources, net balance", "UBP")``
- ``("Ecological Scarcity 2021", "Energy resources", "UBP")``
- ``("Ecological Scarcity 2021", "Mineral resources", "UBP")``
- ``("Ecological Scarcity 2021", "Land use", "UBP")``
- ``("Ecological Scarcity 2021", "Global warming", "UBP")``
- ``("Ecological Scarcity 2021", "Ozone layer depletion", "UBP")``
- ``("Ecological Scarcity 2021", "Main air pollutants and particulates", "UBP")``
- ``("Ecological Scarcity 2021", "Carcinogenic substances into air", "UBP")``
- ``("Ecological Scarcity 2021", "Heavy metals into air", "UBP")``
- ``("Ecological Scarcity 2021", "Water pollutants", "UBP")``
- ``("Ecological Scarcity 2021", "Persistent organic pollutants into water", "UBP")``
- ``("Ecological Scarcity 2021", "Heavy metals into water", "UBP")``
- ``("Ecological Scarcity 2021", "Pesticides into soil", "UBP")``
- ``("Ecological Scarcity 2021", "Heavy metals into soil", "UBP")``
- ``("Ecological Scarcity 2021", "Radioactive substances into air", "UBP")``
- ``("Ecological Scarcity 2021", "Radioactive substances into water", "UBP")``
- ``("Ecological Scarcity 2021", "Noise", "UBP")``
- ``("Ecological Scarcity 2021", "Waste, non radioactive", "UBP")``
- ``("Ecological Scarcity 2021", "Radioactive waste to deposit", "UBP")``
- ``("Ecological Scarcity 2021", "Biotic resources", "UBP")``

The ``total`` method is the sum of the 20 category methods using the weighting
set in the SimaPro export (all category weights are one). It is a mixed supplier
method: most rows characterize biosphere-to-technosphere exchanges, while Noise
characterizes technosphere-to-technosphere transport-service exchanges.

**Basic usage**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("ecoinvent-3.12-cutoff")
    activity = bw2data.Database("ecoinvent-3.12-cutoff").random()

    lcia = EdgeLCIA(
        demand={activity: 1},
        method=("Ecological Scarcity 2021", "total", "UBP"),
    )
    lcia.lci()
    lcia.apply_strategies()
    lcia.evaluate_cfs()
    lcia.lcia()

    print(lcia.score)
    print(lcia.score_by_matrix)  # biosphere and Noise/technosphere components
    table = lcia.generate_cf_table(include_unmatched=True)

A fully executed example is available as
:download:`the annotated Ecological Scarcity 2021 notebook
<../examples/various examples/example_Ecological_Scarcity_2021_UBP.ipynb>`.
It calculates all 20 category scores for an exact ecoinvent activity, checks
their sum against the total, audits exchange matching and the direct lorry
Noise factor, and produces a category-contribution figure.

Select a category tuple instead of ``total`` to calculate one indicator. For
example:

.. code-block:: python

    noise = EdgeLCIA(
        demand={activity: 1},
        method=("Ecological Scarcity 2021", "Noise", "UBP"),
    )
    noise.lci()
    noise.apply_strategies()
    noise.evaluate_cfs()
    noise.lcia()

Regionalized source rows are represented by consumer-location conditions. The
method declares the standard Edges fallback sequence: direct exchange mapping,
aggregate locations, dynamic locations, contained locations, and finally the
global fallback. Use ``generate_cf_table(include_unmatched=True)`` to inspect
both characterized and uncharacterized exchanges for a particular database.
Explicit zero-factor rows are retained because they override broader SimaPro
compartment or geography rules; removing them would incorrectly inherit a
non-zero factor in those contexts.

Noise
^^^^^

SimaPro models Noise using non-material inventory indicators measured in
``tkm``, ``personkm``, and ``km``. Ecoinvent represents the same services as
technosphere products with units ``ton kilometer``, ``person kilometer``, and
``kilometer``. The Noise method therefore targets leaf transport providers:

======================= ===================== ==============================
Transport family        Ecoinvent unit        Eco-factor
======================= ===================== ==============================
Aircraft freight        ton kilometer         40 UBP/tkm
Aircraft passenger      person kilometer      4 UBP/person-km
Rail freight            ton kilometer         4.8 UBP/tkm
Rail passenger          person kilometer      8 UBP/person-km
Passenger car           kilometer             23 UBP/vehicle-km
Lorry freight           ton kilometer         180 / payload UBP/tkm
======================= ===================== ==============================

The lorry source factor is 180 UBP per vehicle-kilometre. It is converted to
ecoinvent's tonne-kilometre service using the documented average payloads:
0.98 t (3.5--7.5 t class), 3.29 t (7.5--16 t), 5.79 t (16--32 t and the
28-metric-ton class), and 15.96 t (>32 t). Market, market-group, and aggregate
transport datasets that purchase a service from another provider in the same
family are excluded. This leaf-provider rule prevents double counting.

**Reference**:

BAFU (Hrsg.) 2021. *Ökofaktoren Schweiz 2021 gemäss der Methode der
ökologischen Knappheit*. Umwelt-Wissen Nr. 2121. Bundesamt für Umwelt, Bern.

---

ImpactWorld+ 2.1
----------------

**Name**: `ImpactWorld+ 2.1_<category>_<level>.json`

**Impact Categories**:

- ``("ImpactWorld+ 2.1", "Freshwater acidification", "damage")``
- ``("ImpactWorld+ 2.1", "Freshwater acidification", "midpoint")``
- ``("ImpactWorld+ 2.1", "Freshwater ecotoxicity, long term", "damage")``
- ``("ImpactWorld+ 2.1", "Freshwater ecotoxicity, long term", "midpoint")``
- ``("ImpactWorld+ 2.1", "Freshwater ecotoxicity, short term", "damage")``
- ``("ImpactWorld+ 2.1", "Freshwater ecotoxicity, short term", "midpoint")``
- ``("ImpactWorld+ 2.1", "Freshwater ecotoxicity", "damage")``
- ``("ImpactWorld+ 2.1", "Freshwater ecotoxicity", "midpoint")``
- ``("ImpactWorld+ 2.1", "Freshwater eutrophication", "damage")``
- ``("ImpactWorld+ 2.1", "Freshwater eutrophication", "midpoint")``
- ``("ImpactWorld+ 2.1", "Land occupation, biodiversity", "damage")``
- ``("ImpactWorld+ 2.1", "Land occupation, biodiversity", "midpoint")``
- ``("ImpactWorld+ 2.1", "Land transformation, biodiversity", "damage")``
- ``("ImpactWorld+ 2.1", "Land transformation, biodiversity", "midpoint")``
- ``("ImpactWorld+ 2.1", "Marine ecotoxicity, long term", "damage")``
- ``("ImpactWorld+ 2.1", "Marine ecotoxicity, long term", "midpoint")``
- ``("ImpactWorld+ 2.1", "Marine ecotoxicity, short term", "damage")``
- ``("ImpactWorld+ 2.1", "Marine ecotoxicity, short term", "midpoint")``
- ``("ImpactWorld+ 2.1", "Marine eutrophication", "damage")``
- ``("ImpactWorld+ 2.1", "Marine eutrophication", "midpoint")``
- ``("ImpactWorld+ 2.1", "Particulate matter formation", "damage")``
- ``("ImpactWorld+ 2.1", "Particulate matter formation", "midpoint")``
- ``("ImpactWorld+ 2.1", "Photochemical ozone formation, ecosystem quality", "damage")``
- ``("ImpactWorld+ 2.1", "Photochemical ozone formation, ecosystem quality", "midpoint")``
- ``("ImpactWorld+ 2.1", "Photochemical ozone formation, human health", "damage")``
- ``("ImpactWorld+ 2.1", "Photochemical ozone formation, human health", "midpoint")``
- ``("ImpactWorld+ 2.1", "Photochemical ozone formation", "damage")``
- ``("ImpactWorld+ 2.1", "Photochemical ozone formation", "midpoint")``
- ``("ImpactWorld+ 2.1", "Terrestrial acidification", "damage")``
- ``("ImpactWorld+ 2.1", "Terrestrial acidification", "midpoint")``
- ``("ImpactWorld+ 2.1", "Terrestrial ecotoxicity, long term", "damage")``
- ``("ImpactWorld+ 2.1", "Terrestrial ecotoxicity, long term", "midpoint")``
- ``("ImpactWorld+ 2.1", "Terrestrial ecotoxicity, short term", "damage")``
- ``("ImpactWorld+ 2.1", "Terrestrial ecotoxicity, short term", "midpoint")``
- ``("ImpactWorld+ 2.1", "Thermally polluted water", "damage")``
- ``("ImpactWorld+ 2.1", "Thermally polluted water", "midpoint")``
- ``("ImpactWorld+ 2.1", "Water availability, freshwater ecosystem", "damage")``
- ``("ImpactWorld+ 2.1", "Water availability, freshwater ecosystem", "midpoint")``
- ``("ImpactWorld+ 2.1", "Water availability, human health", "damage")``
- ``("ImpactWorld+ 2.1", "Water availability, human health", "midpoint")``
- ``("ImpactWorld+ 2.1", "Water availability, terrestrial ecosystem", "damage")``
- ``("ImpactWorld+ 2.1", "Water availability, terrestrial ecosystem", "midpoint")``
- ``("ImpactWorld+ 2.1", "Water scarcity", "damage")``
- ``("ImpactWorld+ 2.1", "Water scarcity", "midpoint")``



**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("ImpactWorld+ 2.1", "Freshwater acidification", "midpoint")
    )

    lcia.lci()
    # you can use .apply_strategies() since the strategies are listed in the LCIA JSON
    lcia.apply_strategies()
    # if not, use the following mapping methods:
    #lcia.map_exchanges()
    #lcia.map_aggregate_locations()
    #lcia.map_dynamic_locations()
    #lcia.map_contained_locations()
    #lcia.map_remaining_locations_to_global()
    lcia.evaluate_cfs()
    lcia.lcia()

**Sample CF JSON**:

.. code-block:: json

    {
      "supplier": {
        "name": "Ammonia",
        "categories": [
          "air"
        ],
        "matrix": "biosphere"
      },
      "consumer": {
        "location": "AD",
        "matrix": "technosphere"
      },
      "value": 0.1801410433590999
    }

**Reference**:  
Bulle, C., Margni, M., Patouillard, L. et al.
IMPACT World+: a globally regionalized life cycle impact assessment method.
Int J Life Cycle Assess 24, 1653–1674 (2019).
https://doi.org/10.1007/s11367-019-01583-0

---

SCP 1.0 (Surplus Cost Potential)
--------------------------------

**Name**: `SCP_1.0.json`

**Impact Category**: Fossil Fuel Resource Scarcity

**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("SCP", "1.0")
    )

    lcia.lci()
    lcia.map_exchanges()
    lcia.evaluate_cfs(parameters={"MCI_OIL": 0.5, "P_OIL": 400, "d": 0.03})
    lcia.lcia()

**Sample CF JSON**:

.. code-block:: json

    {
      "supplier": {
        "name": "Oil, crude",
        "categories": ["natural resource", "in ground"],
        "matrix": "biosphere"
      },
      "consumer": {
        "matrix": "technosphere"
      },
      "value": "(MCI_OIL * P_OIL / 5) / (1 + d)"
    }

**Reference**:  
Loosely adapted from:

Vieira, M.D.M., Huijbregts, M.A.J.
Comparing mineral and fossil surplus costs of renewable and non-renewable electricity production.
Int J Life Cycle Assess 23, 840–850 (2018).
https://doi.org/10.1007/s11367-017-1335-6

---

Parameterized GWP
-----------------

**Name**: `lcia_parameterized_gwp.json`

**Impact Category**: Global Warming Potential (Dynamic)

**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    # Define scenario parameters (e.g., atmospheric CO₂ concentration and time horizon)
    params = {
        "some scenario": {
             "co2ppm": {
                "2020": 410,
                "2050": 450,
                "2100": 500
             },
             "h": {
                "2020": 100,
                "2050": 100,
                "2100": 100
             }
        }
    }

    # Define an LCIA method name (the content will be taken from the JSON file)
    method = ('GWP', 'scenario-dependent', '100 years')

    lcia = EdgeLCIA(
        demand={act: 1},
        method=method,
        parameters=params,
        filepath="lcia_parameterized_gwp.json",
    )
    lcia.lci()
    lcia.map_exchanges()

    # Run scenarios efficiently
    results = []
    for idx in {"2020", "2050", "2100"}:
        lcia.evaluate_cfs(idx)
        lcia.lcia()
        df = lcia.generate_cf_table()

        scenario_result = {
            "scenario": idx,
            "co2ppm": params["some scenario"]["co2ppm"][idx],
            "score": lcia.score,
            "CF_table": df
        }
        results.append(scenario_result)

        print(f"Scenario (CO₂ {params['some scenario']['co2ppm'][idx]} ppm): Impact = {lcia.score}")

See also:

For deterministic regionalized methods, ``generate_cf_table(split_aggregate_consumers=True)``
can be used to replace weighted fallback consumer regions with country-specific
rows in the exported results table.

- examples/simple_parameterized_example_1.json

**Sample CF JSON**:

.. code-block:: json

    {
      "supplier": {
        "name": "Methane, fossil",
        "matrix": "biosphere",
        "operator": "contains"
      },
      "consumer": {
        "matrix": "technosphere"
      },
      "value": "GWP('CH4', H, C_CH4)"
    }

``GWP`` must be supplied as a trusted callable, for example via
``EdgeLCIA(..., allowed_functions={"GWP": GWP})``. Method expressions are
sandboxed to arithmetic, parameters, literals, and bare allowlisted function
calls; arbitrary Python syntax is not supported.

**Reference**:
IPCC AR6, 2021.
https://www.ipcc.ch/assessment-report/ar6/


---

GLAM 1.0 practitioner methods (V1.0.2024.10)
--------------------------------------------

The repository's ``dev/GLAM`` workflow converts the ecoinvent-compatible factors in the
`official GLAM package <https://www.lifecycleinitiative.org/wp-content/uploads/2024/10/V1.0.2024.10.zip>`_
into 32 curated practitioner JSON files bundled under ``edges/data`` and
195 optional native JSON files under ``dev/GLAM/methods_native``. Practitioner
methods are listed by ``get_available_methods()`` and loaded by method tuple.
Native files remain outside the installed package and are loaded by filepath.
Filenames use the same readable family/indicator/level convention as
``edges/data``, for example ``GLAM 1.0_Freshwater ecotoxicity_damage.json``.
Species, calculation approach, scenario and output-scale suffixes distinguish
variants where needed; the complete source release remains in JSON metadata.

The ``practitioner`` profile uses ``lciamethods_CF_GLAM``; the ``native`` profile
preserves the original model's ``lciamethods_CF`` variants, including additional
species groups, scenarios and assessment detail. Practitioner is the default
collection; native is retained separately for research use. Filter
``get_available_methods()`` on the ``"GLAM 1.0"`` family to select a bundled
indicator. Developers can also use ``results/GLAM/manifest.json`` to inspect
source variants. Profiles, scenarios, species groups, midpoint
indicators and damage indicators are separate alternatives; output units remain
those of the selected source indicator.

Mapping corrections resolve source identity inconsistencies for ammonia,
sulfur dioxide, nitric oxide and CFC-113. Nitrogen-oxide acidification factors
use ecoinvent's NO2-equivalent mass basis. Generic ``Sulfur oxides`` factors
are excluded because their mass basis is unspecified; explicit ``Sulfur dioxide``
factors are retained. Definitions without compatible biosphere names,
compartments or units are also excluded.

.. code-block:: python

    from edges import EdgeLCIA, get_available_methods

    methods = [m for m in get_available_methods() if m[0] == "GLAM 1.0"]
    lcia = EdgeLCIA(
        {activity: 1},
        method=("GLAM 1.0", "Terrestrial acidification", "damage"),
    )
    lcia.lci()
    lcia.apply_strategies()
    lcia.evaluate_cfs()
    lcia.lcia()


---

GLAM3 - Land use impacts on biodiversity
----------------------------------------

**Name**: `Land use impacts on biodiversity`

**Impact Category**:

- ``("GLAM3", "biodiversity", "occupation", "average", "amphibians")``
- ``("GLAM3", "biodiversity", "occupation", "average", "birds")``
- ``("GLAM3", "biodiversity", "occupation", "average", "eukaryota")``
- ``("GLAM3", "biodiversity", "occupation", "average", "mammals")``
- ``("GLAM3", "biodiversity", "occupation", "average", "plants")``
- ``("GLAM3", "biodiversity", "occupation", "average", "reptiles")``
- ``("GLAM3", "biodiversity", "transformation", "average", "amphibians")``
- ``("GLAM3", "biodiversity", "transformation", "average", "birds")``
- ``("GLAM3", "biodiversity", "transformation", "average", "eukaryota")``
- ``("GLAM3", "biodiversity", "transformation", "average", "mammals")``
- ``("GLAM3", "biodiversity", "transformation", "average", "plants")``
- ``("GLAM3", "biodiversity", "transformation", "average", "reptiles")``

These methods present different scopes:

* Occupation CFs (in PDF·m²⁻¹) quantify impacts per unit area and time of land occupation.
* Transformation CFs (in PDF·yr·m²⁻¹) quantify impacts per unit area transformed, accounting for regeneration time.
* CFs are provided as average, at country level, with ecoregion-specific CFs for sensitivity purpose, across five biome types.
* The CFs integrate land fragmentation (via the Equivalent Connected Area, ECA) and land use intensity—both drivers of biodiversity loss not jointly included in earlier models.
* CFs cannot be used to assess changes in fragmentation degree, as fragmentation is internally parameterized.
* The Eukaryota CFs represent an aggregated proxy combining plants and vertebrates (amphibians, birds, mammals, reptiles), each weighted equally. They thus serve as a generic biodiversity indicator for overall potential species loss across taxa.

**Description**:

This method, developed within the UNEP Life Cycle Initiative’s GLAM3 framework,
quantifies biodiversity impacts of land use and land-use change on species
richness using updated global data. It combines two major advancements:

1. inclusion of land use intensity and
2. explicit consideration of habitat fragmentation.

Characterization factors (CFs) were derived using a countryside species–area
relationship adjusted for fragmentation, with relative species loss calculated
separately for five species groups — plants, amphibians, birds, mammals, and reptiles.
Regional CFs were scaled to global species loss using extinction probabilities.

The resulting CFs represent potential, long-term losses in species richness
(accounting for extinction debt), expressed in potentially disappeared
fraction of species (PDF). They are available for both land occupation and land
transformation, enabling integration into LCA at multiple spatial scales.

**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("GLAM3", "biodiversity", "occupation", "average", "amphibians")
    )

    lcia.lci()

    # you can use .apply_strategies() since the strategies are listed in the LCIA JSON
    lcia.apply_strategies()
    # if not, use the following mapping methods:
    #lcia.map_exchanges() # finds direct matches
    #lcia.map_aggregate_locations() # finds matches for aggregate regions ("RER", "US" etc.)
    #lcia.map_dynamic_locations() # finds matches for dynamic regions ("RoW", "RoW", etc.)
    #lcia.map_contained_locations() # finds matches for contained regions ("CA" for "CA-QC" if factor of "CA-QC" is not available)
    #lcia.map_remaining_locations_to_global() # applies global factors to remaining locations
    lcia.evaluate_cfs()
    lcia.lcia()

**Sample CF JSON**:

.. code-block:: json

    {
      "supplier": {
        "name": "Occupation, annual crop, greenhouse",
        "categories": [
          "natural resource",
          "land"
        ],
        "matrix": "biosphere"
      },
      "consumer": {
        "location": "AF",
        "matrix": "technosphere"
      },
      "value": 2.99558005008489e-12,
      "weight": 643830.7383041249,
      "uncertainty": {
        "distribution": "discrete_empirical",
        "parameters": {
          "values": [
            7.79534374146956e-12,
            1.50524230465717e-11,
            3.80734278838771e-12,
            9.985618271115879e-12,
            9.985618271115879e-12,
            9.985618271115879e-12,
            9.985618271115879e-12,
            9.985618271115879e-12,
            9.985618271115879e-12,
            1.0017404981279698e-11,
            4.595297532330699e-12,
            1.6189133164701399e-12,
            3.52822420899683e-12,
            7.80635977979514e-13,
            1.0017404981279698e-11,
            1.60177437279945e-12
          ],
          "weights": [
            0.0002681212386553088,
            0.01986688334294251,
            0.005598136518128794,
            0.10351496842799959,
            0.04397028921970691,
            0.006936061677420315,
            0.0019971425916960298,
            0.007822246506266655,
            0.006322221724374011,
            0.021299462915867963,
            0.08460533036349488,
            0.05054301639029757,
            0.21687159321700622,
            0.0364686471004479,
            0.14403400105010292,
            0.24874318136298704
          ]
        }
      }
    }

**Reference**:
Scherer L, Rosa F, Sun Z, et al (2023)
Biodiversity Impact Assessment Considering Land Use Intensities and Fragmentation.
Environ Sci Technol https://doi.org/10.1021/acs.est.3c04191

---

IBIF v2 - Biodiversity intactness
---------------------------------

**Name**: `IBIF biodiversity`

**Impact Categories**:

- ``("IBIF", "biodiversity", "CO2", "overall")``
- ``("IBIF", "biodiversity", "CO2", "plants")``
- ``("IBIF", "biodiversity", "CO2", "vertebrates")``
- ``("IBIF", "biodiversity", "NH3", "overall")``
- ``("IBIF", "biodiversity", "NH3", "plants")``
- ``("IBIF", "biodiversity", "NOx", "overall")``
- ``("IBIF", "biodiversity", "NOx", "plants")``
- ``("IBIF", "biodiversity", "LU", "overall")``
- ``("IBIF", "biodiversity", "LU", "plants")``
- ``("IBIF", "biodiversity", "LU", "vertebrates")``
- ``("IBIF", "biodiversity", "roads", "overall")``
- ``("IBIF", "biodiversity", "roads", "vertebrates")``
- ``("IBIF", "biodiversity", "all pressures", "overall")``
- ``("IBIF", "biodiversity", "all pressures", "plants")``
- ``("IBIF", "biodiversity", "all pressures", "vertebrates")``

These methods present different scopes:

* ``CO2``, ``NH3``, and ``NOx`` are biosphere-to-technosphere emission methods.
* ``LU`` is a biosphere-to-technosphere land occupation method.
* ``roads`` is a technosphere-to-technosphere method targeting road
  infrastructure suppliers with unit ``meter-year``.
* ``all pressures`` combines the relevant pressure families into one built-in
  method. ``overall`` and ``vertebrates`` now include road pressure rows,
  while ``plants`` remains biosphere-only because the source IBIF release does
  not provide a road CF column for plants.

**Description**:

IBIF v2 provides country-level biodiversity-intactness factors derived from the
GLOBIO 4 model and expressed in mean species abundance (MSA) loss space.
Depending on the pressure family, the built-in ``edges`` methods characterize
inventory emissions, land occupation, or road infrastructure. The dedicated
``roads`` methods convert published road-length CFs from per-kilometer to
per-meter so they can match ecoinvent ``meter-year`` road infrastructure
suppliers. The mixed ``all pressures`` methods combine emissions, land use, and
roads in one JSON file.

**Usage Example**:

.. code-block:: python

    import bw2data
    from edges import EdgeLCIA

    bw2data.projects.set_current("some project")
    act = bw2data.Database("some db").random()

    lcia = EdgeLCIA(
        demand={act: 1},
        method=("IBIF", "biodiversity", "all pressures", "overall")
    )

    lcia.lci()
    lcia.apply_strategies()
    lcia.evaluate_cfs()
    lcia.lcia()

    df = lcia.generate_cf_table(split_aggregate_consumers=True)
    print(df[["supplier matrix", "direction", "amount", "CF", "impact"]].head())

**Sample CF JSON**:

.. code-block:: json

    {
      "supplier": {
        "name": "road",
        "operator": "contains",
        "excludes": ["market", "maintenance", "treatment"],
        "unit": "meter-year",
        "location": "AF",
        "matrix": "technosphere"
      },
      "consumer": {
        "matrix": "technosphere"
      },
      "value": 0.000392,
      "weight": 17152234636.8715
    }

This sample row comes from ``("IBIF", "biodiversity", "roads", "overall")``.
The corresponding ``all pressures`` methods append these road rows to the
emission and land occupation CF rows already present in the biosphere side of
the method.

**Reference**:
Schipper, A. M., et al. (2025)
Intactness-Based Biodiversity Impact Factors (IBIF), version 2.
Scientific Data.
https://doi.org/10.1038/s41597-025-05946-1
