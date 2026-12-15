# GeoPolRisk in Edges

This workflow builds two independent methods from versioned inputs. It needs no
inventory database, scenario model, credentials or network access. The paired
method estimates import exposure. The experimental production method describes
exposure to the world producer mix for 38 reference products. Run them
separately. Adding their scores would count overlapping supply chains twice.

## Rebuild and validate

From the repository root, with Edges, openpyxl and pytest installed, run

```sh
python dev/GeoPolRisk/build_paired.py
python dev/GeoPolRisk/candidates/calculate.py
python dev/GeoPolRisk/candidates/reconcile.py
python dev/GeoPolRisk/build_production.py
python -m pytest -q tests/test_geopolrisk.py tests/test_domestic_pairs.py
git diff -- edges/data/GeoPolRisk* dev/GeoPolRisk/global_checks.csv
```

The scripts overwrite the two packaged JSON files and the calculated controls.
The paired notebook calls the same builder. The tests run the Edges strategy
stack and LCIA matrix calculation on synthetic one-kilogram links. They check
all 50 traded resources against the independent workbook means, a bilateral
pair, domestic and wildcard behavior, the production factors and exclusions.

## What changed in the paired method

The [GeoPolRisk equations](https://geopolrisk-py.readthedocs.io/en/latest/background.html)
describe the exposure of a buyer. The published method identifier contains
2024. The source [workbook](results_nonbilateral.xlsx) uses 2022 observations
for this release. Its SHA-256 is
`9e2ba38a907aa14c01fdd653d9a5221c911f2d4995260d375b403e576e9a1c6b`.

1. For importer i and supplier j the workbook contribution is
   `CFij = HHI × CountryPrice_i × SpecificImports_ij / (TotalImports_i + NationalProduction_i) / 0.409412948`.
   Specific Imports is the risk numerator in these data. It already appears
   in the CF. The reference is the [OECD copper average for 2017–2021](https://github.com/akoyamp/geopolrisk-py/blob/9de8da0c6b83e62cda4b5925a250b568a9239765/src/geopolrisk/assessment/core.py#L172-L195).
2. All 5,917 importer totals across the 52 resources reconcile to sums of the
   37,099 supplier contributions, both for risk and for normalized CF. In
   every subtotal the Specific Imports field repeats the last supplier's
   value. For example, one gold subtotal has 40.383 in that field against
   21,012.102 total imports. The builder takes Total Imports for the subtotal
   weight. The workbook stays unchanged.
3. Version 1.3 resolved GLO to country pairs and averaged individual
   contributions using their Specific Imports weights. This weighted the
   supplier term again. The geographical candidate pool and the 0.01% share
   cutoff also dropped observations. The stale subtotal weights were a
   separate problem for fallbacks using GLO rows.
4. In version 1.4 the method opts into `global_aggregation = importer_totals`.
   For GLO to GLO the aggregate strategy uses only GLO-to-importer totals
   and calculates `sum_i(TotalImports_i × sum_j CFij) / sum_i TotalImports_i`.
   This is an explicit choice of exposure for a typical kg of reported
   imports. It is sensitive to re-exports. All mapped importers count, even
   small ones with high unit values. No direct GLO-to-GLO row is stored.
   Other methods keep their usual geographical aggregation and cutoff.

[Locations](locations.json) freeze the ISO2 mapping. Previously `Other Asia, nes`
and `Unknown` were mapped to GLO, creating ambiguous matches. Their supplier
contributions remain inside the importer totals. They have no individual
location rules. The unmapped buyer is excluded from the runtime mean.
[Global controls](global_checks.csv) show both the mapped mean and the mean
including that reporter. They also give each HS basket and importer count.

[Selectors](selectors.json) retain the curated product mapping and the six
fixed defaults from 1.3. Coking coal and diatomite still lack selectors.
Magnesite (HS 251910) now targets the mineral alone. **Magnesium metal is
uncharacterized in the paired method.** A zero matrix entry for an unmatched
product does not establish zero risk. The common lithium exclusions apply
also to CN–HK, which had a shorter list. All 34,122 mapped bilateral numeric
CFs and their weights are preserved. The 301 duplicate matching groups are
gone. Direct country pairs retain the source's contribution semantics.
Domestic country pairs remain zero. Regional, residual and missing-country
fallbacks still use the general Edges strategies and may respond to changes
in the eligible rows. This is not a reconstruction of conditional risks for
individual shipments.

## Comparing the two questions

Values below are kg Cu-eq per kg of the selected product. The [1.3 baseline](paired_1_3_baseline.csv)
records synthetic GLO links evaluated with the method from Edges commit
`8b7d97daff6e9fe87c2fce22d6d6a1e0602c150c`. Its JSON SHA-256 is
`07be09be6d3eef46bd6d7ad07b28c801e8c16c62b81e6f34fe5c0edc5a10f241`.
Join it to the controls by resource. The Magnesite row in the baseline
describes the erroneous magnesium link.

| Product or trade basket | Paired 1.3 | Paired 1.4 | Production 2024 |
|---|---:|---:|---:|
| Gold, mixed trade codes | 14.3936 | 18.5517 | — |
| Magnesium metal | 0.05734 | — | 1.06643 |
| Magnesite | — | 0.02909 | — |
| Metallurgical silicon | 11.85781 | 11.85781 | 1.35545 |
| Tantalum trade basket | 15.4978 | 57.2212 | — |
| Ferroniobium, 66% Nb | 13.0838 | 27.2513 | 11.2620 |
| Copper concentrate | 0.06482 | 0.32658 | — |
| Copper cathode | — | — | 1.00000 |

* **Gold** combines HS 261690 and 710812. The mapped import-weighted
  country unit price is USD 303.07/kg of mixed material. The [2024 metal
  price](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=94)
  of USD 2,388/troy oz is roughly USD 76,776/kg. A change of weighting cannot
  resolve this mass-basis mismatch. [Refinery receipts](https://cdn.lbma.org.uk/downloads/CoO/LBMA-CoO-Data-Download_2018_2024.xlsx)
  combine regional blocks and remelted material. A refined factor would
  require assumptions about country splits and marketable secondary output.
* **Magnesium** pairs previously used an ore price near USD 0.058/kg.
  The new separate series uses primary metal at USD 2.85/kg.
* **Silicon** is one of six geographical defaults. No trade average produced
  11.85781. Its original derivation is unresolved. Use the documented
  production alternative for metallurgical silicon only.
* **Tantalum** HS 810310 in the historical classification combines material
  forms. A powder-specific factor needs refinery output and price data for
  the grade. Export shares alone would count trading hubs as producers.
* **Other metals** need the same product checks. For example, the paired
  nickel, silver, tin and zinc codes cover ores or concentrates. The rare
  earth basket cannot distinguish Nd, Pr, Dy and Tb. The paired method
  retains the historical mappings pending product-specific validation.
  Country-specific CFs cannot be derived from a global production mix alone.

## Production method 0.11

[Version 0.11](VERSIONS.md#011--nickel-metal-and-battery-sulfates) separates
class 1 nickel from direct sulfate and uses a sulfate-specific geography
for cobalt. Unresolved shares enter allocation bounds. Use the product
CFs from the exchanges for inventory calculations.

[Versions 0.7–0.10](VERSIONS.md) extend the 0.6 baseline below with
additional cathode routes, cobalt sulfate for batteries, ferronickel,
ferrosilicon, cadmium and tellurium. The default includes 29 elements.
Gold remains optional. See the version notes for excluded products and
the commands to reproduce earlier methods.

### Common basis through version 0.6

[Country inputs](production_2024.csv) give tonnes of contained element,
normalized political instability, source and allocation. Rows marked
`fixed` give direct or adjusted tonnes. For lead and zinc, `Europe` and
`other` give relative weights within separate pools. Aluminium has
separate regional and country files. Each product has one exposure across
all locations, including domestic links. Check the exact kilogram outputs
in [the builder](build_production.py) before comparing inventories.

For each element normalize allocated tonnes to shares s. Compute
`index = sum(s²) × sum(s × instability) × product price` and divide by the
refined copper index of 1.135431545839 USD/kg. This models a buyer sourcing
in proportion to production with no domestic offset. Its copper reference
differs from the paired method by a factor of 2.77. Values from the two
methods should never be spliced into one score.

* Instability uses the 2024 Normalized column from the [GeoPolRisk-py WGI
  data](https://github.com/akoyamp/geopolrisk-py/blob/9de8da0c6b83e62cda4b5925a250b568a9239765/src/geopolrisk/lib/wgi.db)
  based on [World Bank governance indicators](https://www.worldbank.org/en/publication/worldwide-governance-indicators).
  Database SHA-256 is `6c1a212bc52b832ace147a6237d849e75ca4397ea09923823547e41e02f17b4f`.
* Copper uses 42 countries and 27,600,209 t of refinery output. Sum the
  [USGS 2024 yearbook](https://doi.org/10.5066/P1KEQASH) primary including
  leach and secondary records once. Add [US primary and secondary](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=76)
  of 882,000 and 39,000 t. Exclude Chilean sulfate and direct scrap melt.
  DRC data proxy exports. Use [World Bank copper](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Pink-Sheet-December-2026.pdf#page=2)
  at USD 9.142/kg.
* [Magnesium](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=126)
  uses seven primary smelter countries, 1,084,000 t and USD 2,850/t on the
  European free market. Secondary recovery in alloys is excluded.
* [Silicon](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=174)
  uses the silicon metal column only, 5,445,000 t from 12 named countries.
  The US is withheld and 42,000 t are unallocated. Use the US quotation of
  170.34 cents/lb contained Si and nominal metal mass. Exclude ferrosilicon
  and purified grades.
* Ferroniobium uses 81,090 t contained Nb in Brazil, Canada and Russia
  from yearbook IDs 2075, 2925 and 13935. Exclude Brazil's corresponding
  gross row. The [US trade unit value, note 5](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=138)
  is USD 26 per kg of alloy. The factor is 17.06363 per kg of Nb or
  11.26200 per kg of the specified alloy. Apply the assay only once.

### Five additional metal outputs

These values are kg Cu-eq per kg of the listed product. Only the exact
supplier name, reference product and kilogram unit together trigger a rule.
For example, primary zinc production can deliver zinc, lead or cobalt.
A kilogram of each output receives only its own factor. Waste inputs,
markets, salts, oxides, concentrates and alloys receive none of these five
factors. An unmatched output indicates missing coverage.

| Reference product | CF | Production basis | USD/kg |
|---|---:|---|---:|
| cobalt | 7.93121 | 213,849 t Co in 14 countries | 26.10273 |
| aluminium, primary, liquid | 0.32971 | Midpoint of pooled supply bounds over 113.683 Mt | 2.419 |
| tin | 4.66848 | 362,938 t in 17 countries | 30.066 |
| lead | 0.17870 | 13,013,000 t in 73 countries | 2.069 |
| zinc | 0.31714 | 13,545,000 t in 28 countries | 2.776 |

For Al, Sn, Pb and Zn use 2024 annual [World Bank prices](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Pink-Sheet-December-2026.pdf#page=2).
All five estimates aim to cover primary and recovered output. Some sources
include internal returns and others omit secondary routes. No separate
scrap increment or recycling credit is applied.

**Cobalt.** Start with [BGS refined cobalt](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf#page=26),
table 37. Add Mexico (300 t) and South Africa (500 t) from the
[USGS yearbook](https://doi.org/10.5066/P1KEQASH), records 10625 and 15235.
BGS flags Chinese output reported in Belgium. Assume the difference
between Belgium's 1,000 t and USGS record 1410 (600 t) belongs to China.
That transfer preserves the total. Convert the [LME cash price](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=74)
of USD 11.84/lb using 0.45359237 kg/lb. The geography includes cobalt in
compounds, a proxy for the metal output. It cannot isolate internal
conversion or recovered material. Metal recovered from battery treatment
matches when its reference product is cobalt.

**Aluminium.** Use the 2024 [IAI regional production and recycling series](https://alucycle.international-aluminium.org/public/regional/data/scenario-base_2025_June/tooltip.csv)
in tonnes, excluding alloy additions. The [regional totals](aluminium_regions_2024.csv)
cover 73.009 Mt primary and 40.674 Mt recycled, including new and old scrap.
Use [IAI group membership](https://international-aluminium.org/wp-content/uploads/2023/02/MFA-Regions-2.xlsx)
and [country data](aluminium_countries_2024.csv) from the USGS yearbook
and [US summary](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=44).
Scale primary output to each region's total. Hold selected recycled amounts
as floors, excluding ambiguous alloy or product rows for Cyprus, Saudi
Arabia and Serbia. China and Japan each have a single country in their
group, so their regional totals fully determine their output. Zeroes
indicate no fixed amount. About 15.822 Mt of recycled output remain
unassigned across countries.

For each region, minimize concentration by filling the smallest country
totals first. Maximize it by assigning the residual to the largest producer.
Separately bound political exposure with the region's minimum and maximum
instability. In the open-ended Non Producers group allow instability from
zero to one and omit the residual's contribution to the lower concentration
bound. Combine the lower and upper terms separately. These are outer
limits, since the extremes need not occur together. The JSON records
**0.29949–0.35993** and uses the midpoint. This is a broad supply proxy
for primary liquid aluminium. It does not estimate primary-only risk.
The liquid output captures supply to both ingots and continuously cast
slabs once. Secondary cast and wrought alloys lack a matched metal-content
basis and remain outside the selectors.

**Tin.** Start with [BGS smelter production](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf#page=82),
table 141. Remove Singapore's apparent duplicate of [Malaysia's 16,291 t](https://links.sgx.com/FileOpen/MSC%20Annual%20Report%202024%20-%20Part%201.ashx?App=Announcement&FileID=843735#page=21)
and the broad US recovery estimate of 10,300 t. Replace China with
[194,000 t including secondary refining](https://www.internationaltin.org/global-tin-production-falls-in-2024-on-supply-disruptions/)
and Indonesia with [49,905 t reported by PT Timah from CRU](https://timah.com/userfiles/post/26050569F95D61CC86B.pdf#page=252).
Normalize to the included country sum, about 2.2% below the international total.

**Lead and zinc.** Use the preliminary ILZSG 2024 refined metal controls
for [lead](https://www.ilzsg.org/wp-content/uploads/3.PRESS%20RELEASES/20250224_ILZSG%20February%202024%20Press%20Release%20Pb.pdf#page=2)
and [zinc](https://www.ilzsg.org/wp-content/uploads/3.PRESS%20RELEASES/20250224_ILZSG%20February%202024%20Press%20Release%20Zn.pdf#page=2).
Hold named producers fixed, including China at 5.277 Mt Pb and 6.620 Mt
Zn. Also fix USGS estimates for North Korea and US zinc. Allocate Europe's
1.823 Mt Pb and 2.122 Mt Zn by the relative country amounts from BGS
[lead](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf#page=52)
and [slab zinc](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf#page=88)
tables 81 and 154. Allocate the remaining world tonnage among other
countries by their BGS weights, including Russia and Türkiye where reported.
The resulting totals match by construction. Secondary output coverage and
ownership remain uncertain.

### Lithium, nickel and magnet oxides

Version 0.3 introduced six elements and eight distinct reference products.
The table below uses version 0.11 factors.
The method JSON stores the six elemental values in
`refining_factors_kg_cu_eq_per_kg_element` for auditing. Edges multiplies
inventory kg by the **product CF** in each exchange. The builder already
accounts for the element fraction. Applying the fraction again would
underestimate exposure.

| Element | CF per kg element | Matched reference product | CF per kg product |
|---|---:|---|---:|
| Li | 18.01117 | lithium carbonate or lithium carbonate, battery grade | 3.38343 |
| Ni | 1.10910 | nickel, class 1 | 1.10910 |
| Ni | 3.24028 | nickel sulfate from cobalt production | 1.22897 |
| Nd | 26.01461 | neodymium oxide | 22.30493 |
| Pr | 26.94787 | praseodymium oxide | 22.30493 |
| Dy | 135.03861 | dysprosium oxide | 117.66193 |
| Tb | 437.24810 | terbium oxide | 371.75676 |

All CFs are in kg Cu-eq per kg on the indicated basis. [Refining inputs](refining_2024.csv)
use tonnes of the named lithium compound, contained Ni for both nickel
routes and tonnes of mixed oxide for NdPr. [Monthly Chinese observations](magnet_oxides_china_2024.csv)
give oxide tonnes by feed and include the source links. Use the same
instability value across routes in a country. Pool their contained
tonnages before computing concentration. Use [CIAAW nominal atomic weights](https://ciaaw.org/abridged-atomic-weights.htm)
for stoichiometric conversions.

**Lithium.** Count the first refined chemical. Combine [Chinese carbonate](https://news.smm.cn/news/103128113)
of 680,000 t, already including recycled material, with 321,000 t of
[direct hydroxide](https://news.smm.cn/news/KGRK64YYYYKYRLJPRQBLGNYMO5BO4EJS4KRGZJQ)
after deducting 33,000 t from carbonate conversion. Use the [USGS yearbook](https://doi.org/10.5066/P1KEQASH)
for Argentine and Chilean carbonate and Australian hydroxide, and
[YLB](https://www.ylb.gob.bo/wp-content/uploads/2026/04/Presentation-RPCI_2026_03.pdf#page=12)
for Bolivian carbonate. Exclude Chilean hydroxide to avoid likely overlap.
The five countries account for 243,374 t Li using Li₂CO₃ (13.88/73.888)
and assumed LiOH·H₂O (6.94/41.962). Apply the [Chinese carbonate price](https://pubs.usgs.gov/myb/vol3/2024/myb3-2024-china.pdf#page=6)
of USD 12.50/kg after converting to contained Li.

The inventory rules cover finished carbonate from brine, spodumene and
battery recovery. Both observed hydroxide routes consume carbonate.
Precipitation, washing, conversion to hydroxide and subsequent production
of metal or other salts receive no additional factor. A standalone direct
hydroxide process without an upstream carbonate link remains uncovered.

**Nickel.** The 11 USGS refinery rows exclude a contradictory gross-weight
entry for Cyprus. Add an estimated 43,000 t Indonesian metal based on
[Xinhu](https://finance.sina.com.cn/money/future/fmnews/2025-01-03/doc-inecryri1773617.shtml)
and [Mysteel](https://nie.mysteel.com/a/25010715/645CFC00ED89961D.html).
The total is 1,019,398 t. For chemicals deduct 127,000 t used for plate
from 448,000 t Ni in Chinese sulfate. The [IEA share of 60%](https://www.iea.org/files/ef5e9b70-3374-4caa-ba9d-19c72253bfc4/GlobalCriticalMineralsOutlook2025.pdf#page=135)
implies 535,000 t Ni in global final chemicals. Assign 38,622 t to
[Indonesia](https://api.tbpnickel.com/storage/images/Media/Galeri/Media%20Kit/Harita%20Nickel%20Overview_ENG_091025_Low_compressed.pdf#page=21).
For Japan multiply [78,400 t of reported sulfate](https://www.smm.co.jp/en/ir/event/teleconference/pdf/2024/250509_telephone_E.pdf)
by [22% Ni](https://www.smm.co.jp/en/business/refining/products/nickelsu/).
This assay applies only to that production series.

Of the combined 1,554,398 t Ni, 158,130 t are unassigned outside China.
For the lower limit, keep the full denominator and omit residual contributions.
For the upper limit, add the residual to the largest other producer for
concentration and independently allow maximum instability for the residual.
At [USD 16.814/kg Ni](https://thedocs.worldbank.org/en/doc/74e8be41ceb20fa0da750cda2f6b9e4e-0050012026/related/CMO-Pink-Sheet-December-2026.pdf#page=2)
this gives **1.29272–1.82628**. Versions through 0.10 used this midpoint for metal and the direct
sulfate coproduct. Version 0.11 uses the separate factors in the table.

The nickel sulfate output from cobalt production is treated as anhydrous
NiSO₄ (58.693/154.749). Standalone nickel sulfate production consumes
class 1 nickel and nickel carbonate consumes sulfate, so both conversions
are excluded. Matte, nickel-bearing steel and concentrates remain outside this method.
Version 0.7 adds a separate gross alloy factor for ferronickel.

**Magnet oxides.** The 12 monthly surveys report 95,046.5 t Chinese NdPr
oxide, 2,909.8 t Dy₂O₃ and 704.95 t Tb₄O₇. These totals already include
33,259.5, 930 and 249.35 t from recycled feed, respectively.
For NdPr add [6,197 t in Malaysia](https://company-announcements.afr.com/asx/lyc/029c3bc3-d453-11ef-9c59-5247db1a7877.pdf#page=4)
and [1,294 t in the US](https://investors.mpmaterials.com/investor-news/news-details/2025/MP-Materials-Reports-Fourth-Quarter-and-Full-Year-2024-Results/default.aspx).
These are identified producers. Global coverage is incomplete. A uniform
[75/25 oxide split](https://mpmaterials.com/product/ndpr-oxide) cancels
from each country's share. The [2024 oxide prices](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=156)
are both USD 56/kg, so Nd and Pr have equal oxide factors. Their elemental
factors differ because neodymium oxide contains 85.74% Nd on the inventory
basis and nominal Pr₆O₁₁ contains 82.77% Pr.

For Dy and Tb assume [99% Chinese production](https://uploads.benchmarkminerals.com/x/ca2f96bc34/benchmark-rare-earths-price-assessment-methodology-late-july-2025.pdf#page=21)
for each oxide including secondary material. This share is provisional.
Use the midpoints of the concentration and instability ranges separately
for the unallocated 1%. With China share c and remainder r the inputs are
`HHI = c² + r²/2` and `instability = c × China instability + r/2`.
The surveyed tonnes establish the Chinese output but cancel from this
fixed-share calculation. [USGS oxide prices](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=158)
are USD 257/kg Dy₂O₃ and USD 812/kg Tb₄O₇. Only separated oxides match.
Mixed oxides, downstream metals and magnets receive no additional factor.

### Platinum group metals

Version 0.4 adds 13 exact supplier and metal output pairs. The central
factors represent a buyer of saleable refined metal in 2024. They cover
primary sales plus estimated recovery sold to other buyers. Material
returned to its owner falls outside this supply definition. Edges can
identify products but cannot infer ownership from an inventory link.
Check whether recovery represents sales before applying these factors to
a system with closed-loop refining.

| Metal | Central CF | Supply sensitivity | Cases | Main source of uncertainty |
|---|---:|---:|---:|---|
| Platinum | 6,340.90 | 6,306.24–7,046.53 | 10 | Gross refinery weights include unresolved toll and return flows |
| Palladium | 3,131.96 | 2,935.16–3,488.35 | 10 | Incomplete geography and a large allocated residual |
| Rhodium | 25,595.72 | 25,286.85–27,257.07 | 14 | Countries finishing recovered automotive metal |
| Iridium | 58,102.26 | 44,573.93–67,129.57 | 7 | Undisclosed finishing split and uncertain open-loop recovery |
| Ruthenium | 6,149.76 | 5,131.75–6,360.29 | 11 | Residual allocation to South Africa and possible stock releases |

All values are kg Cu-eq/kg metal. The range is the minimum and maximum
across the listed supply cases at a fixed 2024 price. It excludes price
tests, mine-only estimates and hypothetical owner returns. No probability
distribution is assigned. The qualitative evidence ratings reflect
coverage and reliance on allocation assumptions. Only the market CF
enters LCIA. Scenarios remain available as method metadata.

After loading the production method, inspect an element and the assumption
behind either endpoint with the following code.

```python
pgms = lcia.method_metadata["platinum_group_metals"]
ir = pgms["metals"]["Ir"]
limits = ir["sensitivity_range"]
print(pgms["unit"], ir["market"]["cf"], limits["low"], limits["high"])
print(ir["evidence_confidence"], ir["evidence_limitations"])
print(ir["sensitivity_cases"][limits["low_case"]]["assumption"])
```

The [country allocations](pgm_2024.csv) are reconstructed kilograms of
contained metal. The [case register](pgm_cases_2024.csv) gives the total
mass and defining assumption for every scenario. The builder checks
country totals against the register, then recalculates concentration
and weighted instability from each complete country mix. The [USGS
Engelhard prices](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=148)
are USD 960.70, 994.90, 4,660.44, 4,810.40 and 451.02 per troy ounce for
Pt, Pd, Rh, Ir and Ru, respectively. Divide by 0.0311034768 kg per troy
ounce and use the same refined copper reference as the other elements.

[Johnson Matthey's 2024 balances](https://matthey.com/documents/161599/509428/pgm-market-report-26.pdf/a2d115af-bf7c-f589-29e9-6beacf8a4452#page=27)
set the market totals below. One thousand troy ounces (koz) equal
31.1034768 kg. Sales, refinery output and stock movements can differ.

* **Pt and Pd.** Combine 5,824 and 6,928 koz of primary sales with 1,399
  and 2,921 koz of secondary sales, respectively. Keep [USGS refinery
  amounts](https://doi.org/10.5066/P1KEQASH) for South Africa, Russia,
  Norway, Finland and primary Japanese metal. Allocate the remaining
  59,803 kg Pt and 121,698 kg Pd proportionally across Japanese recovery,
  German and Swiss gross output, US recovery and Chinese recycling.
  Published refinery coverage for Pd falls 19.2% short of market supply.
  The analogous Pt subtotal is close, but reporting boundaries differ.
  The low cases transfer one quarter of each residual to the UK and
  Belgium. The high cases use the lower [Heraeus and SFA supply totals](https://www.heraeus-precious-metals.com/dam/jcr%3A6bd43a1c-db5f-4c5f-b0f1-bc04c029fe88/the-platinum-standard-2026-en.2026-05-20-11-08-35.pdf#page=28).
* **Rh.** Use 729 koz primary and 292 koz open-loop automotive recovery.
  Scale SFA automotive recovery weights to the secondary total. Allocate
  North America to the US and divide Western Europe among Germany, the
  UK and Belgium. Retain Japan and China and divide the rest between
  India and South Korea. The low case sends US recovery to Belgium.
  The high case uses the USGS South African estimate of 19,000 kg.
* **Ir and Ru.** Use 237 and 1,125 koz primary sales. Assume negligible
  open-loop supply in the central cases given [uncertain ownership of
  recycled output](https://matthey.com/documents/161599/3147297/JM_Circularity_Whitepaper.pdf#page=12).
  For both metals the low case uses [Heraeus and SFA estimates](https://www.heraeus-precious-metals.com/dam/jcr%3Ae2b6e23d-21cb-4ea5-9c40-3e0d88f1c5c2/whitepaper-pgm-recycling-for-hydrogen-heraeus-2026-04.pdf#page=3)
  and assigns possible open-loop supply to Japan. For Ir the high case
  halves the German transfer. For Ru it transfers only Northam's estimated
  own-feed share.

For Rh, Ir and Ru, route Zimbabwean feed to South Africa and assign
[Northam's calendar-year refined output](https://senspdf.jse.co.za/documents/2025/JSE/ISSE/NPHE/Interim_25.pdf#page=68)
to Germany. This transfers approximately 2,441, 934 and 3,713 kg,
respectively. The actual division between finishing locations is unknown.
For Ir hold 340 kg in Russia. For Ru hold 200 kg in Russia and 150 kg
in the US. Allocate the residual to South Africa.

The reference product distinguishes different metal outputs of a shared
activity. All five match the group refinery. Pt, Pd and Rh also match
the high-palladium mine operation's metal outputs and catalyst treatment.
Pd additionally matches electronics scrap recovery. Ir matches the
explicit economic-allocation proxy. Markets, ores, compounds, waste
inputs and other products of these activities receive no PGM factor.

### Indium, silver, gallium and germanium

Version 0.5 adds 17 exact supplier and product pairs. The
[country inputs](additional_metals_2024.csv) give kg of metal and 2024
political instability. The [case controls](additional_metals_cases_2024.csv)
give totals and assumptions. Only the central case sets exchange factors.
The ranges compare three allocations per metal at fixed prices, including
the central case. They carry no probabilities and do not cover price risk.

| Metal | Central kg Cu-eq/kg | Range | What changes |
|---|---:|---:|---|
| Indium | 76.82 | 71.07–90.53 | Country estimates and Korean secondary coverage |
| Silver | 75.99 | 53.78–128.92 | Refinery destinations and Chinese production |
| Low-grade gallium | 100.69 | 98.18–100.69 | Source of production statistics |
| Refined germanium | 834.63 | 834.63–892.36 | US output available for resale |

Indium and silver retain their previously selected comparisons. Gallium
and germanium previously had point estimates only. Their exploratory
ranges test specific assumptions and can understate total uncertainty.
Evidence ratings are qualitative judgments. Use the unrounded values to
distinguish the two USGS gallium cases.

```python
metals = lcia.method_metadata["additional_metals"]["metals"]
for symbol, metal in metals.items():
    print(symbol, metal["products"], metal["market"])
    print(metal["evidence_confidence"], metal["evidence_limitations"])
    print(metal["range_basis"], metal["sensitivity_range"])
    print(metal["sensitivity_cases"])
```

**Indium.** Use 1,194 t from seven countries at the Rotterdam price of
USD 311/kg for 99.99% metal. Keep 883 t of Chinese combined output from
the [USGS country data](https://doi.org/10.5066/P1KEQASH). Replace the
Korean primary estimate of 80 t with the 180 t
[USGS summary](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-indium.pdf)
estimate. Exclude Belgian intermediate hydroxide. The alternatives use
the summary without Belgium (1,072 t) or the country data with Korean
primary production alone (1,094 t). Japanese recycled consumption cannot
establish extra supply. Returns of used indium tin oxide targets to their
owners remain uncertain.

**Silver.** Use the [LBMA 2024 price](https://www.lbma.org.uk/articles/lbma-annual-precious-metals-forecast-survey-2024-winners-announced)
of USD 28.27/troy oz. From the [LBMA Silver 2024 sheet](https://cdn.lbma.org.uk/downloads/CoO/LBMA-CoO-Data-Download_2018_2024.xlsx),
exclude grandfathered stocks and split receipts by refinery destination.
Scale 14,561.04 t of mine receipts to 25,618 t and 18,884.83 t of remaining
receipts to 6,048 t separately, then sum by country. The
[World Silver Survey, Appendix 1](https://www.silverinstitute.org/wp-content/uploads/2026/04/World-Silver-Survey-2026.pdf#page=67)
provides the two supply totals. Exclude official sales. The 24 destinations
include proxies for regional aggregates using USGS refinery weights and an
equal split of the European residual across Belgium, Finland, France,
Italy, Spain, Sweden and the UK. The low case scales all eligible receipts
together. The high case holds [Chinese production](https://news.metal.com/newscontent/IDC6CHAENTAFSSTIAY4DAWPIG4GKC3OVHHZICSQ-smm-analysis-silver-prices-skyrocket-to-record-high-2024-production-peaks-at-17681-mt)
at 17,681.045 t and allocates the balance by other gross receipt shares.
Receipts include intermediates and remelting. Reporting periods vary
and recovery sold to other buyers cannot be isolated.

**Gallium.** Use 848 t of [primary low-purity metal](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=87)
and [USD 220/kg for 99.99% metal](https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-gallium.pdf).
Compare the USGS country data (851 t) and
[BGS production](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf#page=34)
(769 t). Grade and processing coverage may differ. Secondary supply and
captive upgrading are unresolved. Count the low-grade output from Bayer
liquor once. Exclude high-grade conversion and gallium chloride.

**Germanium.** Use the [BGS metal subtotal](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf#page=34)
of 212 t at the [USGS European price](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=92)
of USD 1,991/kg for at least 99.999% metal. Hold China at 200 t and
Russia at 5 t. Include all 7 t of US output in the central case, then
test 3.5 t and zero because secondary material may return to its owner.
These are assumed resale shares. Missing production in Belgium, Canada,
Germany, Japan and Ukraine could reduce estimated concentration.

**Inventory boundary.** Match kilogram outputs of `indium` and `silver`,
including listed recovery routes, and the named CLIC producers of
`indium, refined`, `silver, refined` and `germanium, refined`. Exclude
markets and downstream activities that already consume one kg of the
same refined product. The germanium rule requires `germanium production
and refining`. Inventories containing only concentrate have a coverage
gap. A zero contribution in those inventories cannot establish zero risk.

### Manganese, chromium and titanium

Version 0.6 includes 27 elements. The [product cases](candidates/README.md)
provide prices, country evidence and sensitivity assumptions. The builder
recomputes the five selected CFs from the case prices and shares and checks
the product-mass conversion. The other candidate products are excluded.

| Entry point | kg Cu-eq per kg product | Selected comparisons |
|---|---:|---:|
| High-carbon ferromanganese, 74.5% Mn | 0.11019 | 0.10952–0.11303 |
| Manganese sulfate to NMC hydroxide | 0.38725 | 0.37435–0.40142 |
| High-carbon ferrochromium, 55% Cr | 0.33550 | 0.33399–0.33550 |
| High-carbon ferrochromium, 68% Cr | 0.41480 | 0.41294–0.41480 |
| Titanium sponge | 2.89953 | 2.87995–2.91212 |

The sulfate rule matches the last supply step into the listed NMC111,
532, 622, 811 and 955 hydroxide activities. It also covers sodium sulfate
coproduct allocations of the same processes. The sulfate can come through
a market or directly from a listed producer. A producer-to-market link
receives no sulfate factor. This prevents duplication and leaves agricultural
uses outside the battery proxy. The conversion assumes anhydrous inventory
mass. Do not use it with hydrated or solution mass.

Ferroalloys and sponge are matched at their first specified production
step. Chromium shares pool alloy grades. The narrow chromium comparisons
do not measure uncertainty in grade-specific geography. Do not transfer
the sponge CF to titanium dioxide. See `method_metadata["product_factors"]["products"]`
for central and alternative cases, element fractions and evidence limits.
[Additional research](candidates/EVIDENCE.md) covers gold, caustic soda,
pigment, magnesium oxide, holmium and tantalum without activating CFs.

### Further extensions

For future additions require a defined saleable product, country quantities
with identified gaps, a price on the same mass basis, a reproducible copper
reference, and positive and negative matching tests. Keep alternative
allocations experimental when the data cannot identify producer countries.
