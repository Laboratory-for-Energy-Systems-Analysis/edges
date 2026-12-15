# GeoPolRisk production 2024 · versions 0.7–0.10

The bundled production method defaults to **0.10**. It has 186 rules for
38 distinct products and 29 elements. All 117 rules from 0.6 retain their
original values and order. The method has no paired fallback. Do not sum
the two methods. The scope excludes steel and bulk inorganic chemicals.

## Reproduce a version

Run from the Edges repository root. These are method versions, independent
of the Python package version. Each build uses local inputs only.

```sh
for v in 0.6 0.7 0.8 0.9 0.10
do
  python dev/GeoPolRisk/build_production.py --version "$v" --output "/tmp/production-$v.json"
done
cmp /tmp/production-0.10.json edges/data/GeoPolRisk_production_2024.json
python dev/GeoPolRisk/build_production.py --version 0.8 --gold-proxy --output /tmp/production-gold.json
python -m pytest -q tests/test_geopolrisk.py
```

Pass the resulting file path to EdgeLCIA as the method. The usual tuple
`("GeoPolRisk", "production", "2024")` selects the default. Restore the
bundled copy by running the builder without arguments. A historical or
gold-enabled build requires a different destination. Version 0.6 SHA-256
is `12987cabb09b401fbafa540eee7769048ff5cd9588f74af2e3160f5bfca4c705`.

[Milestone definitions](milestones.py) provide the weights, conversions,
exact selectors and limitations. All calculations follow the [same copper
basis](README.md#common-basis-through-version-06). For country shares s,
2024 [instability](candidates/instability_2024.csv) w and USD per kg of
product p, the CF is `sum(s²) × sum(s × w) × p / 1.135431545839`.
Amounts in a case are proportional weights. A contained-element price is
multiplied by the stated mass fraction once. Apply the finished CF directly
to kg of reference product.

In `method_metadata["production_extensions"]`, inspect `products` for the
active flag, confidence, limitations and sensitivity cases. A range spans
the listed alternatives. It is not a confidence interval. The separate
`research_only` and `research_cases` entries never produce matching rules.

| Since | Product | kg Cu-eq/kg | Tested range | Evidence |
|---|---|---:|---:|---|
| 0.7 | Further cathode routes | 1 | fixed | Reference |
| 0.7 | Cobalt sulfate to battery precursors | 2.14874 | 1.87856–2.37966 | Conditional |
| 0.7 | Conventional ferronickel | 0.30894 | 0.29908–0.41556 | Provisional |
| 0.8 | Gold, optional only | 3,655.48 | 3,292.86–5,864.67 | Low |
| 0.9 | Ferrosilicon | 0.50630 | 0.33753–0.52596 | Provisional |
| 0.10 | Cadmium | 0.35571 | 0.35217–0.39848 | Moderate |
| 0.10 | Semiconductor-grade tellurium | 24.49907 | 22.46499–24.49907 | Bulk proxy |

## 0.7 · 182 default rules

**Cathode.** The original [refined copper reference](README.md#common-basis-through-version-06)
already pools primary and secondary supply. Eleven more exact cathode
outputs cover scrap electrorefining, copper cake, electronics, batteries,
cable and coproducts from Co, Au, PGMs and Zn. Exclude alloy manufacture,
scrap inputs, markets and non-cathode outputs from the same activities.

**Cobalt sulfate.** Use the anhydrous inventory convention of 0.38 kg Co/kg.
In [Cobalt Institute figure 43](https://www.cobaltinstitute.org/wp-content/uploads/2025/05/Cobalt-Market-Report-2024.pdf#page=54)
the EXW China sulfate series is priced per tonne of contained Co.
The approximate daily mean gives USD 18.61/kg Co. The chart extremes
give USD 16.27 and 20.61. The chart is a price proxy. To reproduce
the digitization with PyMuPDF and NumPy, use the report with SHA-256
`aa3af159ef09e4d05294380151c7df997773a5cb8b6ce06f801c861a125787db`.
The horizontal axis spans January to January. Hold the first and last
observations constant to the respective endpoints.

```python
import numpy as np
import pymupdf

doc = pymupdf.open("Cobalt-Market-Report-2024.pdf")
drawings = doc[53].get_drawings()
line = drawings[8]["items"]
x, y = np.array([list(i[1]) for i in line] + [list(line[-1][-1])]).T
ticks = sorted(i[1].y for i in drawings[6]["items"] if i[2].x < 90)
scale = np.polyfit(ticks[:5], [35000, 30000, 25000, 20000, 15000], 1)
days = np.linspace(93.898, 504.5, 366, endpoint=False)
price = np.polyval(scale, np.interp(days, x, y)) / 1000
print(price.mean(), price.min(), price.max())
```

Reuse the [refined Co mix](production_2024.csv) of 213,849 t and test
219,297 t from the [USGS country tables](https://doi.org/10.5066/P1KEQASH).
Both cover more than sulfate. The [IEA processing evidence](https://iea.blob.core.windows.net/assets/ef5e9b70-3374-4caa-ba9d-19c72253bfc4/GlobalCriticalMineralsOutlook2025.pdf#page=148)
does not resolve a complete sulfate-only distribution, especially for
integrated processing. Count only listed market or producer inputs to NMC
and NCA hydroxide processes, including allocated sodium sulfate outputs.
The supplier-to-market step and sulfate used to produce metal receive zero.

**Ferronickel.** Use gross FeNi tonnes in the USGS country tables. Exclude
separate contained Ni records, explicit Chinese and Indonesian nickel pig
iron, Austria's mixed alloy and 371 t in Kosovo without a matched score.
The [2024 export figures for HS 720260](https://wits.worldbank.org/trade/comtrade/en/country/ALL/year/2024/tradeflow/Exports/partner/WLD/product/720260)
give USD (580,583,470 + 542,146,630) for (173,748,000 + 151,520,000) kg
in Brazil and Colombia. Use the pooled unit value for price only. Test each
price, omission of estimated Korean output and substitutions from [BGS](https://nora.nerc.ac.uk/id/eprint/541620/1/WMP_2020%20to%202024.pdf).
Keep Brazil on gross mass in both. Country differences in assay remain.

## 0.8 · 182 default rules, 191 with gold

**Gold.** The [refinery pool reconciliation](candidates/EVIDENCE.md#gold)
holds global primary and recovered supply at 3,650.4 and 1,365.3 t.
Use the US primary case with 180 t in the US and 534.106 t in China,
at [USD 2,388 per troy ounce](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=94)
divided by 0.0311034768 kg. Nine exact refined outputs are available
on request. Receipts may include owner returns, remelting and repeated
processing. This uncertainty justifies keeping the allocation optional.

**Tantalum, Mo and Sb.** [The powder evidence](candidates/EVIDENCE.md)
combines multiple grades. A [tantalite price](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026.pdf#page=190)
cannot price capacitor powder. No Ta factor is assigned. The remaining
cases below are isolated diagnostics per kg of product.

* Mo metal combines [Chinese powder](https://www.chinakunyu.cn/newsinfo/7949929.html)
  of 22,400 t, 750 t Japanese metal from USGS and an inferred 762 t of
  [Molymet sales](https://molymet.com/wp-content/uploads/2025/01/Press-Release-2024-ENG.pdf#page=14)
  assigned to Germany. USD 48 million per 1.68 million lb implies
  USD 62.99/kg. Halving Chinese merchant volume moves the CF from 25.41
  to 22.26. Internal use and missing producers preclude a central value.
* For MoO₃, [Molymet feed](https://molymet.com/wp-content/uploads/2025/04/160425-Annual-Report-Molymet-2024_V2-1_compressed.pdf#page=169)
  covers Chile, Mexico and Belgium. Add [US Langeloth roasting](https://www.centerragold.com/investor-news/news-details/2025/Centerra-Gold-Reports-Fourth-Quarter-and-Full-Year-2024-Results-and-2025-Outlook-Strong-Cash-Flow-from-Operating-Activities-and-625-Million-in-Cash-and-Cash-Equivalents-02-20-2025/default.aspx)
  excluding tolling. Multiply [USD 47.72/kg Mo](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-molybdenum.pdf)
  by 0.66656478 for nominal oxide or 0.57 for technical grade. CFs are
  5.51 and 4.71. Roaster inputs cannot establish merchant oxide outputs.
* USGS gives metal-only Sb rows for China and Japan at 182,000 and
  3,800 t. Exclude Bolivia's combined oxide and metal row and antimonial
  lead. At [USD 10.24/lb](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026.pdf#page=46)
  this two-country screen yields 10.03. The geography is incomplete.

## 0.9 · 183 default rules

**Ferrosilicon.** Use 13 named country quantities of contained Si from
[USGS, pp. 174–175](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026.pdf#page=174).
The 75% quote of 131.96 cents/lb Si implies USD 2.182/kg alloy.
Test 50% Si at constant per-Si price. Also compare 19 gross alloy rows
from USGS country tables plus India and Norway converted at 75%.
US output is withheld and the generic inventory has no explicit assay.

**MgO and TiO₂.** [Grade and production audit](candidates/EVIDENCE.md).
Greece's 86,000 t of caustic-calcined material and Israel's 31,609 t
of magnesia in USGS cannot identify a common MgO grade and price.
For TiO₂, compare China's 4.76 Mt across routes with [US pigment output
of 940 kt and USD 3.17/kg](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026.pdf#page=200).
The two-country diagnostic gives 1.07. Exclude pooled upstream oxide
and downstream pigment, confidential output and capacity from the default.

## 0.10 · 186 default rules

**Cadmium and tellurium.** The [USGS refinery table](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-cadmium.pdf)
includes Canadian secondary supply. Use USD 4.12/kg, test the BGS
allocation and omit Canada separately. Count primary and coproduct Cd
before semiconductor purification. The USGS country tables give 931.232 t
of refined Te in six countries. Exclude Swedish concentrate, US copper
telluride and South African slimes. The adjusted BGS comparison has 938 t.
[European and US Te quotes](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-tellurium.pdf)
give USD 81.54 and 74.77/kg. Use the European bulk price at the first
metal output from cement. The semiconductor premium is unknown. Both
elements reach shared CdTe through upstream inputs. Do not apply another
factor to refined semiconductor Cd, CdTe or a downstream PV component.

**Separated oxides.** Single-country China tests use quoted oxide prices
directly. [Ho](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-rare-earths-heavy.pdf),
[Ce and La](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-rare-earths_ver.1.2.pdf)
and [Y](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-yttrium.pdf)
use USD 67, 1.21, 0.97 and 6/kg respectively. The last three prices
refer to at least 99.5%, 99.5% and 99.999% purity. No global separation
split at the applicable grade was established. Do not transfer the oxide
cases to metal, mixed oxide or downstream magnets.

**Zirconium.** [USGS zircon prices and ore quantities](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026.pdf#page=218)
refer to mineral concentrates. No common CF is justified for zirconia,
tetrachloride and nuclear-grade sponge. No such rule is active.
