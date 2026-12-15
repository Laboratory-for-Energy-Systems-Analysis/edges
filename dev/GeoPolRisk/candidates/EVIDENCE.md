# Evidence for products outside production 0.6

The following calculations are research tests. No rule in production 0.6
applies them. Run `python dev/GeoPolRisk/candidates/reconcile.py` from the
Edges root. All input quantities are for 2024 except the two explicitly
labelled Indian fiscal-year tests. [Prices and normalization](README.md)
are the same as in the initial screen.

## Gold

[Country pools](gold_pools.csv) and [results](gold_tests.csv) separate
primary production and secondary recovery. In each test an observed or
assumed country amount replaces its prior allocation. Only the balance
is redistributed. All tests preserve 3,650.4 t primary and 1,365.3 t
recycled supply. This prevents adding refinery throughput to mine output.

| Successive change | kg Cu-eq/kg gold |
|---|---:|
| Earlier China anchor, 534.106 t primary | 3,649.70 |
| Also set US primary to 180 t | 3,655.48 |
| Include all 89 t of reported US scrap recovery in the US allocation | 3,577.75 |
| Assume 265 t of Chinese old scrap is refined domestically | 3,448.86 |
| Assume 330 t of Russian mined gold is refined domestically | 3,307.90 |
| Also allocate 30 t of recovered metal to Russia | 3,299.72 |

The [USGS US refinery series](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-gold.pdf)
includes new and old scrap. Some new scrap may return to its owner.
The [LBMA comparison with Metals Focus](https://www.lbma.org.uk/publications/lbma-country-of-origin-analysis-report-2026/2-gold)
identifies a gap in Russian reporting and distinguishes Chinese scrap
origins from material received by refiners. The domestic-routing cases
are assumptions. The 30 t Russian secondary observation comes from the
[USGS country series](https://doi.org/10.5066/P1KEQASH), record 14000.

The [receipt table](gold_receipts_t.csv) uses the seven refinery destination
blocks in the [LBMA Gold 2024 sheet](https://cdn.lbma.org.uk/downloads/CoO/LBMA-CoO-Data-Download_2018_2024.xlsx)
plus its totals. Sum only origin subtotal rows 4, 28, 53, 61, 68, 104, 112
and 118, in tonnes. Assign ASM and LSM to primary production and use the
remaining non-stock receipts as weights for recovery. Regional blocks
remain equally divided among assumed destinations.

A cross-check shows why these tests cannot narrow the earlier **3,293–5,865**
allocation range. Equal weights assign South Africa 89.4 t, while
[Rand Refinery, p. 39](https://www.randrefinery.com/wp-content/uploads/2025/04/Rand-Refinery-2024-Integrated-Annual-Report_redacted.pdf#page=39)
reports 234 t of gold throughput. Throughput may include reprocessing.
[Eurostat 24412040](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=24412040)
also combines unwrought and semi-manufactured gold. Neither observation
identifies first sales. Keep 3,649.70 as a screening reference only.

## Sodium hydroxide

[Updated bounds](caustic_bounds.csv) use 17 country observations totalling
55.340 Mt. Located coverage rises from 47.7–53.4% to **58.3–65.3%**. The
two world totals and dry-mass price are [documented here](README.md#sodium-chemicals).

| World output | Located share | Conditional bounds, kg Cu-eq/kg dry NaOH |
|---|---:|---:|
| 84.8 Mt | 65.3% | 0.02853–0.08178 |
| 95.0 Mt | 58.3% | 0.02029–0.08542 |

* [China's statistical bulletin](https://www.stats.gov.cn/sj/zxfb/202502/t20250228_1958817.html)
  explicitly reports 43.657 Mt on a 100% basis. Keep the higher precision
  of the USGS country figure, 43.6571 Mt. Keep Egypt and Russia from
  that series.
* [Japan Soda Industry Association](https://jsia.gr.jp/statistics/statistics_01.html)
  gives 3,565,897 t at 97% for calendar 2024. Use 3,458,920.09 t dry.
  [Brazil's Abiclor figures](https://www.industrianews.com.br/2025/05/producao-nacional-de-cloro-cresce-4-mas-pressao-das-importacoes-persiste/)
  give 1.208 Mt. Treat this as dry equivalent provisionally.
* [Eurostat aqueous NaOH](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=20132527)
  reports actual production in kg NaOH. The [12 positive national observations](caustic_eu_2024.csv)
  account for 5.526733 Mt of the 6.939184 Mt EU total. Replace Romania's
  broader figure. Keep the unallocated EU balance of 1.412451 Mt separate.
  Exclude the separate solid product to avoid counting evaporation twice.
  [PRODCOM total production](https://ec.europa.eu/eurostat/documents/120432/19597181/Quick%2Bguide%2Bon%2Baccessing%2BPRODCOM%2Bdata%2BDS-059359.pdf/81375d8e-97f7-0976-f18c-1e5dd32150a5)
  includes captive production.
* Two sensitivities use India. Weight [government reporting-plant data](https://chemicals.gov.in/sites/default/files/inline-files/Glance-2025_1.pdf#page=151)
  for 2023–24 and 2024–25 by 25% and 75% assuming uniform months, or use
  [AMAI's 5.020 Mt](https://ama-india.org/industry-data/caustic-soda/)
  in 2024–25. Neither is an observed calendar-year total.

The lower calculation retains known shares only, without renormalizing.
For the upper calculation add the squared unallocated EU and non-EU shares
separately to HHI and add both shares to weighted instability. These are
outer bounds conditional on distinct missing countries, compatible country
definitions, a common price and the stated world totals. Coverage of the US,
captive use and solution concentrations remain important uncertainties.

## Other product checks

| Product | What the data establish | Why the method leaves it uncovered |
|---|---|---|
| Titanium dioxide | [Chinese production](https://disc.static.szse.cn/disc/disk03/finalpage/2025-04-24/3236f0b5-a171-441f-9729-08f30bb8844c.PDF#page=12) was 4.76 Mt with 663 kt from the chloride route. [EU titanium oxides](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=20121150) and [pigments with at least 80% TiO2](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=20122415) give 200 and 314 kt respectively. | Combining oxide and downstream pigment can duplicate material. Many countries are confidential. Global capacity is unsuitable for country output shares. |
| Magnesium oxide | [EU fused magnesia and other MgO](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=08992915) totals 245.9 kt, with only France disclosing positive output. [USGS](https://pubs.usgs.gov/periodicals/mcs2025/mcs2025-magnesium-compounds.pdf) distinguishes several magnesia grades and sources. | The grade mix, calcination route and country prices remain unresolved. Mine magnesite and magnesium metal factors have different boundaries. |
| Holmium oxide | [EU heavy rare earth metals](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=20132311) are pooled. [Experimental magnet compositions](https://www.mdpi.com/2312-7481/11/4/32) support the possibility of percent-level Ho additions. | Metal group totals cannot identify oxide separation. The China-only test of 31.31 kg Cu-eq/kg oxide remains illustrative. |
| Capacitor-grade tantalum | [Eurostat](https://ec.europa.eu/eurostat/api/comext/dissemination/statistics/1.0/data/DS-059359?lang=en&time=2024&product=24453020) combines unwrought tantalum, sintered forms and powder. [Manufacturer disclosures](https://static.cninfo.com.cn/finalpage/2026-01-07/1224922043.PDF#page=151) cover multiple products and processing stages. | No verified country distribution and matched annual price for capacitor-grade powder. Ore, mixed exports and generic metal do not establish either quantity. |
