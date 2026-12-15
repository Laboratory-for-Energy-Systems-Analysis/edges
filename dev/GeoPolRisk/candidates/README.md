# Production CF candidates for 2024

Production 0.6 uses the two manganese routes, two ferrochromium grades
and titanium sponge. Gold, sodium chemicals and holmium remain research
cases. See [the follow-up evidence](EVIDENCE.md) for updated tests. Run
`python dev/GeoPolRisk/candidates/calculate.py` from the Edges root to
rebuild [the cases](cases.csv), [normalized country shares](shares.csv)
and [partial coverage bounds](partial_coverage.csv) offline. The method builder reads the frozen cases, shares and instability
scores. The LCIA engine needs only the packaged JSON.

Each calculation uses the [production builder](../build_production.py)
and its raw copper reference (1.135431545839 USD/kg), with the
[2024 instability scores](instability_2024.csv) from the
[pinned GeoPolRisk database](https://github.com/akoyamp/geopolrisk-py/blob/9de8da0c6b83e62cda4b5925a250b568a9239765/src/geopolrisk/lib/wgi.db).
The formula is HHI times share-weighted instability times USD/kg divided
by the copper reference. Use the product column directly for kg of a
supplier output. Use the elemental column only if mass has already been
converted. Comparisons test particular assumptions. They have no probability
interpretation. Currency conversion uses the [Federal Reserve 2024
average](https://www.federalreserve.gov/datadownload/Preview.aspx?preview=H10%2FH10%2FRXI_N.A.CH&rel=H10)
of 7.1957 CNY/USD.

| Product | kg Cu-eq/kg product | Cases | Recommendation |
|---|---:|---:|---|
| High-carbon ferromanganese, 74.5% Mn | 0.11019 | 0.10952–0.11303 | Candidate for the specified alloy |
| Titanium sponge | 2.89953 | 2.87995–2.91212 | Candidate at sponge production only |
| Manganese sulfate, anhydrous mass, NMC precursor use | 0.38725 | 0.37435–0.40142 | Conditional on grade and hydration |
| High-carbon ferrochromium, 68% Cr | 0.41480 | 0.41294–0.41480 | Pooled grade proxy |
| High-carbon ferrochromium, 55% Cr | 0.33550 | 0.33399–0.33550 | Pooled grade proxy |
| Gold | 3,649.70 | 3,292.86–5,864.67 | Provisional refinery allocation |
| Holmium oxide | 31.31 | China-only test | No central CF |

## Manganese

[IMnI, p. 21](https://www.manganese.org/sites/default/files/2024-12/AR_2024-EN-lighter.pdf#page=21)
estimates 3.9 Mt high-carbon alloy. Named producers account for 94%.
Divide the remaining 6% equally among Australia, Vietnam and South Africa
or allocate all to each in turn. Average the 12 monthly 2024 table 1
observations in the [USGS manganese surveys](https://www.usgs.gov/centers/national-minerals-information-center/manganese-statistics-and-information)
for 76% alloy. The [US warehouse quote](https://d9-wret.s3.us-west-2.amazonaws.com/assets/palladium/production/s3fs-public/media/files/mis-202412-manga.pdf#page=3)
averages USD 1,390.3125 per long ton of contained Mn. The 74.5% conversion
applies once. The price differential between grades is unknown. Avoid
scoring downstream Mn metal again when it consumes this alloy.

For battery-grade sulfate, [IEA, pp. 182–183](https://www.iea.org/files/ef5e9b70-3374-4caa-ba9d-19c72253bfc4/GlobalCriticalMineralsOutlook2025.pdf#page=183)
assigns 95% to China. Vary Belgium's share of the remaining 5% from zero to
all with the balance in Japan. Use the midpoint of [SMM's 2024 averages](https://news.metal.com/newscontent/FJPGLWZF4RI4X7WIBEAOEGOXIJMPXUAEUBGE5KY-smm-analysis-2024-china-high-purity-manganese-sulphate-market-price-review)
of CNY 5,740.41 and 6,037.40/t and test both ends. The
[quote specification](https://www-old.metal.com/Manganese/202208300001)
uses a minimum of 32% Mn. Divide by 0.32 for contained Mn. Multiply by
0.36384227 only for anhydrous MnSO4. For 32% material use the elemental
factor times 0.32. Actual assay, local tax basis, regional price differences
and recycled feed remain uncertain. NMC hydroxide manufacture is a use
proxy. A generic sulfate supplier also serves non-battery demand.

## Chromium and titanium

Scale [USGS 2024 country data](https://doi.org/10.5066/P1KEQASH)
within the six [ICDA regions reported by OECD, p. 15](https://one.oecd.org/document/DSTI/SC%282025%2915/FINAL/en/pdf#page=15).
Normalize the rounded 100.01% sum. Compare the 16 country quantities alone.
Use the [USGS ferrochromium price](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-chromium.pdf)
of USD 1.76/lb of chromium. Both estimates pool grades and assume the
same average chromium content across producers. The small difference
only tests regional calibration. Carbon grade, country assays, captive
use and charge chrome remain sources of uncertainty. Exclude chromium
metal, oxides and direct stainless scrap.

Use six disclosed [USGS titanium sponge quantities and the USD 13.30/kg
US import value](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-titanium.pdf)
for 2024. The 379.3 kt subtotal excludes undisclosed US output. Compare
country chapters with India retained and [industry table 3](https://www.chinamet.cn/gtft/article/doi/10.7513/j.issn.1004-7638.2025.03.001).
Downstream remelted titanium and direct scrap have different boundaries.
The [4.76 Mt of Chinese titanium dioxide](https://pubs.usgs.gov/myb/vol3/2024/myb3-2024-china.pdf#page=8)
is pigment evidence. The international capacity table cannot supply
matched country output. Never transfer the sponge CF to pigment.

## Gold and holmium

The [gold allocations](gold_2024.csv) are scenarios for refinery
destinations. Scale [LBMA Gold 2024 receipts](https://www.lbma.org.uk/publications/sustainability-and-responsible-sourcing-report-2026/2024-country-of-origin-data)
to [3,650.4 t mined and 1,365.3 t recycled](https://www.gold.org/goldhub/research/gold-demand-trends/gold-demand-trends-full-year-2025/supply)
separately. Exclude grandfathered stocks. Hold Chinese primary output at
[534.106 t including imported material](https://static.cninfo.com.cn/finalpage/2025-03-18/1222822650.PDF#page=2).
Allocate regional blocks equally among assumed refining locations in
the central case. Test removing the anchor, limiting recovery weights
to unprocessed material, alternative regional weights and concentrating
each block in one country. Use [USD 2,388 per troy ounce](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026_ver.1.2.pdf#page=94).
The [Swiss estimate](https://pubs.usgs.gov/myb/vol3/2024/myb3-2024-switzerland.pdf#page=5)
is import-derived and overlaps the receipts. Owner returns, remelting,
non-accredited refiners and actual regional shares are unresolved.

For holmium oxide the [USGS 2024 price](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-rare-earths-heavy.pdf)
is USD 67/kg of oxide. China as sole separator is a stress test.
US import origins cannot establish global separation shares.

## Sodium chemicals

The [USGS country data](https://doi.org/10.5066/P1KEQASH) contain
four identifiable caustic soda quantities. Exclude the ambiguous
Pakistani sodium compounds row. Compare world totals of
[84.8 Mt](https://static.cninfo.com.cn/finalpage/2025-04-15/1223093370.PDF#page=3)
and [95 Mt](https://ama-india.org/wp-content/uploads/2025/10/ama-july-10-10-25.pdf#page=18).
Convert the [2024 Shandong average](https://www.tjbhcd.com/news-hangye/2025年液碱价格高位回落，2026年年均价或同比下滑.html)
of CNY 827.94/t of 32% solution to a dry NaOH basis. Dry-mass consistency
across country statistics remains to be verified.

For soda ash combine country chapters with US, Turkish and global
quantities from [USGS](https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-soda-ash.pdf).
Exclude bicarbonate and sodium sulfate minerals. Pool natural and
synthetic output. The US natural-source USD 169.35/t value is only
a price proxy for synthetic light and dense grades.

For unobserved share r, the missing contribution to HHI lies between 0
and r², and to weighted instability between 0 and r, assuming distinct
missing countries. Multiply the respective endpoints. These conservative
outer bounds depend on the specified totals, prices and country observations.
Neither sodium product has a recommended central value.
