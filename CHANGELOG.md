# Changelog

## Unreleased

### Fixed

- Correct global-to-global weighting in GeoPolRisk paired 1.4. Weight each
  importer's total exposure by its import volume, including small importers.
  Preserve bilateral values and zero exposure for domestic country pairs.
- Remove ambiguous geography aliases and apply the same lithium exclusions
  to CN–HK as elsewhere. Restrict the magnesite proxy to the mineral.
  Magnesium metal is no longer characterized by the paired method.

### Added

- Add the experimental GeoPolRisk production 0.11 method. Select it with
  `("GeoPolRisk", "production", "2024")` for global production exposure
  across 29 elements and 38 reference products. It includes domestic supply,
  uses a 2024 refined copper reference and has no paired-method fallback.
- Match specific production stages and product grades to avoid counting
  downstream conversions twice. The latest additions include secondary and
  coproduct copper cathodes, cobalt sulfate for NMC and NCA precursors,
  ferronickel, ferrosilicon, cadmium and tellurium.
- Provide [reproducible builds](dev/GeoPolRisk/README.md), evidence limits
  and sensitivity cases. The [version notes](dev/GeoPolRisk/VERSIONS.md)
  cover versions 0.7–0.11, the optional gold allocation and research cases
  excluded from default scores.

### Changed

- GeoPolRisk production 0.11 separates class 1 nickel from direct nickel
  sulfate and uses sulfate-specific production shares for battery cobalt
  sulfate. Their factors are 1.10910, 1.22897 and 2.22386 kg Cu-eq per kg
  of product, respectively. The 186 matching rules from 0.10 are unchanged.
- The elemental Ni field now refers to class 1 metal only. The previous
  pooled nickel factor and bounds are available under
  `production_extensions["nickel_0_10"]`. Use `--version 0.10` with a
  separate `--output` path to reproduce the earlier method and schema.

## 1.5.2 - 2026-11-11

### Fixed

- Constrain pandas to versions below 3 in Python and conda packages. With
  country_converter 1.3.2, pandas 3 turns an ISO2 entry into a missing value,
  causing geography resolution to fail while constructing regular expressions.
- Constrain the testing extra to pytest below 9.2 while pytest-forked cannot
  serialize its new NodeId report objects. The incompatible combination caused
  every forked test to exit with status 3, blocking the 1.5.1 publishing workflow.
- Install the testing extra in CI so local and CI test dependency constraints
  stay aligned. Retain subprocess isolation on Unix and native Windows testing.

## 1.5.1 - 2026-11-10

### Added

- Added the opt-in method-level key `"domestic_pairs": "zero"`. A technosphere
  exchange whose consumer is a country and whose supplier is that country, or
  lies inside it (e.g. `US-TX` to `US`), now receives an explicit CF of 0 rather
  than the global-average fallback. Region-to-region and cross-border pairs, and
  methods without the key, are unchanged. Invalid values raise a `ValueError`.
  Multi-country IAM regions (`CHN`, `NAM`, `Australia_NZ`) and the ambiguous
  code `ME` are not treated as countries. Zeroed pairs are counted under `map_exchanges`
  in `strategy_match_counts`.

### Fixed

- Domestic zeroing now takes precedence over CF rows with omitted or `__ANY__`
  locations, including the six geographic defaults in GeoPolRisk. Explicit
  location-pair rules still take precedence, and cross-border CFs are unchanged.
  The paired GeoPolRisk method and its generator now use method version 1.3.
- GeoPolRisk country pairs: domestic exchanges (US to US, JP to JP, ...) no longer
  receive a weighted global-average CF. In the method, only imports carry supply
  risk, so `GeoPolRisk_paired_2024.json` now sets `"domestic_pairs": "zero"`
  (issue #33). Its method version advances from 1.1 to 1.3, and the country-pair
  generator writes the same policy and version.

### Validation

- Added regression coverage for domestic and subnational suppliers, explicit
  domestic overrides, all six shipped wildcard materials, non-location matching
  constraints, uncertainty sampling and incremental `redo_lcia()` reuse.

### Documentation

- Documented the domestic-zero policy and its precedence in the README and
  method schema. Updated the documentation release and software citation to 1.5.1.

## 1.5.0 - 2026-10-22

### Added

- Bundled 32 curated GLAM practitioner methods from V1.0.2024.10.
- Retained 195 native research variants separately under `dev/GLAM/methods_native/`.
  Development links preserve existing practitioner audit paths without
  duplicating the packaged files.

### Changed

- Skip exact supplier-name rules absent from the current inventory before
  compiling CLIPS rules, reducing matching time and memory use while preserving
  rule indices, wildcard matching, geographic near misses and remapping.

### Fixed

- Corrected three carbon-origin aliases in the UBP builder and regenerated the
  Global warming and total methods from the verified source CSV. The rebuild
  adds 12 rules for biogenic methane and land-transformation CO₂/methane across
  four air compartments, preserving every existing rule. Added regression tests
  and refreshed the pinned source validation summary.
- Recognize both original and version-prefixed ecoinvent 3.12 method tuples in
  the independent UBP reference-coverage audit.

### Documentation

- Documented built-in GLAM method selection, optional native variants, source
  provenance and the approved mapping scope and source-coverage limitations.
- Updated the documentation version and software citation for 1.5.0.
- Documented the findings from three local SimaPro UBP result exports.
  Separate confirmed mapping errors from differences in
  characterization, land-use regionalization, long-term emissions and Noise;
  agreement with SimaPro is not treated as proof of correctness.

### Validation

- Completed 288 practitioner LCIA cases across ecoinvent cutoff 3.10, 3.11
  and 3.12, using electricity, wheat and copper inventories. Independent checks
  verified direct CF values and exact final exchange sets after geographic
  fallback, with no missing, unexpected or duplicate mapped edges.
- Ran practitioner validation sequentially in fresh workers with one numerical
  thread and a 2 GiB RSS guard. Native runtime validation remains outside the
  packaged release scope.

## 1.4.1 - 2026-09-08

### Added

- Added Swiss Ecological Scarcity 2021 (UBP) as 20 category methods and one
  total method for ecoinvent cutoff 3.10--3.12. The total combines biosphere
  eco-factors with technosphere transport-service factors for Noise.
- Added a reproducible SimaPro-to-Edges UBP builder and validation audit with
  source fingerprint checks, exhaustive source-row dispositions, target-flow
  reachability checks, and duplicate effective-signature rejection.
- Added compact end-to-end UBP matching audits for ecoinvent cutoff 3.10--3.12,
  including matrix reconciliation, per-strategy match counts, and runtime
  coverage of all six Noise transport families.

### Changed

- Reused batch-loaded Brightway metadata when generating CF tables, avoiding
  repeated database lookups for large mixed-matrix methods.

### Tests

- Relaxed the UBP total-score regression tolerance to accommodate small
  numerical differences between legacy Brightway and Brightway 2.5.

### Documentation

- Documented the Ecological Scarcity method, all method tuples, regionalized
  matching, Noise service-unit and lorry-payload conversions, source
  provenance, and validation workflow.
- Added a guided Ecological Scarcity notebook with executed figures showing
  contributions by flow, process, location, and indicator, plus the Noise
  share of the total. The optional 20-indicator breakdown reconciles with
  the total score.
- Updated the documentation version and software citation for 1.4.1.

### Packaging

- Corrected package repository links and the README's PyPI badge target.
- Included the existing MIT license file in distributions and aligned the
  Python package license classifier with it.
- Included the changelog in the source distribution.

## 1.4.0 - 2026-06-22

### Added

- Added prospective AWARE 2.0 built-in methods for country-average yearly
  characterization factors across ``SSP126``, ``SSP370``, and ``SSP585``.
  The methods include irrigation, non-irrigation, unspecified, and combined
  CPC-discriminated variants.
- Added basin-specific stochastic distributions for prospective AWARE methods,
  with basin IDs retained so values and weights can be aligned before sampling.
- Added explicit method-level interpolation metadata for prospective methods.
  Supported policies can linearly interpolate missing numeric year indices and
  use nearest-endpoint extrapolation outside the available source years.

### Changed

- Made scenario/year interpolation opt-in via method metadata. Methods without
  a supported ``interpolation`` block, such as ``SCP_1.0``, keep the legacy
  exact-or-last parameter fallback behavior.
- Updated deterministic and stochastic CF evaluation to use the declared
  interpolation policy consistently, including aggregate fallback weights and
  uncertainty sampling.

### Documentation

- Added prospective AWARE documentation, an example notebook, and regression
  coverage for deterministic interpolation, stochastic interpolation,
  nearest-endpoint extrapolation, and no-policy fallback behavior.

### Fixes

- Fixed Brightway activity lookup helpers on large databases by avoiding broad
  activity scans and improving tuple/code-based lookup paths.

### Examples

- Updated the French hydrogen AWARE example workflow to use the current
  ecoinvent 3.11 Brightway project name.

### CI

- Fixed the conda build setup in GitHub Actions so the package under test is
  installed reliably.

### Geography

- Bundled IAM and ecoinvent topology mappings derived from premise so
  non-ecoinvent regions such as ``OAS``, ``SSA``, ``LAM``, ``CAZ``,
  ``EUR``, ``REF``, ``MEA``, ``NEU``, ``CHA``, and ecoinvent IAI aggregate
  regions can participate in geographic fallback resolution.
- Registered bundled topology files under separate namespaces to avoid silent
  overwrites where different IAM models use the same region names with
  different country memberships. Bare region lookups now merge matching
  namespaced definitions.
- Suppressed noisy ``Geomatcher`` and ``country_converter`` lookup diagnostics
  during normal failed geography probes, keeping notebook output focused on
  Edges progress messages and actionable warnings.
- Added geography aliases for ``World -> GLO`` and ``US-PR -> PR``.

## 1.3.0 - 2026-05-18

### Security

- Hardened symbolic CF expression evaluation by validating expressions with a
  narrow AST allowlist before evaluation. Supported expressions remain focused
  on arithmetic, parameter names, literals, and bare allowlisted function calls
  such as ``GWP(...)``.
- Replaced the previous ``__builtins__: None`` eval sandbox with sanitized
  globals, blocking object traversal, attribute access, subscripts,
  comprehensions, lambdas, imports, f-strings, and method calls in method
  expressions.
- Documented that Python callables passed through ``allowed_functions`` are
  trusted code, and included the allowed function namespace in the expression
  cache key to avoid stale cached results across different callables.

## 1.2.9 - 2026-04-19

### Mixed supplier methods

- Added support for LCIA methods that combine ``biosphere`` and
  ``technosphere`` supplier matrices in one JSON file. Core workflows now
  support mixed ``biosphere-technosphere`` and
  ``technosphere-technosphere`` characterization in the same run.

### Reporting

- Added ``EdgeLCIA.generate_cf_table(split_aggregate_consumers=True)`` for
  deterministic runs. Weighted fallback rows for aggregate or dynamic consumer
  regions are now replaced by country-specific rows using the exact shares
  stored during geographic fallback matching.
- Stored per-exchange ``reporting_split`` metadata on fallback CF entries so
  the raw country split can be inspected directly on ``cfs_mapping`` and
  deterministic ``scenario_cfs`` entries.
- Mixed-method CF tables now expose ``supplier matrix`` and ``direction``
  columns so biosphere and technosphere contributions can be distinguished in
  the exported results.

### Data

- Added dedicated IBIF v2 road methods:
  ``("IBIF", "biodiversity", "roads", "overall")`` and
  ``("IBIF", "biodiversity", "roads", "vertebrates")``.
- Extended the mixed IBIF ``all pressures`` methods for ``overall`` and
  ``vertebrates`` to include the road pressure rows alongside emissions and
  land occupation.

### Documentation

- Documented mixed supplier-method support and the new IBIF road/all-pressures
  behavior in the README, quickstart, methods guide, user guide, and the
  ``EdgeLCIA.generate_cf_table`` API docstring.

## 1.1 - 2026-04-09

### GeoPolRisk - country pairs

- Updated [`edges/data/GeoPolRisk_paired_2024.json`](/Users/romain/Github/edges/edges/data/GeoPolRisk_paired_2024.json) from version `1.0` to `1.1`.
- Removed all `46` direct `GLO -> GLO` characterization-factor rows from the method.
- Kept the location-resolution logic in the configured `edges` strategy stack:
  `map_exchanges`, `map_aggregate_locations`, `map_dynamic_locations`,
  `map_contained_locations`, and `map_remaining_locations_to_global`.
- Rationale: generic `GLO -> GLO` supplier-consumer pairs should be resolved by
  the mapping strategies, especially `map_aggregate_locations()`, instead of
  being encoded directly in the base paired method file.
