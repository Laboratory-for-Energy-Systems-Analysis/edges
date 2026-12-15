"""
Module that implements the base class for country-specific life-cycle
impact assessments, and the AWARE class, which is a subclass of the
LCIA class.
"""

from __future__ import annotations

from typing import Union, Mapping, Sequence, Any, Optional
import inspect
import math
import os
import sys
import platform
import sqlite3
import scipy
import sparse as sp
import time
import copy
import pickle
import hashlib
from collections import Counter, defaultdict
import json
from pathlib import Path
import bw2calc
import numpy as np
import sparse
import pandas as pd
from prettytable import PrettyTable
import bw2data
from textwrap import fill
from functools import lru_cache


from .utils import (
    format_data,
    get_flow_matrix_positions,
    interpolate_indexed_value,
    supports_linear_nearest_year_interpolation,
    safe_eval_cached,
    validate_parameter_lengths,
    make_hashable,
    assert_no_nans_in_cf_list,
)
from .matrix_builders import initialize_lcia_matrix, build_technosphere_edges_matrix
from .flow_matching import (
    preprocess_cfs,
    normalize_classification_entries,
    normalize_signature_data,
    build_cf_index,
    preprocess_flows,
    count_specificity,
    compute_cf_memoized_factory,
    resolve_candidate_locations,
    group_edges_by_signature,
    compute_average_cf,
)
from .georesolver import GeoResolver
from .uncertainty import sample_cf_distribution, make_distribution_key, get_rng_for_key
from .filesystem_constants import DATA_DIR
from .matching_signatures import find_duplicate_clips_signatures

from bw2calc import __version__ as bw2calc_version

if isinstance(bw2calc_version, str):
    bw2calc_version = tuple(map(int, bw2calc_version.split(".")))

if bw2calc_version >= (2, 0, 0):
    bw2 = False
else:
    bw2 = True

import logging

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _bw2calc_lca_accepts_use_distributions() -> bool:
    """Return True when bw2calc.LCA.__init__ accepts ``use_distributions``."""
    try:
        return "use_distributions" in inspect.signature(bw2calc.LCA.__init__).parameters
    except (TypeError, ValueError):
        return False


class _LegacyInventoryMonteCarloAdapter:
    """Wrap old ``bw2calc.MonteCarloLCA`` to match the iterator contract used here."""

    def __init__(self, mc_lca):
        self._mc_lca = mc_lca
        self.inventory = mc_lca.inventory
        self._keep_first_iteration = False

    def keep_first_iteration(self) -> None:
        self._keep_first_iteration = True

    def __next__(self):
        if self._keep_first_iteration:
            self._keep_first_iteration = False
        else:
            next(self._mc_lca)
            self.inventory = self._mc_lca.inventory
        return self

    def __getattr__(self, item):
        return getattr(self._mc_lca, item)


def _is_cf_exchange(obj: Any) -> bool:
    """Minimal check for a CF 'exchange' entry."""
    return (
        isinstance(obj, dict)
        and isinstance(obj.get("supplier"), dict)
        and isinstance(obj.get("consumer"), dict)
        and ("value" in obj)
    )


def _coerce_method_exchanges(method_obj: Mapping[str, Any]) -> list[dict]:
    """
    Accept a dict like:
    {
      "name": "...",
      "version": "...",
      "description": "...",
      "unit": "...",
      "exchanges": [ { supplier: {...}, consumer: {...}, value: ... }, ... ]
    }
    Return a deep-copied list of exchange dicts; raise if invalid.
    """
    if not isinstance(method_obj, Mapping):
        raise TypeError("Method must be a mapping (dict-like) when provided inline.")

    exchanges = method_obj.get("exchanges")
    if not isinstance(exchanges, Sequence) or not exchanges:
        raise ValueError("Inline method must contain a non-empty 'exchanges' list.")

    if not all(_is_cf_exchange(x) for x in exchanges):
        raise ValueError(
            "Each item in 'exchanges' must have 'supplier' (dict), 'consumer' (dict), and 'value'."
        )

    # Deep copy to avoid mutating caller's object
    return copy.deepcopy(list(exchanges))


import logging


def add_cf_entry(
    cfs_mapping: list,
    supplier_info: dict,
    consumer_info: dict,
    direction: str,
    indices: tuple,
    value: float,
    uncertainty: dict,
    reporting_split: tuple[dict, ...] | None = None,
    value_expression: Any | None = None,
    seen_positions: set[tuple[str, int, int]] | None = None,
) -> None:
    """
    Append a characterized-exchange entry to the in-memory CF mapping,
    skipping positions that were already added for the same direction.
    This prevents duplicate (i, j, k) summation in stochastic mode.
    """

    # Build a set of already-used (direction, i, j) for this mapping so far.
    # If a shared set is provided, this is O(1); otherwise fall back to scanning.
    if seen_positions is not None:
        seen = seen_positions
    else:
        seen = set()
        for e in cfs_mapping:
            ed = e.get("direction", direction)
            for ii, jj in e.get("positions", ()):
                seen.add((ed, int(ii), int(jj)))

    # De-dup incoming indices (also handles duplicates within `indices`)
    unique_positions = []
    skipped = 0
    local_seen = set()  # avoid duplicates within this call
    for i, j in indices:
        key = (direction, int(i), int(j))
        if key in seen or key in local_seen:
            skipped += 1
            continue
        local_seen.add(key)
        unique_positions.append((int(i), int(j)))

    if not unique_positions:
        # Nothing new to add; silently return (or log at debug level)
        if logging.getLogger(__name__).isEnabledFor(logging.DEBUG):
            logging.getLogger(__name__).debug(
                "add_cf_entry: skipped %d duplicate positions for direction=%s",
                skipped,
                direction,
            )
        return

    supplier_entry = dict(supplier_info)
    consumer_entry = dict(consumer_info)

    supplier_entry["matrix"] = (
        "biosphere" if direction == "biosphere-technosphere" else "technosphere"
    )
    consumer_entry["matrix"] = "technosphere"

    entry = {
        "supplier": supplier_entry,
        "consumer": consumer_entry,
        "positions": tuple(unique_positions),
        "direction": direction,
        "value": value,
    }
    if value_expression not in (None, ""):
        entry["value_expression"] = value_expression
    if uncertainty is not None:
        entry["uncertainty"] = uncertainty
    if reporting_split is not None:
        entry["reporting_split"] = tuple(reporting_split)

    cfs_mapping.append(entry)
    if seen_positions is not None:
        seen_positions.update((direction, i, j) for i, j in unique_positions)


@lru_cache(maxsize=None)
def _equality_supplier_signature_cached(hashable_supplier_info: tuple) -> tuple:
    """
    Create a normalized, hashable signature for supplier matching (cached).

    :param hashable_supplier_info: Pre-hashable supplier info tuple.
    :return: A tuple representing the normalized supplier signature.
    """
    info = dict(hashable_supplier_info)

    if "classifications" in info:
        classifications = info["classifications"]

        if isinstance(classifications, (list, tuple)):
            try:
                info["classifications"] = tuple(
                    sorted((str(s), str(c)) for s, c in classifications)
                )
            except Exception:
                info["classifications"] = ()
        elif isinstance(classifications, dict):
            info["classifications"] = tuple(
                (scheme, tuple(sorted(map(str, codes))))
                for scheme, codes in sorted(classifications.items())
            )
        else:
            info["classifications"] = ()

    return make_hashable(info)


def _collect_cf_prefixes_used_by_method(
    raw_cfs_data: list,
) -> dict[str, frozenset[str]]:
    """
    Collect all classification prefixes that appear in a CF method.

    :param raw_cfs_data: Iterable of CF entries.
    :return: A set of prefixes found in CF entries.
    """
    needed = {}

    def _push(scheme, code):
        if code is None:
            return
        sc = str(scheme).lower().strip()
        c = str(code).split(":", 1)[0].strip()
        if not c:
            return
        needed.setdefault(sc, set()).add(c)

    for cf in raw_cfs_data:
        for side in ("supplier", "consumer"):
            cls = cf.get(side, {}).get("classifications")
            if not cls:
                continue
            # normalize to (("SCHEME", ("code", ...)), ...)
            norm = _norm_cls(cls)
            for scheme, codes in norm:
                for code in codes:
                    _push(scheme, code)

    return {k: frozenset(v) for k, v in needed.items()}


def _build_prefix_index_restricted(
    idx_to_norm_classes: dict[int, tuple], required_prefixes: dict[str, frozenset[str]]
) -> dict[str, dict[str, set[int]]]:
    """
    Build an index mapping classification prefixes to activities.

    :param idx_to_norm_classes: Mapping of activity index -> normalized classifications.
    :param required_prefixes: Prefixes to include in the index.
    :return: Dict mapping prefix -> set of activity keys.
    """
    out = {
        scheme: {p: set() for p in prefs} for scheme, prefs in required_prefixes.items()
    }

    for idx, norm in idx_to_norm_classes.items():
        if not norm:
            continue
        for scheme, codes in norm:
            sch = str(scheme).lower().strip()
            wanted = required_prefixes.get(sch)
            if not wanted:
                continue
            for code in codes:
                base = str(code)
                if not base:
                    continue
                # generate progressive prefixes: '01.12' -> '0','01','01.','01.1','01.12'
                # (progressive is safest because your CF can be any prefix)
                for k in range(1, len(base) + 1):
                    pref = base[:k]
                    if pref in wanted:
                        out[sch][pref].add(idx)
    return out


def _norm_cls(x: dict | list | tuple | None) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """
    Normalize classification entries into a tuple of (scheme, (codes,...)).

    :param x: Raw classification data (dict, list of pairs, or None).
    """

    def _san(c):
        # strip trailing ":..." and whitespace once
        return str(c).split(":", 1)[0].strip()

    if not x:
        return ()
    bag = {}
    if isinstance(x, dict):
        for scheme, codes in x.items():
            if codes is None:
                continue
            it = codes if isinstance(codes, (list, tuple, set)) else [codes]
            bag.setdefault(str(scheme), set()).update(_san(c) for c in it)
    elif isinstance(x, (list, tuple)):
        for item in x:
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            scheme, codes = item
            if codes is None:
                continue
            it = codes if isinstance(codes, (list, tuple, set)) else [codes]
            bag.setdefault(str(scheme), set()).update(_san(c) for c in it)
    else:
        return ()
    return tuple((scheme, tuple(sorted(bag[scheme]))) for scheme in sorted(bag))


def make_coo_deterministic(coo: sp.COO) -> sp.COO:
    """Return a COO with deterministically ordered coords and no duplicates.

    - Works for 2D and 3D COO.
    - No use of .sum() (avoids accidental scalar reduction).
    - If `coo` is not a pydata.sparse COO, just return it unchanged.

    :param coo: A sparse.COO matrix.
    :return: A sparse.COO with sorted coords and no duplicates.
    """

    # Pass through non-COO objects unchanged (e.g., scalar, ndarray)
    if not isinstance(coo, sp.COO):
        return coo

    # Fast path: empty matrix
    if coo.nnz == 0:
        # Ensure the metadata flags are consistent
        return sp.COO(
            coords=coo.coords,
            data=coo.data,
            shape=coo.shape,
            has_duplicates=False,
            sorted=True,
        )

    # 1) Compute a flattened linear index for each coordinate column
    lin = np.ravel_multi_index(coo.coords, coo.shape)

    # 2) Sort by linear index (deterministic total ordering)
    order = np.argsort(lin, kind="mergesort")  # stable sort
    lin_sorted = lin[order]
    coords_sorted = coo.coords[:, order]
    data_sorted = coo.data[order]

    # 3) Coalesce duplicates: sum data for identical linear indices
    uniq_lin, first_idx, counts = np.unique(
        lin_sorted, return_index=True, return_counts=True
    )
    if np.any(counts > 1):
        # Sum consecutive runs for duplicates
        summed_data = np.add.reduceat(data_sorted, first_idx)
        uniq_coords = coords_sorted[:, first_idx]
    else:
        # No duplicates; keep sorted arrays
        summed_data = data_sorted
        uniq_coords = coords_sorted

    # 4) Rebuild a canonical COO
    # (flags set so downstream ops know it's sorted)
    return sp.COO(
        coords=uniq_coords,
        data=summed_data,
        shape=coo.shape,
        has_duplicates=False,
        sorted=True,
    )


class EdgeLCIA:
    """
    Class that implements the calculation of the regionalized life cycle impact assessment (LCIA) results.
    Relies on bw2data.LCA class for inventory calculations and matrices.
    """

    def __init__(
        self,
        demand: dict,
        method: Union[str, os.PathLike, Mapping[str, Any], tuple, None] = None,
        weight: Optional[str] = "population",
        parameters: Optional[dict] = None,
        scenario: Optional[str] = None,
        filepath: Optional[str] = None,
        allowed_functions: Optional[dict] = None,
        use_distributions: Optional[bool] = False,
        random_seed: Optional[int] = None,
        iterations: Optional[int] = 100,
        inventory_use_distributions: Optional[bool] = False,
        store_inventory_samples: Optional[bool] = False,
        lca: Optional[bw2calc.LCA] = None,
        additional_topologies: Optional[dict] = None,
        matcher_backend: Optional[str] = "clips",
    ):
        """
        Initialize an EdgeLCIA object for exchange-level life cycle impact assessment.

        :param demand: Dictionary of {activity: amount} for the functional unit.
        :param method: Tuple specifying the LCIA method (e.g., ("AWARE 2.0", "Country", "all", "yearly")).
        :param weight: Weighting scheme for location mapping (default: "population").
        :param use_distributions: If True, sample CF uncertainty as currently implemented.
        :param inventory_use_distributions: If True, iterate a stochastic bw2calc LCA
            in lock-step with LCIA scoring to propagate inventory uncertainty.
        :param store_inventory_samples: If True in inventory Monte Carlo mode, keep the
            per-iteration assessed inventory tensor on ``self.inventory_samples`` for reporting.

        Notes
        -----
        After initialization, the standard evaluation sequence is:
        1. `lci()`
        2. `map_exchanges()`
        3. Optionally: regional mapping methods
        4. `evaluate_cfs()`
        5. `lcia()`
        6. Optionally: `statistics()`, `generate_cf_table()`
        """

        try:
            _equality_supplier_signature_cached.cache_clear()
        except Exception:
            pass

        self.cf_index = None
        self.scenario_cfs = None
        self.scenario_cfs_by_matrix = {"biosphere": [], "technosphere": []}
        self.method_metadata = None
        self.demand = demand
        self.weights = None
        self.consumer_lookup = None
        self.reversed_consumer_lookup = None
        self.processed_technosphere_edges = None
        self.processed_biosphere_edges = None
        self.raw_cfs_data = None
        self.unprocessed_technosphere_edges = []
        self.unprocessed_biosphere_edges = []
        self.score = None
        self.cfs_number = None
        self.filepath = Path(filepath) if filepath else None
        self.reversed_biosphere = None
        self.reversed_activity = None
        self.characterization_matrix = None
        self.characterization_matrices = {"biosphere": None, "technosphere": None}
        self.method = method
        self.position_to_technosphere_flows_lookup = None
        self.technosphere_flows_lookup = defaultdict(list)
        self.technosphere_flow_matrix = None
        self.technosphere_edges = set()
        self.biosphere_edges = set()
        self.technosphere_flows = None
        self.biosphere_flows = None
        self.characterized_inventory = None
        self.characterized_inventories = {"biosphere": None, "technosphere": None}
        self.inventory_use_distributions = bool(inventory_use_distributions)
        self.store_inventory_samples = bool(store_inventory_samples)
        self.inventory_samples = None
        self.inventory_samples_by_matrix = {"biosphere": None, "technosphere": None}
        self._inventory_samples_matrix_kind = None
        self.score_by_matrix: dict[str, Any] = {}
        self.ignored_locations = set()
        self.ignored_method_exchanges = list()
        self.duplicate_method_signature_groups: list[dict[str, Any]] = []
        self.supplier_matrix_types: set[str] = set()
        self.weight_scheme: str = weight
        self.eligible_edges_for_next_bio = None
        self.eligible_edges_for_next_tech = None

        # Accept both "parameters" and "scenarios" for flexibility
        self.parameters = parameters or {}

        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.scenario = scenario  # New: store default scenario
        self.scenario_length = validate_parameter_lengths(parameters=self.parameters)
        self.use_distributions = use_distributions
        self.iterations = iterations
        self.random_seed = random_seed if random_seed is not None else 42
        self.random_state = np.random.default_rng(self.random_seed)

        if lca is not None and self.inventory_use_distributions:
            if _bw2calc_lca_accepts_use_distributions():
                if not getattr(lca, "use_distributions", False):
                    raise ValueError(
                        "inventory_use_distributions=True requires a bw2calc.LCA initialized "
                        "with use_distributions=True."
                    )
            elif hasattr(bw2calc, "MonteCarloLCA") and not isinstance(
                lca, bw2calc.MonteCarloLCA
            ):
                raise ValueError(
                    "On bw2calc versions without LCA(..., use_distributions=...), "
                    "inventory_use_distributions=True requires passing a "
                    "bw2calc.MonteCarloLCA or letting EdgeLCIA create its own LCA."
                )

        if lca is not None:
            self.lca = lca
        elif _bw2calc_lca_accepts_use_distributions():
            self.lca = bw2calc.LCA(
                demand=self.demand,
                use_distributions=self.inventory_use_distributions,
            )
        else:
            self.lca = bw2calc.LCA(demand=self.demand)
        self._load_raw_lcia_data()
        self.log_platform()

        self.cfs_mapping = []

        self.SAFE_GLOBALS = {
            "__builtins__": {},
            "abs": abs,
            "max": max,
            "min": min,
            "round": round,
            "pow": pow,
            "sqrt": math.sqrt,
            "exp": math.exp,
            "log10": math.log10,
        }

        # Allow user-defined trusted functions explicitly
        if allowed_functions:
            self.SAFE_GLOBALS.update(allowed_functions)

        self._cached_supplier_keys = self._get_candidate_supplier_keys()

        self._last_edges_snapshot_bio = set()
        self._last_edges_snapshot_tech = set()
        self._last_eval_scenario_name = None
        self._last_eval_scenario_idx = None
        self._failed_edges_tech: set[tuple[int, int]] = set()
        self._failed_edges_bio: set[tuple[int, int]] = set()
        self._last_nonempty_edges_snapshot_bio = set()
        self._last_nonempty_edges_snapshot_tech = set()
        self._ever_seen_edges_bio: set[tuple[int, int]] = set()
        self._ever_seen_edges_tech: set[tuple[int, int]] = set()
        self._flows_version = None
        self._cls_hits_cache = {}
        self.applied_strategies = []
        self.strategy_match_counts: list[dict[str, Any]] = []
        self._seen_positions: set[tuple[str, int, int]] = set()
        self._cf_avg_cache: dict[tuple, tuple] = {}
        self._cf_avg_cache_hits = 0
        self._cf_avg_cache_misses = 0
        self._cf_pair_match_cache: dict[tuple, Any] = {}
        self._cf_valid_pairs_cache: dict[tuple, tuple] = {}
        self._cf_runtime_stats: dict[str, int] = {}
        persist_flag = (
            str(os.environ.get("EDGES_PERSIST_CF_CACHE", "0")).strip().lower()
        )
        self._cf_persistent_cache_enabled = persist_flag in {"1", "true", "yes", "on"}
        self._cf_persistent_cache_path = Path(
            os.environ.get(
                "EDGES_PERSIST_CF_CACHE_PATH", "/tmp/edges_cf_avg_cache.sqlite3"
            )
        )
        self._cf_persistent_cache_conn: sqlite3.Connection | None = None
        try:
            method_blob = json.dumps(self.raw_cfs_data, sort_keys=True, default=str)
        except Exception:
            method_blob = repr(self.method)
        self._cf_persistent_namespace = hashlib.sha1(
            f"cfavg_v2:{method_blob}".encode("utf-8")
        ).hexdigest()
        self._cf_persistent_hits = 0
        self._cf_persistent_misses = 0
        self._cf_persistent_errors = 0
        self._fallback_cf_failures_count = 0
        self._fallback_cf_failure_examples: list[str] = []
        self._fallback_cf_miss_records: dict[tuple[str, int, int], dict[str, Any]] = {}
        self._fallback_cf_unresolved_keys: set[tuple[str, int, int]] = set()

        # One-time flags for this run:
        self._include_cls_in_supplier_sig = any(
            "classifications" in (cf.get("supplier") or {}) for cf in self.raw_cfs_data
        )
        self._include_cls_in_consumer_sig = any(
            "classifications" in (cf.get("consumer") or {}) for cf in self.raw_cfs_data
        )

        self.additional_topologies = additional_topologies
        self.matcher_backend = str(matcher_backend or "clips").strip().lower()
        if self.matcher_backend != "clips":
            raise ValueError(
                f"Unknown matcher backend '{self.matcher_backend}'. "
                "Supported value is: 'clips'."
            )

    def log_platform(self):
        """
        Log versions of key dependencies and environment variables for debugging.
        """

        self.logger.info(
            "VERSIONS: python %s, numpy %s, scipy %s, sparse %s, platform %s",
            sys.version,
            np.__version__,
            scipy.__version__,
            sp.__version__,
            platform.platform(),
        )

        self.logger.info(
            "THREADS: %s",
            {
                k: os.environ.get(k)
                for k in [
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OMP_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                ]
            },
        )

    @staticmethod
    def _normalize_supplier_matrix_name(value: Any) -> str:
        """Normalize supplier matrix identifiers used in method definitions."""
        return str(value or "").strip().lower()

    def _get_supplier_matrix_types(self) -> set[str]:
        """Return the set of supplier matrix families referenced by the method."""
        source = (
            getattr(self, "raw_cfs_data", None)
            or getattr(self, "scenario_cfs", None)
            or getattr(self, "cfs_mapping", None)
            or []
        )
        return {
            self._normalize_supplier_matrix_name(cf.get("supplier", {}).get("matrix"))
            for cf in source
            if cf.get("supplier")
        }

    def _uses_biosphere_supplier_matrix(self) -> bool:
        return "biosphere" in self._get_supplier_matrix_types()

    def _uses_technosphere_supplier_matrix(self) -> bool:
        return "technosphere" in self._get_supplier_matrix_types()

    def _uses_mixed_supplier_matrices(self) -> bool:
        matrix_types = self._get_supplier_matrix_types()
        return "biosphere" in matrix_types and "technosphere" in matrix_types

    def _active_supplier_matrix_types(self) -> tuple[str, ...]:
        active = []
        if self._uses_biosphere_supplier_matrix():
            active.append("biosphere")
        if self._uses_technosphere_supplier_matrix():
            active.append("technosphere")
        return tuple(active)

    @staticmethod
    def _matrix_type_for_direction(direction: str | None) -> str:
        return (
            "biosphere"
            if str(direction or "").strip().lower() == "biosphere-technosphere"
            else "technosphere"
        )

    @staticmethod
    def _direction_for_matrix_type(matrix_type: str) -> str:
        return (
            "biosphere-technosphere"
            if matrix_type == "biosphere"
            else "technosphere-technosphere"
        )

    def _infer_single_matrix_type(self) -> str:
        matrix_types = self._get_supplier_matrix_types()
        if matrix_types == {"technosphere"}:
            return "technosphere"
        return "biosphere"

    def _inventory_matrix_for_type(
        self, matrix_type: str, lca_obj: bw2calc.LCA | None = None
    ):
        """
        Return the assessed inventory matrix for one supplier matrix family.

        ``matrix_type`` is ``"biosphere"`` or ``"technosphere"``.
        """
        lca_obj = lca_obj or self.lca
        if matrix_type == "biosphere":
            return lca_obj.inventory

        if lca_obj is self.lca and self.technosphere_flow_matrix is not None:
            return self.technosphere_flow_matrix

        return build_technosphere_edges_matrix(
            lca_obj.technosphere_matrix, lca_obj.supply_array
        )

    def _matrix_shape_for_type(self, matrix_type: str) -> tuple[int, int]:
        matrix = self._inventory_matrix_for_type(matrix_type)
        return matrix.shape

    def _normalize_mapping_by_matrix(
        self,
        mapping: dict[str, Any] | None,
        *,
        fallback_attr: str | None = None,
    ) -> dict[str, Any]:
        out = {"biosphere": None, "technosphere": None}
        if isinstance(mapping, dict):
            for key in out:
                if key in mapping:
                    out[key] = mapping[key]

        if fallback_attr and not any(value is not None for value in out.values()):
            value = getattr(self, fallback_attr, None)
            if value is not None:
                out[self._infer_single_matrix_type()] = value
        return out

    def _get_characterization_matrices(self) -> dict[str, Any]:
        return self._normalize_mapping_by_matrix(
            getattr(self, "characterization_matrices", None),
            fallback_attr="characterization_matrix",
        )

    def _get_characterized_inventories(self) -> dict[str, Any]:
        return self._normalize_mapping_by_matrix(
            getattr(self, "characterized_inventories", None),
            fallback_attr="characterized_inventory",
        )

    def _get_inventory_samples_by_matrix(self) -> dict[str, Any]:
        out = self._normalize_mapping_by_matrix(
            getattr(self, "inventory_samples_by_matrix", None)
        )
        if any(value is not None for value in out.values()):
            return out

        value = getattr(self, "inventory_samples", None)
        if value is None:
            return out

        matrix_kind = getattr(self, "_inventory_samples_matrix_kind", None)
        if matrix_kind in out:
            out[matrix_kind] = value
        else:
            out[self._infer_single_matrix_type()] = value
        return out

    def _get_scenario_cfs_by_matrix(self) -> dict[str, list[dict[str, Any]]]:
        out = {"biosphere": [], "technosphere": []}
        source = getattr(self, "scenario_cfs_by_matrix", None)
        if isinstance(source, dict):
            for key in out:
                values = source.get(key)
                if values:
                    out[key] = list(values)
        if any(out.values()):
            return out

        for cf in getattr(self, "scenario_cfs", []) or []:
            if (
                isinstance(cf, dict)
                and not cf.get("positions")
                and not cf.get("supplier")
                and not cf.get("consumer")
            ):
                continue
            matrix_type = self._matrix_type_for_direction(
                cf.get("direction") if isinstance(cf, dict) else None
            )
            if isinstance(cf, dict) and "direction" not in cf:
                supplier = cf.get("supplier", {}) if isinstance(cf, dict) else {}
                matrix_type = self._normalize_supplier_matrix_name(
                    supplier.get("matrix")
                )
                if matrix_type not in out:
                    matrix_type = self._infer_single_matrix_type()
            out[matrix_type].append(cf)
        return out

    def _sync_characterization_aliases(self) -> None:
        matrices = self._get_characterization_matrices()
        active = {k: v for k, v in matrices.items() if v is not None}
        if len(active) == 1:
            matrix_type, matrix = next(iter(active.items()))
            self.characterization_matrix = matrix
            self.characterization_matrices = {
                "biosphere": None,
                "technosphere": None,
            }
            self.characterization_matrices[matrix_type] = matrix
        else:
            self.characterization_matrix = None
            self.characterization_matrices = matrices

    def _sync_inventory_aliases(self) -> None:
        inventories = self._get_characterized_inventories()
        active_inventories = {k: v for k, v in inventories.items() if v is not None}
        if len(active_inventories) == 1:
            matrix_type, inventory = next(iter(active_inventories.items()))
            self.characterized_inventory = inventory
            self.characterized_inventories = {
                "biosphere": None,
                "technosphere": None,
            }
            self.characterized_inventories[matrix_type] = inventory
        else:
            self.characterized_inventory = None
            self.characterized_inventories = inventories

        samples = self._get_inventory_samples_by_matrix()
        active_samples = {k: v for k, v in samples.items() if v is not None}
        if len(active_samples) == 1:
            matrix_type, sample_tensor = next(iter(active_samples.items()))
            self.inventory_samples = sample_tensor
            self._inventory_samples_matrix_kind = matrix_type
            self.inventory_samples_by_matrix = {
                "biosphere": None,
                "technosphere": None,
            }
            self.inventory_samples_by_matrix[matrix_type] = sample_tensor
        else:
            self.inventory_samples = None
            self._inventory_samples_matrix_kind = None
            self.inventory_samples_by_matrix = samples

    def _get_persistent_cf_cache_conn(self) -> sqlite3.Connection | None:
        if not self._cf_persistent_cache_enabled:
            return None
        if self._cf_persistent_cache_conn is not None:
            return self._cf_persistent_cache_conn
        try:
            self._cf_persistent_cache_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self._cf_persistent_cache_path))
            conn.execute(
                "CREATE TABLE IF NOT EXISTS cf_avg_cache ("
                "method_ns TEXT NOT NULL, "
                "key_hash TEXT NOT NULL, "
                "value BLOB NOT NULL, "
                "PRIMARY KEY(method_ns, key_hash))"
            )
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._cf_persistent_cache_conn = conn
            return conn
        except Exception as exc:
            self._cf_persistent_errors += 1
            self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                "Persistent CF cache init failed: %s", exc
            )
            return None

    def _persistent_cf_cache_get(self, key: tuple) -> tuple | None:
        conn = self._get_persistent_cf_cache_conn()
        if conn is None:
            return None
        try:
            key_hash = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()
            row = conn.execute(
                "SELECT value FROM cf_avg_cache WHERE method_ns = ? AND key_hash = ?",
                (self._cf_persistent_namespace, key_hash),
            ).fetchone()
            if row is None:
                self._cf_persistent_misses += 1
                return None
            self._cf_persistent_hits += 1
            return pickle.loads(row[0])
        except Exception as exc:
            self._cf_persistent_errors += 1
            self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                "Persistent CF cache read failed: %s", exc
            )
            return None

    def _persistent_cf_cache_set(self, key: tuple, value: tuple) -> None:
        conn = self._get_persistent_cf_cache_conn()
        if conn is None:
            return
        try:
            key_hash = hashlib.sha1(repr(key).encode("utf-8")).hexdigest()
            payload = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
            conn.execute(
                "INSERT OR REPLACE INTO cf_avg_cache(method_ns, key_hash, value) VALUES(?, ?, ?)",
                (self._cf_persistent_namespace, key_hash, payload),
            )
            conn.commit()
        except Exception as exc:
            self._cf_persistent_errors += 1
            self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                "Persistent CF cache write failed: %s", exc
            )

    def _resolve_method(
        self,
        method: Union[str, os.PathLike, Mapping[str, Any]],
    ) -> tuple[list[dict], dict]:
        """
        Resolve 'method' into (exchanges_list, meta_dict).

        Supports:
          - dict with 'exchanges' (inline method)
          - JSON file path
          - registered/known method name (existing behavior via your loader)

        meta_dict carries name/version/description/unit if present (for reporting).
        """
        meta: dict = {}
        # 1) Inline dict
        if isinstance(method, Mapping):
            exchanges = _coerce_method_exchanges(method)
            # capture metadata (optional keys)
            for k in ("name", "version", "description", "unit"):
                if k in method:
                    meta[k] = method[k]
            return exchanges, meta

        # 2) String/Path: try JSON file first
        if isinstance(method, (str, os.PathLike)):
            path = os.fspath(method)
            if os.path.exists(path) and os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
                if isinstance(payload, Mapping):
                    exchanges = _coerce_method_exchanges(payload)
                    for k in ("name", "version", "description", "unit"):
                        if k in payload:
                            meta[k] = payload[k]
                    return exchanges, meta
                raise ValueError(
                    f"JSON at '{path}' must be an object with an 'exchanges' list."
                )

            # 3) Registered/known name → defer to your existing loader
            if hasattr(self, "_load_registered_method"):
                cf_list = self._load_registered_method(path)
            else:
                # If you had a previous loader, call it here instead
                raise FileNotFoundError(
                    f"'{path}' is neither a JSON file nor a registered method name (no loader found)."
                )

            if not isinstance(cf_list, list) or (
                cf_list and not _is_cf_exchange(cf_list[0])
            ):
                raise ValueError(
                    f"Registered method '{path}' did not yield a valid exchanges list."
                )
            return cf_list, meta

        raise TypeError(
            "method must be a method name (str), JSON filepath (str/Path), "
            "or an inline dict with an 'exchanges' list."
        )

    def _normalize_exchanges(self, exchanges: list[dict]) -> list[dict]:
        """
        - Set default operator='equals' if missing
        - Ensure 'matrix' defaults ('biosphere' for supplier if unset, pass-through otherwise)
        - Preserve any classifications; pre-normalize if your pipeline expects it
        - Do not mutate input in place (work on copies)
        """
        out: list[dict] = []
        for cf in exchanges:
            # shallow copies
            cf = dict(cf)
            s = dict(cf.get("supplier", {}))
            c = dict(cf.get("consumer", {}))

            # defaults that downstream fast paths expect
            s.setdefault("operator", "equals")
            c.setdefault("operator", "equals")
            s.setdefault("matrix", s.get("matrix", "biosphere"))

            # (optional) your code likely uses normalized classifications:
            if "classifications" in s:
                cf["_norm_supplier_cls"] = self._normalize_classifications(
                    s["classifications"]
                )
            if "classifications" in c:
                cf["_norm_consumer_cls"] = self._normalize_classifications(
                    c["classifications"]
                )

            cf["supplier"] = s
            cf["consumer"] = c
            out.append(cf)
        return out

    def _load_raw_lcia_data(self):
        """
        Load and validate raw LCIA data for a given method.

        Supports:
          - inline dict with 'exchanges' (and optional metadata),
          - JSON filepath (str/Path),
          - legacy tuple method name resolved under DATA_DIR (current behavior).
        """
        # ----- 1) Decide the payload source -----------------------------------------
        raw = None  # the object we'll pass to format_data(...)

        # A) Inline dict (your new use case)
        if isinstance(self.method, Mapping):
            raw = self.method
            # create a Path object for consistency
            self.filepath = Path()

        # B) Explicit filepath (string/Path) -> read JSON file
        elif isinstance(self.method, (str, os.PathLike)):
            meth_path = os.fspath(self.method)
            if os.path.exists(meth_path) and os.path.isfile(meth_path):
                with open(meth_path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                self.filepath = Path(meth_path)

        # C) Legacy tuple method name -> resolve under DATA_DIR
        if raw is None:
            if self.filepath is None:
                # self.method can be a tuple (legacy) or anything else; if not tuple, will error out below
                if isinstance(self.method, tuple):
                    self.filepath = DATA_DIR / f"{'_'.join(self.method)}.json"
                else:
                    raise TypeError(
                        "Unsupported 'method' type. Provide a dict with 'exchanges', a JSON filepath, "
                        "or a legacy tuple method name."
                    )

            if not self.filepath.is_file():
                raise FileNotFoundError(f"Data file not found: {self.filepath}")

            with open(self.filepath, "r", encoding="utf-8") as f:
                raw = json.load(f)

        # ----- 2) Run your existing formatting + normalization -----------------------
        # Store full method metadata and exchanges the same way you already do
        self.raw_cfs_data, self.method_metadata = format_data(raw, self.weight_scheme)
        self._resolve_uncertainty_references(raw)

        # check for NaNs in the raw CF data
        assert_no_nans_in_cf_list(self.raw_cfs_data, file_source=self.filepath)

        # Normalize classification entries (your current helper)
        self.raw_cfs_data = normalize_classification_entries(self.raw_cfs_data)

        supplier_matrices = self._get_supplier_matrix_types()
        self.supplier_matrix_types = supplier_matrices

        self._warn_duplicate_matching_signatures()

        # Precompute normalized classification tuples for fast matching (unchanged)
        for cf in self.raw_cfs_data:
            cf["_norm_supplier_cls"] = _norm_cls(
                cf.get("supplier", {}).get("classifications")
            )
            cf["_norm_consumer_cls"] = _norm_cls(
                cf.get("consumer", {}).get("classifications")
            )

        self.raw_cfs_data.sort(
            key=lambda cf: -(
                count_specificity(cf.get("supplier", {}), include_classifications=True)
                + count_specificity(
                    cf.get("consumer", {}), include_classifications=True
                )
            )
        )

        self.cfs_number = len(self.raw_cfs_data)

        # ----- 3) Parameters / scenarios (unchanged) ---------------------------------
        if not self.parameters:
            self.parameters = raw.get("scenarios", raw.get("parameters", {}))
        if not self.parameters:
            self.logger.info(
                f"No parameters or scenarios found in method source: {self.filepath or '<inline method>'}"
            )

        if (
            self.scenario
            and isinstance(self.parameters, dict)
            and self.scenario not in self.parameters
        ):
            self.logger.error(
                f"Scenario '{self.scenario}' not found. Available: {list(self.parameters)}"
            )
            raise ValueError(
                f"Scenario '{self.scenario}' not found in available parameters: {list(self.parameters)}"
            )

        # ----- 4) Required fields and index (unchanged) ------------------------------
        self.required_supplier_fields = {
            k
            for cf in self.raw_cfs_data
            for k in cf["supplier"].keys()
            if k not in {"matrix", "operator", "weight", "position", "excludes"}
        }

        self.cf_index = build_cf_index(self.raw_cfs_data)

    def _resolve_uncertainty_references(self, raw_method: Mapping | None) -> None:
        """Attach top-level uncertainty definitions referenced by CF rows."""
        if not isinstance(raw_method, Mapping):
            return

        definitions = raw_method.get("uncertainties") or raw_method.get(
            "uncertainty_distributions"
        )
        if not isinstance(definitions, Mapping):
            return

        for cf in self.raw_cfs_data or []:
            ref = cf.get("uncertainty_ref")
            if not ref or cf.get("uncertainty") is not None:
                continue
            if ref not in definitions:
                raise ValueError(f"Unknown uncertainty_ref '{ref}' in CF row.")

            uncertainty = copy.deepcopy(definitions[ref])
            uncertainty["ref"] = ref
            if "uncertainty_negative" in cf:
                uncertainty["negative"] = int(bool(cf["uncertainty_negative"]))
            cf["uncertainty"] = uncertainty

    def _warn_duplicate_matching_signatures(self) -> None:
        groups = find_duplicate_clips_signatures(self.raw_cfs_data or [])
        self.duplicate_method_signature_groups = groups
        if not groups:
            return

        def _compact(value: Any, limit: int = 160) -> str:
            try:
                text = json.dumps(value, sort_keys=True, default=str)
            except Exception:
                text = repr(value)
            return text if len(text) <= limit else text[: limit - 1] + "…"

        examples = []
        for group in groups[:3]:
            examples.append(
                "indices=%s supplier=%s consumer=%s values=%s"
                % (
                    list(group["indices"]),
                    _compact(group["supplier"]),
                    _compact(group["consumer"]),
                    _compact(list(group["values"]), limit=80),
                )
            )

        duplicate_entries = sum(group["count"] for group in groups)
        self.logger.warning(
            "Method contains %d duplicate CF matching signature group(s) covering %d CF entries. "
            "These CFs share the same effective CLIPS matching criteria, so only the first matched CF "
            "for a given edge will be applied. Examples: %s",
            len(groups),
            duplicate_entries,
            " | ".join(examples),
        )

    def _cls_candidates_from_cf_cached(
        self, norm_cls, prefix_index_by_scheme, adjacency_keys=None
    ) -> set[int]:
        if not norm_cls:
            return set()
        cache_key = (id(prefix_index_by_scheme), norm_cls)
        base = self._cls_hits_cache.get(cache_key)
        if base is None:
            out = set()
            get_scheme = prefix_index_by_scheme.get
            for scheme, codes in norm_cls:
                bucket = get_scheme(str(scheme).lower().strip())
                if not bucket:
                    continue
                for code in codes:  # codes already sanitized
                    hits = bucket.get(code)  # exact prefix bucket
                    if hits:
                        out |= hits
            base = frozenset(out)  # cache as frozenset
            self._cls_hits_cache[cache_key] = base

        # No extra set() creations — let frozenset intersect in C
        return base if adjacency_keys is None else (base & adjacency_keys)

    def _initialize_weights(self):
        """
        Initialize weights for scenarios and parameters.

        :return: None
        """

        if self.weights is not None:
            return

        if not self.raw_cfs_data:
            self.weights = {}
            return

        self.weights = {}
        for cf in self.raw_cfs_data:
            supplier = cf.get("supplier", {})
            consumer = cf.get("consumer", {})
            supplier_location = supplier.get("location", "__ANY__")
            consumer_location = consumer.get("location", "__ANY__")
            weight = cf.get("weight", 0)

            self.weights[(supplier_location, consumer_location)] = float(weight)

        # Convenience: available locations on each side in the method
        self.method_supplier_locs = {s for (s, _) in self.weights.keys()}
        self.method_consumer_locs = {c for (_, c) in self.weights.keys()}

        if hasattr(self, "geo") and getattr(self, "geo", None) is not None:
            getattr(
                self.geo, "_cached_lookup", lambda: None
            ) and self.geo._cached_lookup.cache_clear()

    def _ensure_filtered_lookups_for_current_edges(self) -> None:
        """Make sure filtered lookups + reversed maps exist for the current edge sets."""
        have = (
            isinstance(getattr(self, "reversed_consumer_lookup", None), dict)
            and isinstance(getattr(self, "reversed_supplier_lookup_bio", None), dict)
            and isinstance(getattr(self, "reversed_supplier_lookup_tech", None), dict)
        )
        if have:
            return

        restrict_sup_bio = {s for s, _ in (self.biosphere_edges or [])} or None
        restrict_sup_tec = {s for s, _ in (self.technosphere_edges or [])} or None
        restrict_con = (
            {c for _, c in (self.biosphere_edges or [])}
            | {c for _, c in (self.technosphere_edges or [])}
        ) or None

        self._preprocess_lookups(
            restrict_supplier_positions_bio=restrict_sup_bio,
            restrict_supplier_positions_tech=restrict_sup_tec,
            restrict_consumer_positions=restrict_con,
        )

    def _get_candidate_supplier_keys(self):
        """
        Get possible supplier activity keys matching a CF entry.

        :return: List of supplier activity keys.
        """

        if hasattr(self, "_cached_supplier_keys"):
            return self._cached_supplier_keys

        grouping_mode = self._detect_cf_grouping_mode()
        cfs_lookup = preprocess_cfs(self.raw_cfs_data, by=grouping_mode)

        keys = set()
        for cf_list in cfs_lookup.values():
            for cf in cf_list:
                filtered = {
                    k: cf["supplier"].get(k)
                    for k in self.required_supplier_fields
                    if cf["supplier"].get(k) is not None
                }

                # Normalize classification field
                if "classifications" in filtered:
                    c = filtered["classifications"]
                    if isinstance(c, dict):
                        filtered["classifications"] = tuple(
                            (scheme, tuple(vals)) for scheme, vals in sorted(c.items())
                        )
                    elif isinstance(c, list):
                        filtered["classifications"] = tuple(c)

                keys.add(make_hashable(filtered))

        self._cached_supplier_keys = keys
        return keys

    def _detect_cf_grouping_mode(self):
        """
        Detect the grouping mode of a CF entry (e.g. technosphere vs biosphere).

        :return: Grouping mode string.
        """

        has_consumer_locations = any(
            "location" in cf.get("consumer", {}) for cf in self.raw_cfs_data
        )
        has_supplier_locations = any(
            "location" in cf.get("supplier", {}) for cf in self.raw_cfs_data
        )
        if has_consumer_locations and not has_supplier_locations:
            return "consumer"
        elif has_supplier_locations and not has_consumer_locations:
            return "supplier"
        else:
            return "both"

    def _resolve_parameters_for_scenario(
        self, scenario_idx: int, scenario_name: Optional[str] = None
    ) -> dict:
        """Resolve symbolic parameters for one scenario/index combination.

        Parameter blocks are expected as ``scenario -> parameter -> index ->
        value``. Exact index matches are always used. Missing numeric year
        indices are interpolated only when the method metadata declares the
        supported interpolation policy; otherwise the last value in the
        parameter mapping is used to preserve legacy behavior. Missing
        explicitly requested scenarios are logged once through the normal
        package logger and resolve to an empty parameter set.
        """
        # Determine effective scenario name
        effective_name = (
            scenario_name
            if scenario_name is not None
            else (self.scenario if self.scenario is not None else None)
        )

        if effective_name is None:
            # No scenario chosen; if params exist, we can still evaluate constants or
            # expressions that don't rely on scenario keys. Return empty silently.
            return {}

        # If we have parameters but the requested name is missing
        if isinstance(self.parameters, dict) and effective_name not in self.parameters:
            # Warn only when user explicitly asked for this scenario
            if scenario_name is not None:
                self.logger.warning(
                    f"No parameter set found for scenario '{effective_name}'. Using empty defaults."
                )
            return {}

        param_set = (
            self.parameters.get(effective_name)
            if isinstance(self.parameters, dict)
            else None
        )
        if not param_set:
            return {}

        # Resolve index-aware values
        resolved = {}
        interpolation_policy = self._interpolation_policy()
        for k, v in param_set.items():
            if isinstance(v, dict):
                resolved[k] = interpolate_indexed_value(
                    v,
                    scenario_idx,
                    interpolation_policy=interpolation_policy,
                )
            else:
                resolved[k] = v
        return resolved

    def _interpolation_policy(self) -> Mapping[str, Any] | None:
        """Return the supported method interpolation policy, if declared."""
        metadata = getattr(self, "method_metadata", None)
        if not isinstance(metadata, Mapping):
            return None

        policy = metadata.get("interpolation")
        if supports_linear_nearest_year_interpolation(policy):
            return policy
        return None

    def _resolve_scenario_name(self, scenario: Optional[str] = None) -> Optional[str]:
        """Return the scenario name to use for CF evaluation.

        Explicit ``evaluate_cfs(..., scenario=...)`` arguments take precedence,
        followed by the instance default set in ``__init__``. If neither is set
        but the method file defines parameter/scenario blocks, the first block is
        used to preserve existing behavior.
        """
        if scenario is not None:
            return scenario
        if self.scenario is not None:
            return self.scenario
        if isinstance(self.parameters, dict) and self.parameters:
            return next(iter(self.parameters))
        return None

    def _update_unprocessed_edges(self):
        """
        Add new edges to the list of unprocessed edges.

        :return: None
        """

        self.processed_biosphere_edges = {
            pos
            for cf in self.cfs_mapping
            if cf["direction"] == "biosphere-technosphere"
            for pos in cf["positions"]
        }

        self.processed_technosphere_edges = {
            pos
            for cf in self.cfs_mapping
            if cf["direction"] == "technosphere-technosphere"
            for pos in cf["positions"]
        }

        if (
            len(self.processed_biosphere_edges) + len(self.processed_technosphere_edges)
            == 0
        ):
            print("WARNING: No eligible edges found. Check the method file!")

        logger.info(
            "Processed edges: %d",
            len(self.processed_biosphere_edges)
            + len(self.processed_technosphere_edges),
        )

        self.unprocessed_biosphere_edges = [
            edge
            for edge in self.biosphere_edges
            if edge not in self.processed_biosphere_edges
        ]

        self.unprocessed_technosphere_edges = [
            edge
            for edge in self.technosphere_edges
            if edge not in self.processed_technosphere_edges
        ]

    @staticmethod
    def _canonical_candidate_tuple(values) -> tuple:
        """Deterministic, hashable candidate tuple for cache keys."""
        if not values:
            return tuple()
        uniq = {make_hashable(v) for v in values}
        return tuple(sorted(uniq, key=repr))

    def _uses_importer_totals(self) -> bool:
        metadata = getattr(self, "method_metadata", None) or {}
        return metadata.get("global_aggregation") == "importer_totals"

    def _compute_average_cf_cached(
        self,
        *,
        candidate_suppliers,
        candidate_consumers,
        supplier_info: dict,
        consumer_info: dict,
        cf_index: dict,
        required_supplier_fields: set,
        required_consumer_fields: set,
    ):
        """
        Cross-strategy cache for compute_average_cf.

        Avoids recomputing the same (supplier signature, consumer signature,
        candidate location pools) combinations across static/dynamic/contained/global
        mapping passes.
        """

        def _normalize_result(result):
            if isinstance(result, tuple) and len(result) == 3:
                return (*result, None)
            return result

        s_fields = set(required_supplier_fields or set())
        c_fields = set(required_consumer_fields or set())
        s_fields.discard("location")
        c_fields.discard("location")

        s_sig = normalize_signature_data(supplier_info, s_fields)
        c_sig = normalize_signature_data(consumer_info, c_fields)
        s_key = make_hashable(s_sig)
        c_key = make_hashable(c_sig)
        sup_cands = self._canonical_candidate_tuple(candidate_suppliers)
        con_cands = self._canonical_candidate_tuple(candidate_consumers)
        # Even a small importer can have a high price per kg.
        use_totals = sup_cands == ("GLO",) and self._uses_importer_totals()
        minimum_share = 0.0 if use_totals else 1e-4

        key = (
            id(cf_index),
            s_key,
            c_key,
            sup_cands,
            con_cands,
            minimum_share,
            tuple(sorted(s_fields)),
            tuple(sorted(c_fields)),
        )
        cached = self._cf_avg_cache.get(key)
        if cached is not None:
            self._cf_avg_cache_hits += 1
            return _normalize_result(cached)

        persistent_key = (
            self._cf_persistent_namespace,
            s_key,
            c_key,
            sup_cands,
            con_cands,
            minimum_share,
            tuple(sorted(s_fields)),
            tuple(sorted(c_fields)),
        )
        persistent_cached = self._persistent_cf_cache_get(persistent_key)
        if persistent_cached is not None:
            self._cf_avg_cache_hits += 1
            persistent_cached = _normalize_result(persistent_cached)
            self._cf_avg_cache[key] = persistent_cached
            return persistent_cached

        self._cf_avg_cache_misses += 1
        result = compute_average_cf(
            candidate_suppliers=sup_cands,
            candidate_consumers=con_cands,
            supplier_info=supplier_info,
            consumer_info=consumer_info,
            required_supplier_fields=required_supplier_fields,
            required_consumer_fields=required_consumer_fields,
            cf_index=cf_index,
            pair_match_cache=self._cf_pair_match_cache,
            valid_pairs_cache=self._cf_valid_pairs_cache,
            stats=self._cf_runtime_stats,
            minimum_share=minimum_share,
        )
        self._cf_avg_cache[key] = result
        self._persistent_cf_cache_set(persistent_key, result)
        return result

    def _record_fallback_cf_failure(
        self,
        *,
        supplier_info,
        consumer_info,
        candidate_suppliers,
        candidate_consumers,
        direction: str,
        indices: list[tuple[int, int]] | tuple[tuple[int, int], ...],
    ) -> None:
        """
        Aggregate fallback CF misses and keep only a small debug sample.
        """
        self._fallback_cf_failures_count += 1
        msg = (
            f"Fallback CF could not be computed for supplier={supplier_info}, consumer={consumer_info} "
            f"with candidate suppliers={candidate_suppliers} and consumers={candidate_consumers}"
        )
        if len(self._fallback_cf_failure_examples) < 5:
            self._fallback_cf_failure_examples.append(msg)
        if self.logger.isEnabledFor(logging.DEBUG):
            self.logger.debug(msg)

        stage = str(getattr(self, "_current_strategy_name", "unknown"))
        for s_idx, c_idx in indices:
            key = (direction, int(s_idx), int(c_idx))
            rec = self._fallback_cf_miss_records.get(key)
            if rec is None:
                self._fallback_cf_miss_records[key] = {
                    "direction": direction,
                    "edge": (int(s_idx), int(c_idx)),
                    "first_miss_stage": stage,
                    "last_miss_stage": stage,
                    "resolved_stage": None,
                    "miss_count": 1,
                }
            else:
                rec["last_miss_stage"] = stage
                rec["miss_count"] = int(rec.get("miss_count", 0)) + 1
            self._fallback_cf_unresolved_keys.add(key)

    def _mark_fallback_cf_resolutions(self, stage_name: str) -> None:
        """
        Mark previously missed fallback edges that have since been characterized.
        """
        if not self._fallback_cf_unresolved_keys:
            return
        processed_bio = set(getattr(self, "processed_biosphere_edges", set()) or set())
        processed_tech = set(
            getattr(self, "processed_technosphere_edges", set()) or set()
        )
        for key in tuple(self._fallback_cf_unresolved_keys):
            direction, s_idx, c_idx = key
            edge = (int(s_idx), int(c_idx))
            done = (
                edge in processed_bio
                if direction == "biosphere-technosphere"
                else edge in processed_tech
            )
            if done:
                rec = self._fallback_cf_miss_records.get(key)
                if rec is not None and rec.get("resolved_stage") is None:
                    rec["resolved_stage"] = stage_name
                self._fallback_cf_unresolved_keys.discard(key)

    def _preprocess_lookups(
        self,
        restrict_supplier_positions_bio: set[int] | None = None,
        restrict_supplier_positions_tech: set[int] | None = None,
        restrict_consumer_positions: set[int] | None = None,
    ):
        """
        Preprocess supplier and consumer flows into lookup dictionaries and
        materialized reversed lookups (dict per position) plus hot-field caches.

        This version caches *base* lookups built from all flows, then constructs
        filtered, tiny lookups for just the positions in `restrict_*` for each run.

        Results populated on self:
          - supplier lookups (filtered):
              self.supplier_lookup_bio / self.supplier_lookup_tech
          - reversed (position -> key dict):
              self.reversed_supplier_lookup_bio / self.reversed_supplier_lookup_tech
              self.reversed_consumer_lookup
          - hot caches:
              self.supplier_loc_bio / self.supplier_loc_tech
              self.supplier_cls_bio / self.supplier_cls_tech
              self.consumer_loc / self.consumer_cls
          - combined supplier_lookup (back-compat):
              self.supplier_lookup
          - prefix indexes (restricted to CF-used codes):
              self.cls_prefidx_supplier_bio / self.cls_prefidx_supplier_tech
              self.cls_prefidx_consumer
        """
        # ---- Figure out required CONSUMER fields once (ignore control/metafields)
        IGNORED_FIELDS = {"matrix", "operator", "weight", "classifications", "position"}
        if not hasattr(self, "required_consumer_fields"):
            self.required_consumer_fields = {
                k
                for cf in self.raw_cfs_data
                for k in cf["consumer"].keys()
                if k not in IGNORED_FIELDS
            }

        if getattr(self, "_base_supplier_lookup_bio", None) is None:
            if self.biosphere_flows:
                self._base_supplier_lookup_bio = preprocess_flows(
                    flows_list=self.biosphere_flows,
                    mandatory_fields=self.required_supplier_fields,
                )
            else:
                self._base_supplier_lookup_bio = {}

        if getattr(self, "_base_supplier_lookup_tech", None) is None:
            if self.technosphere_flows:
                self._base_supplier_lookup_tech = preprocess_flows(
                    flows_list=self.technosphere_flows,
                    mandatory_fields=self.required_supplier_fields,
                )
            else:
                self._base_supplier_lookup_tech = {}

        if getattr(self, "_base_consumer_lookup", None) is None:
            self._base_consumer_lookup = preprocess_flows(
                flows_list=self.technosphere_flows or [],
                mandatory_fields=self.required_consumer_fields,
            )

        base_bio = self._base_supplier_lookup_bio
        base_tech = self._base_supplier_lookup_tech
        base_con = self._base_consumer_lookup

        # ---- Filter lookups down to the positions we will actually touch ----------
        def _filter_lookup(
            base: dict[tuple, list[int]], allowed: set[int] | None
        ) -> dict[tuple, list[int]]:
            if not base:
                return {}
            if allowed is None:
                # No restriction requested
                return base
            if not allowed:
                # Explicitly restrict to empty: return empty
                return {}
            out: dict[tuple, list[int]] = {}
            # Membership test is O(1) with set
            _allowed = allowed
            for key, positions in base.items():
                # positions is a list[int]; keep only those in allowed
                kept = [p for p in positions if p in _allowed]
                if kept:
                    out[key] = kept
            return out

        self.supplier_lookup_bio = _filter_lookup(
            base_bio, restrict_supplier_positions_bio
        )
        self.supplier_lookup_tech = _filter_lookup(
            base_tech, restrict_supplier_positions_tech
        )
        self.consumer_lookup = _filter_lookup(base_con, restrict_consumer_positions)

        # ---- Reversed lookups (materialized) for filtered sets --------------------
        # Map each *position* back to the (hashable) key dict used in the lookup
        def _materialize_reversed(lookup: dict[tuple, list[int]]) -> dict[int, dict]:
            # dict(key) avoids allocations during hot loops elsewhere
            return {
                pos: dict(key) for key, positions in lookup.items() for pos in positions
            }

        self.reversed_supplier_lookup_bio = _materialize_reversed(
            self.supplier_lookup_bio
        )
        self.reversed_supplier_lookup_tech = _materialize_reversed(
            self.supplier_lookup_tech
        )
        self.reversed_consumer_lookup = _materialize_reversed(self.consumer_lookup)

        self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
            "lookups: sup_tech=%d sup_bio=%d con=%d",
            len(self.reversed_supplier_lookup_tech),
            len(self.reversed_supplier_lookup_bio),
            len(self.reversed_consumer_lookup),
        )

        # ---- Enrich consumer reversed lookup with activity metadata (classifications) ----
        # Bring 'classifications' from the activity map if missing (used by class filters)
        if self.position_to_technosphere_flows_lookup:
            for idx, info in self.reversed_consumer_lookup.items():
                extra = self.position_to_technosphere_flows_lookup.get(idx, {})
                if "location" not in info and "location" in extra:
                    info["location"] = extra["location"]
                if "classifications" in extra and "classifications" not in info:
                    info["classifications"] = extra["classifications"]

            for idx, info in self.reversed_supplier_lookup_tech.items():
                extra = self.position_to_technosphere_flows_lookup.get(idx, {})

                if "location" in extra and "location" not in info:
                    info["location"] = extra["location"]

                if "classifications" in extra and "classifications" not in info:
                    info["classifications"] = extra["classifications"]

        # ---- Back-compat: merged supplier_lookup view if needed -------------------
        if self.supplier_lookup_bio and not self.supplier_lookup_tech:
            self.supplier_lookup = self.supplier_lookup_bio
        elif self.supplier_lookup_tech and not self.supplier_lookup_bio:
            self.supplier_lookup = self.supplier_lookup_tech
        else:
            merged: dict[tuple, list[int]] = {}
            for src in (self.supplier_lookup_bio, self.supplier_lookup_tech):
                for k, v in src.items():
                    if k in merged:
                        merged[k].extend(v)
                    else:
                        merged[k] = list(v)
            self.supplier_lookup = merged

        # ---- Hot-field caches (avoid dict lookups in tight loops) -----------------
        self.supplier_loc_bio = {
            i: d.get("location") for i, d in self.reversed_supplier_lookup_bio.items()
        }
        self.supplier_loc_tech = {
            i: d.get("location") for i, d in self.reversed_supplier_lookup_tech.items()
        }
        self.consumer_loc = {
            i: d.get("location") for i, d in self.reversed_consumer_lookup.items()
        }

        self.supplier_cls_bio = {
            i: _norm_cls(d.get("classifications"))
            for i, d in self.reversed_supplier_lookup_bio.items()
        }
        self.supplier_cls_tech = {
            i: _norm_cls(d.get("classifications"))
            for i, d in self.reversed_supplier_lookup_tech.items()
        }
        self.consumer_cls = {
            i: _norm_cls(d.get("classifications"))
            for i, d in self.reversed_consumer_lookup.items()
        }

        # ---- CF-needed classification prefixes (compute once per method) ----------
        if not hasattr(self, "_cf_needed_prefixes"):
            self._cf_needed_prefixes = _collect_cf_prefixes_used_by_method(
                self.raw_cfs_data
            )

        # ---- Build prefix indexes from the *filtered* caches ----------------------
        # Suppliers
        self.cls_prefidx_supplier_bio = _build_prefix_index_restricted(
            self.supplier_cls_bio, self._cf_needed_prefixes
        )
        self.cls_prefidx_supplier_tech = _build_prefix_index_restricted(
            self.supplier_cls_tech, self._cf_needed_prefixes
        )
        # Consumers (always technosphere)
        self.cls_prefidx_consumer = _build_prefix_index_restricted(
            self.consumer_cls, self._cf_needed_prefixes
        )
        self._cls_hits_cache.clear()

    def _prepare_restricted_lookups_from_unprocessed(
        self,
    ) -> tuple[set[int], set[int], set[int]]:
        """
        Build restriction sets from current unprocessed edges and ensure filtered lookups are ready.
        """
        restrict_sup_bio = {s for s, _ in self.unprocessed_biosphere_edges}
        restrict_sup_tec = {s for s, _ in self.unprocessed_technosphere_edges}
        restrict_con = {c for _, c in self.unprocessed_biosphere_edges} | {
            c for _, c in self.unprocessed_technosphere_edges
        }

        self._preprocess_lookups(
            restrict_supplier_positions_bio=restrict_sup_bio or None,
            restrict_supplier_positions_tech=restrict_sup_tec or None,
            restrict_consumer_positions=restrict_con or None,
        )
        return restrict_sup_bio, restrict_sup_tec, restrict_con

    def _filter_edges_by_location_rejects(
        self,
        edges: list[tuple[int, int]],
        direction: str,
    ) -> list[tuple[int, int]]:
        """
        Restrict fallback strategies to edges explicitly rejected by direct matching.

        `map_exchanges()` populates `eligible_edges_for_next_*` with location-mismatch
        candidates and deferred domestic geographic defaults. An empty set means
        "nothing should enter later location fallback stages", while `None` means
        the direct matcher hasn't provided a restriction.
        """

        attr = (
            "eligible_edges_for_next_bio"
            if direction == "biosphere-technosphere"
            else "eligible_edges_for_next_tech"
        )
        allowed = getattr(self, attr, None)
        if allowed is None:
            return edges
        return [edge for edge in edges if edge in allowed]

    def _normalize_redo_demand(self, demand: dict | None) -> dict | None:
        """
        Normalize redo_lcia demand keys for the active Brightway generation.

        For Brightway 2.5+, ``redo_lci`` expects integer activity ids. Accepting
        either ``{activity: amount}`` or ``{activity.id: amount}`` here makes
        redo_lcia consistent with the rest of the user-facing API.
        """

        if demand is None or bw2:
            return demand

        normalized = {}
        for key, amount in demand.items():
            normalized[getattr(key, "id", key)] = amount
        return normalized

    def _get_supplier_info(self, supplier_idx: int, direction: str) -> dict:
        """
        Robustly fetch supplier info for a row index in either direction.
        Uses filtered reversed lookups first; falls back to the full activity map.

        Ensures we also keep the hot caches (loc/cls) coherent when we fill from fallback.
        """
        if direction == "biosphere-technosphere":
            info = self.reversed_supplier_lookup_bio.get(supplier_idx)
            if info is not None:
                return info

            # Fallback for biosphere suppliers: project the dataset to the
            # *method-required* supplier fields (method-agnostic).
            try:
                ds = bw2data.get_activity(self.reversed_biosphere[supplier_idx])
            except Exception:
                ds = {}

            info = self._project_dataset_to_required_fields(
                ds=ds,
                required_fields=self.required_supplier_fields,
            )

            # Optional: lightweight debug if the projection missed any required keys
            missing = [
                k
                for k in self.required_supplier_fields
                if k not in info
                and k not in {"matrix", "operator", "weight", "position", "excludes"}
            ]
            if missing:
                self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                    "biosphere-fallback: missing required supplier keys %s for idx=%s",
                    missing,
                    supplier_idx,
                )
            return info

        # --- technosphere-technosphere
        info = self.reversed_supplier_lookup_tech.get(supplier_idx)
        if info is not None:
            return info

        # Fallback to full activity metadata for this position
        act = self.position_to_technosphere_flows_lookup.get(supplier_idx, {})
        info = dict(act) if act else {}

        # Normalize optional bits to help later class/location logic
        if "classifications" in info:
            self.supplier_cls_tech[supplier_idx] = _norm_cls(info["classifications"])
        if "location" in info:
            self.supplier_loc_tech[supplier_idx] = info["location"]

        if not info or (("location" not in info) and ("classifications" not in info)):
            act = self.position_to_technosphere_flows_lookup.get(supplier_idx, {})
            info = dict(act) if act else {}
            # keep hot caches coherent
            if "classifications" in info:
                self.supplier_cls_tech[supplier_idx] = _norm_cls(
                    info["classifications"]
                )
            if "location" in info:
                self.supplier_loc_tech[supplier_idx] = info["location"]

        return info

    def _project_dataset_to_required_fields(
        self, ds: dict, required_fields: set[str]
    ) -> dict:
        """
        Method-agnostic projection: given a BW2 dataset and the method’s
        required supplier fields, pull values from reasonable source keys.
        - Does not assume a particular LCIA method.
        - Normalizes simple container types where sensible.
        """
        out: dict = {}

        # Where to pull each logical field from (in order of preference).
        # Safe, generic mappings that work across many methods.
        FIELD_SOURCES: dict[str, tuple[str, ...]] = {
            "name": ("name",),
            "reference product": ("reference product", "reference_product"),
            "unit": ("unit",),
            "location": ("location",),
            "categories": ("categories",),
            "classifications": (
                "classifications",
                "categories",
            ),
        }

        for f in required_fields or ():
            if f in {"matrix", "operator", "weight", "position", "excludes"}:
                continue
            candidates = FIELD_SOURCES.get(f, (f,))
            val = None
            for src in candidates:
                if isinstance(ds, dict) and src in ds:
                    val = ds.get(src)
                    break
            if val is None:
                continue

            # Light normalization
            if f == "categories" and isinstance(val, (list, tuple)):
                out[f] = tuple(val)
            else:
                out[f] = val

        # If the method didn’t explicitly require classifications but they are present,
        # keep them as a free bonus (helps other methods without hurting matching).
        if "classifications" not in out:
            cls = ds.get("classifications")
            if cls is not None:
                out["classifications"] = cls
        return out

    def _get_consumer_info(self, consumer_idx):
        """
        Extract consumer information from an exchange.

        :param consumer_idx: Index of the consumer flow.
        :return: Dict with consumer attributes.
        """

        info = self.reversed_consumer_lookup.get(consumer_idx, {})
        if "location" not in info or "classifications" not in info:
            fallback = self.position_to_technosphere_flows_lookup.get(consumer_idx, {})
            if fallback:
                if "location" not in info and "location" in fallback:
                    loc = fallback["location"]
                    info["location"] = loc
                    self.consumer_loc[consumer_idx] = loc
                if "classifications" not in info and "classifications" in fallback:
                    cls = fallback["classifications"]
                    info["classifications"] = cls
                    self.consumer_cls[consumer_idx] = _norm_cls(cls)
        return info

    @lru_cache(maxsize=None)
    def _extract_excluded_subregions(self, idx: int, decomposed_exclusions: frozenset):
        """
        Get excluded subregions for a dynamic supplier or consumer.

        Dynamic residual regions such as ``RoW`` should exclude explicit sibling
        datasets, but they should not collapse just because a same-product
        global fallback dataset exists in the inventory family. A ``GLO``
        dataset is therefore treated like ``RoW``/``RoE`` here and skipped as
        an exclusion source.

        :param idx: Index of the supplier or consumer flow.
        :param decomposed_exclusions: A frozenset of decomposed exclusions for the flow.
        :return: A frozenset of excluded subregions.
        """
        decomposed_exclusions = dict(decomposed_exclusions)

        act = self.position_to_technosphere_flows_lookup.get(idx, {})
        name = act.get("name")
        reference_product = act.get("reference product")
        exclusions = self.technosphere_flows_lookup.get((name, reference_product), [])

        excluded_subregions = []
        for loc in exclusions:
            if loc in ["GLO", "RoW", "RoE"]:
                continue
            if decomposed_exclusions.get(loc):
                excluded_subregions.extend(decomposed_exclusions[loc])
            else:
                excluded_subregions.append(loc)

        self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
            "exclusions[%d]: name=%s | refprod=%s | raw=%s | excluded=%s",
            idx,
            name,
            reference_product,
            sorted(exclusions),
            sorted(excluded_subregions),
        )

        return frozenset(excluded_subregions)

    def lci(self) -> None:
        """
        Perform the life cycle inventory (LCI) calculation and extract relevant exchanges.

        This step computes the inventory matrix using Brightway2 and stores the
        biosphere and/or technosphere exchanges relevant for impact assessment.

        It also builds lookups for flow indices, supplier and consumer locations,
        and initializes flow matrices used in downstream CF mapping.

        Must be called before `map_exchanges()` or any mapping or evaluation step.

        :return: None
        """

        self.lca.lci(factorize=True)

        self.biosphere_edges = set()
        self.technosphere_edges = set()
        self.biosphere_flows = None
        self.technosphere_flow_matrix = None

        if self._uses_technosphere_supplier_matrix():
            self.technosphere_flow_matrix = build_technosphere_edges_matrix(
                self.lca.technosphere_matrix, self.lca.supply_array
            )
            self.technosphere_edges = set(
                list(zip(*self.technosphere_flow_matrix.nonzero()))
            )

        if self._uses_biosphere_supplier_matrix():
            self.biosphere_edges = set(list(zip(*self.lca.inventory.nonzero())))

        unique_biosphere_flows = set(x[0] for x in self.biosphere_edges)

        biosphere_dict = self.lca.biosphere_dict if bw2 else self.lca.dicts.biosphere
        activity_dict = self.lca.activity_dict if bw2 else self.lca.dicts.activity

        if len(unique_biosphere_flows) > 0:
            self.biosphere_flows = get_flow_matrix_positions(
                {k: v for k, v in biosphere_dict.items() if v in unique_biosphere_flows}
            )

        self.technosphere_flows = get_flow_matrix_positions(
            {k: v for k, v in activity_dict.items()}
        )

        self.reversed_activity = {v: k for k, v in activity_dict.items()}
        self.reversed_biosphere = {v: k for k, v in biosphere_dict.items()}

        # Build technosphere flow lookups as in the original implementation.
        self.position_to_technosphere_flows_lookup = {
            i["position"]: {k: i[k] for k in i if k != "position"}
            for i in self.technosphere_flows
        }

        new_version = (
            len(self.biosphere_flows) if self.biosphere_flows else 0,
            len(self.technosphere_flows) if self.technosphere_flows else 0,
        )
        if getattr(self, "_flows_version", None) != new_version:
            self._base_supplier_lookup_bio = None
            self._base_supplier_lookup_tech = None
            self._base_consumer_lookup = None
            self._flows_version = new_version

    def map_exchanges(self):
        """
        Match exchanges using the CLIPSpy/RETE adapter.
        """
        backend = getattr(self, "matcher_backend", "clips")
        if backend != "clips":
            raise ValueError(
                f"Unsupported matcher backend '{backend}'. "
                "Supported value is: 'clips'."
            )

        # Ensure inventory/edges are initialized (same behavior as apply_strategies).
        # Keep this tolerant for lightweight unit tests that instantiate via __new__.
        if hasattr(self, "biosphere_edges") and hasattr(self, "technosphere_edges"):
            edges_ready = not (
                (self.biosphere_edges is None and self.technosphere_edges is None)
                or (not self.biosphere_edges and not self.technosphere_edges)
            )
            if not edges_ready:
                self.lci()

        from .rete.adapter import map_exchanges_clips

        result = map_exchanges_clips(self)
        self._apply_domestic_pairs_zero()
        return result

    def _apply_domestic_pairs_zero(self) -> None:
        """
        Give domestic technosphere exchanges an explicit CF of 0.

        Active only when the method declares ``"domestic_pairs": "zero"``. Runs right
        after direct matching, on the exchanges whose non-location fields matched a CF
        but whose location did not, or whose geographic default was deferred
        (``eligible_edges_for_next_tech``). Among those, an
        exchange whose consumer is a country and whose supplier is that country or
        lies inside it receives CF = 0. Zero entries are recorded in ``cfs_mapping``
        so the exchange stays visible in results and is marked processed; leaving it
        unmatched would let the later strategies assign a global average.
        """
        metadata = getattr(self, "method_metadata", None) or {}
        if metadata.get("domestic_pairs") != "zero":
            return

        direction = "technosphere-technosphere"
        candidates = self._filter_edges_by_location_rejects(
            self.unprocessed_technosphere_edges, direction
        )
        for supplier_idx, consumer_idx in candidates:
            consumer_info = self._get_consumer_info(consumer_idx)
            consumer_loc = (consumer_info or {}).get("location")
            supplier_info = self._get_supplier_info(supplier_idx, direction)
            supplier_loc = supplier_info.get("location") if supplier_info else None
            if not consumer_loc or not supplier_loc:
                continue
            if not self.geo.is_domestic_pair(supplier_loc, consumer_loc):
                continue
            add_cf_entry(
                cfs_mapping=self.cfs_mapping,
                supplier_info=dict(supplier_info),
                consumer_info=dict(consumer_info),
                direction=direction,
                indices=[(supplier_idx, consumer_idx)],
                value=0,
                uncertainty=None,
                seen_positions=self._seen_positions,
            )
        self._update_unprocessed_edges()

    def map_aggregate_locations(self) -> None:
        """
        Map unmatched exchanges using CFs from broader (aggregated) regions.

        This method resolves cases where a direct match was not found by using CFs
        defined at a higher aggregation level (e.g., region = "RER" instead of "FR").

        It computes weighted averages for aggregate CFs using a user-specified
        weighting variable (e.g., population, GDP, resource use) from the method metadata.

        Typical use case: national-level exchanges matched to region-level CFs
        when no country-specific CF is available.

        Notes
        -----
        - Weight values are extracted from the `weight` field in each CF.
        - Uses a two-pass matching strategy: fast signature-based prefiltering, then fallback.

        Preconditions
        -------------
        - `lci()` must be called
        - `map_exchanges()` must be called
        - Weight metadata must be available for aggregation

        Updates
        -------
        - Extends `cfs_mapping` with newly matched aggregate CFs.
        - Updates internal lists of `processed_*` and `unprocessed_*` edges.

        :return: None
        """

        self._ensure_filtered_lookups_for_current_edges()

        self._prepare_restricted_lookups_from_unprocessed()

        self._initialize_weights()
        weight_keys = frozenset(k for k, v in self.weights.items())

        logger.info("Handling static regions…")

        for direction in ["biosphere-technosphere", "technosphere-technosphere"]:

            unprocessed_edges = (
                self.unprocessed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.unprocessed_technosphere_edges
            )
            processed_flows = (
                self.processed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.processed_technosphere_edges
            )

            processed_flows = set(processed_flows)
            edges_index = defaultdict(list)

            # Only direct location rejects should enter fallback stages.
            unprocessed_edges = self._filter_edges_by_location_rejects(
                unprocessed_edges, direction
            )

            for supplier_idx, consumer_idx in unprocessed_edges:
                if (supplier_idx, consumer_idx) in processed_flows:
                    continue

                consumer_loc = self.consumer_loc.get(consumer_idx)

                if not consumer_loc:
                    raise ValueError(
                        f"Consumer flow {consumer_idx} has no 'location' field. "
                        "Ensure all consumer flows have a valid location."
                    )

                # Get supplier info first (tech/bio aware) before reading its location
                supplier_info = self._get_supplier_info(supplier_idx, direction)

                if not supplier_info:
                    # nothing usable for this supplier; skip defensively
                    continue
                supplier_loc = supplier_info.get("location")

                edges_index[(consumer_loc, supplier_loc)].append(
                    (supplier_idx, consumer_idx)
                )

            prefiltered_groups = defaultdict(list)
            remaining_edges = []

            for (consumer_location, supplier_location), edges in edges_index.items():
                if any(
                    x in ("RoW", "RoE") for x in (consumer_location, supplier_location)
                ):
                    continue

                if supplier_location is None:
                    candidate_suppliers_locations = [
                        "__ANY__",
                    ]
                else:
                    candidate_suppliers_locations = resolve_candidate_locations(
                        geo=self.geo,
                        location=supplier_location,
                        weights=weight_keys,
                        containing=True,
                        supplier=True,
                    )

                if len(candidate_suppliers_locations) == 0:
                    candidate_suppliers_locations = [
                        supplier_location,
                    ]

                if consumer_location is None:
                    candidate_consumer_locations = [
                        "__ANY__",
                    ]
                else:
                    candidate_consumer_locations = resolve_candidate_locations(
                        geo=self.geo,
                        location=consumer_location,
                        weights=weight_keys,
                        containing=True,
                        supplier=False,
                    )

                if len(candidate_consumer_locations) == 0:
                    candidate_consumer_locations = [
                        consumer_location,
                    ]

                if (
                    supplier_location == consumer_location == "GLO"
                    and self._uses_importer_totals()
                ):
                    # Each GLO -> importer CF already sums the contributions
                    # of its suppliers. Use exactly that level of the method.
                    candidate_suppliers_locations = ["GLO"]
                    candidate_consumer_locations = sorted(
                        dst
                        for src, dst in weight_keys
                        if src == "GLO" and dst not in {"GLO", "__ANY__"}
                    )
                elif (
                    len(candidate_suppliers_locations) == 1
                    and len(candidate_consumer_locations) == 1
                ):
                    continue

                self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                    "aggregate: (con=%s, sup=%s) → cand_sup=%s | cand_con=%s | edges=%d",
                    consumer_location,
                    supplier_location,
                    candidate_suppliers_locations,
                    candidate_consumer_locations,
                    len(edges),
                )

                for supplier_idx, consumer_idx in edges:

                    supplier_info = self._get_supplier_info(supplier_idx, direction)
                    if not supplier_info:
                        # Nothing useful we can use: skip this edge defensively
                        continue

                    consumer_info = self._get_consumer_info(consumer_idx)

                    sig_fields = set(self.required_supplier_fields)
                    if self._include_cls_in_supplier_sig:
                        sig_fields.add("classifications")

                    _proj = {
                        k: supplier_info[k] for k in sig_fields if k in supplier_info
                    }
                    sig = _equality_supplier_signature_cached(make_hashable(_proj))

                    if sig in self._cached_supplier_keys:

                        prefiltered_groups[sig].append(
                            (
                                supplier_idx,
                                consumer_idx,
                                supplier_info,
                                consumer_info,
                                candidate_suppliers_locations,
                                candidate_consumer_locations,
                            )
                        )
                    else:

                        remaining_edges.append(
                            (
                                supplier_idx,
                                consumer_idx,
                                supplier_info,
                                consumer_info,
                                candidate_suppliers_locations,
                                candidate_consumer_locations,
                            )
                        )

            # Pass 1 (corrected): compute per unique (cand_sup, cand_con, consumer_sig) within each supplier group
            if len(prefiltered_groups) > 0:
                for sig, group_edges in prefiltered_groups.items():
                    memo = {}

                    def _consumer_sig(consumer_info: dict) -> tuple:
                        fields = set(self.required_consumer_fields)
                        if any(
                            "classifications" in cf["consumer"]
                            for cf in self.raw_cfs_data
                        ):
                            fields.add("classifications")
                        proj = {
                            k: consumer_info[k] for k in fields if k in consumer_info
                        }
                        return make_hashable(proj)

                    for (
                        supplier_idx,
                        consumer_idx,
                        supplier_info,
                        consumer_info,
                        cand_sup,
                        cand_con,
                    ) in group_edges:
                        # canonicalize + determinize candidate pools
                        cand_sup_s = tuple(sorted({str(x).strip() for x in cand_sup}))
                        cand_con_s = tuple(sorted({str(x).strip() for x in cand_con}))
                        c_sig = _consumer_sig(consumer_info)
                        mkey = (cand_sup_s, cand_con_s, c_sig)

                        if mkey not in memo:
                            new_cf, matched_cf_obj, agg_uncertainty, reporting_split = (
                                self._compute_average_cf_cached(
                                    candidate_suppliers=cand_sup_s,
                                    candidate_consumers=cand_con_s,
                                    supplier_info=supplier_info,
                                    consumer_info=consumer_info,
                                    required_supplier_fields=self.required_supplier_fields,
                                    required_consumer_fields=self.required_consumer_fields,
                                    cf_index=self.cf_index,
                                )
                            )
                            memo[mkey] = (
                                new_cf,
                                matched_cf_obj,
                                agg_uncertainty,
                                reporting_split,
                            )

                        new_cf, matched_cf_obj, agg_uncertainty, reporting_split = memo[
                            mkey
                        ]

                        if new_cf != 0:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=supplier_info,
                                consumer_info=consumer_info,
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=new_cf,
                                uncertainty=agg_uncertainty,
                                reporting_split=reporting_split,
                                seen_positions=self._seen_positions,
                            )

            # Pass 2
            compute_cf_memoized = compute_cf_memoized_factory(
                cf_index=self.cf_index,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
                compute_fn=self._compute_average_cf_cached,
            )

            grouped_edges = group_edges_by_signature(
                edge_list=remaining_edges,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
            )

            if len(grouped_edges) > 0:
                for (
                    s_key,
                    c_key,
                    (candidate_suppliers, candidate_consumers),
                ), edge_group in grouped_edges.items():

                    new_cf, matched_cf_obj, agg_uncertainty, reporting_split = (
                        compute_cf_memoized(
                            s_key, c_key, candidate_suppliers, candidate_consumers
                        )
                    )

                    if new_cf != 0:
                        for supplier_idx, consumer_idx in edge_group:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=dict(s_key),
                                consumer_info=dict(c_key),
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=new_cf,
                                uncertainty=agg_uncertainty,
                                reporting_split=reporting_split,
                                seen_positions=self._seen_positions,
                            )
                    else:
                        self._record_fallback_cf_failure(
                            supplier_info=s_key,
                            consumer_info=c_key,
                            candidate_suppliers=candidate_suppliers,
                            candidate_consumers=candidate_consumers,
                            direction=direction,
                            indices=edge_group,
                        )

        self._update_unprocessed_edges()
        self.applied_strategies.append("map_aggregate_locations")

    def map_dynamic_locations(self) -> None:
        """
        Handle location-matching for dynamic or relative regions such as 'RoW' or 'RoE'.

        This method computes CFs for exchanges whose consumer location is a dynamic placeholder
        like "Rest of World" (RoW) by averaging over all regions **not** explicitly covered
        by the inventory.

        It uses the known supplier-consumer relationships in the inventory to identify
        excluded subregions, and builds CFs from the remaining regions using a weighted average.

        Typical use case: inventory exchanges with generic locations that need fallback handling
        (e.g., average CF for "RoW" that excludes countries already modeled explicitly).

        Notes
        -----
        - Technosphere exchange structure is analyzed to determine uncovered locations.
        - CFs are matched using exchange signatures and spatial exclusions.
        - Weighted averages are computed from the remaining eligible subregions.

        Preconditions
        -------------
        - `lci()` and `map_exchanges()` must be called
        - `weights` must be defined (e.g., population, GDP, etc.)
        - Suitable for methods with CFs that include relative or global coverage

        Updates
        -------
        - Adds dynamic-region CFs to `cfs_mapping`
        - Updates internal lists of processed and unprocessed exchanges

        :return: None
        """

        self._ensure_filtered_lookups_for_current_edges()

        self._prepare_restricted_lookups_from_unprocessed()

        self._initialize_weights()
        weight_keys = frozenset(k for k, v in self.weights.items())

        logger.info("Handling dynamic regions…")

        for flow in self.technosphere_flows:
            key = (flow["name"], flow["reference product"])
            self.technosphere_flows_lookup[key].append(flow["location"])

        raw_exclusion_locs = {
            loc
            for locs in self.technosphere_flows_lookup.values()
            for loc in locs
            if str(loc).upper() not in {"ROW", "ROE"}
        }
        decomposed_exclusions = self.geo.batch(
            locations=list(raw_exclusion_locs), containing=True
        )
        decomposed_exclusions = frozenset(
            (k, tuple(v)) for k, v in decomposed_exclusions.items()
        )

        # ------------------------------------------------------------
        # NEW: canonicalize exclusions and cache post-resolve candidates
        # ------------------------------------------------------------
        _dyn_cand_cache: dict[tuple, tuple[str, ...]] = {}

        def _canon_exclusions(exclusions) -> frozenset:
            """Turn list/set/dict-of-weights into a stable frozenset of region codes."""
            if exclusions is None:
                return frozenset()
            if isinstance(exclusions, dict):
                return frozenset(exclusions.keys())
            try:
                return frozenset(exclusions)
            except TypeError:
                # If a single code sneaks in
                return frozenset([exclusions])

        def _dynamic_candidates(
            *, role_is_supplier: bool, exclusions
        ) -> tuple[str, ...]:
            """
            Wrap resolve_candidate_locations with:
              - canonicalized exclusions (better cache hit rate upstream),
              - local memo for the post-processing (sorted unique tuple),
              - stable cache key (role, exclusions, weights).
            """
            ex_sig = _canon_exclusions(exclusions)
            key = (role_is_supplier, ex_sig, weight_keys)
            cached = _dyn_cand_cache.get(key)
            if cached is not None:
                return cached

            # Call the underlying (already-cached) resolver with canonical args
            raw = resolve_candidate_locations(
                geo=self.geo,
                location="GLO",
                weights=weight_keys,
                containing=True,
                exceptions=ex_sig,
                supplier=role_is_supplier,
            )
            # Canonical deterministic result (sorted unique tuple)
            result = tuple(sorted(set(raw)))
            _dyn_cand_cache[key] = result
            return result

        # ------------------------------------------------------------

        for direction in ["biosphere-technosphere", "technosphere-technosphere"]:

            unprocessed_edges = (
                self.unprocessed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.unprocessed_technosphere_edges
            )
            processed_flows = (
                self.processed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.processed_technosphere_edges
            )

            processed_flows = set(processed_flows)
            prefiltered_groups = defaultdict(list)
            remaining_edges = []

            # Only direct location rejects should enter fallback stages.
            unprocessed_edges = self._filter_edges_by_location_rejects(
                unprocessed_edges, direction
            )

            for supplier_idx, consumer_idx in unprocessed_edges:
                if (supplier_idx, consumer_idx) in processed_flows:
                    continue

                consumer_info = self._get_consumer_info(consumer_idx)
                supplier_info = self._get_supplier_info(supplier_idx, direction)
                if not supplier_info:
                    # Nothing useful we can use: skip this edge defensively
                    # (or log at DEBUG)
                    continue

                supplier_loc = supplier_info.get("location")
                consumer_loc = self.consumer_loc.get(consumer_idx)

                # Skip if neither side is dynamic
                # Identify dynamic role
                _is_dyn = lambda x: isinstance(x, str) and x.upper() in {"ROW", "ROE"}
                if not (_is_dyn(supplier_loc) or _is_dyn(consumer_loc)):
                    continue

                dynamic_supplier = _is_dyn(supplier_loc)
                dynamic_consumer = _is_dyn(consumer_loc)

                # Resolve fallback candidate locations (via cached wrapper)
                if dynamic_supplier:
                    suppliers_excluded_subregions = self._extract_excluded_subregions(
                        supplier_idx, decomposed_exclusions
                    )
                    candidate_suppliers_locs = _dynamic_candidates(
                        role_is_supplier=True,
                        exclusions=suppliers_excluded_subregions,
                    )
                else:
                    if supplier_loc is None:
                        candidate_suppliers_locs = ("__ANY__",)
                    else:
                        candidate_suppliers_locs = (supplier_loc,)

                if dynamic_consumer:
                    consumers_excluded_subregions = self._extract_excluded_subregions(
                        consumer_idx, decomposed_exclusions
                    )
                    candidate_consumers_locs = _dynamic_candidates(
                        role_is_supplier=False,
                        exclusions=consumers_excluded_subregions,
                    )

                    self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                        "dynamic-cands: consumer=RoW | candidates=%d (e.g. %s...) | excluded=%d",
                        len(candidate_consumers_locs),
                        list(candidate_consumers_locs)[:20],
                        len(_canon_exclusions(consumers_excluded_subregions)),
                    )

                else:
                    if consumer_loc is None:
                        candidate_consumers_locs = ("__ANY__",)
                    else:
                        candidate_consumers_locs = (consumer_loc,)

                if dynamic_consumer and not candidate_consumers_locs:
                    self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                        "dynamic: RoW consumer collapsed to empty set after exclusions; deferring to global pass"
                    )
                    continue

                # project supplier info to the required fields (+classifications) before hashing
                sig_fields = set(self.required_supplier_fields)
                if self._include_cls_in_supplier_sig:
                    sig_fields.add("classifications")

                _proj = {k: supplier_info[k] for k in sig_fields if k in supplier_info}
                sig = _equality_supplier_signature_cached(make_hashable(_proj))

                if sig in self._cached_supplier_keys:
                    prefiltered_groups[sig].append(
                        (
                            supplier_idx,
                            consumer_idx,
                            supplier_info,
                            consumer_info,
                            candidate_suppliers_locs,
                            candidate_consumers_locs,
                        )
                    )
                else:
                    remaining_edges.append(
                        (
                            supplier_idx,
                            consumer_idx,
                            supplier_info,
                            consumer_info,
                            candidate_suppliers_locs,
                            candidate_consumers_locs,
                        )
                    )

            # Pass 1 (corrected): compute per unique (cand_sup, cand_con, consumer_sig)
            if len(prefiltered_groups) > 0:
                for sig, group_edges in prefiltered_groups.items():
                    # Build a small memo to avoid recomputing identical combos in this group
                    memo = {}

                    def _consumer_sig(consumer_info: dict) -> tuple:
                        """Hashable, filtered consumer signature (only required fields + classifications if used)."""
                        fields = set(self.required_consumer_fields)
                        if any(
                            "classifications" in cf["consumer"]
                            for cf in self.raw_cfs_data
                        ):
                            fields.add("classifications")
                        proj = {
                            k: consumer_info[k] for k in fields if k in consumer_info
                        }
                        return make_hashable(proj)

                    for (
                        supplier_idx,
                        consumer_idx,
                        supplier_info,
                        consumer_info,
                        cand_sup,
                        cand_con,
                    ) in group_edges:

                        # Deterministic candidate lists (avoid order-dependent averaging)
                        cand_sup_s = tuple(sorted(set(cand_sup)))
                        cand_con_s = tuple(sorted(set(cand_con)))

                        c_sig = _consumer_sig(consumer_info)
                        memo_key = (cand_sup_s, cand_con_s, c_sig)

                        if memo_key not in memo:

                            new_cf, matched_cf_obj, agg_uncertainty, reporting_split = (
                                self._compute_average_cf_cached(
                                    candidate_suppliers=cand_sup_s,
                                    candidate_consumers=cand_con_s,
                                    supplier_info=supplier_info,
                                    consumer_info=consumer_info,
                                    required_supplier_fields=self.required_supplier_fields,
                                    required_consumer_fields=self.required_consumer_fields,
                                    cf_index=self.cf_index,
                                )
                            )
                            memo[memo_key] = (
                                new_cf,
                                matched_cf_obj,
                                agg_uncertainty,
                                reporting_split,
                            )

                        new_cf, matched_cf_obj, agg_uncertainty, reporting_split = memo[
                            memo_key
                        ]

                        if new_cf:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=supplier_info,
                                consumer_info=consumer_info,
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=new_cf,
                                uncertainty=agg_uncertainty,
                                reporting_split=reporting_split,
                                seen_positions=self._seen_positions,
                            )
                        else:
                            self._record_fallback_cf_failure(
                                supplier_info=supplier_info,
                                consumer_info=consumer_info,
                                candidate_suppliers=list(cand_sup_s),
                                candidate_consumers=list(cand_con_s),
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                            )

            # Pass 2
            compute_cf_memoized = compute_cf_memoized_factory(
                cf_index=self.cf_index,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
                compute_fn=self._compute_average_cf_cached,
            )

            grouped_edges = group_edges_by_signature(
                edge_list=remaining_edges,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
            )

            if len(grouped_edges) > 0:
                for (
                    s_key,
                    c_key,
                    (candidate_supplier_locations, candidate_consumer_locations),
                ), edge_group in grouped_edges.items():

                    new_cf, matched_cf_obj, agg_uncertainty, reporting_split = (
                        compute_cf_memoized(
                            s_key,
                            c_key,
                            candidate_supplier_locations,
                            candidate_consumer_locations,
                        )
                    )

                    if new_cf:
                        for supplier_idx, consumer_idx in edge_group:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=dict(s_key),
                                consumer_info=dict(c_key),
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=new_cf,
                                uncertainty=agg_uncertainty,
                                reporting_split=reporting_split,
                                seen_positions=self._seen_positions,
                            )
                    else:
                        self._record_fallback_cf_failure(
                            supplier_info=s_key,
                            consumer_info=c_key,
                            candidate_suppliers=candidate_supplier_locations,
                            candidate_consumers=candidate_consumer_locations,
                            direction=direction,
                            indices=edge_group,
                        )

        self._update_unprocessed_edges()
        self.applied_strategies.append("map_dynamic_locations")

    def map_contained_locations(self) -> None:
        """
        Resolve unmatched exchanges by assigning CFs from spatially containing regions.

        This method assigns a CF to an exchange based on a broader geographic area that
        contains the exchange's region. For example, if no CF exists for "Québec", but
        a CF exists for "Canada", that CF will be used.

        It is typically used when the method file contains national-level CFs but the
        inventory includes subnational or otherwise finer-grained locations.

        Notes
        -----
        - Uses a geographic containment hierarchy to resolve matches (e.g., geo aggregation trees).
        - Only uncharacterized exchanges are considered.
        - This is conceptually the inverse of `map_aggregate_locations()`.

        Preconditions
        -------------
        - `lci()` and `map_exchanges()` must be called
        - A geo containment structure must be defined or inferred

        Updates
        -------
        - Adds fallback CFs to `cfs_mapping`
        - Updates internal tracking of processed edges

        :return: None
        """

        self._ensure_filtered_lookups_for_current_edges()

        self._prepare_restricted_lookups_from_unprocessed()

        self._initialize_weights()

        logger.info("Handling contained locations…")

        def _geo_contains(container: str, member: str) -> bool:
            """Return True if `container` geographically contains `member`."""
            if not container or not member:
                return False

            try:
                result = self.geo.batch(locations=[member], containing=False) or {}
                containers = result.get(member, [])
            except Exception as e:
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(
                        "geo-contains: batch error member=%s err=%s", member, e
                    )
                return False

            return str(container).strip().upper() in {
                str(c).strip().upper() for c in containers
            }

        # Respect wildcard suppliers in method keys (e.g., ('__ANY__','RER'))
        supplier_wildcard = any(k[0] == "__ANY__" for k in self.weights.keys())
        available_consumer_locs = sorted({loc for _, loc in self.weights.keys()})

        for direction in ["biosphere-technosphere", "technosphere-technosphere"]:

            unprocessed_edges = (
                self.unprocessed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.unprocessed_technosphere_edges
            )
            processed_flows = (
                self.processed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.processed_technosphere_edges
            )

            processed_flows = set(processed_flows)
            edges_index = defaultdict(list)

            # Only direct location rejects should enter fallback stages.
            unprocessed_edges = self._filter_edges_by_location_rejects(
                unprocessed_edges, direction
            )

            for supplier_idx, consumer_idx in unprocessed_edges:
                if (supplier_idx, consumer_idx) in processed_flows:
                    continue

                consumer_loc = self.consumer_loc.get(consumer_idx)

                if not consumer_loc:
                    raise ValueError(
                        f"Consumer flow {consumer_idx} has no 'location' field. "
                        "Ensure all consumer flows have a valid location."
                    )

                # Get supplier info first (tech/bio aware) before reading its location
                supplier_info = self._get_supplier_info(supplier_idx, direction)

                if not supplier_info:
                    continue
                supplier_loc = supplier_info.get("location")

                edges_index[(consumer_loc, supplier_loc)].append(
                    (supplier_idx, consumer_idx)
                )

            prefiltered_groups = defaultdict(list)
            remaining_edges = []

            for (consumer_location, supplier_location), edges in edges_index.items():
                if any(
                    x in ("RoW", "RoE") for x in (consumer_location, supplier_location)
                ):
                    continue

                # Supplier: if CFs use wildcard on supplier side, stick to '__ANY__'.
                # Otherwise, keep the supplier's own location (no up/down traversal here).

                if supplier_wildcard:
                    candidate_suppliers_locations = ["__ANY__"]
                elif supplier_location is None:
                    candidate_suppliers_locations = ["__ANY__"]
                else:
                    candidate_suppliers_locations = [supplier_location]

                # Consumer: climb to the nearest containing region (e.g., IT → RER),
                # limited to locations actually present on the consumer side of method keys.

                # Consumer: climb to the nearest containing region present in the method (prefer non-GLO)
                if consumer_location is None:
                    candidate_consumer_locations = ["__ANY__"]
                else:
                    # Consider only method regions on the consumer side (exclude __ANY__/GLO at first)
                    available_non_global = [
                        loc
                        for loc in available_consumer_locs
                        if loc not in {"__ANY__", "GLO"}
                    ]

                    # Try to find the nearest method region that contains the inventory region
                    # Prioritize a stable order that tends to pick the smallest sensible container;
                    # if you want to strongly prefer RER when present, keep it first.
                    ordered = sorted(available_non_global)

                    # Probe each candidate method region (non-GLO) once so we see what children they claim
                    nearest = next(
                        (
                            cand
                            for cand in ordered
                            if _geo_contains(cand, consumer_location)
                        ),
                        None,
                    )

                    self.logger.isEnabledFor(logging.DEBUG) and self.logger.debug(
                        "contained: consumer %s -> nearest method container %s (ordered candidates=%s)",
                        consumer_location,
                        nearest,
                        ordered,
                    )

                    if nearest is not None:
                        candidate_consumer_locations = [nearest]
                    else:
                        # Nothing but GLO contains this region (or geo data is missing). Leave empty here
                        # so this pass skips; the global pass will handle it.
                        candidate_consumer_locations = []

                # If we couldn't find any suitable consumer region to climb to, skip.

                if not candidate_consumer_locations:
                    continue

                for supplier_idx, consumer_idx in edges:
                    supplier_info = self._get_supplier_info(supplier_idx, direction)
                    if not supplier_info:
                        # Nothing useful we can use: skip this edge defensively
                        # (or log at DEBUG)
                        continue
                    consumer_info = self._get_consumer_info(consumer_idx)

                    sig_fields = set(self.required_supplier_fields)
                    if self._include_cls_in_supplier_sig:
                        sig_fields.add("classifications")

                    _proj = {
                        k: supplier_info[k] for k in sig_fields if k in supplier_info
                    }
                    sig = _equality_supplier_signature_cached(make_hashable(_proj))

                    if sig in self._cached_supplier_keys:
                        prefiltered_groups[sig].append(
                            (
                                supplier_idx,
                                consumer_idx,
                                supplier_info,
                                consumer_info,
                                candidate_suppliers_locations,
                                candidate_consumer_locations,
                            )
                        )
                    else:
                        remaining_edges.append(
                            (
                                supplier_idx,
                                consumer_idx,
                                supplier_info,
                                consumer_info,
                                candidate_suppliers_locations,
                                candidate_consumer_locations,
                            )
                        )

            # Pass 1: compute per unique (cand_sup, cand_con, consumer_sig) within each supplier group
            if len(prefiltered_groups) > 0:
                for sig, group_edges in prefiltered_groups.items():
                    memo = {}

                    def _consumer_sig(consumer_info: dict) -> tuple:
                        fields = set(self.required_consumer_fields)
                        if any(
                            "classifications" in cf["consumer"]
                            for cf in self.raw_cfs_data
                        ):
                            fields.add("classifications")
                        proj = {
                            k: consumer_info[k] for k in fields if k in consumer_info
                        }
                        return make_hashable(proj)

                    for (
                        supplier_idx,
                        consumer_idx,
                        supplier_info,
                        consumer_info,
                        cand_sup,
                        cand_con,
                    ) in group_edges:
                        # Canonicalize candidate pools so equivalent edges share memoized results.
                        cand_sup_s = tuple(sorted({str(x).strip() for x in cand_sup}))
                        cand_con_s = tuple(sorted({str(x).strip() for x in cand_con}))
                        c_sig = _consumer_sig(consumer_info)
                        mkey = (cand_sup_s, cand_con_s, c_sig)

                        if mkey not in memo:
                            (
                                new_cf,
                                matched_cf_obj,
                                agg_uncertainty,
                                _reporting_split,
                            ) = self._compute_average_cf_cached(
                                candidate_suppliers=cand_sup_s,
                                candidate_consumers=cand_con_s,
                                supplier_info=supplier_info,
                                consumer_info=consumer_info,
                                required_supplier_fields=self.required_supplier_fields,
                                required_consumer_fields=self.required_consumer_fields,
                                cf_index=self.cf_index,
                            )
                            memo[mkey] = (
                                new_cf,
                                matched_cf_obj,
                                agg_uncertainty,
                                _reporting_split,
                            )

                        new_cf, matched_cf_obj, agg_uncertainty, _reporting_split = (
                            memo[mkey]
                        )

                        if new_cf != 0:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=supplier_info,
                                consumer_info=consumer_info,
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=new_cf,
                                uncertainty=agg_uncertainty,
                                seen_positions=self._seen_positions,
                            )

            # Pass 2
            compute_cf_memoized = compute_cf_memoized_factory(
                cf_index=self.cf_index,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
                compute_fn=self._compute_average_cf_cached,
            )

            grouped_edges = group_edges_by_signature(
                edge_list=remaining_edges,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
            )

            if len(grouped_edges) > 0:
                for (
                    supplier_info,
                    consumer_info,
                    (candidate_suppliers, candidate_consumers),
                ), edge_group in grouped_edges.items():

                    new_cf, matched_cf_obj, agg_uncertainty, _reporting_split = (
                        compute_cf_memoized(
                            supplier_info,
                            consumer_info,
                            candidate_suppliers,
                            candidate_consumers,
                        )
                    )
                    if new_cf:
                        for supplier_idx, consumer_idx in edge_group:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=dict(supplier_info),
                                consumer_info=dict(consumer_info),
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=new_cf,
                                uncertainty=agg_uncertainty,
                                seen_positions=self._seen_positions,
                            )
                    else:
                        self._record_fallback_cf_failure(
                            supplier_info=supplier_info,
                            consumer_info=consumer_info,
                            candidate_suppliers=candidate_suppliers,
                            candidate_consumers=candidate_consumers,
                            direction=direction,
                            indices=edge_group,
                        )

        self._update_unprocessed_edges()
        self.applied_strategies.append("map_contained_locations")

    def map_remaining_locations_to_global(self) -> None:
        """
        Assign global fallback CFs to exchanges that remain unmatched after all regional mapping steps.

        This method ensures that all eligible exchanges are characterized by assigning a CF
        from the global region ("GLO") when no direct, aggregate, dynamic, or containing region match
        has been found.

        It is the last step in the regional mapping cascade.

        Notes
        -----
        - Uses a weighted global average if multiple CFs exist for the same exchange type.
        - If no global CF exists for a given exchange, it remains uncharacterized.
        - This step guarantees that the system-wide score is computable unless coverage is zero.

        Preconditions
        -------------
        - `lci()` and `map_exchanges()` must be called
        - Should follow other mapping steps: `map_aggregate_locations()`, `map_dynamic_locations()`, etc.

        Updates
        -------
        - Adds fallback CFs to `cfs_mapping`
        - Marks remaining exchanges as processed

        :return: None
        """

        self._ensure_filtered_lookups_for_current_edges()

        self._prepare_restricted_lookups_from_unprocessed()

        self._initialize_weights()
        weight_keys = frozenset(k for k, v in self.weights.items())

        logger.info("Handling remaining exchanges…")

        # Resolve candidate locations for GLO once using utility
        # NOTE: containing=False → return contained regions of GLO (i.e., the world)
        global_supplier_locs = resolve_candidate_locations(
            geo=self.geo,
            location="GLO",
            weights=weight_keys,
            containing=True,
            supplier=True,
        )
        global_consumer_locs = resolve_candidate_locations(
            geo=self.geo,
            location="GLO",
            weights=weight_keys,
            containing=True,
            supplier=False,
        )

        sup_keys = {k[0] for k in self.weights.keys()}
        con_keys = {k[1] for k in self.weights.keys()}
        supplier_wildcard = "__ANY__" in sup_keys

        supplier_global_pool = list(global_supplier_locs or [])
        if "GLO" in sup_keys:
            supplier_global_pool.append("GLO")
        if "__ANY__" in sup_keys:
            supplier_global_pool.append("__ANY__")
        supplier_global_pool = sorted(
            {str(x).strip() for x in supplier_global_pool if x is not None}
        )
        if not supplier_global_pool:
            supplier_global_pool = ["__ANY__"]

        consumer_global_pool = list(global_consumer_locs or [])
        if "GLO" in con_keys:
            consumer_global_pool.append("GLO")
        if "__ANY__" in con_keys:
            consumer_global_pool.append("__ANY__")
        consumer_global_pool = sorted(
            {str(x).strip() for x in consumer_global_pool if x is not None}
        )
        if not consumer_global_pool:
            consumer_global_pool = ["__ANY__"]

        for direction in ["biosphere-technosphere", "technosphere-technosphere"]:

            unprocessed_edges = (
                self.unprocessed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.unprocessed_technosphere_edges
            )
            processed_flows = (
                self.processed_biosphere_edges
                if direction == "biosphere-technosphere"
                else self.processed_technosphere_edges
            )
            processed_flows = set(processed_flows)
            edges_index = defaultdict(list)

            # Only direct location rejects should enter fallback stages.
            unprocessed_edges = self._filter_edges_by_location_rejects(
                unprocessed_edges, direction
            )

            for supplier_idx, consumer_idx in unprocessed_edges:
                if (supplier_idx, consumer_idx) in processed_flows:
                    continue

                consumer_loc = self.consumer_loc.get(consumer_idx)

                if not consumer_loc:
                    raise ValueError(
                        f"Consumer flow {consumer_idx} has no 'location' field. "
                        "Ensure all consumer flows have a valid location."
                    )

                # Get supplier info first (tech/bio aware) before reading its location
                supplier_info = self._get_supplier_info(supplier_idx, direction)

                if not supplier_info:
                    continue
                supplier_loc = supplier_info.get("location")

                edges_index[(consumer_loc, supplier_loc)].append(
                    (supplier_idx, consumer_idx)
                )

            prefiltered_groups = defaultdict(list)
            remaining_edges = []

            for (consumer_location, supplier_location), edges in edges_index.items():

                if supplier_location is None and "__ANY__" in supplier_global_pool:
                    candidate_suppliers_locations = ["__ANY__"]
                else:
                    candidate_suppliers_locations = supplier_global_pool

                if consumer_location is None:
                    candidate_consumers_locations = [
                        "__ANY__",
                    ]
                else:
                    candidate_consumers_locations = consumer_global_pool

                for supplier_idx, consumer_idx in edges:

                    supplier_info = self._get_supplier_info(supplier_idx, direction)
                    if not supplier_info:
                        # Nothing useful we can use: skip this edge defensively
                        continue
                    consumer_info = self._get_consumer_info(consumer_idx)

                    sig_fields = set(self.required_supplier_fields)
                    if self._include_cls_in_supplier_sig:
                        sig_fields.add("classifications")

                    _proj = {
                        k: supplier_info[k] for k in sig_fields if k in supplier_info
                    }
                    sig = _equality_supplier_signature_cached(make_hashable(_proj))

                    if sig in self._cached_supplier_keys:
                        prefiltered_groups[sig].append(
                            (
                                supplier_idx,
                                consumer_idx,
                                supplier_info,
                                consumer_info,
                                candidate_suppliers_locations,
                                candidate_consumers_locations,
                            )
                        )
                    else:
                        remaining_edges.append(
                            (
                                supplier_idx,
                                consumer_idx,
                                supplier_info,
                                consumer_info,
                                candidate_suppliers_locations,
                                candidate_consumers_locations,
                            )
                        )

            # ---- Pass 1 (prefiltered_groups) ----
            if len(prefiltered_groups) > 0:
                for sig, group_edges in prefiltered_groups.items():
                    supplier_info = group_edges[0][2]
                    consumer_info = group_edges[0][3]

                    # 1) Try DIRECT GLO on the CONSUMER side
                    #    Supplier candidates: keep as-is if present, else "__ANY__"
                    if supplier_wildcard:
                        direct_sup_candidates = [
                            loc
                            for loc in ("GLO", "__ANY__")
                            if loc in supplier_global_pool
                        ] or list(supplier_global_pool)
                    else:
                        sup_loc = supplier_info.get("location")
                        direct_sup_candidates = [sup_loc] if sup_loc is not None else []
                        if "GLO" in supplier_global_pool:
                            direct_sup_candidates.append("GLO")
                        if "__ANY__" in supplier_global_pool:
                            direct_sup_candidates.append("__ANY__")
                        direct_sup_candidates = list(
                            dict.fromkeys(
                                str(x).strip()
                                for x in direct_sup_candidates
                                if x is not None
                            )
                        )
                    direct_con_candidates = ["GLO"]

                    # compute_average_cf already ignores fields not present in CFs,
                    # so if supplier 'location' isn't in CF schema, it won't block matches.
                    (
                        glo_cf,
                        matched_cf_obj,
                        glo_unc,
                        reporting_split,
                    ) = self._compute_average_cf_cached(
                        candidate_suppliers=direct_sup_candidates,
                        candidate_consumers=direct_con_candidates,
                        supplier_info=supplier_info,
                        consumer_info=consumer_info,
                        required_supplier_fields=self.required_supplier_fields,
                        required_consumer_fields=self.required_consumer_fields,
                        cf_index=self.cf_index,
                    )

                    if glo_cf != 0:
                        for supplier_idx, consumer_idx, _, _, _, _ in group_edges:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=supplier_info,
                                consumer_info=consumer_info,
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=glo_cf,
                                uncertainty=(
                                    glo_unc
                                    if glo_unc is not None
                                    else (
                                        matched_cf_obj.get("uncertainty")
                                        if matched_cf_obj
                                        else None
                                    )
                                ),
                                reporting_split=reporting_split,
                                seen_positions=self._seen_positions,
                            )
                        continue  # done with this group
                    # If direct GLO fallback didn't work, keep these edges for pass 2.
                    remaining_edges.extend(group_edges)

            # ---- Pass 2 (grouped_edges) ----
            compute_cf_memoized = compute_cf_memoized_factory(
                cf_index=self.cf_index,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
                compute_fn=self._compute_average_cf_cached,
            )

            grouped_edges = group_edges_by_signature(
                edge_list=remaining_edges,
                required_supplier_fields=self.required_supplier_fields,
                required_consumer_fields=self.required_consumer_fields,
            )

            if len(grouped_edges) > 0:
                for (
                    s_key,
                    c_key,
                    (candidate_suppliers, candidate_consumers),
                ), edge_group in grouped_edges.items():

                    glo_cf, matched_cf_obj, glo_unc, reporting_split = (
                        compute_cf_memoized(
                            s_key, c_key, candidate_suppliers, candidate_consumers
                        )
                    )

                    if glo_cf != 0:
                        for supplier_idx, consumer_idx in edge_group:
                            add_cf_entry(
                                cfs_mapping=self.cfs_mapping,
                                supplier_info=dict(s_key),
                                consumer_info=dict(c_key),
                                direction=direction,
                                indices=[(supplier_idx, consumer_idx)],
                                value=glo_cf,
                                uncertainty=(
                                    glo_unc
                                    if glo_unc is not None
                                    else (
                                        matched_cf_obj.get("uncertainty")
                                        if matched_cf_obj
                                        else None
                                    )
                                ),
                                reporting_split=reporting_split,
                                seen_positions=self._seen_positions,
                            )
                        continue

        self._update_unprocessed_edges()
        self.applied_strategies.append("map_remaining_locations_to_global")

    def apply_strategies(self, strategies: list[str] | None = None) -> "EdgeLCIA":
        """
        Execute mapping strategies (strings only) in order.

        If `strategies` is None, read from:
          self.method_metadata["strategies"] (must be a list of strings).

        Valid names:
          - "map_exchanges"
          - "map_aggregate_locations"
          - "map_dynamic_locations"
          - "map_contained_locations"
          - "map_remaining_locations_to_global"

        :params strategies: list of strategy names to apply in order, or None to read from metadata.
        :return: None

        """

        # ---- discover strategies from metadata if not provided
        if strategies is None:
            md = getattr(self, "method_metadata", None) or {}
            strategies = md.get("strategies")

        if strategies is None:
            self.logger.info("No 'strategies' found; nothing to apply.")
            print("No 'strategies' found; nothing to apply.")
            return self

        if not isinstance(strategies, (list, tuple)) or not all(
            isinstance(s, str) for s in strategies
        ):
            raise TypeError("'strategies' must be a list/tuple of strings")

        # Reset per-run CF average cache.
        if not hasattr(self, "_cf_avg_cache"):
            self._cf_avg_cache = {}
        else:
            self._cf_avg_cache.clear()
        if not hasattr(self, "_cf_pair_match_cache"):
            self._cf_pair_match_cache = {}
        else:
            self._cf_pair_match_cache.clear()
        if not hasattr(self, "_cf_valid_pairs_cache"):
            self._cf_valid_pairs_cache = {}
        else:
            self._cf_valid_pairs_cache.clear()
        self._cf_runtime_stats = {}
        self._cf_avg_cache_hits = 0
        self._cf_avg_cache_misses = 0
        self._cf_persistent_hits = 0
        self._cf_persistent_misses = 0
        self._cf_persistent_errors = 0
        self._fallback_cf_failures_count = 0
        self._fallback_cf_failure_examples = []
        self._fallback_cf_miss_records = {}
        self._fallback_cf_unresolved_keys = set()

        # ---- dispatch table
        dispatch = {
            "map_exchanges": getattr(self, "map_exchanges", None),
            "map_aggregate_locations": getattr(self, "map_aggregate_locations", None),
            "map_dynamic_locations": getattr(self, "map_dynamic_locations", None),
            "map_contained_locations": getattr(self, "map_contained_locations", None),
            "map_remaining_locations_to_global": getattr(
                self, "map_remaining_locations_to_global", None
            ),
        }

        # ---- validate names
        for name in strategies:
            if name not in dispatch or not callable(dispatch[name]):
                raise AttributeError(f"Unknown or unavailable strategy '{name}'.")

        # ---- ensure inventory is ready
        edges_ready = not (
            (self.biosphere_edges is None and self.technosphere_edges is None)
            or (not self.biosphere_edges and not self.technosphere_edges)
        )

        if not edges_ready:
            self.lci()

        # ---- execute
        self.logger.info("Applying strategies: %s", strategies)
        self.strategy_match_counts = []
        stage_labels = {
            "map_exchanges": ("Finding direct matches", 1),
            "map_aggregate_locations": ("Resolving aggregate locations", 2),
            "map_dynamic_locations": ("Resolving dynamic locations", 3),
            "map_contained_locations": ("Resolving contained locations", 4),
            "map_remaining_locations_to_global": ("Resolving global locations", 5),
        }
        stage_label_width = max(len(label) for label, _ in stage_labels.values())

        for name in strategies:
            fn = dispatch[name]
            before = Counter(
                direction for direction, _, _ in getattr(self, "_seen_positions", set())
            )
            t0 = time.perf_counter()
            self.logger.info("Running %s()", name)
            self._current_strategy_name = name
            if name in stage_labels:
                stage_label, step = stage_labels[name]
                print(f"{stage_label.ljust(stage_label_width)} [{step}/5]")
            fn()
            self._mark_fallback_cf_resolutions(name)
            after = Counter(
                direction for direction, _, _ in getattr(self, "_seen_positions", set())
            )
            self.strategy_match_counts.append(
                {
                    "strategy": name,
                    "new_biosphere_matches": max(
                        0,
                        after.get("biosphere-technosphere", 0)
                        - before.get("biosphere-technosphere", 0),
                    ),
                    "new_technosphere_matches": max(
                        0,
                        after.get("technosphere-technosphere", 0)
                        - before.get("technosphere-technosphere", 0),
                    ),
                    "cumulative_matches": len(getattr(self, "_seen_positions", set())),
                }
            )
            self.logger.info("Finished %s in %.3fs", name, time.perf_counter() - t0)
        self._current_strategy_name = None

        total_cf_avg_calls = self._cf_avg_cache_hits + self._cf_avg_cache_misses
        if self.logger.isEnabledFor(logging.DEBUG):
            hit_rate = (
                (self._cf_avg_cache_hits / total_cf_avg_calls) * 100.0
                if total_cf_avg_calls
                else 0.0
            )
            self.logger.debug(
                "CF average cache stats: calls=%d, hits=%d, misses=%d, hit_rate=%.2f%%, cache_size=%d",
                total_cf_avg_calls,
                self._cf_avg_cache_hits,
                self._cf_avg_cache_misses,
                hit_rate,
                len(self._cf_avg_cache),
            )
            self.logger.debug(
                "CF runtime caches: pair_match_cache_size=%d, valid_pairs_cache_size=%d, "
                "pair_match_hits=%d, pair_match_misses=%d, valid_pairs_hits=%d, valid_pairs_misses=%d, process_cf_list_calls=%d",
                len(self._cf_pair_match_cache),
                len(self._cf_valid_pairs_cache),
                int(self._cf_runtime_stats.get("pair_match_cache_hits", 0)),
                int(self._cf_runtime_stats.get("pair_match_cache_misses", 0)),
                int(self._cf_runtime_stats.get("valid_pairs_cache_hits", 0)),
                int(self._cf_runtime_stats.get("valid_pairs_cache_misses", 0)),
                int(self._cf_runtime_stats.get("process_cf_list_calls", 0)),
            )
            self.logger.debug(
                "CF persistent cache: enabled=%s, path=%s, hits=%d, misses=%d, errors=%d",
                self._cf_persistent_cache_enabled,
                self._cf_persistent_cache_path,
                self._cf_persistent_hits,
                self._cf_persistent_misses,
                self._cf_persistent_errors,
            )
        if self._fallback_cf_failures_count:
            unique_missed_edges = len(self._fallback_cf_miss_records)
            print(
                f"Warning: {self._fallback_cf_failures_count} fallback miss event(s) "
                f"across {unique_missed_edges} unique edge(s)."
            )
            resolved_later = sum(
                1
                for rec in self._fallback_cf_miss_records.values()
                if rec.get("resolved_stage") is not None
            )
            unresolved_now = len(self._fallback_cf_unresolved_keys)
            print(
                f"Fallback follow-up: {resolved_later} edge(s) were resolved later; "
                f"{unresolved_now} edge(s) remain unmatched."
            )
            if self.logger.isEnabledFor(logging.DEBUG):
                self.logger.debug(
                    "Sample fallback CF misses (up to 5): %s",
                    self._fallback_cf_failure_examples,
                )
        return self

    def evaluate_cfs(self, scenario_idx: str | int = 0, scenario=None):
        """
        Evaluate the characterization factors (CFs) based on expressions, parameters, and uncertainty.

        This step computes the numeric CF values that will populate the characterization matrix.

        Depending on the method and configuration, it supports:
        - Symbolic CFs (e.g., "28 * (1 + 0.01 * (co2ppm - 410))")
        - Scenario-based parameter substitution
        - Uncertainty propagation via Monte Carlo simulation

        Parameters
        ----------
        scenario_idx : str or int, optional
            The scenario index (or year) for time/parameter-dependent evaluation. Defaults to 0.
        scenario : str, optional
            Name of the scenario to evaluate (overrides the default one set in `__init__`).

        Behavior
        --------
        - If `use_distributions=True` and `iterations > 1`, a 3D sparse matrix is created
          (i, j, k) where k indexes Monte Carlo iterations.
        - If symbolic expressions are present, they are resolved using the parameter set
          for the selected scenario and year.
        - Missing numeric years are interpolated only when the method metadata
          declares the supported interpolation policy; otherwise parameter
          lookup keeps the legacy exact-or-last fallback.
        - If deterministic, builds a 2D matrix with direct values.

        Notes
        -----
        - Must be called before `lcia()` to populate the CF matrix.
        - Parameters are pulled from the method file or passed manually via `parameters`.


        Raises
        ------
        ValueError
            If the requested scenario is not found in the parameter dictionary.


        Updates
        -------
        - Sets `characterization_matrix`
        - Populates `scenario_cfs` with resolved CFs

        :return: None
        """

        if self.use_distributions and self.iterations > 1:
            coord_blocks = {"biosphere": [], "technosphere": []}
            data_blocks = {"biosphere": [], "technosphere": []}
            sample_cache = {}
            k_index = np.arange(self.iterations, dtype=np.int64)
            scenario_name = self._resolve_scenario_name(scenario)

            resolved_params = self._resolve_parameters_for_scenario(
                scenario_idx, scenario_name
            )
            interpolation_policy = self._interpolation_policy()

            self._last_eval_scenario_name = scenario_name
            self._last_eval_scenario_idx = scenario_idx

            unique = {}
            for cf in self.cfs_mapping:
                pos_key = (
                    str(cf.get("direction", "")).strip().lower(),
                    tuple(sorted(cf["positions"])),
                )
                unique[pos_key] = cf

            self.cfs_mapping = list(unique.values())
            active_matrix_types = set()

            for cf in self.cfs_mapping:
                matrix_type = self._matrix_type_for_direction(cf.get("direction"))
                active_matrix_types.add(matrix_type)

                key = make_distribution_key(cf)
                if key is None:
                    samples = sample_cf_distribution(
                        cf=cf,
                        n=self.iterations,
                        parameters=resolved_params,
                        random_state=self.random_state,
                        use_distributions=self.use_distributions,
                        SAFE_GLOBALS=self.SAFE_GLOBALS,
                        scenario_idx=scenario_idx,
                        scenario_name=scenario_name,
                        interpolation_policy=interpolation_policy,
                    )
                elif key in sample_cache:
                    samples = sample_cache[key]
                else:
                    rng = get_rng_for_key(key, self.random_seed)
                    samples = sample_cf_distribution(
                        cf=cf,
                        n=self.iterations,
                        parameters=resolved_params,
                        random_state=rng,
                        use_distributions=self.use_distributions,
                        SAFE_GLOBALS=self.SAFE_GLOBALS,
                        scenario_idx=scenario_idx,
                        scenario_name=scenario_name,
                        interpolation_policy=interpolation_policy,
                    )
                    sample_cache[key] = samples

                neg = (cf.get("uncertainty") or {}).get("negative", 0)
                if neg == 1:
                    samples = -samples
                samples = np.asarray(samples, dtype=float)
                positions = np.asarray(cf["positions"], dtype=np.int64)
                if positions.size == 0:
                    continue

                i_block = np.repeat(positions[:, 0], self.iterations)
                j_block = np.repeat(positions[:, 1], self.iterations)
                k_block = np.tile(k_index, positions.shape[0])
                v_block = np.tile(samples, positions.shape[0])

                coord_blocks[matrix_type].append(np.vstack((i_block, j_block, k_block)))
                data_blocks[matrix_type].append(v_block)

            self.characterization_matrices = {"biosphere": None, "technosphere": None}
            for matrix_type in sorted(active_matrix_types):
                if coord_blocks[matrix_type]:
                    coords = np.concatenate(coord_blocks[matrix_type], axis=1)
                    data = np.concatenate(data_blocks[matrix_type])
                else:
                    coords = np.empty((3, 0), dtype=np.int64)
                    data = np.empty((0,), dtype=float)

                if data.size:
                    order = np.lexsort((coords[2], coords[1], coords[0]))
                    coords = coords[:, order]
                    data = data[order]

                n_rows, n_cols = self._matrix_shape_for_type(matrix_type)
                matrix = sparse.COO(
                    coords=coords,
                    data=data,
                    shape=(n_rows, n_cols, self.iterations),
                )
                self.characterization_matrices[matrix_type] = make_coo_deterministic(
                    matrix
                )

            self.scenario_cfs_by_matrix = {"biosphere": [], "technosphere": []}
            self.scenario_cfs = [{"positions": [], "value": 0}]
            self._sync_characterization_aliases()

        else:
            self.scenario_cfs = []
            self.scenario_cfs_by_matrix = {"biosphere": [], "technosphere": []}
            self.characterization_matrices = {"biosphere": None, "technosphere": None}
            scenario_name = self._resolve_scenario_name(scenario)

            resolved_params = self._resolve_parameters_for_scenario(
                scenario_idx, scenario_name
            )

            self._last_eval_scenario_name = scenario_name
            self._last_eval_scenario_idx = scenario_idx

            for cf in self.cfs_mapping:
                matrix_key = self._matrix_type_for_direction(cf.get("direction"))
                if self.characterization_matrices[matrix_key] is None:
                    self.characterization_matrices[matrix_key] = initialize_lcia_matrix(
                        self.lca, matrix_type=matrix_key
                    )

                evaluated_split = self._evaluate_reporting_split(
                    cf.get("reporting_split"),
                    resolved_params=resolved_params,
                    scenario_idx=scenario_idx,
                )
                split_value = self._weighted_value_from_reporting_split(evaluated_split)
                if split_value is None:
                    value = self._evaluate_cf_numeric_value(
                        self._raw_cf_value_for_evaluation(cf),
                        resolved_params=resolved_params,
                        scenario_idx=scenario_idx,
                    )
                else:
                    value = split_value

                entry = {
                    "supplier": cf["supplier"],
                    "consumer": cf["consumer"],
                    "positions": sorted(cf["positions"]),
                    "direction": cf.get("direction"),
                    "value": value,
                }
                if evaluated_split is not None:
                    entry["reporting_split"] = evaluated_split

                self.scenario_cfs.append(entry)
                self.scenario_cfs_by_matrix[matrix_key].append(entry)

                for i, j in entry["positions"]:
                    self.characterization_matrices[matrix_key][i, j] = value

            for matrix_type, matrix in list(self.characterization_matrices.items()):
                if matrix is not None:
                    self.characterization_matrices[matrix_type] = matrix.tocsr()

            self._sync_characterization_aliases()

    def _evaluate_cf_numeric_value(self, raw_value, *, resolved_params, scenario_idx):
        """Return a numeric CF value for a literal or parameter expression.

        Common method rows use a bare parameter name such as ``cf_irri_fr`` or a
        signed parameter such as ``-cf_irri_fr``. Resolve these directly instead
        of sending them through the generic expression parser, which is much
        slower for large scenario parameter dictionaries. More complex
        arithmetic expressions still go through ``safe_eval_cached``.
        """
        try:
            return float(raw_value)
        except Exception:
            pass

        if isinstance(raw_value, str):
            expr = raw_value.strip()
            if expr in resolved_params:
                return float(resolved_params[expr])
            if len(expr) > 1 and expr[0] in "+-" and expr[1:] in resolved_params:
                value = float(resolved_params[expr[1:]])
                return -value if expr[0] == "-" else value
            try:
                return float(
                    safe_eval_cached(
                        expr,
                        parameters=resolved_params,
                        scenario_idx=scenario_idx,
                        SAFE_GLOBALS=self.SAFE_GLOBALS,
                    )
                )
            except Exception as e:
                param_names = ", ".join(sorted(map(str, resolved_params))[:10])
                if len(resolved_params) > 10:
                    param_names += ", ..."
                self.logger.error(
                    "Failed to evaluate symbolic CF %r with scenario_idx=%r "
                    "and parameters [%s]. Error: %s",
                    raw_value,
                    scenario_idx,
                    param_names,
                    e,
                )
                return 0.0

        return 0.0

    @staticmethod
    def _raw_cf_value_for_evaluation(cf: Mapping[str, Any]):
        """Return the expression-bearing value field for a CF row.

        ``value_expression`` is an optional dynamic override used by methods that
        also keep a numeric baseline in ``value``. Existing methods that store
        expressions directly in ``value`` continue to use ``value``.
        """
        expr = cf.get("value_expression")
        if expr not in (None, ""):
            return expr
        return cf.get("value")

    def _evaluate_reporting_split(
        self,
        reporting_split,
        *,
        resolved_params,
        scenario_idx,
    ) -> tuple[dict, ...] | None:
        """Evaluate aggregate fallback split rows for reporting and scoring.

        Geographic fallback can represent an aggregate consumer location as a
        weighted split over country-specific CF rows. Each component may carry
        ``value_expression`` and ``weight_expression``. This method evaluates
        those expressions for the selected scenario/year and, when dynamic
        weights are present, recomputes component shares from the evaluated
        weights.
        """
        if not reporting_split:
            return None

        evaluated = []
        has_dynamic_weights = False
        for component in reporting_split:
            location = component.get("consumer_location")
            share = component.get("share")
            raw_weight = component.get("weight")
            raw_weight_expression = component.get("weight_expression")
            if location is None or share is None:
                continue

            try:
                share = float(share)
            except Exception:
                continue
            if share <= 0:
                continue

            entry = {
                "consumer_location": location,
                "share": share,
                "value": self._evaluate_cf_numeric_value(
                    self._raw_cf_value_for_evaluation(component),
                    resolved_params=resolved_params,
                    scenario_idx=scenario_idx,
                ),
            }
            if raw_weight is not None:
                try:
                    entry["weight"] = float(raw_weight)
                except Exception:
                    pass
            if raw_weight_expression not in (None, ""):
                entry["weight"] = self._evaluate_cf_numeric_value(
                    raw_weight_expression,
                    resolved_params=resolved_params,
                    scenario_idx=scenario_idx,
                )
                has_dynamic_weights = True

            evaluated.append(entry)

        if has_dynamic_weights and evaluated:
            weights = []
            for entry in evaluated:
                try:
                    weight = float(entry.get("weight", 0.0))
                except Exception:
                    weight = 0.0
                if not np.isfinite(weight) or weight < 0.0:
                    weight = 0.0
                weights.append(weight)

            total = float(np.sum(weights, dtype=np.float64))
            if total > 0.0:
                for entry, weight in zip(evaluated, weights):
                    entry["share"] = float(weight / total)
            else:
                for entry in evaluated:
                    entry["share"] = 0.0

        return tuple(evaluated) if evaluated else None

    @staticmethod
    def _weighted_value_from_reporting_split(reporting_split) -> float | None:
        """Return the weighted CF value implied by an evaluated reporting split.

        ``None`` means there was no split and the caller should evaluate the
        parent CF row normally. A numeric return value, including ``0.0``, is the
        aggregate CF to write to the characterization matrix.
        """
        if not reporting_split:
            return None

        total = 0.0
        found = False
        for component in reporting_split:
            try:
                share = float(component.get("share", 0.0))
                value = float(component.get("value"))
            except Exception:
                continue
            if share <= 0.0:
                continue
            total += share * value
            found = True

        return total if found else 0.0

    def _uses_inventory_distributions(self) -> bool:
        """Return True when inventory uncertainty should be propagated across iterations."""
        return bool(
            getattr(self, "inventory_use_distributions", False)
            and self.iterations
            and self.iterations > 1
        )

    def _build_inventory_mc_lca(self) -> bw2calc.LCA:
        """
        Build a fresh stochastic bw2calc LCA iterator for inventory Monte Carlo.

        Re-instantiating from the current datapackages preserves Brightway's own
        iteration workflow while avoiding side effects on ``self.lca``.
        """
        if _bw2calc_lca_accepts_use_distributions():
            if not getattr(self.lca, "use_distributions", False):
                raise RuntimeError(
                    "Inventory uncertainty requires a bw2calc.LCA initialized with "
                    "use_distributions=True."
                )

            packages = getattr(self.lca, "packages", None)
            if packages is None:
                raise RuntimeError(
                    "Inventory uncertainty requires an underlying bw2calc.LCA with "
                    "accessible datapackages."
                )

            mc_lca = bw2calc.LCA(
                demand=dict(self.lca.demand),
                data_objs=packages,
                use_arrays=getattr(self.lca, "use_arrays", False),
                use_distributions=True,
                selective_use=getattr(self.lca, "selective_use", None) or {},
                remapping_dicts=getattr(self.lca, "remapping_dicts", None) or {},
                seed_override=getattr(self.lca, "seed_override", None),
            )
            mc_lca.lci(factorize=True)
            return mc_lca

        if not hasattr(bw2calc, "MonteCarloLCA"):
            raise RuntimeError(
                "Inventory uncertainty is not supported by this bw2calc version."
            )

        mc_lca = bw2calc.MonteCarloLCA(
            demand=dict(getattr(self.lca, "demand", self.demand)),
            seed=self.random_seed,
        )
        next(mc_lca)
        return _LegacyInventoryMonteCarloAdapter(mc_lca)

    def _get_iteration_inventory_matrix(self, lca: bw2calc.LCA, matrix_type: str):
        """Return the assessed inventory matrix for one Monte Carlo iteration."""
        return self._inventory_matrix_for_type(matrix_type, lca_obj=lca).tocsr()

    def _characterization_matrix_for_iteration(
        self, iteration: int, *, matrix_type: str | None = None
    ):
        """Return the 2D characterization slice for one Monte Carlo iteration."""
        matrices = self._get_characterization_matrices()
        if matrix_type is None:
            active = {k: v for k, v in matrices.items() if v is not None}
            if len(active) != 1:
                raise RuntimeError(
                    "Mixed supplier methods require specifying matrix_type when "
                    "requesting one characterization slice."
                )
            _, matrix = next(iter(active.items()))
        else:
            matrix = matrices.get(matrix_type)
        if matrix is None:
            raise RuntimeError(
                f"No characterization matrix is available for matrix_type='{matrix_type}'."
            )
        if isinstance(matrix, sparse.COO):
            return matrix[:, :, iteration].to_scipy_sparse().tocsr()
        return matrix.tocsr()

    def _stack_iteration_matrices(self, matrices: list) -> sparse.COO:
        """Stack 2D sparse matrices into a deterministic 3D sparse.COO tensor."""
        if not matrices:
            raise ValueError("Can't stack an empty sequence of inventory samples.")

        coord_blocks = []
        data_blocks = []
        n_rows, n_cols = matrices[0].shape

        for k, matrix in enumerate(matrices):
            coo = matrix.tocoo()
            if coo.nnz == 0:
                continue
            k_block = np.full(coo.nnz, k, dtype=np.int64)
            coord_blocks.append(
                np.vstack(
                    (
                        coo.row.astype(np.int64, copy=False),
                        coo.col.astype(np.int64, copy=False),
                        k_block,
                    )
                )
            )
            data_blocks.append(np.asarray(coo.data, dtype=float))

        if coord_blocks:
            coords = np.concatenate(coord_blocks, axis=1)
            data = np.concatenate(data_blocks)
        else:
            coords = np.empty((3, 0), dtype=np.int64)
            data = np.empty((0,), dtype=float)

        return make_coo_deterministic(
            sparse.COO(coords=coords, data=data, shape=(n_rows, n_cols, len(matrices)))
        )

    def lcia(self) -> None:
        """
        Perform the life cycle impact assessment (LCIA) using the evaluated characterization matrix.

        This method multiplies the inventory matrix with the CF matrix to produce a scalar score
        or a distribution of scores (for uncertainty propagation).


        Behavior
        --------
        - In deterministic mode: computes a single scalar LCIA score.
        - In CF uncertainty mode: computes a 1D array of LCIA scores across all CF iterations.
        - In inventory uncertainty mode: reuses bw2calc's matrix iteration workflow and
          computes one LCIA score per inventory draw, optionally combined with CF uncertainty.


        Notes
        -----
        - Must be called after `evaluate_cfs()`.
        - Requires the inventory to be computed via `lci()`.
        - Technosphere or biosphere matrix is chosen based on exchange type.


        Updates
        -------
        - Sets `score` to the final impact value(s)
        - Stores `characterized_inventory` as a matrix or tensor

        If no exchanges are matched, the score defaults to 0.

        :return: None
        """

        # check that teh sum of processed biosphere and technosphere
        # edges is superior to zero, otherwise, we exit
        if (
            len(self.processed_biosphere_edges) + len(self.processed_technosphere_edges)
            == 0
        ):
            self.logger.warning(
                "No exchanges were matched or characterized. Score is set to 0."
            )

            self.score = 0
            self.score_by_matrix = {}
            self.characterized_inventories = {
                "biosphere": None,
                "technosphere": None,
            }
            self.inventory_samples_by_matrix = {
                "biosphere": None,
                "technosphere": None,
            }
            self.characterized_inventory = None
            self.inventory_samples = None
            self._inventory_samples_matrix_kind = None
            return

        characterization_matrices = self._get_characterization_matrices()
        active_matrix_types = sorted(
            matrix_type
            for matrix_type, matrix in characterization_matrices.items()
            if matrix is not None
        )
        if not active_matrix_types:
            raise RuntimeError(
                "No characterization matrices are available. Run evaluate_cfs() first."
            )

        inventory_uncertainty = self._uses_inventory_distributions()
        cf_uncertainty = bool(self.use_distributions and self.iterations > 1)
        self.score_by_matrix = {}
        self.characterized_inventories = {"biosphere": None, "technosphere": None}
        self.inventory_samples_by_matrix = {"biosphere": None, "technosphere": None}

        if inventory_uncertainty:
            mc_lca = self._build_inventory_mc_lca()
            mc_lca.keep_first_iteration()
            static_cf_matrices = {
                matrix_type: (
                    None
                    if cf_uncertainty
                    else self._characterization_matrix_for_iteration(
                        0, matrix_type=matrix_type
                    )
                )
                for matrix_type in active_matrix_types
            }
            inventory_matrices = {
                matrix_type: ([] if self.store_inventory_samples else None)
                for matrix_type in active_matrix_types
            }
            scores = {
                matrix_type: np.empty(self.iterations, dtype=float)
                for matrix_type in active_matrix_types
            }

            for iteration in range(self.iterations):
                next(mc_lca)
                for matrix_type in active_matrix_types:
                    iteration_inventory = self._get_iteration_inventory_matrix(
                        mc_lca, matrix_type
                    )
                    if inventory_matrices[matrix_type] is not None:
                        inventory_matrices[matrix_type].append(
                            iteration_inventory.copy()
                        )

                    cf_matrix = (
                        self._characterization_matrix_for_iteration(
                            iteration, matrix_type=matrix_type
                        )
                        if cf_uncertainty
                        else static_cf_matrices[matrix_type]
                    )
                    prod = cf_matrix.multiply(iteration_inventory)
                    if prod is NotImplemented:
                        prod = iteration_inventory.multiply(cf_matrix)
                    scores[matrix_type][iteration] = prod.sum(dtype=np.float64)

            total_score = None
            for matrix_type in active_matrix_types:
                component = np.asarray(scores[matrix_type], dtype=float).reshape(-1)
                self.score_by_matrix[matrix_type] = component
                total_score = (
                    component if total_score is None else total_score + component
                )
                self.inventory_samples_by_matrix[matrix_type] = (
                    self._stack_iteration_matrices(inventory_matrices[matrix_type])
                    if inventory_matrices[matrix_type] is not None
                    else None
                )

            self.score = np.asarray(total_score, dtype=float).reshape(-1)
            self._sync_inventory_aliases()
            if any(
                sample is not None
                for sample in self.inventory_samples_by_matrix.values()
            ):
                setattr(
                    self.lca,
                    "inventory_samples_by_matrix",
                    self.inventory_samples_by_matrix,
                )
                if self.inventory_samples is not None:
                    setattr(self.lca, "inventory_samples", self.inventory_samples)
                elif hasattr(self.lca, "inventory_samples"):
                    delattr(self.lca, "inventory_samples")
            else:
                if hasattr(self.lca, "inventory_samples"):
                    delattr(self.lca, "inventory_samples")
                if hasattr(self.lca, "inventory_samples_by_matrix"):
                    delattr(self.lca, "inventory_samples_by_matrix")

        elif cf_uncertainty:
            total_score = None
            for matrix_type in active_matrix_types:
                inventory = self._inventory_matrix_for_type(matrix_type).tocsr()
                inventory_coo = sparse.COO.from_scipy_sparse(inventory)
                inventory_coo = make_coo_deterministic(inventory_coo)
                inv_expanded = inventory_coo[:, :, None]

                characterized = characterization_matrices[matrix_type] * inv_expanded
                self.characterized_inventories[matrix_type] = characterized
                score = characterized.sum(axis=(0, 1), dtype=np.float64)
                if isinstance(score, sparse.COO):
                    score = np.asarray(score.todense(), dtype=float).reshape(-1)
                else:
                    score = np.asarray(score, dtype=float).reshape(-1)
                self.score_by_matrix[matrix_type] = score
                total_score = score if total_score is None else total_score + score

            self.score = np.asarray(total_score, dtype=float).reshape(-1)
            self._sync_inventory_aliases()

        else:
            total_score = None
            for matrix_type in active_matrix_types:
                cm = characterization_matrices[matrix_type].tocsr()
                inv = self._inventory_matrix_for_type(matrix_type).tocsr()
                prod = cm.multiply(inv)
                if prod is NotImplemented:
                    prod = inv.multiply(cm)
                self.characterized_inventories[matrix_type] = prod
                component = prod.sum(dtype=np.float64)
                self.score_by_matrix[matrix_type] = component
                total_score = (
                    component if total_score is None else total_score + component
                )

            self.score = total_score
            self._sync_inventory_aliases()

    def _covered_positions_from_characterization(
        self, matrix_type: str | None = None
    ) -> set[tuple[int, int]]:
        """
        Return the set of (i, j) positions that already have CF values
        in the current characterization matrix.
        Works for both 2D SciPy CSR and 3D sparse.COO matrices.
        """
        matrices = self._get_characterization_matrices()
        matrix = None
        if matrix_type is None:
            active = {k: v for k, v in matrices.items() if v is not None}
            if len(active) == 1:
                _, matrix = next(iter(active.items()))
        else:
            matrix = matrices.get(matrix_type)

        if matrix is None:
            return set()

        # Uncertainty mode: 3D (i, j, k) COO
        if isinstance(matrix, sparse.COO):
            # coords shape: (3, N); take unique (i, j)
            if matrix.coords.size == 0:
                return set()
            i = matrix.coords[0]
            j = matrix.coords[1]
            return set(zip(map(int, i), map(int, j)))

        # Deterministic mode: 2D SciPy sparse
        ii, jj = matrix.nonzero()
        return set(zip(ii.tolist(), jj.tolist()))

    def _evaluate_cf_value_for_redo(self, cf: dict, scenario_idx, scenario_name):
        """Evaluate one deterministic CF entry during ``redo_lcia``.

        This mirrors the deterministic branch of ``evaluate_cfs``: aggregate
        fallback entries are evaluated from their reporting split when present,
        otherwise the row-level ``value_expression``/``value`` is evaluated.
        """
        params = self._resolve_parameters_for_scenario(scenario_idx, scenario_name)
        evaluated_split = self._evaluate_reporting_split(
            cf.get("reporting_split"),
            resolved_params=params,
            scenario_idx=scenario_idx,
        )
        split_value = self._weighted_value_from_reporting_split(evaluated_split)
        if split_value is not None:
            return split_value, evaluated_split

        return (
            self._evaluate_cf_numeric_value(
                self._raw_cf_value_for_evaluation(cf),
                resolved_params=params,
                scenario_idx=scenario_idx,
            ),
            evaluated_split,
        )

    def redo_lcia(
        self,
        demand: dict | None = None,
        *,
        scenario_idx: int | str | None = None,
        scenario: str | None = None,
        recompute_score: bool = True,
    ) -> None:
        """
        Re-run LCI, preserve the existing characterization_matrix, and only map
        CFs for *new* exchanges that don't already have CF coverage.

        Typical usage after you’ve already done:
            lci(); map_exchanges(); (other mapping); evaluate_cfs(); lcia()

        Parameters
        ----------
        scenario_idx : int|str, optional
            Scenario index/year to use if we need to evaluate numeric CFs
            for newly mapped exchanges (deterministic mode).
            Defaults to the last-used one if available, otherwise 0 or method default.
        scenario : str, optional
            Scenario name to use for evaluating symbolic CFs (deterministic mode).
            Defaults to the last-used one or the class default.
        recompute_score : bool
            If True, recompute the LCIA score using the updated inventory.

        Behavior
        --------
        - Keeps self.characterization_matrix as-is and adds entries for newly mapped edges.
        - In deterministic mode, also extends self.scenario_cfs with the new entries
          so downstream reporting stays consistent.
        - In uncertainty mode, samples new CFs consistently using the same seeding
          scheme used in evaluate_cfs() and appends them into the 3D COO.

        Notes
        -----
        - This method will NOT remove CFs for edges that disappeared from the inventory;
          it only adds CFs for the new edges. If you want a “full refresh”, call
          the usual pipeline again.
        """

        characterization_matrices = self._get_characterization_matrices()
        if not any(matrix is not None for matrix in characterization_matrices.values()):
            raise RuntimeError(
                "redo_lcia() requires existing characterization matrices. "
                "Run the normal pipeline (map/evaluate) once before calling this."
            )

        start_nnz_by_matrix = {}
        for matrix_type, matrix in characterization_matrices.items():
            if matrix is None:
                continue
            if isinstance(matrix, sparse.COO):
                start_nnz_by_matrix[matrix_type] = len(matrix.data)
            else:
                start_nnz_by_matrix[matrix_type] = matrix.nnz
        self.logger.info(
            "Starting characterization_matrix nnz by matrix = %s",
            start_nnz_by_matrix,
        )

        normalized_demand = self._normalize_redo_demand(demand)

        if normalized_demand is not None:
            self.lca.demand.clear()
            self.lca.demand.update(normalized_demand)

        active_matrix_types = sorted(
            set(self._active_supplier_matrix_types())
            | {
                matrix_type
                for matrix_type, matrix in characterization_matrices.items()
                if matrix is not None
            }
        )

        def _previous_edges_snapshot(matrix_type: str) -> set[tuple[int, int]]:
            if matrix_type == "technosphere":
                previous = set(self._last_edges_snapshot_tech or set())
                if not previous:
                    previous = set(self._last_nonempty_edges_snapshot_tech or set())
                if not previous:
                    previous = set(self.technosphere_edges or set())
                return previous

            previous = set(self._last_edges_snapshot_bio or set())
            if not previous:
                previous = set(self._last_nonempty_edges_snapshot_bio or set())
            if not previous:
                previous = set(self.biosphere_edges or set())
            return previous

        previous_snapshots = {
            matrix_type: _previous_edges_snapshot(matrix_type)
            for matrix_type in active_matrix_types
        }

        self.lca.redo_lci(demand=normalized_demand)

        current_edges_by_matrix = {"biosphere": set(), "technosphere": set()}
        if "technosphere" in active_matrix_types:
            self.technosphere_flow_matrix = build_technosphere_edges_matrix(
                self.lca.technosphere_matrix, self.lca.supply_array
            )
            current_edges_by_matrix["technosphere"] = set(
                zip(*self.technosphere_flow_matrix.nonzero())
            )
        if "biosphere" in active_matrix_types:
            current_edges_by_matrix["biosphere"] = set(
                zip(*self.lca.inventory.nonzero())
            )

        new_edges_by_matrix = {"biosphere": set(), "technosphere": set()}
        for matrix_type in active_matrix_types:
            covered = self._covered_positions_from_characterization(matrix_type)
            if matrix_type == "technosphere":
                failed = self._failed_edges_tech
                ever_seen = self._ever_seen_edges_tech
            else:
                failed = self._failed_edges_bio
                ever_seen = self._ever_seen_edges_bio

            if not ever_seen:
                ever_seen |= set(previous_snapshots[matrix_type])

            current_edges = current_edges_by_matrix[matrix_type]
            new_edges = current_edges - covered - failed - ever_seen
            new_edges_by_matrix[matrix_type] = new_edges

            if matrix_type == "technosphere":
                self._last_edges_snapshot_tech = set(current_edges)
                if current_edges:
                    self._last_nonempty_edges_snapshot_tech = set(current_edges)
                self._ever_seen_edges_tech |= new_edges
            else:
                self._last_edges_snapshot_bio = set(current_edges)
                if current_edges:
                    self._last_nonempty_edges_snapshot_bio = set(current_edges)
                self._ever_seen_edges_bio |= new_edges

            self.logger.info(
                "redo_lcia(%s): identified %d new edges (current=%d, covered=%d, ever_seen=%d, failed=%d)",
                matrix_type,
                len(new_edges),
                len(current_edges),
                len(covered),
                len(ever_seen),
                len(failed),
            )

        self.biosphere_edges = set(new_edges_by_matrix["biosphere"])
        self.technosphere_edges = set(new_edges_by_matrix["technosphere"])

        if not any(new_edges_by_matrix.values()):
            self.logger.info("redo_lcia(): No new exchanges to map.")
            self.biosphere_edges = set(current_edges_by_matrix["biosphere"])
            self.technosphere_edges = set(current_edges_by_matrix["technosphere"])
            self._update_unprocessed_edges()
            if recompute_score:
                self.lcia()
            return

        baseline_len = len(self.cfs_mapping)
        self.map_exchanges()
        self.apply_strategies()

        new_cf_entries = self.cfs_mapping[baseline_len:]
        self.logger.info(f"Mapping produced {len(new_cf_entries)} new CF entries")

        if not new_cf_entries:
            self.logger.info("redo_lcia(): Mapping produced no applicable CFs.")
            self._failed_edges_bio |= set(new_edges_by_matrix["biosphere"])
            self._failed_edges_tech |= set(new_edges_by_matrix["technosphere"])
            self.biosphere_edges = set(current_edges_by_matrix["biosphere"])
            self.technosphere_edges = set(current_edges_by_matrix["technosphere"])
            self._update_unprocessed_edges()
            if recompute_score:
                self.lcia()
            return

        if self.use_distributions and self.iterations > 1:
            characterization_matrices = self._get_characterization_matrices()
            coord_blocks = {"biosphere": [], "technosphere": []}
            data_blocks = {"biosphere": [], "technosphere": []}
            sample_cache = {}
            k_index = np.arange(self.iterations, dtype=np.int64)
            effective_scenario_name = (
                scenario
                if scenario is not None
                else (
                    self._last_eval_scenario_name
                    if getattr(self, "_last_eval_scenario_name", None) is not None
                    else self.scenario
                )
            )
            if (
                effective_scenario_name is None
                and isinstance(self.parameters, dict)
                and self.parameters
            ):
                effective_scenario_name = next(iter(self.parameters), None)
            effective_scenario_idx = (
                scenario_idx
                if scenario_idx is not None
                else (
                    self._last_eval_scenario_idx
                    if getattr(self, "_last_eval_scenario_idx", None) is not None
                    else 0
                )
            )
            resolved_params = self._resolve_parameters_for_scenario(
                effective_scenario_idx, effective_scenario_name
            )
            interpolation_policy = self._interpolation_policy()

            for cf in new_cf_entries:
                matrix_type = self._matrix_type_for_direction(cf.get("direction"))
                key = make_distribution_key(cf)
                if key is None:
                    samples = sample_cf_distribution(
                        cf=cf,
                        n=self.iterations,
                        parameters=resolved_params,
                        random_state=self.random_state,
                        use_distributions=self.use_distributions,
                        SAFE_GLOBALS=self.SAFE_GLOBALS,
                        scenario_idx=effective_scenario_idx,
                        scenario_name=effective_scenario_name,
                        interpolation_policy=interpolation_policy,
                    )
                elif key in sample_cache:
                    samples = sample_cache[key]
                else:
                    rng = get_rng_for_key(key, self.random_seed)
                    samples = sample_cf_distribution(
                        cf=cf,
                        n=self.iterations,
                        parameters=resolved_params,
                        random_state=rng,
                        use_distributions=self.use_distributions,
                        SAFE_GLOBALS=self.SAFE_GLOBALS,
                        scenario_idx=effective_scenario_idx,
                        scenario_name=effective_scenario_name,
                        interpolation_policy=interpolation_policy,
                    )
                    sample_cache[key] = samples

                neg = (cf.get("uncertainty") or {}).get("negative", 0)
                if neg == 1:
                    samples = -samples
                samples = np.asarray(samples, dtype=float)
                positions = np.asarray(cf["positions"], dtype=np.int64)
                if positions.size == 0:
                    continue

                i_block = np.repeat(positions[:, 0], self.iterations)
                j_block = np.repeat(positions[:, 1], self.iterations)
                k_block = np.tile(k_index, positions.shape[0])
                v_block = np.tile(samples, positions.shape[0])
                coord_blocks[matrix_type].append(np.vstack((i_block, j_block, k_block)))
                data_blocks[matrix_type].append(v_block)

            for matrix_type in {"biosphere", "technosphere"}:
                if not data_blocks[matrix_type]:
                    continue

                new_coords = np.concatenate(coord_blocks[matrix_type], axis=1)
                new_data = np.concatenate(data_blocks[matrix_type])
                matrix = characterization_matrices.get(matrix_type)
                if matrix is None:
                    base_coords = np.empty((3, 0), dtype=np.int64)
                    base_data = np.empty((0,), dtype=float)
                    shape = (*self._matrix_shape_for_type(matrix_type), self.iterations)
                else:
                    if not isinstance(matrix, sparse.COO):
                        raise RuntimeError(
                            "Expected sparse.COO characterization matrices in uncertainty mode."
                        )
                    base_coords = matrix.coords
                    base_data = matrix.data
                    shape = matrix.shape

                merged_coords = np.concatenate([base_coords, new_coords], axis=1)
                merged_data = np.concatenate([base_data, new_data])
                characterization_matrices[matrix_type] = make_coo_deterministic(
                    sparse.COO(coords=merged_coords, data=merged_data, shape=shape)
                )

            self.characterization_matrices = characterization_matrices
            self._sync_characterization_aliases()

        else:
            characterization_matrices = self._get_characterization_matrices()
            scenario_cfs_by_matrix = self._get_scenario_cfs_by_matrix()
            if self.scenario_cfs is None:
                self.scenario_cfs = []
            for matrix_type, matrix in list(characterization_matrices.items()):
                if matrix is not None:
                    characterization_matrices[matrix_type] = matrix.tolil()

            scenario_name = (
                scenario
                if scenario is not None
                else (
                    self._last_eval_scenario_name
                    if getattr(self, "_last_eval_scenario_name", None) is not None
                    else (
                        self.scenario
                        if self.scenario is not None
                        else (
                            next(iter(self.parameters), None)
                            if isinstance(self.parameters, dict) and self.parameters
                            else None
                        )
                    )
                )
            )

            if scenario_idx is None:
                scenario_idx = (
                    self._last_eval_scenario_idx
                    if getattr(self, "_last_eval_scenario_idx", None) is not None
                    else 0
                )

            for cf in new_cf_entries:
                matrix_type = self._matrix_type_for_direction(cf.get("direction"))
                if characterization_matrices[matrix_type] is None:
                    characterization_matrices[matrix_type] = initialize_lcia_matrix(
                        self.lca, matrix_type=matrix_type
                    )

                val, evaluated_split = self._evaluate_cf_value_for_redo(
                    cf, scenario_idx=scenario_idx, scenario_name=scenario_name
                )
                if val == 0:
                    continue
                for i, j in cf["positions"]:
                    characterization_matrices[matrix_type][i, j] = val

                entry = {
                    "supplier": cf["supplier"],
                    "consumer": cf["consumer"],
                    "positions": sorted(cf["positions"]),
                    "direction": cf.get("direction"),
                    "value": val,
                }
                if evaluated_split is not None:
                    entry["reporting_split"] = evaluated_split
                self.scenario_cfs.append(entry)
                scenario_cfs_by_matrix[matrix_type].append(entry)

            for matrix_type, matrix in list(characterization_matrices.items()):
                if matrix is not None:
                    characterization_matrices[matrix_type] = matrix.tocsr()

            self.characterization_matrices = characterization_matrices
            self.scenario_cfs_by_matrix = scenario_cfs_by_matrix
            self._sync_characterization_aliases()

        end_nnz_by_matrix = {}
        for matrix_type, matrix in self._get_characterization_matrices().items():
            if matrix is None:
                continue
            if isinstance(matrix, sparse.COO):
                end_nnz_by_matrix[matrix_type] = len(matrix.data)
            else:
                end_nnz_by_matrix[matrix_type] = matrix.nnz
        self.logger.info(
            "Ending characterization_matrix nnz by matrix = %s",
            end_nnz_by_matrix,
        )

        self.biosphere_edges = set(current_edges_by_matrix["biosphere"])
        self.technosphere_edges = set(current_edges_by_matrix["technosphere"])
        self._update_unprocessed_edges()

        if scenario is not None:
            self._last_eval_scenario_name = scenario
        elif getattr(self, "_last_eval_scenario_name", None) is None:
            self._last_eval_scenario_name = self.scenario

        if scenario_idx is not None:
            self._last_eval_scenario_idx = scenario_idx
        elif getattr(self, "_last_eval_scenario_idx", None) is None:
            self._last_eval_scenario_idx = 0

        if recompute_score:
            self.lcia()

    def statistics(self):
        """
        Print a summary table of method metadata and coverage statistics.

        This includes:
        - Demand activity name
        - Method name and data file
        - Unit (if available)
        - Total CFs in the method file
        - Number of CFs used (i.e., matched to exchanges)
        - Number of unique CF values applied
        - Number of characterized vs. uncharacterized exchanges
        - Ignored locations or CFs that could not be applied

        This is a useful diagnostic tool to assess method coverage and
        identify missing or unmatched data.

        Output
        ------
        - Prints a PrettyTable to the console
        - Does not return a value

        Notes
        -----
        - Can be used after `lcia()` to assess method completeness
        - Will reflect both direct and fallback-based characterizations
        """

        # build PrettyTable
        table = PrettyTable()
        table.header = False
        rows = []
        try:
            rows.append(
                [
                    "Activity",
                    fill(
                        list(self.lca.demand.keys())[0]["name"],
                        width=45,
                    ),
                ]
            )
        except TypeError:
            rows.append(
                [
                    "Activity",
                    fill(
                        bw2data.get_activity(id=list(self.lca.demand.keys())[0])[
                            "name"
                        ],
                        width=45,
                    ),
                ]
            )
        if isinstance(self.method, tuple):
            method_name = str(self.method)
        else:
            method_name = (
                (self.method_metadata or {}).get("name")
                if isinstance(self.method_metadata, dict)
                else None
            ) or str(self.method)

        rows.append(["Method name", fill(method_name, width=45)])
        if "unit" in self.method_metadata:
            rows.append(["Unit", fill(self.method_metadata["unit"], width=45)])
        rows.append(["Data file", fill(self.filepath.stem, width=45)])
        rows.append(["CFs in method", self.cfs_number])
        rows.append(
            [
                "CFs used",
                len([x["value"] for x in self.cfs_mapping if len(x["positions"]) > 0]),
            ]
        )
        unique_cfs = set(
            [
                x["value"]
                for x in self.cfs_mapping
                if len(x["positions"]) > 0 and x["value"] is not None
            ]
        )
        rows.append(
            [
                "Unique CFs used",
                len(unique_cfs),
            ]
        )

        if self.ignored_method_exchanges:
            rows.append(
                ["CFs without eligible exc.", len(self.ignored_method_exchanges)]
            )

        if self.ignored_locations:
            rows.append(["Product system locations ignored", self.ignored_locations])

        if len(self.processed_biosphere_edges) > 0:
            rows.append(
                [
                    "Exc. characterized",
                    len(self.processed_biosphere_edges),
                ]
            )
            rows.append(
                [
                    "Exc. uncharacterized",
                    len(self.unprocessed_biosphere_edges),
                ]
            )

        if len(self.processed_technosphere_edges) > 0:
            rows.append(
                [
                    "Exc. characterized",
                    len(self.processed_technosphere_edges),
                ]
            )
            rows.append(
                [
                    "Exc. uncharacterized",
                    len(self.unprocessed_technosphere_edges),
                ]
            )

        for row in rows:
            table.add_row(row)

        print(table)

    def generate_cf_table(
        self, include_unmatched=False, split_aggregate_consumers=False
    ) -> pd.DataFrame:
        """
        Generate a detailed reporting table of characterized exchanges.

        Parameters
        ----------
        include_unmatched : bool, optional
            If ``True``, append inventory exchanges that remained unmatched.
            These rows keep the exchange metadata and amount, with ``CF`` and
            ``impact`` left empty.
        split_aggregate_consumers : bool, optional
            Deterministic mode only. If ``True``, replace weighted consumer-side
            fallback rows with country-level rows using the exact shares stored
            during geographic fallback matching. This affects weighted fallback
            rows created from composite consumer regions such as ``RER``,
            ``GLO``, ``RoW``, ``RoE``, and other non-country composite regions.
            Direct matches and unmatched rows are left unchanged.

        Returns
        -------
        pd.DataFrame
            A row-wise table of characterized exchanges. Deterministic runs
            include ``amount``, ``CF``, and ``impact`` columns. Uncertainty
            runs include summary statistics columns for the sampled amounts,
            CFs, and impacts. Supplier and consumer classification schemes are
            expanded into additional columns named ``supplier {scheme}`` and
            ``consumer {scheme}``. Mixed supplier methods also include
            ``supplier matrix`` and ``direction`` columns so
            ``biosphere-technosphere`` and
            ``technosphere-technosphere`` rows can be distinguished.

        Notes
        -----
        - Requires :meth:`evaluate_cfs` to have been called first. If not,
          an empty DataFrame is returned.
        - When ``split_aggregate_consumers=True``, the original weighted
          aggregate row disappears and is replaced by country rows whose
          ``amount`` and ``impact`` sum back to the original row.
        - Mixed methods can export both biosphere and technosphere supplier
          rows in the same table. ``split_aggregate_consumers=True`` only
          expands weighted consumer-side geographic fallback rows; it does not
          alter the supplier matrix family of a match.
        - The raw split metadata is also accessible on ``self.cfs_mapping`` and
          on deterministic ``self.scenario_cfs`` entries via the
          ``reporting_split`` field.
        - ``split_aggregate_consumers=True`` is not supported in uncertainty
          mode and raises ``NotImplementedError``.
        """

        def _norm_classifications(cls):
            """
            Normalize various 'classifications' payloads into:
              dict[str, set[str]]  => {scheme: {code1, code2, ...}}

            Supported inputs:
              - dict[str, list[str] | str]
              - list[tuple[str, str]] (first two entries used as (scheme, code))
              - list[str] where items look like 'scheme:code' (parsed)
            Bare strings without 'scheme:code' are ignored to avoid spurious columns.
            """
            result = {}
            if not cls:
                return result

            # dict case
            if isinstance(cls, dict):
                for scheme, codes in cls.items():
                    if codes is None:
                        continue
                    if isinstance(codes, (list, tuple, set)):
                        for code in codes:
                            if code is None:
                                continue
                            result.setdefault(str(scheme).lower(), set()).add(str(code))
                    else:
                        result.setdefault(str(scheme).lower(), set()).add(str(codes))
                return result

            # iterable case (list/tuple/set)
            if isinstance(cls, (list, tuple, set)):
                for item in cls:
                    if item is None:
                        continue
                    # tuple-like ('cpc', '1234', ...)
                    if isinstance(item, (list, tuple)) and len(item) >= 2:
                        scheme, code = item[0], item[1]
                        if scheme is None or code is None:
                            continue
                        result.setdefault(str(scheme).lower(), set()).add(str(code))
                    # string 'scheme:code'
                    elif isinstance(item, str) and ":" in item:
                        scheme, code = item.split(":", 1)
                        result.setdefault(scheme.strip().lower(), set()).add(
                            code.strip()
                        )
                    # ignore other bare strings to avoid creating noisy columns
                return result

            # string 'scheme:code'
            if isinstance(cls, str) and ":" in cls:
                scheme, code = cls.split(":", 1)
                result.setdefault(scheme.strip().lower(), set()).add(code.strip())
                return result

            return result

        def _codes_to_cell(d, scheme):
            """Turn a dict[str, set[str]] into a '; '-joined string for a scheme."""
            if not isinstance(d, dict):
                return None
            codes = d.get(scheme, None)
            if not codes:
                return None
            return "; ".join(sorted({str(c) for c in codes if c is not None}))

        def _split_reporting_rows(rows):
            """Expand stored aggregate-consumer splits into country-level rows."""
            split_rows = []
            for original in rows:
                row = dict(original)
                reporting_split = row.pop("_reporting_split", None)
                if (
                    not reporting_split
                    or row.get("CF") is None
                    or row.get("impact") is None
                ):
                    split_rows.append(row)
                    continue

                try:
                    amount = float(row["amount"])
                except Exception:
                    split_rows.append(row)
                    continue

                grouped = {}
                for component in reporting_split:
                    location = component.get("consumer_location")
                    share = component.get("share")
                    value = component.get("value")
                    if location is None or share is None or value is None:
                        continue

                    try:
                        share = float(share)
                        value = float(value)
                    except Exception:
                        continue
                    if share <= 0:
                        continue

                    bucket = grouped.setdefault(
                        location,
                        {"share": 0.0, "weighted_cf": 0.0},
                    )
                    bucket["share"] += share
                    bucket["weighted_cf"] += share * value

                if not grouped:
                    split_rows.append(row)
                    continue

                for location, bucket in grouped.items():
                    share = bucket["share"]
                    if share <= 0:
                        continue

                    expanded = dict(row)
                    expanded["consumer location"] = location
                    expanded["amount"] = amount * share
                    expanded["CF"] = bucket["weighted_cf"] / share
                    expanded["impact"] = amount * bucket["weighted_cf"]
                    split_rows.append(expanded)

            return split_rows

        # ``lci`` already batch-loads the metadata needed for reporting. Reuse
        # it here instead of issuing one SQLite query per CF-table row. This is
        # especially important for large mixed methods, whose tables can
        # contain hundreds of thousands of repeated supplier/consumer nodes.
        reporting_technosphere_lookup = (
            getattr(self, "position_to_technosphere_flows_lookup", None) or {}
        )
        reporting_biosphere_lookup = {
            flow["position"]: {
                key: value for key, value in flow.items() if key != "position"
            }
            for flow in (getattr(self, "biosphere_flows", None) or ())
        }

        def _reporting_node(matrix_type, index):
            lookup = (
                reporting_biosphere_lookup
                if matrix_type == "biosphere"
                else reporting_technosphere_lookup
            )
            if index in lookup:
                return lookup[index]
            key = (
                self.reversed_biosphere[index]
                if matrix_type == "biosphere"
                else self.reversed_activity[index]
            )
            return bw2data.get_activity(key)

        characterization_matrices = self._get_characterization_matrices()
        scenario_cfs_by_matrix = self._get_scenario_cfs_by_matrix()
        if not self.scenario_cfs and not any(
            matrix is not None for matrix in characterization_matrices.values()
        ):
            self.logger.warning(
                "generate_cf_table() called before evaluate_cfs(). Returning empty DataFrame."
            )
            return pd.DataFrame()

        data = []
        supplier_schemes_seen = set()
        consumer_schemes_seen = set()
        inventory_uncertainty = self._uses_inventory_distributions()
        uncertain_mode = bool(
            hasattr(self, "iterations")
            and self.iterations > 1
            and (self.use_distributions or inventory_uncertainty)
        )
        if split_aggregate_consumers and uncertain_mode:
            raise NotImplementedError(
                "generate_cf_table(split_aggregate_consumers=True) is only "
                "supported for deterministic tables."
            )
        inventory_samples_by_matrix = self._get_inventory_samples_by_matrix()

        active_matrix_types = sorted(
            matrix_type
            for matrix_type in (
                set(
                    matrix_type
                    for matrix_type, entries in scenario_cfs_by_matrix.items()
                    if entries
                )
                | set(
                    matrix_type
                    for matrix_type, matrix in characterization_matrices.items()
                    if matrix is not None
                )
                | (
                    {
                        (
                            "biosphere"
                            if getattr(self, "unprocessed_biosphere_edges", None)
                            else None
                        ),
                        (
                            "technosphere"
                            if getattr(self, "unprocessed_technosphere_edges", None)
                            else None
                        ),
                    }
                    if include_unmatched
                    else set()
                )
            )
            if matrix_type is not None
        )

        if inventory_uncertainty and any(
            inventory_samples_by_matrix.get(matrix_type) is None
            for matrix_type in active_matrix_types
        ):
            raise RuntimeError(
                "generate_cf_table() in inventory uncertainty mode requires stored "
                "inventory samples. Re-run lcia() with store_inventory_samples=True."
            )

        if uncertain_mode:
            for matrix_type in active_matrix_types:
                cm = characterization_matrices.get(matrix_type)
                if cm is None:
                    continue
                inventory = self._inventory_matrix_for_type(matrix_type)
                inventory_sample_tensor = inventory_samples_by_matrix.get(matrix_type)
                direction = self._direction_for_matrix_type(matrix_type)

                if isinstance(cm, sparse.COO):
                    positions = zip(*cm.sum(axis=2).nonzero())
                else:
                    positions = zip(*cm.nonzero())

                for i, j in positions:
                    consumer = _reporting_node("technosphere", j)
                    supplier = _reporting_node(matrix_type, i)

                    if isinstance(cm, sparse.COO):
                        samples = (
                            np.array(cm[i, j, :].todense()).flatten().astype(float)
                        )
                    else:
                        samples = np.full(self.iterations, float(cm[i, j]), dtype=float)

                    if inventory_uncertainty:
                        amount_samples = (
                            np.array(inventory_sample_tensor[i, j, :].todense())
                            .flatten()
                            .astype(float)
                        )
                        amount = float(amount_samples.mean())
                    else:
                        amount = float(inventory[i, j])
                        amount_samples = np.full(self.iterations, amount, dtype=float)

                    impact_samples = amount_samples * samples

                    amount_p = np.percentile(amount_samples, [5, 25, 50, 75, 95])
                    cf_p = np.percentile(samples, [5, 25, 50, 75, 95])
                    impact_p = np.percentile(impact_samples, [5, 25, 50, 75, 95])

                    s_cls = _norm_classifications(supplier.get("classifications"))
                    c_cls = _norm_classifications(consumer.get("classifications"))
                    supplier_schemes_seen.update(s_cls.keys())
                    consumer_schemes_seen.update(c_cls.keys())

                    entry = {
                        "supplier matrix": matrix_type,
                        "direction": direction,
                        "supplier name": supplier["name"],
                        "consumer name": consumer["name"],
                        "consumer reference product": consumer.get("reference product"),
                        "consumer location": consumer.get("location"),
                        "amount": amount,
                        "amount (mean)": amount_samples.mean(),
                        "amount (std)": amount_samples.std(),
                        "amount (min)": amount_samples.min(),
                        "amount (5th)": amount_p[0],
                        "amount (25th)": amount_p[1],
                        "amount (50th)": amount_p[2],
                        "amount (75th)": amount_p[3],
                        "amount (95th)": amount_p[4],
                        "amount (max)": amount_samples.max(),
                        "CF (mean)": samples.mean(),
                        "CF (std)": samples.std(),
                        "CF (min)": samples.min(),
                        "CF (5th)": cf_p[0],
                        "CF (25th)": cf_p[1],
                        "CF (50th)": cf_p[2],
                        "CF (75th)": cf_p[3],
                        "CF (95th)": cf_p[4],
                        "CF (max)": samples.max(),
                        "impact (mean)": impact_samples.mean(),
                        "impact (std)": impact_samples.std(),
                        "impact (min)": impact_samples.min(),
                        "impact (5th)": impact_p[0],
                        "impact (25th)": impact_p[1],
                        "impact (50th)": impact_p[2],
                        "impact (75th)": impact_p[3],
                        "impact (95th)": impact_p[4],
                        "impact (max)": impact_samples.max(),
                        "_supplier_cls": s_cls,
                        "_consumer_cls": c_cls,
                    }

                    if matrix_type == "biosphere":
                        entry["supplier categories"] = supplier.get("categories")
                    else:
                        entry["supplier reference product"] = supplier.get(
                            "reference product"
                        )
                        entry["supplier location"] = supplier.get("location")

                    data.append(entry)

        else:
            for matrix_type in active_matrix_types:
                inventory = self._inventory_matrix_for_type(matrix_type)
                direction = self._direction_for_matrix_type(matrix_type)
                for cf in scenario_cfs_by_matrix.get(matrix_type, []):
                    for i, j in cf["positions"]:
                        consumer = _reporting_node("technosphere", j)
                        supplier = _reporting_node(matrix_type, i)

                        amount = float(inventory[i, j])
                        cf_value = cf["value"]
                        impact = amount * cf_value

                        s_cls = _norm_classifications(supplier.get("classifications"))
                        c_cls = _norm_classifications(consumer.get("classifications"))
                        supplier_schemes_seen.update(s_cls.keys())
                        consumer_schemes_seen.update(c_cls.keys())

                        entry = {
                            "supplier matrix": matrix_type,
                            "direction": cf.get("direction", direction),
                            "supplier name": supplier["name"],
                            "consumer name": consumer["name"],
                            "consumer reference product": consumer.get(
                                "reference product"
                            ),
                            "consumer location": consumer.get("location"),
                            "amount": amount,
                            "CF": cf_value,
                            "impact": impact,
                            "_supplier_cls": s_cls,
                            "_consumer_cls": c_cls,
                            "_reporting_split": cf.get("reporting_split"),
                        }

                        if matrix_type == "biosphere":
                            entry["supplier categories"] = supplier.get("categories")
                        else:
                            entry["supplier reference product"] = supplier.get(
                                "reference product"
                            )
                            entry["supplier location"] = supplier.get("location")

                        data.append(entry)

        if include_unmatched is True:
            for matrix_type in active_matrix_types:
                unprocess_exchanges = (
                    self.unprocessed_biosphere_edges
                    if matrix_type == "biosphere"
                    else self.unprocessed_technosphere_edges
                )
                inventory = self._inventory_matrix_for_type(matrix_type)
                inventory_sample_tensor = inventory_samples_by_matrix.get(matrix_type)
                direction = self._direction_for_matrix_type(matrix_type)

                for i, j in unprocess_exchanges:
                    supplier = _reporting_node(matrix_type, i)
                    consumer = _reporting_node("technosphere", j)

                    if inventory_uncertainty:
                        amount_samples = (
                            np.array(inventory_sample_tensor[i, j, :].todense())
                            .flatten()
                            .astype(float)
                        )
                        amount = float(amount_samples.mean())
                    else:
                        amount = float(inventory[i, j])

                    s_cls = _norm_classifications(supplier.get("classifications"))
                    c_cls = _norm_classifications(consumer.get("classifications"))
                    supplier_schemes_seen.update(s_cls.keys())
                    consumer_schemes_seen.update(c_cls.keys())

                    entry = {
                        "supplier matrix": matrix_type,
                        "direction": direction,
                        "supplier name": supplier["name"],
                        "consumer name": consumer["name"],
                        "consumer reference product": consumer.get("reference product"),
                        "consumer location": consumer.get("location"),
                        "amount": amount,
                        "CF": None,
                        "impact": None,
                        "_supplier_cls": s_cls,
                        "_consumer_cls": c_cls,
                    }

                    if matrix_type == "biosphere":
                        entry["supplier categories"] = supplier.get("categories")
                    else:
                        entry["supplier reference product"] = supplier.get(
                            "reference product"
                        )
                        entry["supplier location"] = supplier.get("location")

                    data.append(entry)

        if split_aggregate_consumers:
            data = _split_reporting_rows(data)
        else:
            for entry in data:
                entry.pop("_reporting_split", None)

        # Build DataFrame
        df = pd.DataFrame(data)

        # Add per-scheme columns (sorted for determinism)
        supplier_scheme_cols = []
        consumer_scheme_cols = []

        for scheme in sorted(supplier_schemes_seen):
            col = f"supplier {scheme}"
            df[col] = df["_supplier_cls"].apply(lambda d: _codes_to_cell(d, scheme))
            supplier_scheme_cols.append(col)

        for scheme in sorted(consumer_schemes_seen):
            col = f"consumer {scheme}"
            df[col] = df["_consumer_cls"].apply(lambda d: _codes_to_cell(d, scheme))
            consumer_scheme_cols.append(col)

        # Drop temp dict columns
        if "_supplier_cls" in df.columns:
            df = df.drop(columns=["_supplier_cls"])
        if "_consumer_cls" in df.columns:
            df = df.drop(columns=["_consumer_cls"])

        # Order columns
        base_cols = [
            "supplier matrix",
            "direction",
            "supplier name",
            "supplier categories",
            "supplier reference product",
            "supplier location",
            # supplier scheme columns inserted here
            "consumer name",
            "consumer reference product",
            "consumer location",
            # consumer scheme columns inserted here
            "amount",
        ]

        # CF/impact columns
        if uncertain_mode:
            amount_metric_cols = []
            if inventory_uncertainty:
                amount_metric_cols = [
                    "amount (mean)",
                    "amount (std)",
                    "amount (min)",
                    "amount (5th)",
                    "amount (25th)",
                    "amount (50th)",
                    "amount (75th)",
                    "amount (95th)",
                    "amount (max)",
                ]
            metric_cols = amount_metric_cols + [
                "CF (mean)",
                "CF (std)",
                "CF (min)",
                "CF (5th)",
                "CF (25th)",
                "CF (50th)",
                "CF (75th)",
                "CF (95th)",
                "CF (max)",
                "impact (mean)",
                "impact (std)",
                "impact (min)",
                "impact (5th)",
                "impact (25th)",
                "impact (50th)",
                "impact (75th)",
                "impact (95th)",
                "impact (max)",
            ]
        else:
            metric_cols = ["CF", "impact"]

        # stitch together while skipping absent columns
        ordered = []
        for col in base_cols:
            if col == "supplier location":
                # insert supplier scheme cols right after supplier location
                if col in df.columns:
                    ordered.append(col)
                ordered.extend([c for c in supplier_scheme_cols if c in df.columns])
                continue
            if col == "consumer location":
                if col in df.columns:
                    ordered.append(col)
                ordered.extend([c for c in consumer_scheme_cols if c in df.columns])
                continue
            if col in df.columns:
                ordered.append(col)

        ordered += [c for c in metric_cols if c in df.columns]

        # Final selection (keep only existing)
        df = df[[c for c in ordered if c in df.columns]]

        return df

    @property
    def geo(self):
        """
        Get the GeoResolver instance for location containment checks.

        :return: GeoResolver object.
        """
        if getattr(self, "_geo", None) is None:
            self._geo = GeoResolver(self.weights, self.additional_topologies)
        return self._geo
