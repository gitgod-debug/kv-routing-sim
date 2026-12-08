"""The cost model, with every constant read from a cited config file.

    rupees per 1k successful requests
      = (instances x price_per_hour_usd x usd_to_inr) / successful_requests_per_hour x 1000

A replica runs on one GPU, and an instance is paid for whole: `instances` is the replica count
divided by `compute.gpus_per_instance`, rounded up. With one GPU per instance it is the replica
count.

A successful request is one within the SLO: its TTFT within `slo.ttft_p95_ms` and, when the optional
`slo.tpot_p95_ms` is set, its time per output token within that. Serving more traffic by missing the
SLO therefore does not lower the cost. A constant still marked `<TBD>` raises rather than defaulting
to zero, and so does a field the model does not have: a mistyped name must not be ignored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

TBD = "<TBD>"

# The fields of each section. `source`, `date` and `note` are for the reader. Any other name is
# refused, so that `tpot_p95` for `tpot_p95_ms` cannot pass as a limit that was never applied.
SECTION_FIELDS = {
    "fx": ("usd_to_inr", "source", "date", "note"),
    "compute": ("sku", "provider", "region", "gpus_per_instance", "price_per_hour_usd", "source",
                "date", "note"),
    "slo": ("ttft_p95_ms", "tpot_p95_ms", "source", "date", "note"),
}
TOP_FIELDS = ("schema_version", "currency", "fx", "compute", "slo", "excluded", "note")
SCHEMA_VERSION = 1
# Upper limits, so that a typo cannot give an infinite cost: the product of the two stays finite.
MAX_PRICE_PER_HOUR_USD = 1e6
MAX_USD_TO_INR = 1e6
MAX_GPUS_PER_INSTANCE = 1024


class UnfilledCostModel(RuntimeError):
    """Raised when a cost constant is still `<TBD>`."""


@dataclass(frozen=True, slots=True)
class CostModel:
    usd_to_inr: float
    price_per_hour_usd: float
    sku: str
    ttft_p95_slo_ms: float
    provenance: dict[str, Any]
    # The per-token half of the SLO, in ms; None leaves it out, so only TTFT is limited.
    tpot_p95_slo_ms: float | None = None
    # GPUs in one instance of the SKU. The price is for the whole instance, a replica uses one GPU.
    gpus_per_instance: int = 1

    @classmethod
    def from_yaml(cls, path: str | Path) -> CostModel:
        """Load from a YAML file, or `"default"` for the cost model shipped with the package.

        Raises:
            UnfilledCostModel: If any constant is still `<TBD>`.
            ValueError: If a constant is missing, not a finite number, or out of range: the price,
                the exchange rate, the first-token limit and a per-token limit must be above 0,
                and the price and the rate have an upper limit. Also for a field name the model
                does not have, and for a currency other than INR.
            yaml.YAMLError: If the file is not valid YAML.
        """
        if str(path) == "default":
            from .. import data

            text = data.cost_model().read_text(encoding="utf-8")
        else:
            text = Path(path).read_text(encoding="utf-8")
        raw = yaml.load(text, Loader=_EachKeyOnce)  # a SafeLoader that refuses a key twice
        missing = _find_tbd(raw)
        if missing:
            raise UnfilledCostModel(
                f"{path}: {len(missing)} constant(s) still {TBD} -> {missing}. "
                "Every value needs a source and a date before any rupee figure is produced. "
                "No defaults are supplied on purpose."
            )
        if not isinstance(raw, dict) or not all(
                isinstance(raw.get(s), dict) for s in SECTION_FIELDS):
            raise ValueError("a cost model needs the sections fx, compute and slo")
        for key in raw:
            if key in TOP_FIELDS:
                continue
            # A line of a section that lost its indent is read as a field of the file itself.
            home = next((s for s, known in SECTION_FIELDS.items() if key in known), None)
            if home:
                raise ValueError(f"{key} is at the top level of the file, where it is not read. "
                                 f"It belongs under {home}: indent it")
            raise ValueError(f"{key} is not a field of a cost model. The top level holds: "
                             f"{', '.join(TOP_FIELDS)}")
        for section, known in SECTION_FIELDS.items():
            unknown = sorted(str(k) for k in raw[section] if k not in known)
            if unknown:
                raise ValueError(f"{section}.{unknown[0]} is not a field of a cost model. The "
                                 f"fields of {section} are: {', '.join(known)}")
        version = raw.get("schema_version", SCHEMA_VERSION)
        if isinstance(version, bool) or version != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}, got {version!r}")
        currency = raw.get("currency", "INR")
        if not isinstance(currency, str) or currency.strip().upper() != "INR":
            raise ValueError(
                f"currency must be INR, got {currency!r}. Every cost here is in rupees. For "
                "another currency, put its rate to one US dollar in fx.usd_to_inr and read the "
                "rupee figures as that currency")
        gpus = raw["compute"].get("gpus_per_instance", 1)
        if (isinstance(gpus, bool) or not isinstance(gpus, int)
                or not 1 <= gpus <= MAX_GPUS_PER_INSTANCE):
            raise ValueError("compute.gpus_per_instance must be a whole number from 1 to "
                             f"{MAX_GPUS_PER_INSTANCE:,}, got {gpus!r}")
        model = cls(
            usd_to_inr=_number(raw["fx"], "usd_to_inr", "fx.usd_to_inr"),
            price_per_hour_usd=_number(raw["compute"], "price_per_hour_usd",
                                       "compute.price_per_hour_usd"),
            sku=str(_present(raw["compute"], "sku", "compute.sku")),
            ttft_p95_slo_ms=_number(raw["slo"], "ttft_p95_ms", "slo.ttft_p95_ms"),
            provenance=raw,
            tpot_p95_slo_ms=(None if raw["slo"].get("tpot_p95_ms") is None
                             else _number(raw["slo"], "tpot_p95_ms", "slo.tpot_p95_ms")),
            gpus_per_instance=gpus,
        )
        for name, value, most in (
                ("fx.usd_to_inr", model.usd_to_inr, MAX_USD_TO_INR),
                ("compute.price_per_hour_usd", model.price_per_hour_usd, MAX_PRICE_PER_HOUR_USD),
                ("slo.ttft_p95_ms", model.ttft_p95_slo_ms, math.inf)):
            if not (math.isfinite(value) and 0 < value <= most):
                limit = "" if most == math.inf else f" and at most {most:,.0f}"
                raise ValueError(f"{name} must be a number above 0{limit}, got {value}")
        tpot = model.tpot_p95_slo_ms
        if tpot is not None and not (math.isfinite(tpot) and tpot > 0):
            # 0 would be a limit nothing can meet. The option --tpot-slo-ms 0 means "no limit",
            # and in a file "no limit" is written by leaving the line out.
            raise ValueError(f"slo.tpot_p95_ms must be a number above 0, got {tpot}. For no "
                             "per-token limit in `kvsim replay`, pass --tpot-slo-ms 0. Without "
                             "this line the command uses its own limit")
        return model

    @property
    def slo_label(self) -> str:
        """Name the SLO this cost model applies, for use in a sentence."""
        if self.tpot_p95_slo_ms is None:
            return "p95 TTFT SLO"
        return "SLO (p95 TTFT and p95 time per output token)"

    def meets_slo(self, p95_ttft_ms: float, p95_tpot_ms: float) -> bool:
        """Return whether p95 TTFT, and p95 TPOT when it is limited, are within the SLO.

        A run with no multi-token request has a NaN TPOT, which cannot miss the limit.
        """
        if not p95_ttft_ms <= self.ttft_p95_slo_ms:
            return False
        return self.tpot_p95_slo_ms is None or not p95_tpot_ms > self.tpot_p95_slo_ms

    def instances(self, n_replicas: int) -> int:
        """Whole instances that hold `n_replicas` replicas, one GPU each."""
        return -(-n_replicas // self.gpus_per_instance)

    def inr_per_1k_requests(self, *, n_replicas: int, successful_requests_per_hour: float) -> float:
        if successful_requests_per_hour <= 0:
            return float("inf")  # served nothing; cost per unit of useful work is undefined
        inr_per_hour = self.instances(n_replicas) * self.price_per_hour_usd * self.usd_to_inr
        return inr_per_hour / successful_requests_per_hour * 1000.0


def _present(section: dict[str, Any], key: str, where: str) -> Any:
    if section.get(key) is None:
        raise ValueError(f"{where} is missing")
    return section[key]


class _EachKeyOnce(yaml.SafeLoader):
    """The safe loader, with one more refusal: a key written twice in one mapping.

    YAML keeps the last value and says nothing, so of two `ttft_p95_ms` lines the first would be
    ignored. A cost model is a short file that people edit by hand.
    """

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            # `<<: *anchor` merges another mapping in: not a key of this one.
            if (not isinstance(key_node, yaml.ScalarNode)
                    or key_node.tag == "tag:yaml.org,2002:merge"):
                continue
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"the key {key!r} is written twice", key_node.start_mark)
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def _number(section: dict[str, Any], key: str, where: str) -> float:
    """A number from the file. YAML reads `yes` as true, and float(True) would be 1.0."""
    value = _present(section, key, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        hint = ""
        if isinstance(value, str):
            try:
                float(value)
                hint = ". YAML reads a number such as 1e3 as text: write 1000 or 1.0e+3"
            except ValueError:
                pass
        raise TypeError(f"{where} must be a number, got {value!r}{hint}")
    try:
        return float(value)
    except OverflowError:  # a whole number of hundreds of digits
        raise ValueError(f"{where} is too large to be a number") from None


def _find_tbd(node: Any, path: str = "", seen: set[int] | None = None) -> list[str]:
    """Paths of the values still marked `<TBD>`.

    Each list and mapping is visited once. YAML aliases let a small file name one node many
    times, and walking every path to it would not end.
    """
    seen = set() if seen is None else seen
    out: list[str] = []
    if isinstance(node, (dict, list)):
        if id(node) in seen:
            return out
        seen.add(id(node))
    if isinstance(node, dict):
        for k, v in node.items():
            out.extend(_find_tbd(v, f"{path}.{k}" if path else str(k), seen))
    elif isinstance(node, list):
        for i, v in enumerate(node):
            out.extend(_find_tbd(v, f"{path}[{i}]", seen))
    elif isinstance(node, str) and node.strip() == TBD:
        out.append(path)
    return out


def successful_requests(ttft_ms: list[float], slo_p95_ms: float,
                        tpot_ms: list[float] | None = None,
                        tpot_slo_ms: float | None = None) -> int:
    """Count the requests that met the SLO, the denominator of the cost.

    With a per-token limit a request must meet both limits. `tpot_ms` is aligned with `ttft_ms`, and
    a NaN in it (a single-token request) cannot miss the limit.
    """
    if tpot_slo_ms is None or tpot_ms is None:
        return sum(1 for t in ttft_ms if t <= slo_p95_ms)
    return sum(1 for t, g in zip(ttft_ms, tpot_ms, strict=True)
               if t <= slo_p95_ms and not g > tpot_slo_ms)
