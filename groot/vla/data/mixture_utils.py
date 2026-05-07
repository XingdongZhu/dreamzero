# Copyright (c) 2026, DreamZero authors. All rights reserved.
"""Inventory-style helpers for building ``mixture_spec``.

The training data config normally has to expand to a verbose ``mixture_spec``
list (see ``LeRobotMixtureDataset.from_mixture_spec``). In practice, users
only care about:

    {embodiment_tag: {weight, paths}}

so we let configs express that flat mapping under a ``datasets:`` key and use
:func:`build_mixture_spec` as a Hydra ``_target_`` to translate it at runtime.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence


def build_mixture_spec(
    datasets: Dict[str, Dict[str, Any]],
    distribute_weights: bool = True,
) -> List[dict]:
    """Convert an inventory mapping into a ``mixture_spec`` list.

    Inventory schema (as written in YAML)::

        datasets:
          <embodiment_tag>:
            weight: 1.0                      # optional, default 1.0
            paths:
              - /abs/path/to/dataset_A       # one GEAR-format dataset dir
              - /abs/path/to/dataset_B

    Result (as consumed by ``LeRobotMixtureDataset.from_mixture_spec``)::

        [
          {"dataset_path": {<tag>: [paths...]},
           "dataset_weight": <float>,
           "distribute_weights": <bool>},
          ...
        ]

    Args:
        datasets: Per-embodiment inventory. An empty / None entry is skipped,
            making it easy to comment out robots from YAML.
        distribute_weights: Propagated into every generated entry. When
            ``True``, the configured weight is spread across the inventory
            paths proportionally to each dataset's length (see upstream
            behaviour in :meth:`from_mixture_spec`).

    Returns:
        A list of mixture_spec dicts ready to be fed to
        ``from_mixture_spec``.

    Raises:
        ValueError: If the resulting list is empty (no configured robots).
    """
    spec: List[dict] = []
    for embodiment_tag, cfg in datasets.items():
        if cfg is None:
            continue

        paths: Sequence[str] = cfg.get("paths") or []
        if not paths:
            continue

        weight = float(cfg.get("weight", 1.0))
        spec.append(
            {
                "dataset_path": {str(embodiment_tag): [str(p) for p in paths]},
                "dataset_weight": weight,
                "distribute_weights": bool(distribute_weights),
            }
        )

    if not spec:
        raise ValueError(
            "No datasets configured. Provide at least one entry under `datasets:` "
            "in the data inventory YAML (and make sure `paths:` is non-empty)."
        )
    return spec
