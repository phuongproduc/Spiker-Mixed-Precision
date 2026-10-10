"""Immutable representation of a single design point.

A ``DesignPoint`` is the atomic unit of the DSE framework. Its ``id`` is a
deterministic hash of its content, so two structurally identical points always
share the same identity and can be de-duplicated by storage.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Tuple


def _stable_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class LayerConfig:
    """Quantization configuration of a single network layer."""

    name: str
    fp_dec: int
    weights_bw: int
    neurons_bw: int
    neuron_model: str = "lif"

    def as_optim_dict(self) -> Dict[str, int]:
        return {
            "fp_dec": self.fp_dec,
            "weights_bw": self.weights_bw,
            "neurons_bw": self.neurons_bw,
        }


@dataclass(frozen=True)
class TrainingConfig:
    """Training hyper-parameters relevant to a design point."""

    epochs: int = 0
    batch_size: int = 128
    learning_rate: float = 5e-4
    seed: int = 0


@dataclass(frozen=True)
class HardwareConfig:
    """Hardware-level knobs that do not depend on a specific layer."""

    n_cycles: int = 100
    device: str = "cpu"
    stochastic: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DesignPoint:
    """A single candidate configuration.

    ``layers`` is an ordered tuple with one ``LayerConfig`` per network layer.
    The ``id`` is derived from the serialized content so it is stable across
    processes and runs.
    """

    layers: Tuple[LayerConfig, ...]
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    hardware_config: HardwareConfig = field(default_factory=HardwareConfig)
    id: str = field(default="", compare=False)

    def __post_init__(self) -> None:
        if not self.id:
            object.__setattr__(self, "id", self.compute_id())

    def compute_id(self) -> str:
        payload = self.to_dict()
        payload.pop("id", None)
        return hashlib.sha1(_stable_json(payload).encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_optim_config(self) -> Dict[str, Dict[str, int]]:
        """Map to the ``optim_config`` shape expected by ``spikerplus.Optimizer``."""
        return {layer.name: layer.as_optim_dict() for layer in self.layers}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "DesignPoint":
        layers = tuple(LayerConfig(**layer) for layer in payload["layers"])
        training = TrainingConfig(**payload.get("training_config", {}))
        hardware = HardwareConfig(**payload.get("hardware_config", {}))
        return cls(
            layers=layers,
            training_config=training,
            hardware_config=hardware,
            id=payload.get("id", ""),
        )


@dataclass(frozen=True)
class StageResult:
    """Output produced by a single pipeline stage for one design point."""

    stage: str
    design_point_id: str
    success: bool = True
    metrics: Mapping[str, Any] = field(default_factory=dict)
    artifacts: Mapping[str, Any] = field(default_factory=dict)
    error: str = ""


@dataclass(frozen=True)
class Result:
    """Aggregated outcome of evaluating a full pipeline for one design point."""

    design_point_id: str
    metrics: Mapping[str, Any] = field(default_factory=dict)
    stages: Tuple[StageResult, ...] = ()
    success: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
