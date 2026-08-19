# -*- coding: utf-8 -*-
"""Serializable graph trace and transform specifications."""

import hashlib
import json
import os
import typing as tp
from dataclasses import asdict, dataclass, field

import yaml

__all__ = [
    "GraphModuleCall",
    "GraphOperatorCall",
    "GraphTensor",
    "GraphTrace",
    "GraphTransform",
    "GraphTransformSpec",
    "SkippedTransform",
]


@dataclass(frozen=True)
class GraphTensor:
    id: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    producer: str | None = None
    consumers: tuple[str, ...] = ()


@dataclass(frozen=True)
class GraphOperatorCall:
    id: str
    op: str
    scope: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    metadata: dict[str, tp.Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GraphModuleCall:
    id: str
    path: str
    module_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    call_index: int


@dataclass(frozen=True)
class GraphTrace:
    model_type: str
    tensors: tuple[GraphTensor, ...]
    operators: tuple[GraphOperatorCall, ...]
    modules: tuple[GraphModuleCall, ...]
    probe: dict[str, tp.Any] = field(default_factory=dict)
    schema_version: int = 1

    def to_dict(self) -> dict[str, tp.Any]:
        return asdict(self)

    @property
    def fingerprint(self) -> str:
        payload = self.to_dict()
        payload.pop("probe", None)
        for tensor in payload["tensors"]:
            tensor.pop("device", None)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    @classmethod
    def from_dict(cls, value: dict[str, tp.Any]) -> "GraphTrace":
        return cls(
            model_type=value["model_type"],
            tensors=tuple(
                GraphTensor(
                    **{
                        **item,
                        "shape": tuple(item.get("shape", ())),
                        "consumers": tuple(item.get("consumers", ())),
                    }
                )
                for item in value.get("tensors", [])
            ),
            operators=tuple(
                GraphOperatorCall(
                    **{
                        **item,
                        "inputs": tuple(item.get("inputs", ())),
                        "outputs": tuple(item.get("outputs", ())),
                    }
                )
                for item in value.get("operators", [])
            ),
            modules=tuple(
                GraphModuleCall(
                    **{
                        **item,
                        "inputs": tuple(item.get("inputs", ())),
                        "outputs": tuple(item.get("outputs", ())),
                    }
                )
                for item in value.get("modules", [])
            ),
            probe=value.get("probe", {}),
            schema_version=value.get("schema_version", 1),
        )


@dataclass(frozen=True)
class GraphTransform:
    kind: str
    target: str
    sources: tuple[str, ...]
    parameters: dict[str, tp.Any] = field(default_factory=dict)
    reason: str = ""


@dataclass(frozen=True)
class SkippedTransform:
    kind: str
    sources: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class GraphTransformSpec:
    model: str
    graph_fingerprint: str
    transforms: tuple[GraphTransform, ...] = ()
    skipped: tuple[SkippedTransform, ...] = ()
    probe: dict[str, tp.Any] = field(default_factory=dict)
    schema_version: int = 1

    def to_dict(self) -> dict[str, tp.Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, tp.Any]) -> "GraphTransformSpec":
        return cls(
            model=value["model"],
            graph_fingerprint=value["graph_fingerprint"],
            transforms=tuple(
                GraphTransform(**{**item, "sources": tuple(item.get("sources", ()))})
                for item in value.get("transforms", [])
            ),
            skipped=tuple(
                SkippedTransform(**{**item, "sources": tuple(item.get("sources", ()))})
                for item in value.get("skipped", [])
            ),
            probe=value.get("probe", {}),
            schema_version=value.get("schema_version", 1),
        )

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "GraphTransformSpec":
        with open(path, encoding="utf-8") as file:
            value = yaml.safe_load(file)
        return cls.from_dict(value)

    def dump(self, path: str | os.PathLike[str]) -> None:
        path = os.fspath(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as file:
            yaml.safe_dump(self.to_dict(), file, sort_keys=False)

    def validate_trace(self, trace: GraphTrace) -> None:
        if self.graph_fingerprint != trace.fingerprint:
            raise RuntimeError(
                f"Graph fingerprint mismatch for {self.model}: "
                f"expected {self.graph_fingerprint}, got {trace.fingerprint}"
            )
