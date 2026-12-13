"""Structural env-config contract and task-owned checkpoint codecs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


class EnvConfig(Protocol):
    """Env fields consumed by generic preset validation and CLI convergence."""

    rewards: Any
    terminations: Any
    observations: Any
    commands: Any
    scene: Any


@dataclass(frozen=True)
class EnvConfigCodec:
    config_type: type
    encode: Callable[[Any], dict]
    decode: Callable[[dict], EnvConfig]


_CODECS: dict[str, EnvConfigCodec] = {}


def register_env_config(name: str, config_type: type, encode, decode) -> None:
    """Register serialization owned by a concrete task, not by ``mimic``."""
    _CODECS[name] = EnvConfigCodec(config_type, encode, decode)


def _discover() -> None:
    if not _CODECS:
        from mimic.plugins import load_task_plugins

        load_task_plugins()


def encode_env_config(cfg: EnvConfig) -> dict:
    _discover()
    matches = [codec for codec in _CODECS.values() if isinstance(cfg, codec.config_type)]
    if len(matches) != 1:
        raise TypeError(f"no unique env-config codec for {type(cfg).__qualname__}; registered: {sorted(_CODECS)}")
    return matches[0].encode(cfg)


def decode_env_config(raw: dict, name: str | None = None) -> EnvConfig:
    _discover()
    if name is None:
        if len(_CODECS) != 1:
            raise ValueError(f"env-config codec is ambiguous; select one of: {sorted(_CODECS)}")
        name = next(iter(_CODECS))
    if name not in _CODECS:
        raise KeyError(f"unknown env-config codec {name!r}; registered: {sorted(_CODECS)}")
    return _CODECS[name].decode(raw)
