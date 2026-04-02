from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version


class DistributionNotFound(Exception):
    pass


@dataclass
class Distribution:
    version: str


def get_distribution(name: str) -> Distribution:
    try:
        return Distribution(version=version(name))
    except PackageNotFoundError as exc:
        raise DistributionNotFound(name) from exc
