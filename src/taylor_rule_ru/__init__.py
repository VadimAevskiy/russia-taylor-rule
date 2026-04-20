"""Taylor rule reference implementation for Russia.

This package reproduces Chapter 2 of the doctoral thesis of Vadim Aevskiy
(Aix Marseille Université, 2021) and extends it with three systematic macro
trading strategies.
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("taylor_rule_ru")
except PackageNotFoundError:
    __version__ = "0.1.0"
