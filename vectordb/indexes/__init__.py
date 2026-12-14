"""Nearest-neighbour index implementations.

Every index exposes ``insert``, ``remove`` and ``knn`` and returns results as
a list of ``(distance, id)`` tuples sorted nearest-first.
"""
from .brute_force import BruteForce
from .hnsw import HNSW
from .kd_tree import KDTree

__all__ = ["BruteForce", "KDTree", "HNSW"]
