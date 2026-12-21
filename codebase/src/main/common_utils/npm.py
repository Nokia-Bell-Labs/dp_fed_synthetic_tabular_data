"""Exact bounded-chunk count-scale normalized permutation marginals.

For k child identities and s retained children, every ordered draw has weight
1/P(s,k). Each eligible root therefore contributes mass one, including k=0.
"""

from dataclasses import dataclass
from itertools import permutations
import math

import numpy as np


@dataclass
class LocalPartition:
    parent_columns: dict[tuple[str, int], np.ndarray]
    child_columns: dict[tuple[str, int], np.ndarray]
    sizes: np.ndarray
    starts: np.ndarray


def histogram(partition: LocalPartition, cap: int) -> np.ndarray:
    return np.bincount(partition.sizes, minlength=cap + 1).astype(np.float64)


def count_npm(partition: LocalPartition, scope: tuple, shape: tuple[int, ...],
              bins: tuple[tuple[int, ...], ...], order: int, chunk_tuples: int) -> list[np.ndarray]:
    if order not in (1, 2, 3) or chunk_tuples < 1:
        raise ValueError("invalid NPM enumeration settings")
    positions = sorted({attr[1] for attr in scope if attr[0] == "child"})
    k = len(positions)
    if k > order:
        raise ValueError("NPM scope exceeds the permutation order")
    outputs = []
    for block in bins:
        result = np.zeros(math.prod(shape), dtype=np.float64)
        for size in block:
            if size < k:
                raise ValueError("descriptor includes a size unavailable to the scope")
            roots = np.flatnonzero(partition.sizes == size)
            weight = 1 / math.perm(size, k)
            # Enumerate positions lazily. Each intermediate tuple array contains
            # at most chunk_tuples roots, independently of the population size.
            for draw in permutations(range(size), k):
                offsets = dict(zip(positions, draw))
                for start in range(0, len(roots), chunk_tuples):
                    selected = roots[start:start + chunk_tuples]
                    coordinates = []
                    for axis, (role, position, column, component) in enumerate(scope):
                        if role == "group_size":
                            # A full binned release collapses the size coordinate;
                            # dependency sketches may explicitly measure size.
                            values = np.full(len(selected), 0 if shape[axis] == 1 else size, dtype=np.int64)
                        elif role == "parent":
                            values = partition.parent_columns[column, component][selected]
                        elif role == "child":
                            indices = partition.starts[selected] + offsets[position]
                            values = partition.child_columns[column, component][indices]
                        else:
                            raise ValueError("unknown NPM attribute role")
                        coordinates.append(values)
                    if coordinates:
                        indices = np.ravel_multi_index(tuple(coordinates), shape)
                        np.add.at(result, indices, weight)
                    else:
                        result[0] += len(selected) * weight
        outputs.append(result.reshape(shape))
    return outputs
