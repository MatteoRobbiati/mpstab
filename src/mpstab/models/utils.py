"""Circuit transpilation and Clifford-replacement helpers."""

import random
from copy import deepcopy
from typing import List, Optional

import networkx as nx
import numpy as np
from qibo import Circuit, gates
from qibo.transpiler.optimizer import Preprocessing
from qibo.transpiler.pipeline import Passes
from qibo.transpiler.placer import Random
from qibo.transpiler.router import ShortestPaths
from qibo.transpiler.unroller import NativeGates, Unroller

from mpstab.gates import PAULI_ROTATIONS

DEFAULT_NATIVE_GATES = (gates.GPI2, gates.RZ, gates.Z, gates.CZ)

# Clifford angles a non-Clifford gate may be snapped to, per gate family.
_ROTATION_CLIFFORD_ANGLES = np.arange(-2, 3) * np.pi / 2.0
_GPI2_CLIFFORD_ANGLES = np.arange(4) * np.pi / 2.0


#: Attribute values a gate copy may share with the original: immutable.
_IMMUTABLE = (str, bytes, bool, int, float, complex, type(None), type)

#: The same types, for an exact-type lookup that skips ``isinstance``.
_IMMUTABLE_TYPES = frozenset(_IMMUTABLE)

#: Containers a gate copy duplicates, one level deep.
_CONTAINERS = (list, set, dict)


def _plain(value) -> bool:
    """Whether ``value`` is immutable all the way down, or one container deep."""
    kind = type(value)
    # exact types first, checked in C: what every standard gate holds
    if kind in _IMMUTABLE_TYPES:
        return True
    if kind in (tuple, list, set, frozenset):
        if _IMMUTABLE_TYPES.issuperset(map(type, value)):
            return True
    elif kind is dict:
        if _IMMUTABLE_TYPES.issuperset(
            map(type, value)
        ) and _IMMUTABLE_TYPES.issuperset(map(type, value.values())):
            return True
    # subclasses of the immutable types, and containers nested one level
    if isinstance(value, _IMMUTABLE):
        return True
    if isinstance(value, tuple):
        return all(isinstance(v, _IMMUTABLE) for v in value)
    if isinstance(value, (list, set, frozenset)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(_plain(k) and _plain(v) for k, v in value.items())
    return False


def _plain_twin(gate):
    """
    A copy of ``gate`` with its list, set and dict attributes duplicated, or
    ``None`` if an attribute is not :func:`_plain`.

    It is what ``copy.copy`` does for a class with no copy hooks, as qibo's
    gates are, without the generic ``__reduce_ex__`` round trip.
    """
    gate_class = type(gate)
    if hasattr(gate_class, "__copy__") or hasattr(gate_class, "__slots__"):
        return None
    attributes = {}
    for name, value in vars(gate).items():
        kind = type(value)
        if kind in _IMMUTABLE_TYPES:
            attributes[name] = value
        elif kind in _CONTAINERS:
            if value and not _plain(value):
                return None
            attributes[name] = value.copy()
        elif _plain(value):
            attributes[name] = value
        else:
            return None
    twin = gate_class.__new__(gate_class)
    twin.__dict__.update(attributes)
    return twin


def copy_circuit(circuit: Circuit) -> Circuit:
    """
    An independent copy of ``circuit``, the same as ``deepcopy`` would give,
    including a gate queued twice staying one gate.

    Gates holding only scalars, tuples and small containers of them (every
    standard gate) are copied with their containers duplicated, far faster
    than ``deepcopy``; a circuit with anything else (matrix gates,
    measurements, a cached state) is deep-copied.
    """
    plain_circuit = (
        not circuit.measurements
        and circuit.accelerators is None
        and circuit.compiled is None
        and circuit._final_state is None
        and all(_plain(v) for v in circuit.init_kwargs.values())
    )
    if not plain_circuit:
        return deepcopy(circuit)
    twins = {}
    for gate in circuit.queue:
        if id(gate) not in twins:
            twin = _plain_twin(gate)
            if twin is None:
                return deepcopy(circuit)
            twins[id(gate)] = twin
    new = circuit.__class__(**circuit.init_kwargs)
    for gate in circuit.queue:
        new.add(twins[id(gate)])
    return new


def hardware_compatible_circuit(
    circuit: Circuit,
    native_gates: Optional[List] = DEFAULT_NATIVE_GATES,
    connectivity: Optional[nx.Graph] = None,
) -> Circuit:
    """
    Unroll ``circuit`` into ``native_gates`` and, given a ``connectivity``
    graph, place and route it on that topology too.
    """
    unroller = Unroller(NativeGates(0).from_gatelist(list(native_gates)))
    if connectivity is None:
        return unroller(circuit)
    pipeline = Passes(
        [Preprocessing(), Random(), ShortestPaths(), unroller],
        connectivity=connectivity,
    )
    transpiled, _ = pipeline(circuit)
    return transpiled


def get_closest_angle(old_angle, candidates):
    """Return the closest angle to `old_angle` among some `candidates`."""
    differences = np.abs(
        np.arctan2(np.sin(candidates - old_angle), np.cos(candidates - old_angle))
    )
    return candidates[np.argmin(differences)]


def replace_non_clifford_gate(gate, replacement_method, candidates=None, rng=None):
    """
    Replace a non-Clifford RX/RY/RZ, RXX/RYY/RZZ or GPI2 gate with a Clifford one.

    Args:
        gate: the gate to replace.
        replacement_method: ``"closest"`` Clifford angle, or a ``"random"`` one.
        candidates: the Clifford angles to choose from. Defaults to the
            multiples of pi/2 legal for the gate.
        rng: source of the ``"random"`` draw, such as a seeded
            ``random.Random``. Defaults to the global ``random`` module.
    """
    if candidates is None:
        if gate.name in PAULI_ROTATIONS:
            candidates = _ROTATION_CLIFFORD_ANGLES
        elif isinstance(gate, gates.GPI2):
            candidates = _GPI2_CLIFFORD_ANGLES
        else:
            raise NotImplementedError(
                f"replace_non_clifford_gate does not support gate type {gate.name}"
            )

    if replacement_method == "random":
        new_angle = (random if rng is None else rng).choice(candidates)
    elif replacement_method == "closest":
        new_angle = get_closest_angle(gate.parameters[0], candidates)
    else:
        raise ValueError(f"Unknown method {replacement_method!r}")

    new_gate = deepcopy(gate)
    new_gate.parameters = [new_angle]
    return new_gate
