"""
The ``"diagonalize"`` method: append to the head a unitary ``D`` that rotates
the tail-folded observable onto few commuting Pauli strings, synthesise the
two together, and measure what ``D`` leaves in as few settings as it allows.

``D`` is a sequence of Pauli rotations in the dressed frame, the same form as
the head's, so the head synthesis takes ``[R_1 .. R_k, D_1 .. D_m]`` in one
pass (``appended_rotations`` of
:meth:`~mpstab.evolutors.hqsmpo.HQSMPO.resynthesize_head`). With
``D O_k D^dag = sum_P d_P P``, the device runs the joint head and measures
the strings ``R'^dag P R'`` through its Clifford residual ``R'``, grouped
into qubit-wise-commuting settings as in
:class:`~mpstab.qpu.measurement.pauli.PauliSampling`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from mpstab.qpu.measurement.abstract import (
    MeasurementMethod,
    MeasurementPlan,
    basis_measurement,
)
from mpstab.qpu.measurement.diagonalization import (
    Diagonalization,
    gaussian_diagonalizer,
    greedy_diagonalizer,
)
from mpstab.qpu.measurement.pauli import (
    _real_coefficients,
    allocate_shots_by_variance,
    build_measurement_plan,
    estimate_groups,
)
from mpstab.qpu.measurement.pauli_expansion import (
    fold_pool_through_residual,
    fold_truncation_l2,
    heavy_pauli_strings,
    pool_pauli_terms,
    truncation_error_estimate,
)

#: The diagonalizers by ``kind``.
_KINDS = ("gaussian", "greedy")


@dataclass(frozen=True)
class Diagonalize(MeasurementMethod):
    """
    The ``"diagonalize"`` method.

    The folded tail of every term is expanded into all its Pauli strings
    above ``min_weight`` of its weight
    (:func:`~mpstab.qpu.measurement.pauli_expansion.heavy_pauli_strings`), the
    terms are pooled, and ``D`` is found on the pooled operator, so a
    Hamiltonian gets one ``D`` for all its terms.

    Args:
        kind: ``"gaussian"``
            (:func:`~mpstab.qpu.measurement.diagonalization.gaussian_diagonalizer`),
            exact on a free-fermion tail, which it takes to one-qubit ``Z``
            strings, one setting; it raises on any other tail. ``"greedy"``
            (:func:`~mpstab.qpu.measurement.diagonalization.greedy_diagonalizer`),
            for any tail, which it takes towards a single string.
        tolerance: for ``"gaussian"``, the share of the weight allowed outside
            the Majorana bilinears; for ``"greedy"``, the residual weight at
            which it stops. What is left is measured, not dropped.
        max_rotations: a cap on the rotations of ``"greedy"``.
        min_weight: the relative weight below which the strings of a folded
            tail are left out; the weight they carry is the bias
            ``truncation_l2``.
        max_strings: raise rather than expand a folded tail into more strings
            than this; a free-fermion tail on ``n`` qubits has at most
            ``n (2n - 1)``.
    """

    kind: str = "gaussian"
    tolerance: float = 1e-3
    max_rotations: int | None = None
    min_weight: float = 1e-14
    max_strings: int = 100_000

    name: ClassVar[str] = "diagonalize"

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise ValueError(f"Unknown kind {self.kind!r}, expected one of {_KINDS}.")

    def rotations_after_head(self, model, terms, cut_index, max_bond_dimension):
        """The rotations of ``D``."""
        return self.diagonalize(model, terms, cut_index, max_bond_dimension)[
            0
        ].rotations

    def diagonalize(self, model, terms, cut_index, max_bond_dimension) -> tuple:
        """
        Fold, expand and pool the terms and find ``D``:
        ``(diagonalization, truncation_l2, bond_truncation_l2)``, the last two
        as in :class:`~mpstab.qpu.measurement.abstract.MeasurementPlan`.

        Raises:
            ValueError: for ``"gaussian"`` on a tail that is not free-fermion,
                or if a folded tail has more than ``max_strings`` strings.
        """
        ensembles, truncation_l2, bond_truncation_l2 = [], 0.0, 0.0
        for pauli, coefficient in terms.items():
            operator, sign = model.build_post_head_mpo(
                pauli, cut_index, max_bond_dimension
            )
            sites = model.tn_engine.operator_site_arrays(operator)
            bond_truncation_l2 += fold_truncation_l2(coefficient, sites, model.nqubits)
            ensemble = heavy_pauli_strings(sites, self.min_weight, self.max_strings)
            truncation_l2 += abs(coefficient) * truncation_error_estimate(ensemble)[1]
            ensembles.append((coefficient * sign, ensemble))
        truncated = max_bond_dimension is not None or bond_truncation_l2 > 0.0
        operator = _real_coefficients(pool_pauli_terms(ensembles), check=not truncated)
        if self.kind == "gaussian":
            diagonalization = gaussian_diagonalizer(operator, self.tolerance)
        else:
            diagonalization = greedy_diagonalizer(
                operator, tol=self.tolerance, max_rotations=self.max_rotations
            )
        return diagonalization, float(truncation_l2), float(bond_truncation_l2)

    def measured_grouping(
        self, model, diagonalization: Diagonalization, resynthesis
    ) -> tuple:
        """
        ``(grouping, constant)``: the strings of ``D O D^dag`` through the
        residual of the joint head, grouped, and its identity part.

        Raises:
            ValueError: if ``resynthesis`` was not synthesised with the
                rotations of ``diagonalization``.
        """
        if tuple(resynthesis.appended_rotations) != tuple(
            (pauli, float(angle)) for pauli, angle in diagonalization.rotations
        ):
            raise ValueError(
                "The head was not synthesised with the rotations of D: build the "
                "plan with HQSMPO.plan, which asks the method for them."
            )
        measured = diagonalization.rotated_operator()
        constant = measured.pop("I" * model.nqubits, 0.0)
        if not model.stab_engine.is_identity(resynthesis.residual_circuit):
            measured = fold_pool_through_residual(
                measured, resynthesis.residual_circuit, model.stab_engine
            )
        return build_measurement_plan(_real_coefficients(measured)), float(constant)

    def build_plan(
        self,
        model,
        terms,
        constant,
        cut_index,
        resynthesis,
        max_bond_dimension,
        n_shots,
        epsilon,
        seed,
    ) -> MeasurementPlan:
        """
        Find ``D`` and measure ``D O D^dag`` after the joint head
        ``resynthesis``. ``seed`` is unused, nothing is random.
        """
        diagonalization, truncation_l2, bond_truncation_l2 = self.diagonalize(
            model, terms, cut_index, max_bond_dimension
        )
        grouping, offset = self.measured_grouping(model, diagonalization, resynthesis)
        if epsilon is not None:
            n_shots = int(np.ceil(grouping.shots_for_precision(epsilon)))
        return MeasurementPlan(
            method=self.name,
            circuits=tuple(
                resynthesis.circuit + basis_measurement(group.setting, model.nqubits)
                for group in grouping.groups
            ),
            shots=allocate_shots_by_variance(grouping, n_shots),
            recombination=(grouping.groups, grouping.coefficients),
            constant=constant + offset,
            truncation_l1=None,
            truncation_l2=truncation_l2,
            bond_truncation_l2=bond_truncation_l2,
        )

    def estimate(self, plan, frequencies, seed=None):
        """As :class:`~mpstab.qpu.measurement.pauli.PauliSampling` does."""
        return estimate_groups(plan, frequencies)
