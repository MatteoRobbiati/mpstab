.. _hqsmpo:

Hybrid quantum-classical execution: HQSMPO
==========================================

An :class:`~mpstab.HSMPO` evaluates a circuit entirely on a classical computer.
Its cost grows with the magic and the entanglement of the chain of dressed
rotations, so some circuits are out of reach. A quantum computer runs any
circuit natively, but it is noisy and returns averages over a finite number of
shots, so the shorter the circuit, the better the answer.

:class:`~mpstab.evolutors.hqsmpo.HQSMPO` splits the work between the two: the
device runs the beginning of the circuit, and mpstab takes care of the rest
classically. This page explains the idea; the pages below explain how the part
that runs on the device becomes a circuit.

.. toctree::
   :maxdepth: 1

   clifford_extraction_synthesis
   rustiq_resynthesis

The head/tail split
-------------------

In the HSMPO frame a circuit is a chain of dressed Pauli rotations
:math:`R'_1, \dots, R'_R` followed by a single Clifford :math:`C`, and an
expectation value reads

.. math::

   \langle O \rangle = \langle 0|\, R'^\dagger_1 \cdots R'^\dagger_R\, C^\dagger\, O\, C\, R'_R \cdots R'_1 \,|0\rangle .

Cut the chain at ``cut_index`` :math:`k`. The first :math:`k` rotations form the
**head**, :math:`H = R'_k \cdots R'_1`, and the rest the **tail**,
:math:`T = R'_R \cdots R'_{k+1}`. Grouping the tail with the observable,

.. math::

   \langle O \rangle = \langle 0|\, H^\dagger\, O_{\rm tail}\, H \,|0\rangle,
   \qquad O_{\rm tail} = T^\dagger C^\dagger\, O\, C\, T .

The head is a state the device prepares; the tail is a new observable,
computed classically in the Heisenberg picture: mpstab conjugates :math:`O` by
the tableau and then by each tail rotation, keeping the result as an MPO.

.. themed-figure:: ../../_static/figures/hqsmpo_split.svg
   :align: center
   :width: 100%

``cut_index`` moves work between the two sides. At ``cut_index =
len(magic_gates)`` the whole chain runs on the device and the classical side
only handles the Clifford :math:`C`; at ``cut_index = 0`` nothing runs on the
device and the computation is an ordinary HSMPO. In between, a shorter head
means a shorter, less noisy circuit, and a longer tail means a larger MPO,
whose truncation and measurement cost grow with it
(:doc:`../fidelity_and_approximation` and ``HQSMPO.tail_truncation``).

Three stages
------------

:meth:`~mpstab.evolutors.hqsmpo.HQSMPO.expectation_at_cut` chains three stages,
which can also be run separately.

1. **Synthesis.** The head is a list of dressed rotations about multi-qubit
   Pauli strings, which a device cannot run as such. A synthesiser
   (``head_synthesis``) turns it into native gates. All of them leave a
   Clifford *residual* at the end, which is never run: like :math:`C`, it is
   folded into the observable by the tableau. The head runs on
   :math:`|0\dots0\rangle` and only the state it prepares matters, which the
   synthesisers use. Four are available:

   - ``"extraction"`` (:class:`~mpstab.qpu.synthesis.ExtractionSynthesis`,
     the default): Clifford extraction aware of the input state,
     dependency-free and aware of the device connectivity; see
     :doc:`clifford_extraction_synthesis`;
   - ``"search"`` (:class:`~mpstab.qpu.synthesis.SearchSynthesis`): spends a
     time budget (seconds to minutes) on a beam search and on resynthesising
     suffixes of the best head, then shortens its two-qubit blocks;
   - ``"rustiq"`` (:class:`~mpstab.qpu.synthesis.RustiqSynthesis`):
     rustiq's Pauli-network synthesis, an optional dependency; see
     :doc:`rustiq_resynthesis`;
   - ``"cnot_ladder"`` (:class:`~mpstab.qpu.synthesis.CnotLadderSynthesis`):
     the textbook decomposition, with no residual.

   ``head_synthesis`` also takes a list of them, of which the cheapest head is
   kept (fewest two-qubit gates, then the lowest two-qubit depth), e.g.
   ``["extraction", "rustiq"]``, at the cost of running each.

   With ``original_prefix=True`` (the default) the heads that run a prefix of
   the original circuit and synthesise the rest compete too, so the head is
   never longer than the original circuit up to the cut.

   A head depends on the angles only through which of their combinations are
   multiples of :math:`\pi/2`: it is synthesised once per structure and
   evaluated at the current angles, so new parameters cost no new synthesis.

2. **Measurement.** The device cannot measure an MPO directly. Three methods
   turn :math:`O_{\rm tail}` into circuits and shots:

   - ``"pauli"`` (:class:`~mpstab.qpu.measurement.pauli.PauliSampling`)
     samples Pauli strings from the MPO and groups them into qubit-wise
     commuting measurement settings;
   - ``"shadows"`` (:class:`~mpstab.qpu.measurement.shadows.ClassicalShadows`)
     measures random single-qubit bases and contracts each snapshot with the
     MPO. With ``basis_probabilities="optimal"`` each qubit draws its basis
     with the probabilities that minimise the variance on this particular
     tail (locally biased shadows): a qubit where the tail is mostly
     :math:`Z` is measured mostly in :math:`Z`, and the variance
     :math:`\sum_P c_P^2 \prod_q 1/\beta_q(P_q)` is never above the uniform
     :math:`\sum_P c_P^2\, 3^{|P|}`;
   - ``"diagonalize"`` (:class:`~mpstab.qpu.measurement.diagonalize.Diagonalize`)
     finds Pauli rotations :math:`D` that take :math:`O_{\rm tail}` onto few
     commuting strings, and synthesises them together with the head, as
     rotations after the head's. The device runs the joint head and measures
     :math:`D O_{\rm tail} D^\dagger` in as few settings as it has groups.
     With ``kind="gaussian"``, a free-fermion tail, a sum of Majorana
     bilinears in the Jordan-Wigner order of the qubits, goes exactly to
     one-qubit :math:`Z` strings, one setting, by Givens rotations of
     neighbouring Majorana modes (:math:`Z` and :math:`XX` rotations); any
     other tail raises. ``kind="greedy"`` takes any tail towards a single
     string, one Jacobi rotation at a time, and measures what is left.

   All return an :class:`~mpstab.qpu.measurement.ExpectationResult` with an
   error bar, ``total_error``.

3. **Execution.** :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.plan` builds the
   circuits and saves them as OpenQASM; a device, or a simulator through
   :func:`~mpstab.qpu.execution.backend.run_plan`, runs them; ``estimate``
   recombines the counts into the expectation value.

With ``light_cone=True``, the rotations outside the light cone of the
observable are dropped first: a rotation that commutes with the observable and
with every later rotation that matters cancels exactly, so it need not be run
in the head nor folded in the tail.

With ``initial_cut=k0`` (experimental), the first :math:`k_0` dressed
rotations are known to leave a product state: the head prepares that state
with one-qubit rotations and synthesises only the rotations from :math:`k_0`
on, as it does for ``initial_state``. The state is checked to lie within
``initial_cut_discarded_weight`` of a product state, or the head raises.
``recipe(..., initial_cut_check=True)`` estimates, at the best priced cut
:math:`k`, whether some :math:`k_0` would pay, without changing the verdict
(:mod:`~mpstab.evolutors.initial_cut`). The state of the light-cone rotations
before :math:`k_0` is evolved as an MPS, each bond keeping the fewest Schmidt
values that leave out ``initial_cut_discarded_weight`` over all bonds, and the
head is priced in three ways: a product state prepared by one-qubit rotations,
if every bond keeps one value; the MPS loaded exactly, at the Iten et al.
lower bound per bond, with the rest synthesised for an unknown input; and,
with ``initial_cut_experimental=True``, the state sampled as a
quasi-probability over product states, at a variance factor
:math:`\prod_b (2(\sum_i s_i)^2 - 1)^2` over the Schmidt values of each bond.
``recipe.initial_cut`` holds one row per :math:`k_0` with the gates of each
mode and its shots over those of the cut without it.

Usage
-----

.. code-block:: python

    from mpstab import HQSMPO
    from mpstab.models.ansatze import ParametricKickedIsing

    hs = HQSMPO(
        ansatz=ParametricKickedIsing(nqubits=6, n_steps=3, delta_h=0.2),
        head_synthesis="extraction",
    )
    cut_index = len(hs.magic_gates) // 2

    # One call: synthesize, plan, run on a simulator, estimate.
    result = hs.expectation_at_cut("ZZIIII", cut_index, method="pauli",
                                   n_shots=20000, seed=0)
    print(result.value, result.total_error)

    # The same split contracted classically: a reference, not a measurement.
    exact = hs.expectation_at_cut("ZZIIII", cut_index, method="simulation").value

On a device, run the stages yourself:

.. code-block:: python

    from mpstab.qpu.measurement import estimate

    plan = hs.plan("ZZIIII", cut_index, method="pauli", n_shots=20000, seed=0)
    counts = ...  # run plan.circuits on the device, with their shot counts
    result = estimate(plan, counts)

Noise on the device biases the head. The circuits that correct it can be added
to the same plan: see :class:`~mpstab.models.error_mitigation.VnCDRMitigation`
and the :doc:`../../tutorials/error_mitigation` tutorial.

Where to cut
------------

Before running anything, :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.recipe` tells
whether an observable is best computed on a laptop, on a device, or split
between the two, and which cuts to use. It needs a classical budget
:math:`\chi_{\max}` (``max_bond_dimension``), the error rate :math:`\gamma` of
the device per two-qubit gate, in the model where noise damps the signal by
:math:`e^{-\gamma N_{2q}}`, and a target accuracy :math:`\varepsilon`. Every
option is held to the same standard, an error within :math:`\varepsilon`: the
laptop's from truncation, the device's from shot noise. All the steps run
classically, on the rotations in the light cone of the observable:

1. **Bounds.** Two upper bounds on the bond dimension at every cut :math:`k`,
   computed from the dressed generators alone, whatever the angles: one for
   the head, as an MPS grown from :math:`|0\rangle`, and one for the tail, as
   an MPO (:func:`~mpstab.evolutors.recipe.cut_bounds`). A generator acting on
   both sides of a bond can at most double the state's Schmidt rank there and
   quadruple the operator's, and the rank never exceeds the number of
   independent Pauli directions, over GF(2), on either side. The head bound
   grows with :math:`k` and the tail bound shrinks: if both fit in
   :math:`\chi_{\max}` at some cut, the verdict is **classical**. This is the
   cheap exit.
2. **Forward check.** The bounds are worst cases. HSMPO evolves the
   light-cone rotations forward at :math:`\chi_{\max}` and at
   :math:`\chi_{\max}/2`, in the Clifford frame ``clifford_frame="auto"``
   picks, and
   :math:`\varepsilon_{\rm cl} = |\langle O\rangle_{\chi_{\max}} -
   \langle O\rangle_{\chi_{\max}/2}|` estimates the error of the first
   (0 if it is untruncated). The verdict is **classical** if

   .. math::

      \varepsilon_{\rm cl} \le s\,\varepsilon
      \quad\text{and}\quad
      F_{\chi_{\max}} \ge F_{\min},

   with the safety factor :math:`s` = ``classical_safety`` (0.5 by default),
   :math:`F_{\chi_{\max}}` the truncation fidelity of the run at
   :math:`\chi_{\max}` (the product of the weights kept at each truncation)
   and :math:`F_{\min}` = ``classical_min_fidelity`` (0.99 by default).

   The two conditions answer different questions. The fidelity bounds the
   error of any observable, :math:`|\langle O\rangle_{\chi} - \langle
   O\rangle| \le 2\lVert O\rVert\sqrt{1-F}`, but that bound is far too loose
   to be the criterion: at :math:`\varepsilon = 10^{-2}` it asks for
   :math:`F \ge 0.99998`, while a local observable is usually accurate long
   before. :math:`\varepsilon_{\rm cl}` is the realistic estimate, but it
   measures convergence in :math:`\chi`, not distance from the exact value:
   it is small whenever the two runs agree, and two runs that both lose most
   of the state can agree on a wrong value. On an 8-qubit kicked Ising chain
   at :math:`\chi_{\max} = 2`, the runs at 2 and 1 agree to :math:`10^{-5}`
   and both miss :math:`\langle Z\rangle` by 0.07, with
   :math:`F_{\chi_{\max}} = 0.93`. So the fidelity is the gate and
   :math:`\varepsilon_{\rm cl}` the measure: a fidelity close to 1 says the
   truncation is mild, the regime where the step from
   :math:`\chi_{\max}/2` to :math:`\chi_{\max}` tracks the remaining error.
   On kicked-Ising, Trotterised Ising, Floquet, Hamming-weight-preserving
   and hardware-efficient circuits of 6 to 24 qubits, every run that passed
   :math:`\varepsilon_{\rm cl} \le s\,\varepsilon` but missed the exact value
   by more than :math:`\varepsilon` had :math:`F < 0.97`; the default 0.99
   leaves a margin. ``classical_check="bounds"`` skips this step and the
   exact split of step 3.
3. **Backward fold.** The tail rotations are folded into the observable one
   at a time, from the last, at :math:`\chi_{\max}`. The first cut
   :math:`k^\ast` whose tail folds without truncation is usually much earlier
   than the bound predicts. A step counts as untruncated if it loses less
   than :math:`10^{-10}` of the operator's weight; the recipe folds with an
   SVD cutoff of :math:`10^{-14}`, whatever the engine's, so roundoff never
   reaches that and only the bond cap does. If the fold reaches :math:`k=0`, or if the head
   of :math:`k^\ast` also evolves untruncated at :math:`\chi_{\max}` (an exact
   split), the verdict is again **classical**. The fold also gives the
   single-shot variance :math:`\mathrm{Var}(k)` of every tail with
   :math:`k \ge k^\ast`, for the ways a device can measure it. Pauli
   sampling keeps the strings of the tail drawn with probability
   :math:`c_P^2/\sum_Q c_Q^2`, folds the resynthesis residual into them,
   groups them into qubit-wise-commuting settings and splits the shots
   across the groups :math:`G` in proportion to :math:`\sqrt{V_G}`, with
   :math:`V_G = \sum_{P\in G} c_P^2`: its variance is
   :math:`\big(\sum_G \sqrt{V_G}\big)^2`. The sweep only bounds it, by
   :math:`\lVert c\rVert_1^2 \le \prod_j (|\cos\theta_j| + |\sin\theta_j|)^2`
   over the tail rotations, a bound that doubles with every large-angle
   rotation; at each priced cut the recipe builds the plan and takes its
   variance instead. The strings the plan leaves out are a bias. The bound
   :math:`\sum_{P\notin S}|c_P|` cannot be computed, but their weight
   :math:`b_s = (\sum_{P\notin S} c_P^2)^{1/2}` is exact, and it is what the
   bias would be if their expectations had random signs; on every circuit
   checked against a statevector it was above the exact bias. The recipe
   samples four times as many strings, up to 12800, until
   :math:`b_s \le (\varepsilon - b_{\rm tail})/4`, prices the shots for the
   error :math:`\varepsilon - b_{\rm tail} - b_s` left to statistics, and
   does not price Pauli sampling at a cut where it never gets there;
   ``recipe.scores[i].string_samples`` gives the number to pass as
   ``PauliSampling(n_string_samples=...)`` to build the priced plan, and
   ``recipe.scores[i].string_bias`` the :math:`b_s` it was priced with. Classical shadows
   measure every qubit in a random Pauli basis, with variance
   :math:`\sum_P c_P^2\, 3^{|P|}`, computed exactly from the folded MPO: it
   grows with the weight of the strings rather than with their number, so it
   stays small on long tails that remain local, and blows up on tails of
   heavy strings. Locally biased shadows lower it further, to
   :math:`\sum_P c_P^2 \prod_q 1/\beta_q(P_q)` at the per-qubit basis
   probabilities :math:`\beta_q` that minimise it for this tail. None of the
   three wins everywhere; ``variance="best"`` (the default) prices each cut
   with the smallest, and ``recipe.scores`` records which, as
   ``"pauli"``, ``"shadows"`` or ``"biased_shadows"``
   (``ClassicalShadows(basis_probabilities="optimal")``). Shadows can take
   the Clifford residual of the resynthesis two ways: folded into the tail,
   so the device runs the head alone, or run after the head, at the price of
   its two-qubit gates. The recipe prices both, and
   ``recipe.scores[i].tail_handling`` records the cheaper, to pass as
   ``ClassicalShadows(tail_handling=...)``. With ``diagonalize="gaussian"``
   or ``"greedy"``, the recipe also prices the head synthesised together with
   :math:`D`, with the variance of the plan
   :class:`~mpstab.qpu.measurement.diagonalize.Diagonalize` builds, at the
   cuts where :math:`D` exists, and records it as ``"diagonalize"``.
4. **Shots.** The heads of the cuts :math:`k \ge k^\ast` are resynthesised
   with ``head_synthesis``, and each cut needs about
   :math:`N(k) = \mathrm{Var}(k)\, e^{2\gamma N_{2q}(k)} / \varepsilon^2`
   shots, against :math:`e^{2\gamma N_{2q}^{\rm orig}} / \varepsilon^2` for the
   original circuit, with :math:`N_{2q}^{\rm orig}` the CNOTs of the part of
   it the observable sees: walking backwards, a gate or two-qubit block
   drops if it commutes with the observable and with every later block kept
   that it overlaps; each block left costs the CNOTs its unitary needs, and
   nothing if it leaves a known product state a product. If the cut with the fewest shots
   beats the original circuit, the verdict is **frame** when that cut is
   :math:`K`, the whole chain compiled in the Clifford frame with nothing
   folded, and **hybrid** when it is a true split, :math:`k < K`. Otherwise
   it is **quantum**: run the original circuit.

   The factor :math:`e^{2\gamma N_{2q}}` is the price of a signal damped by
   :math:`f = e^{-\gamma N_{2q}}` and divided by a calibrated :math:`f`, at a
   variance :math:`f^{-2}`. Four options refine it string by string, for the
   cuts and the original circuit alike. With ``damping="strings"`` and a
   :class:`~mpstab.models.noise.NoiseModel` as ``noise``, each measured
   string :math:`P` is damped by its own fidelity :math:`f_P`
   (:func:`~mpstab.qpu.pricing.string_fidelities`): the noise is
   Pauli-twirled and carried backwards along sampled Clifford paths of the
   circuit, exactly on Clifford circuits, so a string pays only for the
   errors that reach it. ``readout``, a noise model or a flip probability
   :math:`p` on every qubit (by default the readout errors of ``noise``),
   rescales a string measured on :math:`w` qubits by :math:`r_P = (1-2p)^w`.
   ``mitigation`` sets the variance factor :math:`m(f)`: :math:`f^{-2}` for
   ``"rescaling"``, :math:`\sum_i c_i^2 f^{-2\lambda_i}` for exponential
   ``"zne"`` at the noise scales :math:`\lambda_i` with Richardson
   coefficients :math:`c_i`, and :math:`f^{-4}` for ``"pec"``. The Pauli
   plan then has variance
   :math:`\big(\sum_G (\sum_{P\in G} c_P^2\, m(f_P)/r_P^2)^{1/2}\big)^2`;
   shadows divide their basis probabilities by :math:`r_q^2` on each qubit
   and take the :math:`c_P^2`-weighted mean of :math:`m(f_P)` over the
   plan's strings. ``recipe.scores[i].gate_count_log_shots`` keeps the
   gate-count price, the pessimistic one.
5. **Budget.** If the best of these options needs more than ``max_shots``
   shots (:math:`10^8` by default; ``None`` sets no budget), the verdict is
   **infeasible**: no option reaches :math:`\varepsilon`.

.. code-block:: python

    import numpy as np
    from qibo import Circuit, gates

    from mpstab import HQSMPO

    # A hard head (T-like rotations, CNOT bricks), then two small-angle
    # Trotter steps of the transverse-field Ising model.
    rng = np.random.default_rng(0)
    circuit = Circuit(6)
    for q in range(6):
        circuit.add(gates.H(q))
    for layer in range(4):
        for q in range(6):
            circuit.add(gates.RZ(q, np.pi / 4 * rng.choice([-1, 1])))
        for q in range(layer % 2, 5, 2):
            circuit.add(gates.CNOT(q, q + 1))
    for _ in range(2):
        for q in range(5):
            circuit.add(gates.CNOT(q, q + 1))
            circuit.add(gates.RZ(q + 1, 0.04))
            circuit.add(gates.CNOT(q, q + 1))
        for q in range(6):
            circuit.add(gates.RX(q, 0.036))

    hs = HQSMPO(circuit, max_bond_dimension=2, head_synthesis="extraction",
                light_cone=True)
    recipe = hs.recipe("IIZIII", gamma=0.018, epsilon=1e-2)
    print(recipe.verdict, recipe.cut, recipe.optimal_cuts)
    print(recipe.summary())

    if recipe.verdict in ("hybrid", "frame"):
        result = hs.expectation_at_cut("IIZIII", recipe.cut, method="pauli",
                                       epsilon=1e-2, seed=0)

Here HSMPO at :math:`\chi_{\max} = 2` is within :math:`10^{-4}` of the exact
value, so the verdict is classical, although no bound certifies a classical
cut. ``recipe.classical_error``, ``recipe.classical_fidelity`` and
``recipe.classical_seconds`` hold the forward check. ``recipe.cut`` is the cut
to use, and ``recipe.optimal_cuts`` the ranges of cuts that support the
verdict: for a hybrid or frame verdict, the cuts whose shots are within
``shot_tolerance`` (2 by default) of the fewest; for a classical one, the cuts
both bounds certify, :math:`K` for the forward check, or the cuts equivalent
to :math:`k^\ast` for an exact split. ``recipe.scores`` lists every priced cut
with its variance, head gates and shots. Cuts with the same light-cone
rotations in their head are equivalent, so each score covers a range of cuts,
and ``n_cuts`` caps how many of these ranges are resynthesised. The recipe
prices the light-cone head, which is the one ``HQSMPO(..., light_cone=True)``
runs, and the original circuit on the part the observable sees;
``recipe.original_two_qubit_gates_total`` counts all its two-qubit gates as
written. It
takes a single Pauli string: for a Hamiltonian, run it on each term.
