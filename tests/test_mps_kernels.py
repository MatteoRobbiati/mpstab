"""The BLAS-heavy factorizations behind the windowed MPS kernels: Cholesky QR
and the Gram-matrix truncation must agree with Householder QR and the SVD."""

import itertools

import numpy as np
import pytest
from qibo import Circuit
from scipy.linalg import expm
from utils import pauli_matrix

from mpstab.engines import QuimbEngine
from mpstab.engines.tensor_networks._core import kernels
from mpstab.engines.tensor_networks._core.linalg import base, cpu, gpu

RNG = np.random.default_rng(7)


def _complex(rows, cols, rank=None):
    m = RNG.normal(size=(rows, cols)) + 1j * RNG.normal(size=(rows, cols))
    if rank is not None:
        u, s, vh = np.linalg.svd(m, full_matrices=False)
        m = (u[:, :rank] * s[:rank]) @ vh[:rank]
    return m


def _decaying(rows, cols, decay=0.2):
    """A matrix with geometrically decaying singular values, like MPS bonds."""
    u, _ = np.linalg.qr(_complex(rows, rows))
    v, _ = np.linalg.qr(_complex(cols, cols))
    k = min(rows, cols)
    return (u[:, :k] * np.exp(-decay * np.arange(k))) @ v[:, :k].conj().T


@pytest.mark.parametrize("shape", [(40, 40), (64, 20), (12, 1)])
def test_cholesky_qr_matches_householder(shape):
    m = _complex(*shape)
    q, r = cpu._cholesky_qr(m)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(shape[1]), atol=1e-12)
    np.testing.assert_allclose(q @ r, m, atol=1e-12)
    np.testing.assert_allclose(np.triu(r), r)


def test_cholesky_qr_recovers_orthogonality_of_ill_conditioned_input():
    m = _decaying(60, 30, decay=0.5)  # condition number ~ e^15 ~ 3e6
    q, r = cpu._cholesky_qr(m)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(30), atol=1e-12)
    np.testing.assert_allclose(q @ r, m, atol=1e-12)


@pytest.mark.parametrize("m", [_complex(10, 20), _complex(20, 10, rank=4)])
def test_cholesky_qr_declines_wide_or_rank_deficient(m):
    assert cpu._cholesky_qr(m) is None
    q, r = cpu._qr(m)  # falls back to Householder
    np.testing.assert_allclose(q @ r, m, atol=1e-12)


@pytest.mark.parametrize("shape", [(30, 50), (50, 30), (40, 40)])
@pytest.mark.parametrize("max_bond", [None, 12])
def test_splits_match_svd_truncation(shape, max_bond):
    m = _decaying(*shape)
    cutoff = 1e-10
    u, s, vh = np.linalg.svd(m, full_matrices=False)
    k = base.n_kept(s, cutoff, max_bond)
    best = (u[:, :k] * s[:k]) @ vh[:k]

    iso, rest = cpu._split_left_isometry(m, cutoff, max_bond)
    assert iso.shape[1] == k
    np.testing.assert_allclose(iso.conj().T @ iso, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(iso @ rest, best, atol=1e-10)

    rest, iso = cpu._split_right_isometry(m, cutoff, max_bond)
    assert iso.shape[0] == k
    np.testing.assert_allclose(iso @ iso.conj().T, np.eye(k), atol=1e-12)
    np.testing.assert_allclose(rest @ iso, best, atol=1e-10)


def test_split_of_zero_matrix_keeps_one_value():
    iso, rest = cpu._split_left_isometry(np.zeros((6, 9), complex), 1e-10, None)
    assert iso.shape == (6, 1)
    np.testing.assert_allclose(iso @ rest, 0.0)


def _quimb_conjugation(engine, operator, rotations, max_bond):
    """The generic quimb route: two MPO-MPO products per rotation, the bond cap
    applied to the conjugated operator only."""
    for generator, angle in rotations:
        rotation = engine._pauli_exp(generator, angle)
        rotation_dag = engine._pauli_exp(generator, -angle)
        operator = rotation_dag.apply(operator, compress=True)
        operator = operator.apply(rotation, compress=True, max_bond=max_bond)
    return operator


@pytest.mark.parametrize("max_bond", [None, 4])
def test_windowed_operator_conjugation_matches_quimb(max_bond):
    rng = np.random.default_rng(3)
    n, base = 6, "IZXIYI"
    rotations = [
        ("".join(rng.choice(list("IXYZ"), n)), rng.uniform(-1.5, 1.5))
        for _ in range(12)
    ] + [("IIXIII", 0.7), ("IIIIII", 0.3), ("ZIIIIY", -1.1)]
    engine = QuimbEngine()

    fast = engine.conjugate_operator_many(engine.pauli_mpo(base), rotations, max_bond)
    generic = _quimb_conjugation(engine, engine.pauli_mpo(base), rotations, max_bond)
    np.testing.assert_allclose(fast.to_dense(), generic.to_dense(), atol=1e-11)

    if max_bond is None:
        exact = pauli_matrix(base)
        for generator, angle in rotations:
            r = expm(-0.5j * angle * pauli_matrix(generator))
            exact = r.conj().T @ exact @ r
        np.testing.assert_allclose(fast.to_dense(), exact, atol=1e-11)


@pytest.mark.parametrize("generator", ["XXII", "IIXX", "XXZZ"])
def test_conjugation_by_a_commuting_rotation_truncates_nothing(generator):
    # R^dag O R = O when the generator commutes with O, but the intermediate
    # O R has twice the rank: capping it at O's own bond used to drop half of O.
    engine = QuimbEngine()
    operator = engine.conjugate_operator_many(
        engine.pauli_mpo("ZZII"), [("XIII", 0.4), ("IXII", 0.9)], None
    )
    bond = max(a.shape[0] for a in engine.operator_site_arrays(operator))
    # The operator has strings in {Z, Y} x {Z, Y} on qubits 0, 1: the generator
    # commutes with every one of them.
    commuting = [(generator, 0.7)]
    folded = engine.conjugate_operator_many(operator, commuting, bond)
    exact = engine.conjugate_operator_many(operator, commuting, None)
    np.testing.assert_allclose(folded.to_dense(), exact.to_dense(), atol=1e-12)


def test_fold_capped_at_the_exact_bond_is_exact():
    # A tail whose exact fold never needs more than chi must come out exact at
    # chi, whatever the rank of the intermediate one-sided products.
    rng = np.random.default_rng(11)
    n = 6
    rotations = [
        ("".join(rng.choice(list("IXYZ"), n)), rng.uniform(-1.5, 1.5))
        for _ in range(10)
    ]
    engine = QuimbEngine()
    operator = engine.pauli_mpo("IIZZII")
    exact = operator
    bond = 1
    for rotation in rotations:
        exact = engine.conjugate_operator_many(exact, [rotation], None)
        bond = max(bond, max(a.shape[0] for a in engine.operator_site_arrays(exact)))
    capped = engine.conjugate_operator_many(operator, rotations, bond)
    np.testing.assert_allclose(capped.to_dense(), exact.to_dense(), atol=1e-10)


def test_single_conjugation_matches_many():
    engine = QuimbEngine()
    rotations = [("XYZI", 0.4), ("IZZX", -0.9), ("YIIY", 1.3)]
    one_by_one = engine.pauli_mpo("ZIXI")
    for generator, angle in rotations:
        one_by_one = engine.conjugate_operator(one_by_one, generator, angle, None)
    batched = engine.conjugate_operator_many(engine.pauli_mpo("ZIXI"), rotations, None)
    np.testing.assert_allclose(one_by_one.to_dense(), batched.to_dense(), atol=1e-12)


@pytest.mark.parametrize("shape", [(30, 50), (50, 30)])
def test_zero_cutoff_keeps_the_exact_rank(shape):
    """Gram eigenvalues at roundoff level are zeros, not directions to keep."""
    m = _complex(*shape, rank=7)
    for split in (cpu._split_left_isometry, cpu._split_right_isometry):
        a, b = split(m, 0.0, None)
        assert min(a.shape + b.shape) == 7
        np.testing.assert_allclose(a @ b, m, atol=1e-10)


def _degenerate_hermitian(order):
    """A Hermitian matrix with exactly repeated integer eigenvalues, like the
    Gram matrices of Clifford+T operators."""
    q, _ = np.linalg.qr(_complex(order, order))
    values = np.repeat(np.arange(1.0, order // 2 + 1), 2)[:order]
    return (q * values) @ q.conj().T


@pytest.mark.parametrize("order", [4, 2 * cpu._HEEVR_MIN_ORDER])
def test_eigh_is_orthonormal_on_a_degenerate_spectrum(order):
    hermitian = _degenerate_hermitian(order)
    values, vectors = cpu._eigh(hermitian)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(order), atol=1e-12)
    np.testing.assert_allclose(hermitian @ vectors, vectors * values, atol=1e-10)


def test_eigh_falls_back_when_heevr_loses_orthogonality():
    """MRRR may return non-orthogonal eigenvectors on clustered eigenvalues;
    those must be recomputed, not handed to the splits as an isometry."""
    order = 2 * cpu._HEEVR_MIN_ORDER
    hermitian = _degenerate_hermitian(order)
    heevr = cpu._HEEVR

    def skewed(*args, **kwargs):
        values, vectors, m, isuppz, info = heevr(*args, **kwargs)
        vectors = vectors.copy()
        vectors[:, 1] += 1e-2 * vectors[:, 0]
        return values, vectors, m, isuppz, info

    _, vectors = cpu._eigh(hermitian, heevr=skewed)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(order), atol=1e-12)


class _PlainSVD(base.Linalg):
    """The generic split, on Householder QR and the SVD (as on the GPU)."""

    def qr(self, matrix):
        return np.linalg.qr(matrix)

    def svd(self, matrix):
        return np.linalg.svd(matrix, full_matrices=False)


class _OnlyQR(base.Linalg):
    """A backend that forgot its SVD."""

    def qr(self, matrix):
        return np.linalg.qr(matrix)


def test_linalg_needs_qr_and_svd():
    with pytest.raises(TypeError, match="qr"):
        base.Linalg()
    with pytest.raises(TypeError, match="svd"):
        _OnlyQR()


@pytest.mark.parametrize("cutoff", [0.0, 1e-10])
@pytest.mark.parametrize("max_bond", [None, 3])
def test_generic_linalg_keeps_the_numpy_bonds(cutoff, max_bond):
    """Roundoff singular values are dropped on both paths, even at cutoff 0."""
    state = [RNG.normal(size=(1, 2, 1)) + 0j for _ in range(6)]
    copies = [list(state), list(state)]
    centers = [0, 0]
    rotations = [("XYZIII", 0.4), ("IZZXYI", -0.9), ("ZIIIIX", 1.3), ("IYXXZI", 0.2)]
    for k, linalg in enumerate((cpu.NUMPY, _PlainSVD())):
        for generator, angle in rotations:
            centers[k] = kernels.pauli_rotation(
                copies[k], centers[k], generator, angle, max_bond, cutoff, linalg
            )
    assert [a.shape for a in copies[0]] == [a.shape for a in copies[1]]
    for pauli in ("ZIIIII", "XXIYZI", "IIIZZZ"):
        expected = kernels.pauli_expectation(copies[0], centers[0], pauli)
        value = kernels.pauli_expectation(copies[1], centers[1], pauli, _PlainSVD())
        assert value == pytest.approx(expected, abs=1e-12)


def test_kernels_keep_single_precision():
    """complex64 sites stay complex64 through rotations and conjugations."""
    linalg = _PlainSVD()
    state = [(RNG.normal(size=(1, 2, 1)) + 0j).astype(np.complex64) for _ in range(5)]
    center = 0
    for generator, angle in [("XYZII", 0.4), ("IZZXY", -0.9), ("IIZII", 0.3)]:
        center = kernels.pauli_rotation(
            state, center, generator, np.float64(angle), None, 0.0, linalg
        )
    assert {site.dtype for site in state} == {np.dtype(np.complex64)}

    operator = [np.eye(2, dtype=np.complex64).reshape(1, 4, 1) for _ in range(4)]
    operator[1] = np.diag([1, -1]).astype(np.complex64).reshape(1, 4, 1)
    center = kernels.move_center(operator, 3, 0, linalg)
    kernels.operator_conjugation(operator, center, "XYII", 0.7, None, 0.0, linalg)
    assert {site.dtype for site in operator} == {np.dtype(np.complex64)}


def test_mismatched_lengths_raise():
    state = [np.ones((1, 2, 1), dtype=complex) / np.sqrt(2) for _ in range(3)]
    operator = [np.eye(2, dtype=complex).reshape(1, 4, 1) for _ in range(2)]
    with pytest.raises(ValueError, match="2 sites"):
        kernels.operator_expectation(state, operator)
    with pytest.raises(ValueError, match="sites"):
        kernels.pauli_transitions(state, state[:2], ["ZZZ"])


@pytest.mark.parametrize("budget", [kernels.ENVIRONMENT_BUDGET, 0])
def test_shared_prefix_expectations_match_one_by_one(budget):
    # Nested strings share prefixes; a zero budget keeps no environment at all.
    rng = np.random.default_rng(4)
    engine = QuimbEngine()
    n = 8
    state = engine.build_circuit_mps(n, Circuit(n), None)
    for _ in range(30):
        a = int(rng.integers(n - 1))
        letters = ["I"] * n
        letters[a], letters[a + 1] = rng.choice(list("XYZ"), 2)
        engine.pauli_rot(state, "".join(letters), float(rng.uniform(-3, 3)), None)
    view = engine.state_sites(state)
    view.center = kernels.move_center(view, view.center, 2)
    paulis = ["IIXZ" + "Z" * k + "I" * (4 - k) for k in range(5)]
    paulis += ["IIY" + "I" * 5, "IIIIIIII", "IIXZZYIX"]
    shared = kernels.pauli_expectations_from(view, view.center, paulis, budget=budget)
    single = [kernels.pauli_expectation(view, view.center, p) for p in paulis]
    view.commit()
    np.testing.assert_allclose(shared, single, atol=1e-12)


def test_batched_rotations_match_one_at_a_time():
    """Without truncation, fusing neighbouring rotations into gates is exact."""
    rng = np.random.default_rng(5)
    engine = QuimbEngine(svd_cutoff=0.0)
    rotations = []
    for _ in range(60):
        letters = ["I"] * 6
        kind = rng.integers(3)
        if kind == 0:
            letters[rng.integers(6)] = rng.choice(list("XYZ"))
        elif kind == 1:
            a = rng.integers(5)
            letters[a], letters[a + 1] = rng.choice(list("XYZ"), 2)
        else:
            for q in rng.choice(6, size=3, replace=False):
                letters[q] = rng.choice(list("XYZ"))
        rotations.append(("".join(letters), float(rng.uniform(-3, 3))))
    assert len(kernels.fuse_local_rotations(rotations)) < len(rotations)
    batched = engine.build_circuit_mps(6, Circuit(6), None)
    single = engine.build_circuit_mps(6, Circuit(6), None)
    engine.pauli_rots(batched, rotations, None)
    for generator, angle in rotations:
        engine.pauli_rot(single, generator, angle, None)
    probes = ["ZIIIII", "XYIIZI", "IIIZZZ", "YIXIZX"]
    np.testing.assert_allclose(
        engine.pauli_expvals(batched, probes),
        engine.pauli_expvals(single, probes),
        atol=1e-12,
    )


def test_fusion_does_not_move_a_rotation_past_a_later_gate():
    """A rotation fused into a gate must not reset its other site: ``IXI`` must
    stay after the ``IYZ`` gate, which acts on site 1 after the ``XXI`` gate."""
    rotations = [("XXI", 0.7), ("IYZ", 0.9), ("ZII", 0.4), ("IXI", 1.3)]
    engine = QuimbEngine(svd_cutoff=0.0)
    batched = engine.build_circuit_mps(3, Circuit(3), None)
    single = engine.build_circuit_mps(3, Circuit(3), None)
    engine.pauli_rots(batched, rotations, None)
    for generator, angle in rotations:
        engine.pauli_rot(single, generator, angle, None)
    probes = ["".join(p) for p in itertools.product("IXYZ", repeat=3)]
    np.testing.assert_allclose(
        engine.pauli_expvals(batched, probes),
        engine.pauli_expvals(single, probes),
        atol=1e-12,
    )


def test_fused_gates_truncate_like_one_rotation_each_on_a_single_rotation():
    """A lone two-site rotation becomes a gate truncated by the same rule."""
    engine = QuimbEngine()
    for generator in ("XZII", "IIYY"):
        prepared = [("XIIX", 0.7), ("IYYI", 1.1), ("ZIZI", 0.4)]
        gate = engine.build_circuit_mps(4, Circuit(4), 2)
        rotation = engine.build_circuit_mps(4, Circuit(4), 2)
        for generator_, angle in prepared:
            engine.pauli_rot(gate, generator_, angle, 2)
            engine.pauli_rot(rotation, generator_, angle, 2)
        engine.pauli_rots(gate, [(generator, 0.9)], 2)
        engine.pauli_rot(rotation, generator, 0.9, 2)
        assert engine.squared_norm(gate) == pytest.approx(
            engine.squared_norm(rotation), abs=1e-12
        )


# -- CupyLinalg -------------------------------------------------------------------


class _NumpyAsCupy:
    """cupy's array API, on numpy: CupyLinalg's logic without a GPU."""

    asnumpy = staticmethod(np.asarray)

    def __getattr__(self, name):
        return getattr(np, name)


def _cuda_available() -> bool:
    if gpu.cupy is None:
        return False
    try:
        return gpu.cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:  # cupy installed, but no usable CUDA driver or device
        return False


@pytest.fixture(
    params=[
        "numpy-stand-in",
        pytest.param(
            "gpu",
            marks=pytest.mark.skipif(
                not _cuda_available(), reason="needs cupy and a GPU"
            ),
        ),
    ]
)
def cupy_linalg(request):
    """CupyLinalg on the NumPy stand-in, or on the installed cupy."""
    if request.param == "numpy-stand-in":
        return gpu.CupyLinalg(_NumpyAsCupy())
    return gpu.CupyLinalg()


def test_cupy_linalg_factorizations(cupy_linalg):
    m = _complex(12, 5)
    q, r = cupy_linalg.qr(cupy_linalg.asarray(m))
    q, r = cupy_linalg.to_numpy(q), cupy_linalg.to_numpy(r)
    assert isinstance(q, np.ndarray) and q.shape == (12, 5)
    np.testing.assert_allclose(q.conj().T @ q, np.eye(5), atol=1e-12)
    np.testing.assert_allclose(q @ r, m, atol=1e-12)
    u, s, vh = (
        cupy_linalg.to_numpy(x) for x in cupy_linalg.svd(cupy_linalg.asarray(m))
    )
    assert np.all(np.diff(s) <= 0)
    np.testing.assert_allclose((u * s) @ vh, m, atol=1e-12)


@pytest.mark.parametrize("max_bond", [None, 3])
def test_cupy_linalg_matches_numpy(cupy_linalg, max_bond):
    state = [RNG.normal(size=(1, 2, 1)) + 0j for _ in range(6)]
    host, device = list(state), [cupy_linalg.asarray(site) for site in state]
    centers = [0, 0]
    for generator, angle in [("XYZIII", 0.4), ("IZZXYI", -0.9), ("ZIIIIX", 1.3)]:
        centers[0] = kernels.pauli_rotation(
            host, centers[0], generator, angle, max_bond, 1e-10
        )
        centers[1] = kernels.pauli_rotation(
            device, centers[1], generator, angle, max_bond, 1e-10, cupy_linalg
        )
    assert [a.shape for a in host] == [a.shape for a in device]
    for pauli in ("ZIIIII", "XXIYZI", "IIIZZZ"):
        expected = kernels.pauli_expectation(host, centers[0], pauli)
        value = kernels.pauli_expectation(device, centers[1], pauli, cupy_linalg)
        assert value == pytest.approx(expected, abs=1e-10)


def test_cupy_linalg_needs_cupy():
    if gpu.cupy is not None:
        pytest.skip("cupy is installed")
    with pytest.raises(ImportError, match="cupy"):
        gpu.CupyLinalg()


def _random_sites(n_sites, bond=3):
    bonds = [1] + [min(bond, 2 ** min(s, n_sites - s)) for s in range(1, n_sites)]
    bonds.append(1)
    return [
        RNG.normal(size=(bonds[s], 2, bonds[s + 1]))
        + 1j * RNG.normal(size=(bonds[s], 2, bonds[s + 1]))
        for s in range(n_sites)
    ]


def _dense(sites):
    vector = sites[0]
    for site in sites[1:]:
        vector = np.tensordot(vector, site, axes=(-1, 0))
    return vector.reshape(-1)


def _random_paulis(count, n_sites):
    return ["".join(RNG.choice(list("IXYZ"), n_sites)) for _ in range(count)]


@pytest.mark.parametrize("n_sites", [1, 2, 5])
def test_pauli_sum_operator_matches_dense(n_sites):
    paulis = _random_paulis(6, n_sites) + ["I" * n_sites]
    weights = RNG.normal(size=len(paulis))
    operator, center = kernels.pauli_sum_operator(paulis, weights, None, 0.0)
    expected = sum(w * pauli_matrix(p) for p, w in zip(paulis, weights))
    np.testing.assert_allclose(_dense_operator(operator, n_sites), expected, atol=1e-12)
    norm = kernels.squared_norm(operator, center)
    assert norm == pytest.approx(np.vdot(expected, expected).real)


def test_pauli_sum_operator_compresses():
    """The magnetization has operator bond 2, whatever the number of terms."""
    n = 8
    paulis = ["I" * q + "Z" + "I" * (n - q - 1) for q in range(n)]
    operator, _ = kernels.pauli_sum_operator(paulis, np.ones(n), None, 1e-14)
    assert max(site.shape[2] for site in operator) == 2


@pytest.mark.parametrize("n_sites", [1, 3, 6])
def test_operator_expectation_matches_dense(n_sites):
    sites = _random_sites(n_sites)
    psi = _dense(sites)
    paulis = _random_paulis(5, n_sites)
    weights = RNG.normal(size=len(paulis))
    operator, _ = kernels.pauli_sum_operator(paulis, weights, None, 0.0)
    hamiltonian = sum(w * pauli_matrix(p) for p, w in zip(paulis, weights))
    assert kernels.operator_expectation(sites, operator) == pytest.approx(
        psi.conj() @ hamiltonian @ psi
    )


@pytest.mark.parametrize("n_sites", [1, 3, 6])
def test_pauli_pair_traces_match_dense(n_sites):
    """Tr(X A Y B) for Pauli pairs, against dense matrices."""
    operator_a, _ = kernels.pauli_sum_operator(
        _random_paulis(4, n_sites), RNG.normal(size=4), None, 0.0
    )
    operator_b, _ = kernels.pauli_sum_operator(
        _random_paulis(5, n_sites), RNG.normal(size=5), None, 0.0
    )
    matrix_a = _dense_operator(operator_a, n_sites)
    matrix_b = _dense_operator(operator_b, n_sites)
    pairs = list(zip(_random_paulis(8, n_sites), _random_paulis(8, n_sites)))
    pairs += [("I" * n_sites,) * 2]
    values = kernels.pauli_pair_traces(operator_a, operator_b, pairs)
    expected = [
        np.trace(pauli_matrix(x) @ matrix_a @ pauli_matrix(y) @ matrix_b)
        for x, y in pairs
    ]
    np.testing.assert_allclose(values, expected, atol=1e-10)
    assert values[-1] == pytest.approx(
        kernels.operator_trace_product(operator_a, operator_b)
    )


@pytest.mark.parametrize(
    "terms",
    [
        [(0.7, "IIIII", "IIIII"), (0.3, "IIXII", "IIXII")],
        [(0.6, "IIIII", "IIIII"), (0.2, "XIZII", "XIZII"), (0.2j, "IIIIY", "ZIIII")],
        "random",
    ],
)
def test_operator_channel_matches_dense(terms):
    n_sites = 5
    if terms == "random":
        lefts, rights = _random_paulis(5, n_sites), _random_paulis(5, n_sites)
        weights = RNG.normal(size=5) + 1j * RNG.normal(size=5)
        terms = list(zip(weights, lefts, rights))
    paulis = _random_paulis(6, n_sites)
    operator, center = kernels.pauli_sum_operator(paulis, RNG.normal(size=6), None, 0.0)
    before = _dense_operator(operator, n_sites)
    kept_squared_norm_fractions = []
    center = kernels.operator_channel(
        operator,
        center,
        terms,
        None,
        0.0,
        kept_squared_norm_fractions=kept_squared_norm_fractions,
    )
    expected = sum(w * pauli_matrix(a) @ before @ pauli_matrix(b) for w, a, b in terms)
    np.testing.assert_allclose(_dense_operator(operator, n_sites), expected, atol=1e-12)
    assert all(k == pytest.approx(1.0) for k in kept_squared_norm_fractions)
    # Still canonical around the returned center.
    assert kernels.squared_norm(operator, center) == pytest.approx(
        np.vdot(expected, expected).real
    )


def _dense_operator(operator, n_sites):
    """An MPO as a matrix; the physical index of its sites is 2 * out + in."""
    dense = operator[0]
    for site in operator[1:]:
        dense = np.tensordot(dense, site, axes=(-1, 0))
    dense = dense.reshape([2, 2] * n_sites).transpose(
        list(range(0, 2 * n_sites, 2)) + list(range(1, 2 * n_sites, 2))
    )
    return dense.reshape(2**n_sites, 2**n_sites)


def test_density_sites_and_trace_product():
    sites = _random_sites(4)
    psi = _dense(sites)
    density = kernels.density_sites(sites)
    np.testing.assert_allclose(
        _dense_operator(density, 4), np.outer(psi, psi.conj()), atol=1e-12
    )
    paulis = _random_paulis(4, 4)
    operator, _ = kernels.pauli_sum_operator(paulis, RNG.normal(size=4), None, 0.0)
    expected = np.trace(np.outer(psi, psi.conj()) @ _dense_operator(operator, 4))
    assert kernels.operator_trace_product(density, operator) == pytest.approx(expected)
    assert kernels.operator_trace_product(operator, density) == pytest.approx(expected)
    for left in (True, False):
        product = kernels.multiply_pauli(operator, "XIYZ", left)
        dense, pauli = _dense_operator(operator, 4), pauli_matrix("XIYZ")
        np.testing.assert_allclose(
            _dense_operator(product, 4),
            pauli @ dense if left else dense @ pauli,
            atol=1e-12,
        )
