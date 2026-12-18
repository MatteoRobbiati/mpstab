"""
One entry point for every random number mpstab and its dependencies draw.

mpstab draws its random numbers from one shared numpy ``Generator``: every
function with a ``seed`` argument left to ``None`` uses it. Some of mpstab's
code, and its dependencies, also draw from the global generators of Python's
``random``, of numpy, of the qibo backend and of quimb. :func:`set_seed`
reseeds all of them at once, so a script that calls it once, at the top, gives
the same numbers at every run:

.. code-block:: python

    import mpstab

    mpstab.set_seed(seed=42)

stim keeps no global state: mpstab passes it seeds drawn from the shared
generator.
"""

import random

import numpy as np
import quimb.gen.rand
from qibo.backends import get_backend

#: The generator behind every mpstab function whose ``seed`` is ``None``.
_shared_generator = np.random.default_rng()


def set_seed(seed: int | None) -> None:
    """
    Seed every random number generator mpstab and its dependencies draw from.

    That is mpstab's shared generator (:func:`random_generator`), Python's
    ``random`` module, numpy's global generator (``np.random``), the current
    qibo backend and quimb's generators.

    Args:
        seed: the seed. ``None`` reseeds everything from fresh operating-system
            entropy, which undoes an earlier fixed seed.

    Example:
        .. code-block:: python

            import mpstab
            from mpstab import HSMPO
            from mpstab.models.ansatze import KickedIsing

            mpstab.set_seed(seed=42)
            hsmpo = HSMPO(KickedIsing(nqubits=6, n_steps=2, theta_h=0.7).circuit)
            hsmpo.expectation(observable="ZIIIII", nshots=1000)  # same at every run
    """
    global _shared_generator
    _shared_generator = np.random.default_rng(seed)
    random.seed(seed)
    np.random.seed(seed)
    get_backend().set_seed(seed)
    quimb.gen.rand.seed_rand(seed)


def random_generator(seed: int | None = None) -> np.random.Generator:
    """
    The numpy generator a function with a ``seed`` argument draws from.

    Args:
        seed: the function's seed. ``None`` gives mpstab's shared generator,
            which :func:`set_seed` controls; an integer gives a new generator
            seeded with it, independent of everything else.

    Returns:
        A numpy ``Generator``.
    """
    if seed is None:
        return _shared_generator
    return np.random.default_rng(seed)


def python_random(seed: int | None = None) -> random.Random:
    """
    The Python ``random.Random`` a function with a ``seed`` argument draws
    from, for code that needs one.

    Args:
        seed: the function's seed. ``None`` gives a generator seeded from
            mpstab's shared generator, so :func:`set_seed` controls it too.

    Returns:
        A ``random.Random``.
    """
    if seed is None:
        seed = int(_shared_generator.integers(2**63))
    return random.Random(seed)
