.. _running_on_gpu:

Running on a GPU
================

:class:`~mpstab.engines.CuTensorNetEngine` runs the tensor-network part of
:class:`~mpstab.HSMPO` and :class:`~mpstab.HQSMPO` on an NVIDIA GPU. It uses the
same algorithms and the same truncation rule as the default
:class:`~mpstab.engines.QuimbEngine`, so both engines give the same results up to
floating-point roundoff. The stabilizer part stays on the CPU.

Installation
------------

The engine needs CuPy and NVIDIA cuQuantum (cuTensorNet), both CUDA 12 wheels:

.. code-block:: bash

    pip install "mpstab[cutensornet]"

The machine needs an NVIDIA driver for CUDA 12. CuPy also compiles some of its
kernels at run time, which needs the CUDA headers: a CUDA toolkit on the
machine, or ``pip install "cupy-cuda12x[ctk]"``. mpstab itself imports without
these packages; they are loaded when a ``CuTensorNetEngine`` is built.

Usage
-----

Pass the engine to the simulator; everything else is unchanged:

.. code-block:: python

    from mpstab import HQSMPO, HSMPO
    from mpstab.engines import CuTensorNetEngine
    from mpstab.models.ansatze import HardwareEfficient

    ansatz = HardwareEfficient(nqubits=24, nlayers=10)
    simulator = HSMPO(ansatz, max_bond_dimension=256, tn_engine=CuTensorNetEngine())
    print(simulator.expectation({"Z" + "I" * 23: 1.0}))

    # The head/tail split runs on the GPU too.
    split = HQSMPO(ansatz, tn_engine=CuTensorNetEngine(svd_cutoff=0.0))

Options of :class:`~mpstab.engines.CuTensorNetEngine`:

- ``dtype="complex64"``: single precision. It halves the memory and is much
  faster on GPUs with few double-precision units (most non-datacenter cards,
  and the A40 below), at about ``1e-7`` relative accuracy.
- ``svd_cutoff``: the relative singular-value cutoff, as in
  :class:`~mpstab.engines.QuimbEngine`. ``None`` keeps quimb's default
  (``1e-10``), ``0.0`` truncates only through ``max_bond_dimension``.
- The engine runs on CuPy's current device: ``cupy.cuda.Device(1).use()``
  selects the second GPU.

Not covered on the GPU: DMRG, the plain-MPS baseline
``truncation_fidelity_pure_tn``, the adjoint gradient (``gradient(method="flips")``
works) and entangled initial states (initial states must be product states).
These stay with :class:`~mpstab.engines.QuimbEngine`.

Performance
-----------

The GPU pays a fixed cost for every call, so it only helps when the QR and SVD
of the bond-doubled windows dominate the run time, that is at large bond
dimensions.

The figure shows the time to build an :class:`~mpstab.HSMPO` and take one
expectation value, for :class:`~mpstab.models.ansatze.HardwareEfficient`
circuits on 24 qubits, with the number of layers and the maximum bond dimension
growing together. The speedup is the CPU time over the GPU time. On this
hardware:

- at ``χ = 64`` the CPU is faster than the GPU in either precision;
- in double precision the GPU overtakes the CPU between ``χ = 128`` and
  ``χ = 256``, and is 4.3 times faster at ``χ = 512``;
- in single precision it is faster from ``χ = 128`` on, 47 times faster at
  ``χ = 512``. The A40 has few double-precision units, which is why
  ``complex64`` gains so much more here; on a datacenter GPU with full
  double-precision throughput the two are closer.

In double precision the expectation values agree with the CPU ones to
``1e-12`` or better.

.. image:: ../_static/figures/gpu_vs_cpu_a40.png
   :width: 100%
   :alt: Time per expectation value on CPU and on an NVIDIA A40.

.. list-table:: Hardware and software of the benchmark
   :widths: 20 80

   * - GPU
     - NVIDIA A40 (46 GB), driver 620.70.06, CUDA 12.6, CuPy 14.2.0,
       cuTensorNet 2.15.0
   * - CPU
     - Intel Xeon Gold 6338 (2.0 GHz), one thread (``OMP_NUM_THREADS=1``),
       on the same node as the GPU
   * - Software
     - Python 3.12, NumPy 2.5.5, quimb 1.16.0
   * - Machine
     - a GPU node of the C3SE Vera cluster, Chalmers

Running on a cluster
--------------------

On a SLURM cluster where software runs in containers, an
`Apptainer <https://apptainer.org/>`_ image with the dependencies is enough.
This definition file builds one on the CUDA 12 development image, which brings
the headers CuPy needs:

.. code-block:: text

    Bootstrap: docker
    From: nvidia/cuda:12.6.3-devel-ubuntu24.04

    %post
        apt-get update && apt-get install -y --no-install-recommends python3 python3-pip
        rm -rf /var/lib/apt/lists/*
        pip install --no-cache-dir --break-system-packages "mpstab[cutensornet]"

Build it once, on a login node, and run a script in a GPU job with ``--nv``,
which gives the container access to the GPU:

.. code-block:: bash

    apptainer build mpstab-gpu.sif mpstab-gpu.def
    sbatch --gpus-per-node=1 --time=00:30:00 \
        --wrap "apptainer exec --nv mpstab-gpu.sif python3 my_simulation.py"

How GPUs are requested (partition, card type, cores per GPU) depends on the
cluster: see its documentation.
