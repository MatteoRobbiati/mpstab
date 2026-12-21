"""
Kernels shared by every stabilizers engine.

They act on Pauli strings as bits, with no engine: an engine pulls Paulis back
through a user's Clifford circuit, and the algorithms built on top of that,
such as the measurement frame, finish the work here.
"""
