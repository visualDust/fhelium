"""FHElium operations and CKKS value-state rules shared by Eager, the compiler and the Backend.

:mod:`fhelium.ir._operations` catalogs every operation by its MLIR name with its effect and, for RNS and NTT operations, the residue structure that generated kernels implement. :mod:`fhelium.ir.ckks_state` computes the scale, residue and prime-row transitions of CKKS operations.
"""
