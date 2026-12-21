# Shared numerical spectral APIs

`eigen_decomposition(sym(A)).decompose_ascending()` returns ascending eigenvalues
and corresponding eigenvectors, using the existing tmech eigensolver. It does not
change native solver ordering, basis signs, degeneracy handling or tolerances.
The returned `eigen_decomposition_result<Value, Dim>` owns its arrays.

`isotropic_scalar_derivative(kind, x, order)`, `confluent_derivative(kind, x, order)`
and `confluent_divided_difference(kind, points)` support log, exp and sqrt.
The last accepts a copied `std::array` or `std::vector` of finite points; empty
or nonfinite input throws `std::invalid_argument` before sorting or recursion.
This prevents invalid recursive ranges for NaN/Inf points in the old duplicated
routines; finite-point behavior is unchanged.
Scalar derivatives extend tmech's existing isotropic functors. No eigensolver is
introduced. CAS owns symbolic operations and its content cache; generated code
uses these numerical APIs directly and needs no Codegen runtime header.

The high-order divided difference retains CAS/Codegen's relative sqrt(epsilon)
endpoint test, the lower-endpoint confluent limit, and recursive operation order.
This policy is separate from the existing native isotropic first/second tensor
derivatives' cancellation regularization, which remains unchanged. This migration
does not claim improved conditioning or arbitrary-order numerical accuracy near
the threshold. Bare eigenvectors/projectors in repeated eigenspaces are basis
choices; CAS and generated code must use the same tmech version and backend.

## Attribution and transfer authorization

Copyright (c) 2025-2026 Peter Lenz. The ascending ordering adapter and high-order
scalar/confluent routines originate in:

- NumSim Codegen `include/numsim_codegen/runtime/spectral.h`
  (source revision `39b05bd`).
- NumSim CAS `include/numsim_cas/tensor/data/tensor_data_isotropic.h` and
  `spectral_decomposition_cache.h` (source revision `ff06ab2`).

Before transfer, the copyright owner explicitly confirmed control of the necessary
rights and authorized BSD-3-Clause distribution of these numerical routines with
Peter Lenz's attribution retained. The transfer applies to these routines; the
remaining CAS and Codegen code retains its existing license. The BSD-3-Clause
terms in this repository's LICENSE apply to the transferred implementation.
