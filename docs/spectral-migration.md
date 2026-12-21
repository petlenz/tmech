# Shared numerical spectral APIs

`eigen_decomposition(sym(A)).decompose_ascending()` returns ascending eigenvalues
and corresponding eigenvectors, using the existing tmech eigensolver. It does not
change native solver ordering, basis signs, degeneracy handling or tolerances.
The returned `eigen_decomposition_result<Value, Dim>` owns its arrays.

`isotropic_scalar_derivative(function, x, order)`,
`confluent_derivative(function, x, order)` and
`confluent_divided_difference(function, points)` accept function objects.
For example:

```cpp
auto value = tmech::confluent_divided_difference(
    tmech::isotropic_log{}, std::vector<double>{2., 2., 5.});
```

The public `isotropic_log`, `isotropic_exp` and `isotropic_sqrt` names alias the
same scalar functors used by native isotropic tensor functions. Custom functions
use their `apply(x)`, `derivative(x)` and `second_derivative(x)` methods for orders
zero, one and two, and provide `derivative(x, order)` for higher orders. Stateful
functions are supported; no function registry is required. Native tensor first
and second derivatives continue to use those same methods.

The points argument is a copied `std::array` or `std::vector` of finite points;
empty or nonfinite input throws `std::invalid_argument` before sorting or
recursion. The derivative order is determined at runtime, including orders
above five. `symdiff::derivative<N>(expression, variable)` instead differentiates
symbolic expression types at compile time. It is not used to implement this
runtime scalar interface. The higher-order formulas extend the existing native
scalar functors; orders zero through two reuse their existing methods. That
reuse can change the last bit compared with the formerly duplicated formulas.
CAS owns symbolic operations and its content cache; generated code uses these
numerical APIs directly and needs no Codegen runtime header. No eigensolver is
introduced.

The high-order divided difference retains CAS/Codegen's relative sqrt(epsilon)
endpoint test, the lower-endpoint confluent limit, and recursive operation order.
The native isotropic first tensor derivative instead tests cancellation in the
function values with a relative sqrt(epsilon) band and uses the derivative at
the midpoint. Its second tensor derivative uses a relative epsilon^(1/4) band
for eigenvalue or first divided-difference cancellation and averages f''/2 over
the three nodes. Those native policies remain unchanged. Consequently native
tensor derivatives and the scalar confluent helper can differ near repeated
spectra; selecting the native derivative path is a numerical policy choice,
not a claim of bitwise parity with the former CAS/Codegen helper. This migration
does not claim improved conditioning or arbitrary-order numerical accuracy near
the threshold. Bare eigenvectors/projectors in repeated eigenspaces are basis
choices; CAS and generated code must use the same tmech version and backend.

## Implementation provenance

The ascending ordering adapter and higher-order scalar/confluent routines were
added through an AI coding assistant in pull request #47. They adapt numerical
implementations previously present in:

- NumSim Codegen `include/numsim_codegen/runtime/spectral.h`
  (source revision `39b05bd`).
- NumSim CAS `include/numsim_cas/tensor/data/tensor_data_isotropic.h` and
  `spectral_decomposition_cache.h` (source revision `ff06ab2`).

Peter Lenz did not author that contribution. The copyright owner previously
confirmed control of the necessary rights and authorized BSD-3-Clause
redistribution of these numerical routines. That narrow authorization concerns
redistribution; it does not attribute the AI-assisted additions to Peter Lenz.
The remaining CAS and Codegen code retains its existing license. The existing
BSD 3-Clause notices for preexisting tmech code are retained. This correction
asserts no new copyright ownership.
