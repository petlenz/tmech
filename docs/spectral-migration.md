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
zero, one and two, and may provide `derivative(x, order)` for higher orders. Stateful
functions are supported; no function registry is required. Native tensor first
and second derivatives continue to use those same methods.

The points argument is a copied `std::array` or `std::vector` of finite points;
empty or nonfinite input throws `std::invalid_argument` before sorting or
recursion. The derivative order is determined at runtime, including orders
above five. `symdiff::derivative<N>(expression, variable)` instead differentiates
symbolic expression types at compile time. It is not used to implement this
runtime scalar interface. The higher-order formulas extend the existing native
scalar functors; orders zero through two reuse their derivative methods, with
stable algebraic rearrangements for log and sqrt.
CAS owns symbolic operations and its content cache; generated code uses these
numerical APIs directly and needs no Codegen runtime header. No eigensolver is
introduced.

## Stable scalar and tensor coefficients

The scalar divided-difference helper and native isotropic tensor first/second
derivatives now use the same low-order kernels. Both tensor derivatives sum
rank-one projectors over **all** eigenvalues. Near-but-distinct eigenvalues are
not collapsed according to the eigensolver's repeated-eigenvalue metadata.
Coefficients sort their nodes, so permutation of a point multiset selects the
same numerical operations.

For square root, first and second divided differences use rationalized formulas
involving sums of square roots. The second formula divides sequentially to
avoid an overflowing denominator product. Logarithm uses `log1p` for close
positive first-order nodes; exponential uses `expm1` and scales large gaps in
the exponent. The native scalar second derivatives of log and sqrt also avoid
intermediate powers that overflow while the answer remains representable.
Separated nodes use divided-difference quotients. Equal function values or
equal first divided differences never by themselves trigger a local derivative
approximation: such equalities can be exact for widely separated nodes.

For clustered built-in nodes, higher divided differences use Taylor coefficients
and complete homogeneous symmetric polynomials around the endpoint midpoint.
Log and sqrt use dimensionless offsets relative to that positive midpoint;
exp uses absolute offsets. The series is attempted when the maximum normalized
offset is at most 1/8 for log/sqrt, or the maximum absolute offset is at most
one for exp. Coefficients use normalized recurrences rather than a
factorial quotient. A geometric tail bound, including the complete homogeneous
polynomial bound, controls termination; an accidentally zero correction does
not terminate the sum. There is a budget of 64 correction terms. If the bound
does not converge within that budget, evaluation returns to the recursive path.
Exactly confluent built-in coefficients also use the normalized recurrence.
This stabilizes orders beyond two in the clustered regime; it does not certify
arbitrary-order accuracy for other configurations, extreme scaling, or overflow.

Custom functions need only `apply`, `derivative` and `second_derivative` for
orders zero through two. Nearby custom nodes with cancellation in the function-value subtraction
(or first-coefficient subtraction for second order) use Hermite--Genocchi
derivative integrals: a first derivative along the interval, or a second derivative over
the barycentric triangle. Closeness bands are sqrt(epsilon) and
fourth-root(epsilon), respectively, times max(1, absolute endpoint magnitude).
The subtraction must also differ by at most that order's tolerance times the
larger absolute operand. In addition, the nodes must be relatively close
(without the unit floor), or the corresponding derivative samples at endpoints
and midpoint must vary by at most that relative tolerance. Second-order checks
also sample the interior node. Proximity alone does not classify tiny but widely
separated nodes as a cluster. The integrator compares four- and eight-point
Gauss rules, subdividing at most
eight levels per one-dimensional integral. It accepts when the rule difference
is at most 32 epsilon times the weighted absolute sample magnitude; at the depth
limit it returns the eight-point estimate. The triangle integral nests two such
integrals, so both costs and sampling limitations apply to each dimension.
This is a bounded numerical fallback for smooth custom functions, not a
certified error bound. Narrow features, nonsmooth functions or oscillations
missed by both rules may defeat the estimate. Separated custom nodes retain
quotient evaluation instead of integrating across arbitrary features. Those
quotients inherit rounding in the supplied `apply` values: adding a huge constant
can discard significant digits before subtraction. No arbitrary additive-shift
invariance or arbitrary-feature/oscillation accuracy is guaranteed for custom
functions by these sampling rules.

A custom function with `derivative(x, order)` can also evaluate higher orders.
Without that optional method a requested scalar derivative or confluent limit
above order two throws `std::invalid_argument`; distinct-node recursion can
still evaluate a higher divided difference using its lower-order subproblems.
Custom higher-order recursion retains the relative sqrt(epsilon) confluent
band, now centered at the endpoint midpoint; no higher-order clustered accuracy
claim is made for arbitrary custom functions. Repeated recursive subtraction
outside the built-in series region can still lose accuracy at high orders.

These policies intentionally change numerical behavior near repeated eigenvalues
and remove the previous native value-cancellation and scalar lower-endpoint
approximations. Accuracy checks cover finite differences, independent reference
coefficients, rotations and permutations, rather than bitwise agreement with
those approximations. This does not alter eigensolver ordering, basis signs or
its own tolerances. Bare eigenvectors/projectors in repeated eigenspaces remain
basis choices; use the supported tmech revision consistently in CAS and generated
code.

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
