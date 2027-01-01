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
functions are supported; no function registry is required. Native tensor derivatives use the same methods. Retain one
`isotropic_tensor_function(A, function)` expression for its value and all
`.derivative<N>()` calls (rank `2+2*N`); `.derivative()` and
`.second_derivative()` remain available. An overload accepts cached
`eigen_decomposition_result` pairs and owns their eigenvalues/projectors,
without another eigensolve. Do not modify the input tensor after constructing
the expression: an lvalue input is held by reference and decomposed on first
use, so a later change is seen only if nothing was evaluated yet. Construct a
new expression for the new input. Higher orders sum all direction permutations of
projector chains, with symmetric input pairs. Dense tensor size and the
factorial direction sum limit practical orders.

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

## Equal points

`confluent_derivative(function, x, order)` evaluates `[f; x, ..., x]` with
`order + 1` equal points through the path of `confluent_divided_difference`:
the first and second divided-difference kernels (including a user
`isotropic_divided_difference_traits<F>` specialization), then the series or
recursive path for higher orders. The two therefore return the same bits for
every finite `x`, function and order, so code that emits one and code that
evaluates the other agree exactly. The guarantee holds for one tmech revision
and one set of compiler flags. It is not made under `-ffast-math` or between
builds with different floating-point contraction (FMA) settings. Native tensor
derivatives are unchanged; equal eigenvalues there take the same kernels.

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

For clustered nodes of functions with `isotropic_series_traits` (the built-in
log, exp and sqrt), higher divided differences use Taylor coefficients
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
orders zero through two. Their first and second divided differences come from
`isotropic_divided_difference_traits<F>`; the default kernels below apply
unless a specialization supplies closed forms, as the built-in functions do.
Series traits, when present, are tried first; they do not disable the
integral fallback when the series does not converge.
Nearby nodes with cancellation in the function-value subtraction
(or first-coefficient subtraction for second order) use Hermite--Genocchi
derivative integrals: a first derivative along the interval, or a second derivative over
the barycentric triangle. Closeness bands are sqrt(epsilon) and
fourth-root(epsilon), respectively, times max(1, absolute endpoint magnitude).
The subtraction must also differ by at most that order's tolerance times the
larger absolute operand. In addition, the nodes must be relatively close
(without the unit floor), or the corresponding derivative samples at endpoints
and midpoint must vary by at most that relative tolerance. Second-order checks
also sample the interior node. Proximity alone does not classify tiny but widely
separated nodes as a cluster. Each one-dimensional integral uses a fixed
eight-point Gauss--Legendre rule (exact for degree 15); the triangle nests two,
so a coefficient costs 8 first-derivative or 64 second-derivative samples plus
the gate checks. Over intervals this short a smooth integrand is resolved to
rounding, and the cost stays fixed when the samples are noisy, for example a
`second_derivative` computed by finite differences. Such noise passes into the
coefficient unchanged; no error estimate is attempted.
This is a numerical fallback for smooth custom functions, not a
certified error bound. Narrow features, nonsmooth functions or oscillations
missed by the samples may defeat the estimate. Separated custom nodes retain
quotient evaluation instead of integrating across arbitrary features. Those
quotients inherit rounding in the supplied `apply` values: adding a huge constant
can discard significant digits before subtraction. No arbitrary additive-shift
invariance or arbitrary-feature/oscillation accuracy is guaranteed for custom
functions by these sampling rules.

A custom function with `derivative(x, order)` can also evaluate higher orders.
For the scalar `confluent_divided_difference`, without that method (or series
traits) a confluent limit above order two throws `std::invalid_argument`;
distinct scalar nodes still recurse through lower-order subproblems. Tensor
derivatives `derivative<N>()` with N > 2 always need the confluent limit, since
every chain includes the path through one eigenvalue N + 1 times, so they
require the method or series traits at compile time (`static_assert`).
Custom higher-order recursion retains the relative sqrt(epsilon) confluent
band, centered at the endpoint midpoint; no higher-order clustered accuracy
claim is made for arbitrary custom functions. Repeated recursive subtraction
outside the series region can still lose accuracy at high orders.

Tensor derivatives of every order do not throw: non-finite eigenvalues give NaN
coefficients, as the first and second derivatives always did. Input validation
and its exceptions belong to the scalar `confluent_divided_difference` only.

These policies intentionally change numerical behavior near repeated eigenvalues
and remove the previous native value-cancellation and scalar lower-endpoint
approximations. Accuracy checks cover finite differences, independent reference
coefficients, rotations and permutations, rather than bitwise agreement with
those approximations. This does not alter eigensolver ordering, basis signs or
its own tolerances. Bare eigenvectors/projectors in repeated eigenspaces remain
basis choices; use the supported tmech revision consistently in CAS and generated
code.

## Source references

- NumSim Codegen `include/numsim_codegen/runtime/spectral.h`
  (source revision `39b05bd`).
- TensCAS (then named numsim-cas) `include/numsim_cas/tensor/data/tensor_data_isotropic.h` and
  `spectral_decomposition_cache.h` (source revision `ff06ab2`).
