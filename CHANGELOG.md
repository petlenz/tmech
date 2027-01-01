# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed
- `cof` and `adj` of a 1x1 tensor return 1 instead of `1/a`
  ([#53](https://github.com/petlenz/tmech/issues/53)).
- The scalar LU solver no longer crashes g++ 14 with an internal compiler error;
  CI now also builds with g++ 14
  ([#57](https://github.com/petlenz/tmech/issues/57)).
- `eigen_decomposition`: a non-finite entry anywhere in the input gives NaN
  eigenvalues and eigenvectors ([#51](https://github.com/petlenz/tmech/issues/51)).
  The 3D solver dropped a NaN off-diagonal entry and returned finite eigenpairs,
  and the closed-form 2D and 3D paths ignored the lower triangle; isotropic tensor functions, their
  derivatives and `polar_decomposition` built on it are now NaN as well. Results
  for finite input are unchanged. The check costs about 1-3 ns (33-43
  instructions) per 3D decomposition and also works under `-ffast-math` /
  `-ffinite-math-only` for `float` and `double`. Defining
  `TMECH_EIGEN_NO_NONFINITE_CHECK` removes it; NaN or infinite input then can give
  wrong finite eigenvalues.
- `dot()` accepted one operand of higher order, so `dot(A, v)` with a
  second-order `A` returned Aᵀv. Both operands must now be first order
  ([#34](https://github.com/petlenz/tmech/issues/34)). This also rejects
  `dot(v, A)`; write `inner_product<sequence<1>, sequence<1>>(v, A)` for v·A and
  `inner_product<sequence<2>, sequence<1>>(A, v)` for A v.
- `det`, `inv` and `invf` accept a 1x1 tensor (rank-2 and rank-4 inverse), so the
  symbolic `det` and the derivatives of `cof`/`adj` compile in dimension 1
  ([#56](https://github.com/petlenz/tmech/issues/56)).
- `tensor::operator*=` with a tensor operand returned wrong values: the
  contraction was written into the tensor while it was still being read
  ([#65](https://github.com/petlenz/tmech/issues/65)).
- `detail::gemm_wrapper` with one inner index (`R x 1` times `1 x C`, the outer
  product of a column and a row) writes all `R*C` entries, scalar and xsimd; it set
  only the first `R`, with wrong values. No tensor expression of 1.3.0 reached it
  ([#70](https://github.com/petlenz/tmech/pull/70)).
- The `double_contraction` example and the spectral test build with `-Wall -Wextra -Werror`
  (an unused variable and a dangling `else` warning)
  ([#73](https://github.com/petlenz/tmech/pull/73)).
- Docs: the expressions page explains why a sum written as one expression is
  faster than the same sum split into several statements
  ([#69](https://github.com/petlenz/tmech/issues/69)).
- Under `-ffast-math` / `-ffinite-math-only` the non-finite guards of the isotropic
  divided differences and `confluent_divided_difference` were folded away, and clang
  reported them with `-Wnan-infinity-disabled`. They now use the exponent-bit test of
  the eigen decomposition, `detail::finite_value`, which also covers `long double`
  (binary64, x87 and binary128), and the split `exp` form no longer overflows under
  fast-math ([#72](https://github.com/petlenz/tmech/issues/72)).
- Docs: the README, the expressions page and the doxygen comments state that the
  right-hand side of a contraction must be wrapped in `tmech::eval` when the target is
  also an operand (`o = tmech::eval(s*o)`), and list the affected and safe forms
  ([#81](https://github.com/petlenz/tmech/issues/81)).

### Added
- Stencil-size template parameter for `num_diff_central` and
  `num_diff_sym_central`: `2` (default, `O(h²)`) or an odd `2k+1` (`O(h^2k)`),
  e.g. `num_diff_central<void, 5>(f, x)`. The default step depends on the size:
  unchanged for two points, `1e-3` for 5 and `5e-3` for 7
  ([#27](https://github.com/petlenz/tmech/issues/27)).
- `try_inv` / `try_invf` for rank-4 tensors: the result of `inv` / `invf` as a
  `std::optional`, empty when the LU factorization meets a pivot whose reciprocal
  is not finite: a zero, a NaN, or a subnormal too small to be inverted
  ([#52](https://github.com/petlenz/tmech/issues/52)).
- Docs: the README and a new documentation page describe the compiler options that
  matter for performance: `TMECH_MAX_TREE_NODES_UNROLL=32` for GCC when an expression
  has more than 16 nodes, and a per-file `-mllvm -inline-threshold=1000` for Clang, with
  the measured compile cost and a neo-Hookean example
  ([#88](https://github.com/petlenz/tmech/pull/88)).

### Changed
- `otimes`, `otimesu`, `otimesl` and `outer_product` of operands with flat storage
  (tensors, `full` adaptors, element-wise expressions of them) write straight into the
  result in `=`, construction, `+=` and `-=`, instead of evaluating index by index:
  `o += otimes(a, b)` for 3D rank-2 tensors takes 170 instead of 326 instructions with
  g++-13 and 95 instead of 365 with clang (`-O3 -march=znver3`). Results are
  bit-identical for plain and element-wise operands; lazy operands such as `a*b` or
  `pow(a, 3)` now give exactly the result of evaluating the operand first, which can
  differ from before in the last digit. Index sequences that are not a permutation
  of the result's indices keep the old path
  ([#44](https://github.com/petlenz/tmech/issues/44)).
- `adaptor<..., full<Dim>> = inv(A)`, `cof(A)` and `adj(A)` now compile and give the
  tensor results
  ([#63](https://github.com/petlenz/tmech/pull/63)).
- `dcontract`, `ddcontract`, `inner_product`, `operator*` and `dot` no longer keep
  copies of plain operands, and keep the result only when it is read element-wise
  (`+=`, `-=`, inside an expression); results above `TMECH_CONTRACTION_STACK_LIMIT`
  (16 KiB) are then held on the heap. `o += ddcontract(A, B)` for 3D rank-8 tensors
  needs 1.6 KB of stack instead of 158 KB at `-O3` and 2 KB instead of 473 KB at
  `-O0`; results are bit-identical ([#45](https://github.com/petlenz/tmech/issues/45)).
- `dcontract` with an outer product of two rank-2 tensors no longer builds the rank-4
  tensor: `otimes(a,b):E` is `a (b:E)`, `E:otimes(a,b)` is `(E:a) b`, `otimesu(a,b):E`
  is `a E bᵀ`, `otimesl(a,b):E` is `a Eᵀ bᵀ` (and `E:otimesu`, `E:otimesl` likewise),
  and `C:otimes(a,b)`, `otimes(a,b):C` contract `C` with one factor only. In 3D
  `dcontract(otimes(a,b), E)` takes 52 instead of 669 instructions (g++-13 -O3), the
  same as a hand-written loop; values agree to 1e-14
  ([#67](https://github.com/petlenz/tmech/issues/67)).
- Scaled outer products `s * otimes*(a, b)`, `otimes*(a, b) * s` and
  `otimes*(a, b) / s` write straight into the result in `=`, construction, `+=` and
  `-=`, and so does every product of two `eye` operands. With gcc only scaled
  products of two `eye` operands do; scaled tensor operands keep the element-wise
  path. The elasticity split
  `C = l*otimes(I,I); C += m*otimesu(I,I); C += m*otimesl(I,I);` is 2 to 4 times
  faster with clang 18 and unchanged with g++ 13
  ([#69](https://github.com/petlenz/tmech/issues/69)).
- Contractions evaluate a lazy operand past the unroll limits (more than
  `TMECH_MAX_TREE_NODES_UNROLL` expression nodes or `TMECH_MAX_LOOP_UNROLL_SIZE`
  entries) with a run-time loop instead of a fully unrolled one: under g++ for every
  such operand, under every compiler for sums. `P:C:P` with a lazy projector is
  1.3-4x faster with g++-14, a contraction with a sum of 9 tensors 1.3-4x faster with
  clang-18 ([#68](https://github.com/petlenz/tmech/issues/68)).
- `o = C` with a non-const, rvalue or other-value-type tensor `C`, or with an adaptor,
  reads `C` in place instead of copying it to a temporary first: for 3D rank-4 tensors
  it takes 87 instead of 189 instructions with g++-13 (`-O3`), as for a const `C`;
  clang-18 is unchanged ([#84](https://github.com/petlenz/tmech/issues/84)).

## [1.3.0] - 2026-12-22

### Fixed
- Small GEMV kernel: `is_small_gemv` had no bound on the row count, so
  `dcontract(tensor<double,3,8>, tensor<double,3,2>)` (729 rows) overflowed the
  MSVC parser stack with xsimd enabled (C1026). Rows are now capped at
  `MAX_SMALL_GEMV_ROWS = 81`, which keeps 3D rank-4 and rank-6 contractions with a
  rank-2 tensor on the fast path ([#49](https://github.com/petlenz/tmech/pull/49)).
- `adaptor = adaptor` copies the values; the implicit (deprecated) copy assignment
  rebound the view to the other pointer
  ([#35](https://github.com/petlenz/tmech/issues/35)).
- `eigen_decomposition` at near-repeated eigenvalues (#37): the 3D closed form is
  checked by its residuals and polished with Jacobi rotations when they fail; the
  2D path uses the cancellation-free `hypot` form; `decompose()` is idempotent.
- Eigenbases are built from the eigenvector projectors `e_i ⊗ e_i` instead of
  Sylvester products, so `log`, `sqrt`, `exp` and `polar_decomposition` are exact
  for any eigenvalue split; new accessor `projectors()`.
- Eigenvalues count as repeated when closer than √ε relative to the pair, at any
  scale; the derivative of an isotropic tensor function falls back to `f'` at the
  midpoint only where `f(λᵢ) − f(λⱼ)` cancels.
- `second_derivative()` of isotropic tensor functions was wrong for an exactly
  repeated eigenvalue pair (error of the order of f''(λ), #40). It is now the
  Daleckii–Krein form `Σ f[λᵢ, λₖ, λⱼ] (Pᵢ H Pₖ K Pⱼ + Pᵢ K Pₖ H Pⱼ)` over the
  rank-one projectors with confluent divided differences: one expression for every
  multiplicity, continuous across the near-repeated switch, symmetric in each index
  pair and under exchange of the two derivative pairs, and about 17× faster
  (3D `log`: 110 µs → 6.4 µs). Unused private helpers of the old form removed.

### Added
- Shared spectral numerical APIs for downstream symbolic and generated code
  ([#47](https://github.com/petlenz/tmech/pull/47)):
  `eigen_decomposition::decompose_ascending()` returns an owning
  `eigen_decomposition_result` in ascending order (the native order and basis signs
  are unchanged); the `log`, `exp` and `sqrt` scalar functors gain arbitrary-order
  derivatives; `confluent_divided_difference` evaluates confluent divided
  differences and throws `std::invalid_argument` for empty or non-finite points.
- Isotropic tensor functions evaluate derivatives of any order from one cached
  eigendecomposition: `f.derivative<N>()` has rank `2 + 2N`, and `derivative()` /
  `second_derivative()` remain as orders one and two. Precomputed eigenpairs can be
  passed directly, `isotropic_tensor_function(pairs, tmech::isotropic_log{})`, and
  the expression owns its eigenvalues and projectors
  (`isotropic_cached_decomposition`). `isotropic_log`, `isotropic_exp` and
  `isotropic_sqrt` name the built-in functors. Extension points:
  `isotropic_divided_difference_traits<F>` (closed-form kernels) and
  `isotropic_series_traits<F>` (Taylor coefficients); orders above two need
  `derivative(x, order)` or a series-traits specialization
  ([#48](https://github.com/petlenz/tmech/pull/48)).
- `isotropic_tensor_function(A, f)` takes a functor object, so the scalar function can
  carry parameters (for example the Seth–Hill strain `(x^(m/2) − 1)/m` with a runtime
  `m`). The object is copied into the expression and used for the value, `derivative()`
  and `second_derivative()`; its member functions need not be static. The
  `isotropic_tensor_function<F>(A)` form is unchanged.

### Changed
- Divided differences of isotropic tensor functions share stable kernels: closed
  forms for `sqrt`, `log1p` / `expm1` for `log` / `exp`, midpoint Taylor series for
  clustered eigenvalues of the built-in functions and a fixed 8-point Gauss rule for
  custom functions. Near-repeated second derivatives improve from about 1e-4 to
  about 1e-9 relative error.
  Tensor derivatives of every order stay `noexcept` and give NaN for non-finite
  eigenvalues ([#48](https://github.com/petlenz/tmech/pull/48)).
- `adaptor<..., full<Dim>>` assigns through `raw_data()` like `tensor`: products are
  evaluated straight into the target and other expressions are copied flat
  (`dcontract(C, a)` into an adaptor about 40 % faster). As for `tensor`, aliasing
  is the caller's responsibility: write `v = tmech::eval(v * b)` when the target is
  an operand ([#35](https://github.com/petlenz/tmech/issues/35)).
- `compute_decomposition()` / `sort_eigenvalues()` no longer take the unused
  `eigenvectors` flag (internal `detail` API).

### Tests
- GCC 15 builds the test executable with `-ffp-contract=off`: at `-O3` with FMA
  (`-march=x86-64-v3`, the Ubuntu 26.04 default) it miscompiled the reference
  loops of the 2×2 complex `sym`/`skew` tests. `skewSymmetricPartEvaluate` now
  checks `skew()` instead of `sym()`.

## [1.2.0] - 2026-10-01

### Added
- `mandel<Dim>` adaptor tag beside `voigt`/`full`, packing a symmetric rank-2
  tensor into a length-6 (3D) / length-3 (2D) array and a rank-4 tensor into a
  6×6 / 3×3 matrix with the isometric √2 off-diagonal weights, so that
  `A:B == mandel(A)·mandel(B)` and a dense LU solve over the packed storage is
  equivalent to the tensor system. Added the free function
  `convert_tensor_to_mandel` for the direct packing path
  ([#30](https://github.com/petlenz/tmech/issues/30)).

### Fixed
- CMake: `tmechConfigVersion.cmake` carried a broken version string (a
  missing `$`), so `find_package(tmech 1.1)` with a version requirement could
  never succeed; consumers can now require `tmech 1.2` for the Mandel adaptor.
- CMake: `TMECH_BUILD_TESTS` and `TMECH_BUILD_EXAMPLES` default to ON only
  when tmech is the top-level project; as a subproject (add_subdirectory,
  FetchContent) only the library is configured.
- CMake: minimum version 3.15, so `option()` honours variables set by a parent
  project (CMP0077) and consumers no longer need `CACHE ... FORCE`.

## [1.1.1] - 2026-07-22

### Fixed
- `inner_product<SeqL, SeqR>` silently returned a zero-initialised result when
  one operand needed a basis change and the other was a lazy expression-template
  (no `raw_data()`), e.g. `inner_product<...>(F, 1.0*T)`. A non-exhaustive
  `if constexpr` dispatch skipped the contraction entirely; the guard is now the
  correct 2×2 over both operands. Added a lazy-operand regression test
  ([#28](https://github.com/petlenz/tmech/issues/28)).

## [1.1.0] - 2026-07-15

### Added
- Portable SIMD-accelerated GEMM kernels with an optional [xsimd](https://github.com/xtensor-stack/xsimd)
  backend (`TMECH_USE_XSIMD`), including small/medium/large kernel tiers and a
  scalar fallback for non-vectorizable types.
- `TMECH_MAX_TREE_NODES_UNROLL` and `TMECH_MAX_LOOP_UNROLL_SIZE` user-tunable
  unroll thresholds.
- Google Benchmark suite and reporting scripts comparing tmech against Eigen
  and Fastor.
- `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, issue/PR templates, and
  `CITATION.cff`.
- Read the Docs build configuration (`.readthedocs.yaml`).

### Changed
- Modernized the CMake package (imported target `tmech::tmech`,
  `find_package(tmech)` support, `TMECH_*` option names).
- Multi-platform CI matrix (Linux/macOS/Windows × GCC/Clang/MSVC ×
  Debug/Release × xsimd on/off).
- Documentation now consistently states the BSD 3-Clause license.

### Fixed
- Uninitialized SIMD accumulator in the GEMM kernel.
- Removed a debug print and other leftovers from library code paths.
- `levi_civita<T, Dim>::operator()(i, j, k)` returned the negated permutation
  symbol (e.g. `e(0,1,2)` gave `-1` instead of `+1`); the rank-3 Levi-Civita
  symbol is now mathematically correct, with a direct symbol-value test
  ([#13](https://github.com/petlenz/tmech/issues/13)).

## [1.0.0] - 2022-09-23

### Added
- Initial public release: header-only higher-order tensor algebra with an
  expression-template / CRTP engine, tensor products (`otimes`, `otimesu`,
  `otimesl`), single/double contraction, inverse, determinant, trace,
  exponential, polar/eigenvalue/spectral decompositions, isotropic tensor
  functions, a compile-time symbolic differentiation module (`symdiff`), and
  Abaqus UMAT/VUMAT adaptors.

[Unreleased]: https://github.com/petlenz/tmech/compare/v1.3.0...HEAD
[1.3.0]: https://github.com/petlenz/tmech/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/petlenz/tmech/compare/v1.1.1...v1.2.0
[1.1.1]: https://github.com/petlenz/tmech/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/petlenz/tmech/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/petlenz/tmech/releases/tag/v1.0.0
