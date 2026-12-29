# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Stencil-size template parameter for `num_diff_central` and
  `num_diff_sym_central`: `2` (default, `O(h²)`) or an odd `2k+1` (`O(h^2k)`),
  e.g. `num_diff_central<void, 5>(f, x)`. The default step depends on the size:
  unchanged for two points, `1e-3` for 5 and `5e-3` for 7
  ([#27](https://github.com/petlenz/tmech/issues/27)).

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
- Scaled outer products `s * otimes*(a, b)`, `otimes*(a, b) * s` and
  `otimes*(a, b) / s` write straight into the result in `=`, construction, `+=` and
  `-=`, and so does every product of two `eye` operands. With gcc only scaled
  products of two `eye` operands do; scaled tensor operands keep the element-wise
  path. The elasticity split
  `C = l*otimes(I,I); C += m*otimesu(I,I); C += m*otimesl(I,I);` is 2 to 4 times
  faster with clang 18 and unchanged with g++ 13
  ([#69](https://github.com/petlenz/tmech/issues/69)).
- With clang, scaled products of two `eye` operands and `+=` / `-=` of them no longer
  check at run time whether the result overlaps the table of identity entries. At
  `-march=native` the elasticity split becomes straight-line code with the 0/1
  entries folded: 122 instead of 187 instructions (506 instead of 552 at `-O3`).
  Its run time stays within noise; values are bit-identical
  ([#69](https://github.com/petlenz/tmech/issues/69)).
- `adaptor<..., full<Dim>> = inv(A)`, `cof(A)` and `adj(A)` now compile and give the
  tensor results.

### Fixed
- `cof` and `adj` of a 1x1 tensor return 1 instead of `1/a`
  ([#53](https://github.com/petlenz/tmech/issues/53)).
- The scalar LU solver no longer crashes g++ 14 with an internal compiler error;
  CI now also builds with g++ 14
  ([#57](https://github.com/petlenz/tmech/issues/57)).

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
