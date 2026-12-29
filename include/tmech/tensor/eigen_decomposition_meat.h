/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef EIGEN_DECOMPOSITION_MEAT_H
#define EIGEN_DECOMPOSITION_MEAT_H

namespace detail {

#ifdef TMECH_ENABLE_LAPACK
#ifndef TMECH_LAPACK_GEEV_DECLARED
#define TMECH_LAPACK_GEEV_DECLARED
extern "C" {
extern int dgeev_(char *, char *, int *, double *, int *, double *, double *,
                  double *, int *, double *, int *, double *, int *, int *);
extern int sgeev_(char *, char *, int *, float *, int *, float *, float *,
                  float *, int *, float *, int *, float *, int *, int *);
}
#endif // TMECH_LAPACK_GEEV_DECLARED
#endif // TMECH_ENABLE_LAPACK

//==========================================================================
//
//  eigen_decomposition_base — shared implementation
//
//==========================================================================

template <typename _Tensor, typename _Derived>
eigen_decomposition_base<_Tensor, _Derived>::eigen_decomposition_base(
    _Tensor const &data) noexcept
    : _data(), _eigval(), _eigvectors(), _eig_basis(),
      _non_repeated_eigenvalues({0}), _permut(),
      _all_repeated_eigenvalues(false), _pair_repeated_eigenvalues(false),
      _is_init(false), _nonfinite(false), _data_base(data) {}

template <typename _Tensor, typename _Derived>
eigen_decomposition_base<_Tensor, _Derived>::eigen_decomposition_base(
    eigen_decomposition_base const &data) noexcept
    : _data(), _eigval(), _eigvectors(), _eig_basis(),
      _non_repeated_eigenvalues({0}), _permut(),
      _all_repeated_eigenvalues(false), _pair_repeated_eigenvalues(false),
      _is_init(false), _nonfinite(false), _data_base(data._data_base) {}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::decompose() noexcept {
  std::iota(_permut.begin(), _permut.end(), 0);
  _data = _data_base;
  static_cast<_Derived *>(this)->compute_decomposition();
  return std::make_tuple(eigenvalues(), eigenvectors());
}

// Own the ascending eigenpairs while preserving the native solver result.
template <typename _Tensor, typename _Derived>
inline auto eigen_decomposition_base<_Tensor, _Derived>::decompose_ascending() noexcept {
  const auto eigenpairs = decompose();
  const auto& values = std::get<0>(eigenpairs);
  const auto& vectors = std::get<1>(eigenpairs);
  std::array<size_type, Dim> order{};
  std::iota(order.begin(), order.end(), size_type{0});
  // NaN eigenvalues have no order; fast-math comparisons on them are undefined.
  if (!_nonfinite) {
    std::sort(order.begin(), order.end(), [&](size_type a, size_type b) {
      return values[a] < values[b];
    });
  }
  eigen_decomposition_result<value_type, Dim> result;
  for (size_type i = 0; i < Dim; ++i) {
    result.eigenvalues[i] = values[order[i]];
    result.eigenvectors[i] = vectors[order[i]];
  }
  return result;
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::decompose_eigenbasis() noexcept {
  if (!_is_init) {
    _all_repeated_eigenvalues = false;
    _pair_repeated_eigenvalues = false;
    _data = _data_base;
    std::iota(_permut.begin(), _permut.end(), 0);
    std::iota(_non_repeated_eigenvalues.begin(),
              _non_repeated_eigenvalues.end(), 0);
    static_cast<_Derived *>(this)->compute_decomposition();
    // NaN eigenpairs: skip the projector arithmetic, which fast-math may fold to finite values.
    if (_nonfinite) {
      for (size_type i{0}; i < Dim; ++i) {
        fill_nan(_projectors[i].raw_data(), Dim * Dim);
        fill_nan(_eig_basis[i].raw_data(), Dim * Dim);
      }
      _is_init = true;
      return std::make_tuple(eigenvalues(), eigenbasis());
    }
    for (size_type i{0}; i < Dim; ++i)
      _projectors[i] = otimes(_eigvectors[i], _eigvectors[i]);
    get_repeated_eigenvalues();
    evaluate_eigenbasis();
    _is_init = true;
  }
  return std::make_tuple(eigenvalues(), eigenbasis());
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::eigenvalues() const noexcept {
  return eigen_decomposition_values_wrapper<_Derived>(
      *static_cast<const _Derived *>(this));
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::eigenvectors() const noexcept {
  return eigen_decomposition_vectors_wrapper<_Derived>(
      *static_cast<const _Derived *>(this));
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::eigenbasis() const noexcept {
  return eigen_decomposition_basis_wrapper<_Derived>(
      *static_cast<const _Derived *>(this));
}

template <typename _Tensor, typename _Derived>
constexpr inline auto const &
eigen_decomposition_base<_Tensor, _Derived>::projectors() const noexcept {
  return _projectors;
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::all_eigenvalues_repeated()
    const noexcept {
  return _all_repeated_eigenvalues;
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::pair_eigenvalues_repeated()
    const noexcept {
  return _pair_repeated_eigenvalues;
}

template <typename _Tensor, typename _Derived>
constexpr inline typename eigen_decomposition_base<_Tensor, _Derived>::size_type
eigen_decomposition_base<_Tensor, _Derived>::number_non_repeated_eigenvalues()
    const noexcept {
  if constexpr (Dim == 2) {
    return (all_eigenvalues_repeated() ? 1 : 2);
  } else if constexpr (Dim == 3) {
    return (all_eigenvalues_repeated()    ? 1
            : pair_eigenvalues_repeated() ? 2
                                          : 3);
  }
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::permutation() const noexcept {
  return _permut;
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::non_repeated_eigenvalues_index()
    const noexcept {
  switch (number_non_repeated_eigenvalues()) {
  case 1:
    return std::vector<size_type>{_non_repeated_eigenvalues[0]};
  case 2:
    return std::vector<size_type>{_non_repeated_eigenvalues[0],
                                  _non_repeated_eigenvalues[1]};
  case 3:
    return std::vector<size_type>{_non_repeated_eigenvalues[0],
                                  _non_repeated_eigenvalues[1],
                                  _non_repeated_eigenvalues[2]};
  default:
    return std::vector<size_type>(0);
  }
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor,
                         _Derived>::get_repeated_eigenvalues() noexcept {
  if constexpr (Dim == 2) {
    if (close(_eigval[0], _eigval[1])) {
      _all_repeated_eigenvalues = true;
    }
  } else if constexpr (Dim == 3) {
    const auto equal_12{close(_eigval[0], _eigval[1])};
    const auto equal_13{close(_eigval[0], _eigval[2])};
    const auto equal_23{close(_eigval[1], _eigval[2])};
    _all_repeated_eigenvalues = false;
    _pair_repeated_eigenvalues = false;
    if (equal_12 && equal_13 && equal_23) {
      _all_repeated_eigenvalues = true;
      return;
    }
    // Non-repeated eigenvalue always first entry
    if (equal_12) {
      _non_repeated_eigenvalues[0] = 2;
      _non_repeated_eigenvalues[1] = 0;
      _pair_repeated_eigenvalues = true;
    } else if (equal_13) {
      _non_repeated_eigenvalues[0] = 1;
      _non_repeated_eigenvalues[1] = 0;
      _pair_repeated_eigenvalues = true;
    } else if (equal_23) {
      _non_repeated_eigenvalues[0] = 0;
      _non_repeated_eigenvalues[1] = 1;
      _pair_repeated_eigenvalues = true;
    }
  }
}

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::evaluate_eigenbasis() noexcept {
  const tmech::eye<value_type, Dim, 2> I;
  // Projectors e_i (x) e_i instead of Sylvester's products: exact idempotents that sum to the
  // identity for any eigenvalue split; a repeated group gets the sum of its projectors.
  if constexpr (Dim == 2) {
    if (_all_repeated_eigenvalues) {
      _eig_basis[0] = I;
    } else {
      _eig_basis[0] = _projectors[0];
      _eig_basis[1] = _projectors[1];
    }
  } else if constexpr (Dim == 3) {
    if (_all_repeated_eigenvalues) {
      _eig_basis[0] = I;
    } else if (_pair_repeated_eigenvalues) {
      _eig_basis[_non_repeated_eigenvalues[0]] = _projectors[_non_repeated_eigenvalues[0]];
      _eig_basis[_non_repeated_eigenvalues[1]] = I - _projectors[_non_repeated_eigenvalues[0]];
    } else {
      _eig_basis[0] = _projectors[0];
      _eig_basis[1] = _projectors[1];
      _eig_basis[2] = _projectors[2];
    }
  }
}

// Under -ffinite-math-only the compiler may assume every floating-point value is finite and fold
// std::isfinite or a bit test of such a value, so read the bits from memory through a volatile.
template <typename _Tensor, typename _Derived>
inline bool eigen_decomposition_base<_Tensor, _Derived>::finite_entry(
    value_type const *const value) noexcept {
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
  if constexpr (std::is_same_v<value_type, float> || std::is_same_v<value_type, double>) {
    using bits_type = std::conditional_t<sizeof(value_type) == 4, std::uint32_t, std::uint64_t>;
    constexpr int mantissa{std::numeric_limits<value_type>::digits - 1};
    constexpr bits_type exponent{static_cast<bits_type>(~bits_type{0} >> 1 >> mantissa << mantissa)};
    bits_type bits;
    std::memcpy(&bits, value, sizeof(bits));
    volatile bits_type const opaque{bits};
    return (opaque & exponent) != exponent;
  } else {
    return std::isfinite(*value);
  }
#else
  return std::isfinite(*value);
#endif
}

// Writes a quiet NaN as a bit pattern: a NaN value may be dropped under -ffinite-math-only.
template <typename _Tensor, typename _Derived>
inline void eigen_decomposition_base<_Tensor, _Derived>::fill_nan(
    value_type *const data, size_type const size) noexcept {
  if constexpr (std::is_same_v<value_type, float> || std::is_same_v<value_type, double>) {
    using bits_type = std::conditional_t<sizeof(value_type) == 4, std::uint32_t, std::uint64_t>;
    constexpr int mantissa{std::numeric_limits<value_type>::digits - 1};
    constexpr bits_type exponent{static_cast<bits_type>(~bits_type{0} >> 1 >> mantissa << mantissa)};
    constexpr bits_type nan{static_cast<bits_type>(exponent | bits_type{1} << (mantissa - 1))};
    for (size_type i{0}; i < size; ++i)
      std::memcpy(data + i, &nan, sizeof(nan));
  } else {
    std::fill(data, data + size, std::numeric_limits<value_type>::quiet_NaN());
  }
}

// A non-finite entry anywhere gives NaN eigenpairs: the solvers' comparisons (std::max,
// off2 > 0, convergence tests) would drop a NaN and return finite values.
// TMECH_EIGEN_NO_NONFINITE_CHECK removes the check; define it for the whole program.
template <typename _Tensor, typename _Derived>
inline bool
eigen_decomposition_base<_Tensor, _Derived>::nonfinite_input() noexcept {
  _nonfinite = false;
#ifndef TMECH_EIGEN_NO_NONFINITE_CHECK
  for (size_type i{0}; i < Dim * Dim; ++i)
    _nonfinite = _nonfinite || !finite_entry(_data.raw_data() + i);
  if (_nonfinite) {
    fill_nan(_eigval.data(), Dim);
    for (size_type i{0}; i < Dim; ++i)
      fill_nan(_eigvectors[i].raw_data(), Dim);
  }
#endif
  return _nonfinite;
}

// --- Static helpers ---

// Repeated means closer than sqrt(eps) relative to the pair itself (scale invariant);
// the divided differences of the derivatives are not better than that anyway.
template <typename _Tensor, typename _Derived>
constexpr inline bool eigen_decomposition_base<_Tensor, _Derived>::close(
    value_type const a, value_type const b) noexcept {
  const auto tol{std::sqrt(std::numeric_limits<value_type>::epsilon())};
  return std::fabs(a - b) <= tol * std::max(std::fabs(a), std::fabs(b));
}

template <typename _Tensor, typename _Derived>
constexpr inline auto eigen_decomposition_base<_Tensor, _Derived>::mul(
    value_type *data, value_type const *const lhs,
    value_type const *const rhs) noexcept {
  const value_type r0{rhs[0]}, r1{rhs[1]}, r2{rhs[2]};
  data[0] = lhs[0] * r0 + lhs[1] * r1 + lhs[2] * r2;
  data[1] = lhs[3] * r0 + lhs[4] * r1 + lhs[5] * r2;
  data[2] = lhs[6] * r0 + lhs[7] * r1 + lhs[8] * r2;
}

template <typename _Tensor, typename _Derived>
constexpr inline auto eigen_decomposition_base<_Tensor, _Derived>::dot(
    value_type const *const lhs, value_type const *const rhs) noexcept {
  return lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
}

// --- sort_eigenvalues (3D only, called by derived classes) ---

template <typename _Tensor, typename _Derived>
constexpr inline auto
eigen_decomposition_base<_Tensor, _Derived>::sort_eigenvalues(
    int sortType, bool isRotation) noexcept {
  if (sortType != 0) {
    std::array<size_type, 3> index{0, 1, 2};
    if (_eigval[index[0]] > _eigval[index[1]])
      std::swap(index[0], index[1]);
    if (_eigval[index[0]] > _eigval[index[2]])
      std::swap(index[0], index[2]);
    if (_eigval[index[1]] > _eigval[index[2]])
      std::swap(index[1], index[2]);

    // Odd permutation check
    if ((index[0] == 0 && index[1] == 2 && index[2] == 1) ||
        (index[0] == 1 && index[1] == 0 && index[2] == 2) ||
        (index[0] == 2 && index[1] == 1 && index[2] == 0))
      isRotation = !isRotation;

    if (sortType == -1) {
      // Descending: eval[0] >= eval[1] >= eval[2]
      std::swap(index[0], index[2]);
      isRotation = !isRotation;
    }

    const std::array<value_type, 3> unorderedEVal{_eigval};
    for (size_type j = 0; j < 3; ++j) {
      _eigval[j] = unorderedEVal[index[j]];
      _permut[j] = index[j];
    }

    const std::array<tensor1, 3> unorderedEVec{_eigvectors};
    for (size_type j = 0; j < 3; ++j) {
      _eigvectors[j] = unorderedEVec[index[j]];
    }
  }
  // Ensure ordered eigenvectors form a right-handed basis
  if (!isRotation) {
    _eigvectors[2] = -_eigvectors[2];
  }
}

//==========================================================================
//
//  eigen_decomposition_inline — analytical implementation
//
//==========================================================================

template <typename _Tensor>
constexpr inline auto
eigen_decomposition_inline<_Tensor>::compute_decomposition() noexcept {
  if (this->nonfinite_input())
    return;
  if constexpr (Dim == 2) {
    evaluate_detail_2D(this->_data(0, 0), this->_data(0, 1), this->_data(1, 1));
  } else if constexpr (Dim == 3) {
    evaluate_detail_3D(this->_data(0, 0), this->_data(0, 1), this->_data(0, 2),
                       this->_data(1, 1), this->_data(1, 2), this->_data(2, 2));
  }
}

// Symmetric 2x2 (upper triangle, as in 3D): lambda = m -/+ r with r = hypot(h, b), no
// discriminant cancellation; the eigenvector comes from the larger of the two columns of A - lambda I.
template <typename _Tensor>
constexpr inline auto eigen_decomposition_inline<_Tensor>::evaluate_detail_2D(
    value_type const a00, value_type const a01, value_type const a11) noexcept {
  const value_type m{(a00 + a11) / 2};
  const value_type h{(a00 - a11) / 2};
  const value_type r{std::hypot(h, a01)};
  this->_eigval[0] = m - r;
  this->_eigval[1] = m + r;
  if (r == safe_cast<value_type>(0)) {
    this->_eigvectors[0] = tensor1{1, 0};
    this->_eigvectors[1] = tensor1{0, 1};
    return;
  }
  // v1 belongs to m + r; (h + r, b) or (b, r - h), whichever cannot cancel
  const tensor1 v1{h >= safe_cast<value_type>(0) ? tensor1{h + r, a01} : tensor1{a01, r - h}};
  this->_eigvectors[1] = v1 / norm(v1);
  this->_eigvectors[0] = tensor1{-this->_eigvectors[1](1), this->_eigvectors[1](0)};
}

template <typename _Tensor>
constexpr inline auto eigen_decomposition_inline<_Tensor>::evaluate_detail_3D(
    value_type const _a00, value_type const _a01, value_type const _a02,
    value_type const _a11, value_type const _a12, value_type const _a22) noexcept {

  // Precondition: factor out maximum absolute value to guard
  // against floating-point overflow in eigenvalue computation.
  const value_type max0{std::max(std::fabs(_a00), std::fabs(_a01))};
  const value_type max1{std::max(std::fabs(_a02), std::fabs(_a11))};
  const value_type max2{std::max(std::fabs(_a12), std::fabs(_a22))};
  const value_type maxAbsElement{std::max(std::max(max0, max1), max2)};

  if (maxAbsElement == 0.) {
    // Zero matrix
    this->_eigval[0] = 0;
    this->_eigval[1] = 0;
    this->_eigval[2] = 0;
    this->_eigvectors[0] = tensor1{1, 0, 0};
    this->_eigvectors[1] = tensor1{0, 1, 0};
    this->_eigvectors[2] = tensor1{0, 0, 1};
    return;
  }

  const value_type invMaxAbsElement{safe_cast<value_type>(1) / maxAbsElement};
  const value_type a00 = _a00 * invMaxAbsElement;
  const value_type a01 = _a01 * invMaxAbsElement;
  const value_type a02 = _a02 * invMaxAbsElement;
  const value_type a11 = _a11 * invMaxAbsElement;
  const value_type a12 = _a12 * invMaxAbsElement;
  const value_type a22 = _a22 * invMaxAbsElement;

  const value_type off2{a01 * a01 + a02 * a02 + a12 * a12};

  if (off2 > safe_cast<value_type>(0)) {
    // Non-diagonal: compute eigenvalues via cubic characteristic equation
    const value_type q{(a00 + a11 + a22) / safe_cast<value_type>(3)};

    const value_type b00{a00 - q};
    const value_type b11{a11 - q};
    const value_type b22{a22 - q};

    const value_type p{std::sqrt(
        (b00 * b00 + b11 * b11 + b22 * b22 + off2 * safe_cast<value_type>(2)) /
        safe_cast<value_type>(6))};

    const value_type c00{b11 * b22 - a12 * a12};
    const value_type c01{a01 * b22 - a12 * a02};
    const value_type c02{a01 * a12 - b11 * a02};
    const value_type det{(b00 * c00 - a01 * c01 + a02 * c02) / (p * p * p)};

    const value_type halfDet{std::min(
        std::max(det * safe_cast<value_type>(0.5), -safe_cast<value_type>(1)),
        safe_cast<value_type>(1))};

    constexpr value_type twoThirdsPi{safe_cast<value_type>(2) *
                                     safe_cast<value_type>(M_PI) /
                                     safe_cast<value_type>(3)};
    const value_type angle{std::acos(halfDet) / safe_cast<value_type>(3)};
    const value_type beta2{std::cos(angle) * safe_cast<value_type>(2)};
    const value_type beta0{std::cos(angle + twoThirdsPi) *
                           safe_cast<value_type>(2)};
    const value_type beta1{-(beta0 + beta2)};

    // Eigenvalues ordered: alpha0 <= alpha1 <= alpha2
    this->_eigval[0] = q + p * beta0;
    this->_eigval[1] = q + p * beta1;
    this->_eigval[2] = q + p * beta2;

    if (halfDet >= 0.) {
      compute_eigenvector0(a00, a01, a02, a11, a12, a22, this->_eigval[2],
                           this->_eigvectors[2]);
      compute_eigenvector1(a00, a01, a02, a11, a12, a22, this->_eigvectors[2],
                           this->_eigval[1], this->_eigvectors[1]);
      this->_eigvectors[0] = cross(this->_eigvectors[1], this->_eigvectors[2]);
    } else {
      compute_eigenvector0(a00, a01, a02, a11, a12, a22, this->_eigval[0],
                           this->_eigvectors[0]);
      compute_eigenvector1(a00, a01, a02, a11, a12, a22, this->_eigvectors[0],
                           this->_eigval[1], this->_eigvectors[1]);
      this->_eigvectors[2] = cross(this->_eigvectors[0], this->_eigvectors[1]);
    }
  } else {
    // Diagonal matrix
    this->_eigval[0] = a00;
    this->_eigval[1] = a11;
    this->_eigval[2] = a22;
    this->_eigvectors[0] = tensor1{1, 0, 0};
    this->_eigvectors[1] = tensor1{0, 1, 0};
    this->_eigvectors[2] = tensor1{0, 0, 1};
  }

  // The closed form loses accuracy near repeated eigenvalues (issue #37): check the residuals on
  // the scaled matrix and, only if they fail, polish with Jacobi rotations from the closed-form basis.
  const tensor2 a{a00, a01, a02, a01, a11, a12, a02, a12, a22};
  constexpr value_type eps{std::numeric_limits<value_type>::epsilon()};
  constexpr value_type residual_tol{256 * eps}; // generic spectra: ~1e-15; the failures: ~1e-9
  constexpr size_type max_sweeps{64};
  value_type residual{0};
  for (size_type i{0}; i < 3; ++i)
    residual = std::max(residual, norm(tensor1{a * this->_eigvectors[i] - this->_eigval[i] * this->_eigvectors[i]}));
  if (residual > residual_tol) {
    tensor2 Q; // columns are the eigenvectors
    for (size_type i{0}; i < 3; ++i)
      for (size_type k{0}; k < 3; ++k)
        Q(k, i) = this->_eigvectors[i](k);
    tensor2 A{trans(Q) * a * Q};
    for (size_type sweep{0}; sweep < max_sweeps; ++sweep) {
      const value_type off{A(0, 1) * A(0, 1) + A(0, 2) * A(0, 2) + A(1, 2) * A(1, 2)};
      const value_type diag{A(0, 0) * A(0, 0) + A(1, 1) * A(1, 1) + A(2, 2) * A(2, 2)};
      if (off <= eps * eps * diag)
        break;
      for (size_type p{0}; p < 2; ++p) {
        for (size_type q{p + 1}; q < 3; ++q) {
          if (A(p, q) == safe_cast<value_type>(0))
            continue;
          const value_type theta{(A(q, q) - A(p, p)) / (2 * A(p, q))};
          const value_type t{std::copysign(safe_cast<value_type>(1), theta) /
                             (std::fabs(theta) + std::sqrt(theta * theta + 1))};
          const value_type c{safe_cast<value_type>(1) / std::sqrt(t * t + 1)};
          tensor2 G{eye<value_type, 3, 2>()}; // rotation in the (p, q) plane
          G(p, p) = c;
          G(q, q) = c;
          G(p, q) = t * c;
          G(q, p) = -t * c;
          A = tensor2{trans(G) * A * G};
          Q = tensor2{Q * G};
        }
      }
    }
    for (size_type i{0}; i < 3; ++i) {
      this->_eigval[i] = A(i, i);
      for (size_type k{0}; k < 3; ++k)
        this->_eigvectors[i](k) = Q(k, i);
    }
  }
  // Revert preconditioning scaling
  for (size_type i{0}; i < 3; ++i) {
    this->_eigval[i] *= maxAbsElement;
  }

  this->sort_eigenvalues(-1, true);
}

template <typename _Tensor>
constexpr inline auto
eigen_decomposition_inline<_Tensor>::compute_orthogonal_complement(
    tensor1 const &W, tensor1 &U, tensor1 &V) const noexcept {
  if (std::fabs(W(0)) > std::fabs(W(1))) {
    const auto invLength =
        safe_cast<value_type>(1) / std::sqrt(W(0) * W(0) + W(2) * W(2));
    U = tensor1(
        {-W(2) * invLength, safe_cast<value_type>(0), +W(0) * invLength});
  } else {
    const auto invLength =
        safe_cast<value_type>(1) / std::sqrt(W(1) * W(1) + W(2) * W(2));
    U = tensor1({0, +W(2) * invLength, -W(1) * invLength});
  }
  V = cross(W, U);
}

template <typename _Tensor>
constexpr inline auto eigen_decomposition_inline<_Tensor>::compute_eigenvector0(
    value_type const a00, value_type const a01, value_type const a02,
    value_type const a11, value_type const a12, value_type const a22,
    value_type const eval0, tensor1 &evec0) const noexcept {

  const tensor1 row0{a00 - eval0, a01, a02};
  const tensor1 row1{a01, a11 - eval0, a12};
  const tensor1 row2{a02, a12, a22 - eval0};
  const tensor1 r0xr1{cross(row0, row1)}, r0xr2{cross(row0, row2)}, r1xr2{cross(row1, row2)};

  const value_type d0{base::dot(r0xr1.raw_data(), r0xr1.raw_data())};
  const value_type d1{base::dot(r0xr2.raw_data(), r0xr2.raw_data())};
  const value_type d2{base::dot(r1xr2.raw_data(), r1xr2.raw_data())};

  value_type dmax = d0;
  int imax = 0;
  if (d1 > dmax) {
    dmax = d1;
    imax = 1;
  }
  if (d2 > dmax) {
    imax = 2;
  }

  if (imax == 0) {
    evec0 = r0xr1 * (safe_cast<value_type>(1) / std::sqrt(d0));
  } else if (imax == 1) {
    evec0 = r0xr2 * (safe_cast<value_type>(1) / std::sqrt(d1));
  } else {
    evec0 = r1xr2 * (safe_cast<value_type>(1) / std::sqrt(d2));
  }
}

template <typename _Tensor>
constexpr inline auto eigen_decomposition_inline<_Tensor>::compute_eigenvector1(
    value_type const a00, value_type const a01, value_type const a02,
    value_type const a11, value_type const a12, value_type const a22,
    tensor1 const &evec0, value_type const eval1,
    tensor1 &evec1) const noexcept {

  tensor1 U, V;
  compute_orthogonal_complement(evec0, U, V);

  // Reduce 3x3 system to 2x2: M = J^T * (A - eval1*I) * J
  // where J = [U V]
  tensor1 AU{a00 * U(0) + a01 * U(1) + a02 * U(2),
             a01 * U(0) + a11 * U(1) + a12 * U(2),
             a02 * U(0) + a12 * U(1) + a22 * U(2)};
  tensor1 AV{a00 * V(0) + a01 * V(1) + a02 * V(2),
             a01 * V(0) + a11 * V(1) + a12 * V(2),
             a02 * V(0) + a12 * V(1) + a22 * V(2)};

  value_type m00{base::dot(U.raw_data(), AU.raw_data()) - eval1};
  value_type m01{base::dot(U.raw_data(), AV.raw_data())};
  value_type m11{base::dot(V.raw_data(), AV.raw_data()) - eval1};

  const value_type absM00{std::fabs(m00)};
  const value_type absM01{std::fabs(m01)};
  const value_type absM11{std::fabs(m11)};

  if (absM00 >= absM11) {
    const value_type maxAbsComp{std::max(absM00, absM01)};
    if (maxAbsComp > safe_cast<value_type>(0)) {
      if (absM00 >= absM01) {
        m01 /= m00;
        m00 = safe_cast<value_type>(1) /
              std::sqrt(safe_cast<value_type>(1) + m01 * m01);
        m01 *= m00;
      } else {
        m00 /= m01;
        m01 = safe_cast<value_type>(1) /
              std::sqrt(safe_cast<value_type>(1) + m00 * m00);
        m00 *= m01;
      }
      evec1 = U * m01 - V * m00;
    } else {
      evec1 = U;
    }
  } else {
    const value_type maxAbsComp{std::max(absM11, absM01)};
    if (maxAbsComp > safe_cast<value_type>(0)) {
      if (absM11 >= absM01) {
        m01 /= m11;
        m11 = safe_cast<value_type>(1) /
              std::sqrt(safe_cast<value_type>(1) + m01 * m01);
        m01 *= m11;
      } else {
        m11 /= m01;
        m01 = safe_cast<value_type>(1) /
              std::sqrt(safe_cast<value_type>(1) + m11 * m11);
        m11 *= m01;
      }
      evec1 = U * m11 - V * m01;
    } else {
      evec1 = U;
    }
  }
}

//==========================================================================
//
//  eigen_decomposition_lapack — optional LAPACK-based implementation
//  (only compiled when TMECH_ENABLE_LAPACK is defined; requires linking LAPACK)
//
//==========================================================================
#ifdef TMECH_ENABLE_LAPACK
template <typename _Tensor>
constexpr inline auto
eigen_decomposition_lapack<_Tensor>::compute_decomposition() noexcept {
  if (this->nonfinite_input())
    return;
  // Make a working copy — LAPACK destroys the input matrix.
  // Note: for symmetric tensors, row-major == column-major,
  // so passing raw_data() directly to LAPACK is valid.
  auto data_copy = this->_data;

  int n = static_cast<int>(Dim);
  int lda = n;
  value_type wi[Dim]{}; // imaginary parts (zero for symmetric)
  value_type vl[1]{};   // left eigenvectors not computed
  int ldvl = 1;
  value_type vr[Dim * Dim]{}; // right eigenvectors (column-major)
  int ldvr = n;
  constexpr int lwork_size = 4 * static_cast<int>(Dim);
  value_type work[lwork_size]{};
  int lwork = lwork_size;
  int info = 0;

  char jobvl = 'N';
  char jobvr = 'V';

  if constexpr (std::is_same_v<value_type, double>) {
    dgeev_(&jobvl, &jobvr, &n, data_copy.raw_data(), &lda, this->_eigval.data(),
           wi, vl, &ldvl, vr, &ldvr, work, &lwork, &info);
  } else if constexpr (std::is_same_v<value_type, float>) {
    sgeev_(&jobvl, &jobvr, &n, data_copy.raw_data(), &lda, this->_eigval.data(),
           wi, vl, &ldvl, vr, &ldvr, work, &lwork, &info);
  }

  // Sort eigenvalues ascending
  std::array<size_type, Dim> idx;
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_type i1, size_type i2) {
    return this->_eigval[i1] < this->_eigval[i2];
  });

  const auto temp_eigval = this->_eigval;
  for (size_type i = 0; i < Dim; ++i) {
    this->_eigval[i] = temp_eigval[idx[i]];
    this->_permut[i] = idx[i];
    // LAPACK stores eigenvectors as columns (column-major)
    for (size_type j = 0; j < Dim; ++j) {
      this->_eigvectors[i](j) = vr[idx[i] * ldvr + j];
    }
  }
}
#endif // TMECH_ENABLE_LAPACK

} // NAMESPACE DETAIL
#endif // EIGEN_DECOMPOSITION_MEAT_H
