#ifndef TST_GTEST_H
#define TST_GTEST_H

#include "gtest/gtest.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <type_traits>
#include <utility>
#include <tmech/tmech.h>

using namespace testing;

using complexd = std::complex<double>;
using complexf = std::complex<float>;

using tensor2 = tmech::tensor<double, 3, 2>;
using tensor4 = tmech::tensor<double, 3, 4>;

template <typename T>
struct test_tolerance {
    static constexpr double value = 5e-7;
};
template <>
struct test_tolerance<float> {
    static constexpr double value = 5e-5;
};
template <>
struct test_tolerance<std::complex<float>> {
    static constexpr double value = 5e-4;
};
template <>
struct test_tolerance<std::complex<double>> {
    static constexpr double value = 5e-5;
};

template <typename T>
static constexpr double test_tol_v = test_tolerance<T>::value;

template <typename T>
static constexpr double test_rel_tol_v = test_tolerance<T>::value;

template <typename T>
struct test_abs_floor {
    static constexpr double value = 1e-12;
};
template <>
struct test_abs_floor<float> {
    static constexpr double value = 1e-7;
};
template <>
struct test_abs_floor<std::complex<float>> {
    static constexpr double value = 1e-7;
};

template <typename T>
static constexpr double test_abs_floor_v = test_abs_floor<T>::value;

template <typename T>
inline bool almost_equal_scalar_scaled(T actual, T expected,
                                       double rel_tol = test_rel_tol_v<T>,
                                       double abs_floor = test_abs_floor_v<T>) {
  const long double err =
      static_cast<long double>(std::abs(actual - expected));
  const long double ref = std::max(
      static_cast<long double>(1.0),
      static_cast<long double>(std::abs(expected)));
  const long double tol = std::max(
      static_cast<long double>(abs_floor),
      static_cast<long double>(rel_tol) * ref);
  return err <= tol;
}

template <typename TensorA, typename TensorB>
inline bool almost_equal_tensor_scaled(
    TensorA const &actual, TensorB const &expected, double rel_tol = -1.0,
    double abs_floor = -1.0) {
  using value_type = typename std::decay_t<TensorA>::value_type;
  if (rel_tol < 0) {
    rel_tol = test_rel_tol_v<value_type>;
  }
  if (abs_floor < 0) {
    abs_floor = test_abs_floor_v<value_type>;
  }
  const double err =
      static_cast<double>(std::abs(tmech::norm(actual - expected)));
  const double n_actual = static_cast<double>(std::abs(tmech::norm(actual)));
  const double n_expected =
      static_cast<double>(std::abs(tmech::norm(expected)));
  const double ref = std::max(1.0, std::max(n_actual, n_expected));
  const double tol = std::max(abs_floor, rel_tol * ref);
  return err <= tol;
}

#define EXPECT_TENSOR_NEAR(actual, expected, rel_tol, abs_floor)              \
  EXPECT_TRUE(almost_equal_tensor_scaled((actual), (expected),                \
                                         (rel_tol), (abs_floor)))

#define EXPECT_SCALAR_NEAR(actual, expected, rel_tol, abs_floor)              \
  EXPECT_TRUE(almost_equal_scalar_scaled((actual), (expected),                \
                                         (rel_tol), (abs_floor)))

#define EXPECT_TENSOR_NEAR_DEFAULT(ValueType, actual, expected)               \
  EXPECT_TRUE(almost_equal_tensor_scaled(                                     \
      (actual), (expected),                                                   \
      test_rel_tol_v<ValueType>, test_abs_floor_v<ValueType>))

#define EXPECT_SCALAR_NEAR_DEFAULT(ValueType, actual, expected)               \
  EXPECT_TRUE(almost_equal_scalar_scaled<ValueType>(                          \
      (actual), (expected),                                                   \
      test_rel_tol_v<ValueType>, test_abs_floor_v<ValueType>))

template <typename T>
static constexpr inline auto positive_value(T const value) {
  return (value < T(0) ? T(0) : value);
}

template <typename T>
static constexpr inline auto negative_value(T const value) {
  return (value > T(0) ? T(0) : value);
}

//==========================================================================
// Deterministic test matrix generators
//
// Tests that involve numerically sensitive operations (inversion,
// determinant, eigendecomposition, polar decomposition, numerical
// differentiation) must NOT use randn() because:
//   - Random matrices can be near-singular → inv() blows up
//   - Random symmetric matrices can have near-repeated eigenvalues
//   - Tolerances that pass 99% of the time still cause CI flakiness
//
// Instead, use these helpers which produce well-conditioned matrices
// with a deterministic seed derived from compile-time constants.
//==========================================================================

namespace test_helpers {

/// Seed a std::mt19937 from compile-time type/dim/rank info
/// so each test instantiation gets a unique but reproducible sequence.
template <typename T, std::size_t Dim, std::size_t Rank>
inline std::mt19937 &get_rng() {
  // Combine Dim, Rank, and sizeof(T) into a unique seed
  static std::mt19937 gen(42u + Dim * 1000u + Rank * 100u + sizeof(T) * 10u);
  return gen;
}

/// Fill a tensor with deterministic pseudo-random values in [-1, 1]
template <typename T, std::size_t Dim, std::size_t Rank>
inline auto seeded_randn(tmech::tensor<T, Dim, Rank> &t) {
  auto &gen = get_rng<T, Dim, Rank>();
  std::uniform_real_distribution<T> dist(static_cast<T>(-1), static_cast<T>(1));
  constexpr std::size_t N = tmech::tensor<T, Dim, Rank>::size();
  for (std::size_t i = 0; i < N; ++i) {
    t.raw_data()[i] = dist(gen);
  }
}

/// Create a well-conditioned rank-2 tensor (condition number ~ 10)
/// by constructing A = Q * D * Q^T where D has controlled eigenvalues.
template <typename T, std::size_t Dim> inline auto well_conditioned_rank2() {
  tmech::tensor<T, Dim, 2> A;
  // Use a fixed, known well-conditioned matrix
  if constexpr (Dim == 2) {
    // Eigenvalues: 1, 3  →  cond = 3
    A = tmech::tensor<T, 2, 2>{static_cast<T>(2.0), static_cast<T>(1.0),
                               static_cast<T>(1.0), static_cast<T>(2.0)};
  } else if constexpr (Dim == 3) {
    // Eigenvalues: ~0.24, ~1.26, ~4.34  →  cond ~ 18
    A = tmech::tensor<T, 3, 2>{
        static_cast<T>(2.0306), static_cast<T>(0.162), static_cast<T>(2.0208),
        static_cast<T>(0.162),  static_cast<T>(1.245), static_cast<T>(0.0),
        static_cast<T>(2.0208), static_cast<T>(0.0),   static_cast<T>(2.561)};
  }
  return A;
}

/// Create a well-conditioned non-symmetric rank-2 tensor.
/// Constructed as (well_conditioned_spd + skew) so it's invertible.
template <typename T, std::size_t Dim>
inline auto well_conditioned_nonsym_rank2() {
  tmech::tensor<T, Dim, 2> A;
  if constexpr (Dim == 2) {
    A = tmech::tensor<T, 2, 2>{
        tmech::safe_cast<T>(3.0), tmech::safe_cast<T>(-1.0),
        tmech::safe_cast<T>(0.5), tmech::safe_cast<T>(2.0)};
  } else if constexpr (Dim == 3) {
    A = tmech::tensor<T, 3, 2>{
        tmech::safe_cast<T>(3.0),  tmech::safe_cast<T>(-0.5),
        tmech::safe_cast<T>(0.3),  tmech::safe_cast<T>(0.7),
        tmech::safe_cast<T>(2.5),  tmech::safe_cast<T>(-0.4),
        tmech::safe_cast<T>(-0.2), tmech::safe_cast<T>(0.6),
        tmech::safe_cast<T>(4.0)};
  }
  return A;
}

/// Create a well-conditioned SPD rank-2 tensor (for eigenvalue/sign/sqrt tests)
template <typename T, std::size_t Dim>
inline auto well_conditioned_spd_rank2() {
  return well_conditioned_rank2<T, Dim>();
}

/// Create a second well-conditioned non-symmetric rank-2 tensor (for tests
/// needing two distinct matrices)
template <typename T, std::size_t Dim>
inline auto well_conditioned_nonsym_rank2_b() {
  tmech::tensor<T, Dim, 2> B;
  if constexpr (Dim == 2) {
    B = tmech::tensor<T, 2, 2>{static_cast<T>(2.0), static_cast<T>(0.7),
                               static_cast<T>(-0.3), static_cast<T>(3.5)};
  } else if constexpr (Dim == 3) {
    B = tmech::tensor<T, 3, 2>{
        static_cast<T>(4.0),  static_cast<T>(0.3),  static_cast<T>(-0.7),
        static_cast<T>(-0.5), static_cast<T>(2.0),  static_cast<T>(0.8),
        static_cast<T>(0.4),  static_cast<T>(-0.6), static_cast<T>(3.0)};
  }
  return B;
}

/// Create a well-conditioned deformation-gradient-like tensor F
/// (for polar decomposition tests: det(F) > 0, well-conditioned)
template <typename T, std::size_t Dim> inline auto well_conditioned_defgrad() {
  tmech::tensor<T, Dim, 2> F;
  if constexpr (Dim == 2) {
    F = tmech::tensor<T, 2, 2>{static_cast<T>(1.2), static_cast<T>(0.3),
                               static_cast<T>(-0.1), static_cast<T>(1.5)};
  } else if constexpr (Dim == 3) {
    F = tmech::tensor<T, 3, 2>{
        static_cast<T>(1.3),   static_cast<T>(0.2),   static_cast<T>(-0.1),
        static_cast<T>(-0.15), static_cast<T>(1.1),   static_cast<T>(0.25),
        static_cast<T>(0.1),   static_cast<T>(-0.05), static_cast<T>(1.4)};
  }
  return F;
}

} // namespace test_helpers

//==========================================================================
// Test macros
//==========================================================================

// dot product
#define dotProduct(ValueType, Dim)                                             \
  TEST(gtest, dotProduct_##ValueType##_##Dim) {                                \
    tmech::tensor<ValueType, Dim, 1> a, b;                                     \
    a.randn();                                                                 \
    b.randn();                                                                 \
    ValueType sum{0};                                                          \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      sum += a(i) * b(i);                                                      \
    }                                                                          \
    EXPECT_EQ(true, (sum == tmech::dot(a, b)));                                \
  }

TEST(gtest, dotProductExpressionAndAdaptorOperands) {
  tmech::tensor<double, 3, 1> a{1, 2, 3}, b{4, 5, 6};
  double pa[3]{1, 2, 3}, pb[3]{4, 5, 6};
  tmech::adaptor<double, 3, 1, tmech::full<3>> va{pa}, vb{pb};
  EXPECT_EQ(32.0, tmech::dot(va, vb));
  EXPECT_EQ(32.0, tmech::dot(a, vb));
  EXPECT_EQ(32.0, tmech::dot(va, b));
  EXPECT_EQ(64.0, tmech::dot(a + va, b));
  EXPECT_EQ(64.0, tmech::dot(a, 2.0 * b));
}

// compare equal operator
#define compareEqualOperator(ValueType, Dim, Rank)                             \
  TEST(gtest, compareEqualOperator_##ValueType##_##Dim##_##Rank) {             \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, (a == b));                                                 \
  }

#define compareEqualOperatorEvaluate(ValueType, Dim, Rank)                     \
  TEST(gtest, compareEqualOperatorEvaluate_##ValueType##_##Dim##_##Rank) {     \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, (a + a == b * 2));                                         \
    EXPECT_EQ(true, (2 * a == b + b));                                         \
    EXPECT_EQ(true, (a + a == b + b));                                         \
  }

#define compareEqualOperatorFunction(ValueType, Dim, Rank, Function)            \
  TEST(                                                                         \
      gtest,                                                                    \
      compareEqualOperatorFunction_##ValueType##_##Dim##_##Rank##_##Function) { \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                   \
    a.randn();                                                                  \
    b = a;                                                                      \
    EXPECT_EQ(true, (tmech::Function(a) == tmech::Function(b)));                \
  }

// compare not equal operator
#define compareNoEqualOperator(ValueType, Dim, Rank)                           \
  TEST(gtest, compareNoEqualOperator_##ValueType##_##Dim##_##Rank) {           \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, !(a != b));                                                \
  }

#define compareNoEqualOperatorEvaluate(ValueType, Dim, Rank)                   \
  TEST(gtest, compareNoEqualOperatorEvaluate_##ValueType##_##Dim##_##Rank) {   \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, !(a + a != b * 2));                                        \
    EXPECT_EQ(true, !(2 * a != b + b));                                        \
    EXPECT_EQ(true, !(a + a != b + b));                                        \
  }

// compare greater operator
#define compareGreaterOperator(ValueType, Dim, Rank)                           \
  TEST(gtest, compareGreaterOperator_##ValueType##_##Dim##_##Rank) {           \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(2));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, (a > b));                                                  \
  }

#define compareGreaterOperatorEvaluate(ValueType, Dim, Rank)                   \
  TEST(gtest, compareGraterOperatorEvaluate_##ValueType##_##Dim##_##Rank) {    \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(2));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, (a + a > b * 2));                                          \
    EXPECT_EQ(true, (2 * a > b + b));                                          \
    EXPECT_EQ(true, (a + a > b + b));                                          \
  }

// compare less operator
#define compareLessOperator(ValueType, Dim, Rank)                              \
  TEST(gtest, compareLessOperator_##ValueType##_##Dim##_##Rank) {              \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(2));                                         \
    EXPECT_EQ(true, (a < b));                                                  \
  }

#define compareLessOperatorEvaluate(ValueType, Dim, Rank)                      \
  TEST(gtest, compareLessOperatorEvaluate_##ValueType##_##Dim##_##Rank) {      \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(2));                                         \
    EXPECT_EQ(true, (a + a < b * 2));                                          \
    EXPECT_EQ(true, (2 * a < b + b));                                          \
    EXPECT_EQ(true, (a + a < b + b));                                          \
  }

// compare greater equal operator
#define compareGreaterEqualOperator(ValueType, Dim, Rank)                      \
  TEST(gtest, compareGreaterEqualOperator_##ValueType##_##Dim##_##Rank) {      \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(2));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, (a >= b));                                                 \
  }

#define compareGreaterEqualOperatorEvaluate(ValueType, Dim, Rank)              \
  TEST(gtest,                                                                  \
       compareGreaterEqualOperatorEvaluate_##ValueType##_##Dim##_##Rank) {     \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(2));                                         \
    b.fill(static_cast<ValueType>(1));                                         \
    EXPECT_EQ(true, (a + a >= b * 2));                                         \
    EXPECT_EQ(true, (2 * a >= b + b));                                         \
    EXPECT_EQ(true, (a + a >= b + b));                                         \
  }

// compare less equal operator
#define compareLessEqualOperator(ValueType, Dim, Rank)                         \
  TEST(gtest, compareLessEqualOperator_##ValueType##_##Dim##_##Rank) {         \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(2));                                         \
    EXPECT_EQ(true, (a <= b));                                                 \
  }

#define compareLessEqualOperatorEvaluate(ValueType, Dim, Rank)                 \
  TEST(gtest, compareLessEqualOperatorEvaluate_##ValueType##_##Dim##_##Rank) { \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(1));                                         \
    b.fill(static_cast<ValueType>(2));                                         \
    EXPECT_EQ(true, (a + a <= b * 2));                                         \
    EXPECT_EQ(true, (2 * a <= b + b));                                         \
    EXPECT_EQ(true, (a + a <= b + b));                                         \
  }

#define inv_function_2(ValueType, Dim)                                         \
  TEST(gtest, inv_function_2_##ValueType##_##Dim##_) {                         \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::inv(a) * a,                           \
                                  tmech::eye<ValueType, Dim, 2>(), 5e-5));     \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::inv(tmech::abs(a)) * tmech::abs(a),   \
                                  tmech::eye<ValueType, Dim, 2>(), 5e-5));     \
  }

#define inv_function_4(ValueType, Dim)                                         \
  TEST(gtest, inv_function_4_##ValueType##_##Dim##_) {                         \
    using SeqL = tmech::sequence<1, 4>;                                        \
    using SeqR = tmech::sequence<2, 3>;                                        \
    tmech::tensor<ValueType, Dim, 4> A;                                        \
    ValueType mu{200}, lambda{600};                                            \
    const auto I{tmech::eye<ValueType, Dim, 2>()};                             \
    const auto IIsym{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * 0.5};     \
    A = 2 * mu * IIsym + lambda * tmech::otimes(I, I);                         \
    const auto Anew{tmech::basis_change<tmech::sequence<1, 3, 4, 2>>(A)};      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::dcontract(tmech::inv(A), A),    \
                                        IIsym, 5e-5));                         \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                             \
                  tmech::dcontract(tmech::inv(tmech::abs(A)), tmech::abs(A)),  \
                  IIsym, 5e-5));                                               \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::dcontract(                                      \
                            tmech::basis_change<tmech::sequence<1, 4, 2, 3>>(  \
                                tmech::inv(Anew, SeqL(), SeqR())),             \
                            A),                                                \
                        IIsym, 5e-5));                                         \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::dcontract(                                      \
                            tmech::basis_change<tmech::sequence<1, 4, 2, 3>>(  \
                                tmech::inv(tmech::abs(Anew), SeqL(), SeqR())), \
                            tmech::abs(A)),                                    \
                        IIsym, 5e-5));                                         \
  }

// inv full rank 4 — STABILIZED: fixed well-conditioned rank-4 tensor
#define inv_full_function_4(ValueType, Dim)                                    \
  TEST(gtest, inv_full_function_4_##ValueType##_##Dim##_) {                    \
    const auto I{tmech::eye<ValueType, Dim, 2>()};                             \
    const auto II{tmech::otimesu(I, I)};                                       \
    const auto IIsym{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * 0.5};     \
    ValueType mu{200}, lambda{600};                                            \
    tmech::tensor<ValueType, Dim, 4> A;                                        \
    A = 2 * mu * IIsym + lambda * tmech::otimes(I, I) +                        \
        static_cast<ValueType>(50) *                                           \
            (tmech::otimesu(I, I) - tmech::otimesl(I, I));                     \
    const auto Anew{tmech::basis_change<tmech::sequence<1, 3, 4, 2>>(A)};      \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 5e-3 : 8e-5)};                      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::dcontract(tmech::invf(A), A),   \
                                        II, eps));                             \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                             \
                  tmech::dcontract(tmech::invf(tmech::abs(A)), tmech::abs(A)), \
                  II, eps));                                                   \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                             \
                  tmech::dcontract(                                            \
                      tmech::basis_change<tmech::sequence<1, 4, 2, 3>>(        \
                          tmech::invf(Anew, tmech::sequence<1, 4, 2, 3>())),   \
                      A),                                                      \
                  II, eps));                                                   \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::dcontract(                                      \
                            tmech::basis_change<tmech::sequence<1, 4, 2, 3>>(  \
                                tmech::invf(tmech::abs(Anew),                  \
                                            tmech::sequence<1, 4, 2, 3>())),   \
                            tmech::abs(A)),                                    \
                        II, eps));                                             \
  }

// =============================================================================
// Issue #14: partial-pivoted LU robustness tests.
// All three FAIL on the current non-pivoted Doolittle LU and PASS after the
// partial-pivoting fix.
// =============================================================================

// Anisotropic 6×6 Voigt: a Minor-symmetric but Major-asymmetric rank-4
// tensor (e.g. non-associative plasticity / anisotropic damage tangent).
// The existing inv_function_4 only covers MinorMajor-sym inputs.
#define inv_anisotropic_voigt_4(ValueType, Dim)                                \
  TEST(gtest, inv_anisotropic_voigt_4_##ValueType##_##Dim##_) {                \
    const auto I{tmech::eye<ValueType, Dim, 2>()};                             \
    const auto IIsym{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * 0.5};     \
    ValueType mu{200}, lambda{600};                                            \
    tmech::tensor<ValueType, Dim, 4> A_iso =                                   \
        2 * mu * IIsym + lambda * tmech::otimes(I, I);                         \
    /* Non-associative-style perturbation: outer(g, f) with g != f. */         \
    tmech::tensor<ValueType, Dim, 2> g, f;                                     \
    if constexpr (Dim == 3) {                                                  \
      g(0, 0) = static_cast<ValueType>(1);                                     \
      g(1, 1) = static_cast<ValueType>(0.5);                                   \
      g(2, 2) = static_cast<ValueType>(0.3);                                   \
      g(0, 1) = g(1, 0) = static_cast<ValueType>(0.2);                         \
      g(0, 2) = g(2, 0) = static_cast<ValueType>(0.1);                         \
      f(0, 0) = static_cast<ValueType>(0.3);                                   \
      f(1, 1) = static_cast<ValueType>(1);                                     \
      f(2, 2) = static_cast<ValueType>(0.5);                                   \
      f(0, 2) = f(2, 0) = static_cast<ValueType>(0.2);                         \
      f(1, 2) = f(2, 1) = static_cast<ValueType>(0.1);                         \
    } else {                                                                   \
      g(0, 0) = static_cast<ValueType>(1);                                     \
      g(1, 1) = static_cast<ValueType>(0.5);                                   \
      g(0, 1) = g(1, 0) = static_cast<ValueType>(0.2);                         \
      f(0, 0) = static_cast<ValueType>(0.3);                                   \
      f(1, 1) = static_cast<ValueType>(1);                                     \
      f(0, 1) = f(1, 0) = static_cast<ValueType>(0);                           \
    }                                                                          \
    tmech::tensor<ValueType, Dim, 4> A =                                       \
        A_iso + static_cast<ValueType>(0.5) * tmech::otimes(g, f);             \
    /* Minor-project to enforce both pair symmetries to machine prec. */       \
    A = 0.25 * (A + tmech::basis_change<tmech::sequence<2, 1, 3, 4>>(A) +      \
                tmech::basis_change<tmech::sequence<1, 2, 4, 3>>(A) +          \
                tmech::basis_change<tmech::sequence<2, 1, 4, 3>>(A));          \
    /* With the correct natural Voigt packing (no implicit major-       \
     * transpose) plus partial-pivoted LU, the dcontract residual is    \
     * machine precision for Minor-only Major-asymmetric inputs. */     \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 1e-5 : 1e-13)};                     \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                      \
                  tmech::dcontract(tmech::inv(A), A), IIsym, eps));            \
  }

// Pivoting-required 6×6: a deliberately constructed input where the
// (0,0) Voigt entry is small while off-diagonal coupling is large. A
// non-pivoted Doolittle LU divides by a tiny pivot first and amplifies
// FP error; partial pivoting selects the largest |__A[k,0]| pivot.
#define inv_pivoting_required_4(ValueType, Dim)                                \
  TEST(gtest, inv_pivoting_required_4_##ValueType##_##Dim##_) {                \
    const auto I{tmech::eye<ValueType, Dim, 2>()};                             \
    const auto IIsym{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * 0.5};     \
    /* Construct a Minor-Major-sym rank-4 with O(1)-entry Voigt matrix       \
     * but a deliberately tiny (0,0,0,0) entry. The base 100·IIsym +         \
     * 50·I⊗I gives a Voigt 6×6 with diagonal ~150 and off-pair             \
     * entries 50. Subtracting (150 - ε) at (0,0,0,0) only drops the         \
     * single Voigt[0,0] to ε, leaving a dense O(50) row 0 in Voigt.         \
     * Without partial pivoting the LU multiplier on row k is                \
     * Voigt[k,0]/ε ≈ 5e10, and the (1,1) Schur entry computes               \
     * 150 - 5e10·50 ≈ -2.5e12. The +150 itself is preserved at this        \
     * magnitude in double, but subsequent Schur cancellations across       \
     * multiple elimination steps compound roundoff, ending at ~1e-3         \
     * error in the inverse. With pivoting, row 1 (Voigt[1,0]=50) is        \
     * swapped in first and the multiplier collapses to 50/50 = 1,          \
     * restoring machine-precision accuracy. */                              \
    tmech::tensor<ValueType, Dim, 4> A =                                       \
        static_cast<ValueType>(100) * IIsym +                                  \
        static_cast<ValueType>(50) * tmech::otimes(I, I);                      \
    /* outer(e00, e00) is nonzero only at (0,0,0,0). Explicit zero       \
     * init guards against future changes to tensor<>'s default ctor. */ \
    tmech::tensor<ValueType, Dim, 2> e00;                                      \
    for (size_t i = 0; i < Dim; ++i)                                           \
      for (size_t j = 0; j < Dim; ++j)                                         \
        e00(i, j) = static_cast<ValueType>(0);                                 \
    e00(0, 0) = static_cast<ValueType>(1);                                     \
    /* Voigt[0,0] = A(0,0,0,0) = 100·IIsym(0,0,0,0) + 50·δ_00·δ_00 = 150.    \
     * Adjust so A(0,0,0,0) becomes ε without touching other entries.       \
     * (outer(e00, e00) is nonzero only at (0,0,0,0).) */                    \
    const ValueType eps_pivot{static_cast<ValueType>(                          \
        std::is_same_v<ValueType, float> ? 1e-4 : 1e-9)};                      \
    A = A + (eps_pivot - static_cast<ValueType>(150)) *                        \
                tmech::otimes(e00, e00);                                       \
    /* Empirical residuals on this matrix:                                    \
     *   double 3D:  1.1e-16 (pivoted) vs 4.4e-7  (unpivoted)                 \
     *   double 2D:  0       (pivoted) vs 1.3e-6  (unpivoted)                 \
     *   float  3D:  6.0e-8  (pivoted) vs 4.5e-3  (unpivoted)                 \
     *   float  2D:  2.3e-13 (pivoted) vs 1.3e-2  (unpivoted)                 \
     * Tolerance is chosen between with/without pivoting so reverting         \
     * the pivoting fix is caught. */                                         \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 1e-4 : 1e-10)};                     \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                      \
                  tmech::dcontract(tmech::inv(A), A), IIsym, eps));            \
  }

// Anisotropic rank-2: matrix with small (0,0) and large off-diagonals.
// Note: rank-2 inv uses the closed-form Cramer formulas (invert_2_2 /
// invert_3_3) — NOT lu_detail — so this test does not exercise the
// partial-pivoting code path. Kept as a sanity check that the direct
// inverters handle small leading entries correctly.
#define inv_anisotropic_2(ValueType, Dim)                                      \
  TEST(gtest, inv_anisotropic_2_##ValueType##_##Dim##_) {                      \
    tmech::tensor<ValueType, Dim, 2> A;                                        \
    if constexpr (Dim == 3) {                                                  \
      A(0, 0) = static_cast<ValueType>(1e-3);                                  \
      A(0, 1) = static_cast<ValueType>(100);                                   \
      A(0, 2) = static_cast<ValueType>(50);                                    \
      A(1, 0) = static_cast<ValueType>(200);                                   \
      A(1, 1) = static_cast<ValueType>(1);                                     \
      A(1, 2) = static_cast<ValueType>(-30);                                   \
      A(2, 0) = static_cast<ValueType>(75);                                    \
      A(2, 1) = static_cast<ValueType>(20);                                    \
      A(2, 2) = static_cast<ValueType>(0.5);                                   \
    } else {                                                                   \
      A(0, 0) = static_cast<ValueType>(1e-3);                                  \
      A(0, 1) = static_cast<ValueType>(100);                                   \
      A(1, 0) = static_cast<ValueType>(200);                                   \
      A(1, 1) = static_cast<ValueType>(1);                                     \
    }                                                                          \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 5e-3 : 5e-5)};                      \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                      \
                  tmech::inv(A) * A,                                           \
                  tmech::eye<ValueType, Dim, 2>(), eps));                      \
  }

// Build the Minor-only Major-asymmetric rank-4 used by the
// non-default-Voigt lock-in tests below. Factored out so each
// mapping test can re-use the same A and the same IIsym.
#define BUILD_ANISOTROPIC_MAJOR_ASYM_A(ValueType, Dim)                         \
    const auto I{tmech::eye<ValueType, Dim, 2>()};                             \
    const auto IIsym{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * 0.5};     \
    ValueType mu{200}, lambda{600};                                            \
    tmech::tensor<ValueType, Dim, 4> A_iso =                                   \
        2 * mu * IIsym + lambda * tmech::otimes(I, I);                         \
    tmech::tensor<ValueType, Dim, 2> g, f;                                     \
    if constexpr (Dim == 3) {                                                  \
      g(0, 0) = static_cast<ValueType>(1);                                     \
      g(1, 1) = static_cast<ValueType>(0.5);                                   \
      g(2, 2) = static_cast<ValueType>(0.3);                                   \
      g(0, 1) = g(1, 0) = static_cast<ValueType>(0.2);                         \
      g(0, 2) = g(2, 0) = static_cast<ValueType>(0.1);                         \
      f(0, 0) = static_cast<ValueType>(0.3);                                   \
      f(1, 1) = static_cast<ValueType>(1);                                     \
      f(2, 2) = static_cast<ValueType>(0.5);                                   \
      f(0, 2) = f(2, 0) = static_cast<ValueType>(0.2);                         \
      f(1, 2) = f(2, 1) = static_cast<ValueType>(0.1);                         \
    } else {                                                                   \
      g(0, 0) = static_cast<ValueType>(1);                                     \
      g(1, 1) = static_cast<ValueType>(0.5);                                   \
      g(0, 1) = g(1, 0) = static_cast<ValueType>(0.2);                         \
      f(0, 0) = static_cast<ValueType>(0.3);                                   \
      f(1, 1) = static_cast<ValueType>(1);                                     \
      f(0, 1) = f(1, 0) = static_cast<ValueType>(0);                           \
    }                                                                          \
    tmech::tensor<ValueType, Dim, 4> A =                                       \
        A_iso + static_cast<ValueType>(0.5) * tmech::otimes(g, f);             \
    /* Minor-project to enforce both pair symmetries; Major-asymmetric    \
     * because outer(g, f) with g != f breaks (1,2)↔(3,4) swap. */        \
    A = 0.25 * (A + tmech::basis_change<tmech::sequence<2, 1, 3, 4>>(A) +      \
                tmech::basis_change<tmech::sequence<1, 2, 4, 3>>(A) +          \
                tmech::basis_change<tmech::sequence<2, 1, 4, 3>>(A));

// Ground-truth lock-in for inv with non-default Voigt mappings on a
// Major-asymmetric Minor-only rank-4. For each mapping we construct
// Anew = basis_change<PermFwd>(A) where PermFwd is the inverse of
// merged_seq = SeqL ++ SeqR. Then:
//   S = basis_change<PermInv>(inv(Anew, SeqL, SeqR))   // PermInv = merged_seq
//   dcontract(S, A) must equal IIsym at machine precision.
//
// This is a ground-truth check — no comparison to another inv() path,
// so a bug that breaks both default and custom paths the same way is
// still caught here as a dcontract-identity violation.
//
// On the pre-convert-fix code (which packs the major-transpose M(k,l,i,j)
// in the natural Voigt slot), S ends up as the major-transpose of
// inv(A) and the dcontract residual is ~1e-3 on these inputs — fails.
//
// Three mappings cover three conjugacy classes of S_4 on the index
// quartet:
//   <1,4,2,3>  3-cycle      (2 3 4)
//   <1,3,2,4>  transposition (2 3)         [self-inverse]
//   <2,3,4,1>  4-cycle      (1 2 3 4)

#define inv_voigt_map_1423_anisotropic_4(ValueType, Dim)                       \
  TEST(gtest, inv_voigt_map_1423_anisotropic_4_##ValueType##_##Dim##_) {       \
    BUILD_ANISOTROPIC_MAJOR_ASYM_A(ValueType, Dim)                             \
    using PermFwd = tmech::sequence<1, 3, 4, 2>;                               \
    using PermInv = tmech::sequence<1, 4, 2, 3>;                               \
    tmech::tensor<ValueType, Dim, 4> Anew = tmech::basis_change<PermFwd>(A);   \
    using SeqL = tmech::sequence<1, 4>;                                        \
    using SeqR = tmech::sequence<2, 3>;                                        \
    tmech::tensor<ValueType, Dim, 4> S_custom =                                \
        tmech::inv(Anew, SeqL(), SeqR());                                      \
    tmech::tensor<ValueType, Dim, 4> S_unpermuted =                            \
        tmech::basis_change<PermInv>(S_custom);                                \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 1e-5 : 1e-13)};                     \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                \
                        tmech::dcontract(S_unpermuted, A), IIsym, eps));       \
  }

#define inv_voigt_map_1324_anisotropic_4(ValueType, Dim)                       \
  TEST(gtest, inv_voigt_map_1324_anisotropic_4_##ValueType##_##Dim##_) {       \
    BUILD_ANISOTROPIC_MAJOR_ASYM_A(ValueType, Dim)                             \
    using Perm = tmech::sequence<1, 3, 2, 4>;                                  \
    tmech::tensor<ValueType, Dim, 4> Anew = tmech::basis_change<Perm>(A);      \
    using SeqL = tmech::sequence<1, 3>;                                        \
    using SeqR = tmech::sequence<2, 4>;                                        \
    tmech::tensor<ValueType, Dim, 4> S_custom =                                \
        tmech::inv(Anew, SeqL(), SeqR());                                      \
    tmech::tensor<ValueType, Dim, 4> S_unpermuted =                            \
        tmech::basis_change<Perm>(S_custom);                                   \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 1e-5 : 1e-13)};                     \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                \
                        tmech::dcontract(S_unpermuted, A), IIsym, eps));       \
  }

#define inv_voigt_map_2341_anisotropic_4(ValueType, Dim)                       \
  TEST(gtest, inv_voigt_map_2341_anisotropic_4_##ValueType##_##Dim##_) {       \
    BUILD_ANISOTROPIC_MAJOR_ASYM_A(ValueType, Dim)                             \
    using PermFwd = tmech::sequence<4, 1, 2, 3>;                               \
    using PermInv = tmech::sequence<2, 3, 4, 1>;                               \
    tmech::tensor<ValueType, Dim, 4> Anew = tmech::basis_change<PermFwd>(A);   \
    using SeqL = tmech::sequence<2, 3>;                                        \
    using SeqR = tmech::sequence<4, 1>;                                        \
    tmech::tensor<ValueType, Dim, 4> S_custom =                                \
        tmech::inv(Anew, SeqL(), SeqR());                                      \
    tmech::tensor<ValueType, Dim, 4> S_unpermuted =                            \
        tmech::basis_change<PermInv>(S_custom);                                \
    constexpr ValueType eps{static_cast<ValueType>(                            \
        std::is_same_v<ValueType, float> ? 1e-5 : 1e-13)};                     \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                \
                        tmech::dcontract(S_unpermuted, A), IIsym, eps));       \
  }

// abs function
#define absFunction(ValueType, Dim, Rank)                                      \
  TEST(gtest, absFunc_##ValueType##_##Dim##_##Rank) {                          \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(-10));                                       \
    b.fill(static_cast<ValueType>(10));                                        \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::abs(a), b, 5e-6));              \
  }
#define absFunctionEvaluate(ValueType, Dim, Rank)                              \
  TEST(gtest, absFuncEvaluate_##ValueType##_##Dim##_##Rank) {                  \
    tmech::tensor<ValueType, Dim, Rank> a, b;                                  \
    a.fill(static_cast<ValueType>(-10));                                       \
    b.fill(static_cast<ValueType>(10));                                        \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::abs(a + a), (b + b), 5e-6));    \
  }

// adjoint function — STABILIZED: fixed matrix
#define adjFunction(ValueType, Dim)                                            \
  TEST(gtest, adjFunc_##ValueType##_##Dim) {                                   \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::adj(a),                         \
                                        tmech::det(a) * tmech::inv(a), 5e-5)); \
  }

#define adjFunctionEvaluate(ValueType, Dim)                                    \
  TEST(gtest, adjFuncEvaluate_##ValueType##_##Dim) {                           \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::adj(a + a),                     \
                                        tmech::det(a + a) * tmech::inv(a + a), \
                                        5e-5));                                \
  }

// cofactor function — STABILIZED: fixed matrix
#define cofFunction(ValueType, Dim)                                            \
  TEST(gtest, cofFunc_##ValueType##_##Dim) {                                   \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::cof(a),                         \
                                        tmech::trans(tmech::adj(a)), 5e-5));   \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::cof(tmech::abs(a)),                             \
                        tmech::trans(tmech::adj(tmech::abs(a))), 5e-5));       \
  }

#define cofFunctionEvaluate(ValueType, Dim)                                    \
  TEST(gtest, cofFuncEvaluate_##ValueType##_##Dim) {                           \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::cof(a + a),                           \
                                  tmech::trans(tmech::adj(a + a)), 5e-5));     \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::cof(tmech::abs(a + a)),                         \
                        tmech::trans(tmech::adj(tmech::abs(a + a))), 5e-5));   \
  }

// basis change second order — safe with randn (no inversion)
#define basisChange2(ValueType, Dim)                                           \
  TEST(gtest, basisChange2_##ValueType##_##Dim) {                              \
    using Seq = tmech::sequence<2, 1>;                                         \
    tmech::tensor<ValueType, Dim, 2> a, b;                                     \
    a = tmech::randn<ValueType, Dim, 2>();                                     \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        b(j, i) = a(i, j);                                                     \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::basis_change<Seq>(a), b, 5e-6));      \
  }
#define basisChangeEvaluate2(ValueType, Dim)                                   \
  TEST(gtest, basisChangeEvaluate2_##ValueType##_##Dim) {                      \
    using Seq = tmech::sequence<2, 1>;                                         \
    tmech::tensor<ValueType, Dim, 2> a, b;                                     \
    a = tmech::randn<ValueType, Dim, 2>();                                     \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        b(j, i) = static_cast<ValueType>(2.0) * a(i, j);                       \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::basis_change<Seq>(a + a), b, 5e-6));  \
  }

// basis change fourth order — safe with randn
#define basisChange4(ValueType, Dim)                                           \
  TEST(gtest, basisChange4_##ValueType##_##Dim) {                              \
    using Seq = tmech::sequence<2, 1, 4, 3>;                                   \
    tmech::tensor<ValueType, Dim, 4> a, b;                                     \
    a = tmech::randn<ValueType, Dim, 4>();                                     \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            b(i, j, k, l) = a(j, i, l, k);                                     \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::basis_change<Seq>(a), b, 5e-6));      \
  }
#define basisChangeEvaluate4(ValueType, Dim)                                   \
  TEST(gtest, basisChangeEvaluate4_##ValueType##_##Dim) {                      \
    using Seq = tmech::sequence<2, 1, 4, 3>;                                   \
    tmech::tensor<ValueType, Dim, 4> a, b;                                     \
    a = tmech::randn<ValueType, Dim, 4>();                                     \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            b(i, j, k, l) = static_cast<ValueType>(2.0) * a(j, i, l, k);       \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::basis_change<Seq>(a + a), b, 5e-6));  \
  }

// inner product test — safe with randn (uses abs, no inversion)
#define inner_product2(ValueType, Dim)                                         \
  TEST(gtest, inner_product2_##ValueType##_##Dim) {                            \
    using SeqL = tmech::sequence<2>;                                           \
    using SeqR = tmech::sequence<1>;                                           \
    tmech::tensor<ValueType, Dim, 2> a, b, c;                                  \
    a = tmech::abs(tmech::randn<ValueType, Dim, 2>());                         \
    b = tmech::abs(tmech::randn<ValueType, Dim, 2>());                         \
    c.fill(0);                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          c(i, j) += a(i, k) * b(k, j);                                        \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    constexpr double tol = test_tol_v<ValueType>;                               \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqL, SeqR>(a, b), c, tol));      \
    c.fill(0);                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          c(i, j) += a(k, i) * b(j, k);                                        \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqR, SeqL>(a, b), c, tol));      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqR, SeqL>(tmech::abs(a), b), c, \
                        tol));                                                 \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqR, SeqL>(a, tmech::abs(b)), c, \
                        tol));                                                 \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::inner_product<SeqR, SeqL>(      \
                                            tmech::abs(a), tmech::abs(b)),     \
                                        c, tol));                              \
  }

#define inner_product4(ValueType, Dim)                                         \
  TEST(gtest, inner_product4_##ValueType##_##Dim) {                            \
    using SeqL = tmech::sequence<3, 4>;                                        \
    using SeqR = tmech::sequence<1, 2>;                                        \
    constexpr double tol = test_tol_v<ValueType>;                               \
    tmech::tensor<ValueType, Dim, 4> a, b, c;                                  \
    a = tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    b = tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    c.fill(0);                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            for (std::size_t m{0}; m < Dim; ++m) {                             \
              for (std::size_t n{0}; n < Dim; ++n) {                           \
                c(i, j, k, l) += a(i, j, m, n) * b(m, n, k, l);                \
              }                                                                \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqL, SeqR>(a, b), c, tol));      \
    c.fill(0);                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            for (std::size_t m{0}; m < Dim; ++m) {                             \
              for (std::size_t n{0}; n < Dim; ++n) {                           \
                c(i, j, k, l) += a(m, n, i, j) * b(k, l, m, n);                \
              }                                                                \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqR, SeqL>(a, b), c, tol));      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqR, SeqL>(tmech::abs(a), b), c, \
                        tol));                                                 \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::inner_product<SeqR, SeqL>(a, tmech::abs(b)), c, \
                        tol));                                                 \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::inner_product<SeqR, SeqL>(      \
                                            tmech::abs(a), tmech::abs(b)),     \
                                        c, tol));                              \
  }

// Regression: inner_product must give identical results for lazy
// expression-template operands and materialised tensors. A non-exhaustive
// constexpr dispatch in inner_product_wrapper::evaluate_imp used to skip the
// contraction entirely and return a zero-initialised result when one operand
// needed a basis change and the other was a lazy (no-raw_data) expression.
#define inner_product_lazy(ValueType, Dim)                                     \
  TEST(gtest, inner_product_lazy_##ValueType##_##Dim) {                        \
    constexpr double tol = test_tol_v<ValueType>;                             \
    const ValueType one(1);                                                    \
    tmech::tensor<ValueType, Dim, 2> F =                                       \
        tmech::abs(tmech::randn<ValueType, Dim, 2>());                         \
    tmech::tensor<ValueType, Dim, 4> G =                                       \
        tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    /* LHS needs a basis change, RHS does not: lazy RHS was the broken case */ \
    {                                                                          \
      using L = tmech::sequence<1>;                                            \
      using R = tmech::sequence<1>;                                            \
      tmech::tensor<ValueType, Dim, 4> ref = tmech::inner_product<L, R>(F, G); \
      EXPECT_EQ(true, almost_equal_tensor_scaled(                                     \
                          tmech::inner_product<L, R>(F, one * G), ref, tol));  \
      EXPECT_EQ(true, almost_equal_tensor_scaled(                                     \
                          tmech::inner_product<L, R>(one * F, G), ref, tol));  \
      EXPECT_EQ(true, almost_equal_tensor_scaled(                                     \
                    tmech::inner_product<L, R>(one * F, one * G), ref, tol));  \
    }                                                                          \
    /* RHS needs a basis change, LHS does not: lazy LHS was the broken case */ \
    {                                                                          \
      using L = tmech::sequence<2>;                                            \
      using R = tmech::sequence<2>;                                            \
      tmech::tensor<ValueType, Dim, 4> ref = tmech::inner_product<L, R>(F, G); \
      EXPECT_EQ(true, almost_equal_tensor_scaled(                                     \
                          tmech::inner_product<L, R>(one * F, G), ref, tol));  \
      EXPECT_EQ(true, almost_equal_tensor_scaled(                                     \
                          tmech::inner_product<L, R>(F, one * G), ref, tol));  \
    }                                                                          \
  }

template <typename TensorA, typename TensorB>
inline bool same_values(TensorA const &a, TensorB const &b) {
  return std::equal(a.raw_data(), a.raw_data() + a.size(), b.raw_data());
}

// A contraction read element-wise (+=, -=, inside an expression) gives exactly
// the sum with the contraction evaluated on its own, also when the target is
// one of the operands.
#define contraction_in_place(ValueType, Dim)                                   \
  TEST(gtest, contraction_in_place_##ValueType##_##Dim) {                      \
    using T2 = tmech::tensor<ValueType, Dim, 2>;                               \
    using T4 = tmech::tensor<ValueType, Dim, 4>;                               \
    const T4 A = tmech::randn<ValueType, Dim, 4>();                            \
    const T4 B = tmech::randn<ValueType, Dim, 4>();                            \
    const T2 b = tmech::randn<ValueType, Dim, 2>();                            \
    {                                                                          \
      const T4 p = tmech::dcontract(A, B);                                     \
      T4 o = A;                                                                \
      o += tmech::dcontract(o, B);                                             \
      EXPECT_TRUE(same_values(o, T4(A + p)));                                  \
      o = B;                                                                   \
      o -= tmech::dcontract(A, o);                                             \
      EXPECT_TRUE(same_values(o, T4(B - p)));                                  \
      o = A;                                                                   \
      o = o + tmech::dcontract(o, B) * ValueType(2);                           \
      EXPECT_TRUE(same_values(o, T4(A + p * ValueType(2))));                   \
    }                                                                          \
    {                                                                          \
      const T2 p = tmech::dcontract(A, tmech::dcontract(B, b));               \
      T2 o = b;                                                                \
      o += tmech::dcontract(A, tmech::dcontract(B, o));                       \
      EXPECT_TRUE(same_values(o, T2(b + p)));                                  \
      o = b;                                                                   \
      o = tmech::eval(tmech::dcontract(A, o));                                 \
      EXPECT_TRUE(same_values(o, T2(tmech::dcontract(A, b))));                 \
    }                                                                          \
  }

template <typename Expression>
struct contracts_outer_product : std::false_type {};

template <typename LHS, typename RHS, typename SeqL, typename SeqR>
struct contracts_outer_product<tmech::detail::inner_product_wrapper<LHS, RHS, SeqL, SeqR>>
    : std::bool_constant<tmech::detail::outer_product_contraction<
          std::decay_t<LHS>, std::decay_t<RHS>, SeqL, SeqR>::value> {};

template <typename Expression>
constexpr bool contracts_outer_product_v =
    contracts_outer_product<std::decay_t<Expression>>::value;

// gemm_wrapper with one inner index, (Rows x 1)(1 x Cols), is the outer product of a
// column and a row: every one of the Rows*Cols entries is written.
template <typename LHS, typename RHS, typename Result, std::size_t Rows, std::size_t Cols>
void check_gemm_column_times_row() {
  std::array<LHS, Rows> lhs;
  std::array<RHS, Cols> rhs;
  std::array<Result, Rows * Cols> result;
  for (std::size_t i{0}; i < Rows; ++i) lhs[i] = LHS(0.5) * static_cast<LHS>(i + 1);
  for (std::size_t j{0}; j < Cols; ++j) rhs[j] = static_cast<RHS>(j) - RHS(1.25);
  result.fill(Result(-7));
  tmech::detail::gemm_wrapper<LHS, RHS, Result, Rows, 1, 1, Cols>::evaluate(
      lhs.data(), rhs.data(), result.data());
  for (std::size_t i{0}; i < Rows; ++i)
    for (std::size_t j{0}; j < Cols; ++j)
      EXPECT_EQ(result[i * Cols + j], Result(lhs[i] * rhs[j]))
          << Rows << "x1 * 1x" << Cols << " at (" << i << "," << j << ")";
}

TEST(gtest, gemm_wrapper_column_times_row) {
  check_gemm_column_times_row<double, double, double, 9, 9>();
  check_gemm_column_times_row<double, double, double, 3, 3>();
  check_gemm_column_times_row<double, double, double, 1, 4>();
  check_gemm_column_times_row<double, double, double, 5, 2>();
  check_gemm_column_times_row<double, double, double, 2, 7>();
  check_gemm_column_times_row<float, float, float, 9, 9>();
  check_gemm_column_times_row<float, float, float, 3, 5>();
  check_gemm_column_times_row<float, double, double, 4, 3>();
}

// A double contraction with otimes, otimesu or otimesl skips the rank-4 tensor; it
// matches the contraction with the evaluated outer product, also for lazy operands,
// in +=, -= and inside expressions, and when the target is one of the operands.
#define contraction_outer_product(ValueType, Dim, Tol)                         \
  TEST(gtest, contraction_outer_product_##ValueType##_##Dim) {                 \
    using T2 = tmech::tensor<ValueType, Dim, 2>;                               \
    using T4 = tmech::tensor<ValueType, Dim, 4>;                               \
    const T2 a = tmech::randn<ValueType, Dim, 2>();                            \
    const T2 b = tmech::randn<ValueType, Dim, 2>();                            \
    const T2 E = tmech::randn<ValueType, Dim, 2>();                            \
    const T4 C = tmech::randn<ValueType, Dim, 4>();                            \
    const T4 X1 = tmech::otimes(a, b);                                         \
    const T4 X2 = tmech::otimesu(a, b);                                        \
    const T4 X3 = tmech::otimesl(a, b);                                        \
    const auto near = [](auto const &x, auto const &y) {                       \
      return almost_equal_tensor_scaled(x, y, Tol, 0.0);                       \
    };                                                                         \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      tmech::otimes(a, b), E))>);                              \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      tmech::otimesu(a, b), E))>);                             \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      tmech::otimesl(a, b), E))>);                             \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      E, tmech::otimes(a, b)))>);                              \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      E, tmech::otimesu(a, b)))>);                             \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      E, tmech::otimesl(a, b)))>);                             \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      tmech::otimes(a, b), C))>);                              \
    static_assert(contracts_outer_product_v<decltype(tmech::dcontract(         \
                      C, tmech::otimes(a, b)))>);                              \
    static_assert(!contracts_outer_product_v<decltype(tmech::dcontract(        \
                      C, tmech::otimesu(a, b)))>);                             \
    static_assert(!contracts_outer_product_v<decltype(tmech::dcontract(X1, E))>); \
    {                                                                          \
      /* other sequence pairs and outer products keep the general path */      \
      using S12 = tmech::sequence<1, 2>;                                       \
      using S21 = tmech::sequence<2, 1>;                                       \
      using S34 = tmech::sequence<3, 4>;                                       \
      using S43 = tmech::sequence<4, 3>;                                       \
      const auto Y = tmech::outer_product<S21, S34>(a, b);                     \
      const tmech::tensor<ValueType, Dim, 3> c3 =                              \
          tmech::randn<ValueType, Dim, 3>();                                   \
      const tmech::tensor<ValueType, Dim, 1> c1 =                              \
          tmech::randn<ValueType, Dim, 1>();                                   \
      static_assert(!contracts_outer_product_v<decltype(                       \
                        tmech::inner_product<S43, S12>(tmech::otimes(a, b), E))>); \
      static_assert(!contracts_outer_product_v<decltype(                       \
                        tmech::inner_product<S34, S21>(tmech::otimesu(a, b), E))>); \
      static_assert(!contracts_outer_product_v<decltype(                       \
                        tmech::inner_product<S12, S12>(tmech::otimes(a, b), E))>); \
      static_assert(!contracts_outer_product_v<decltype(tmech::dcontract(Y, E))>); \
      static_assert(!contracts_outer_product_v<decltype(                       \
                        tmech::dcontract(tmech::otimes(c3, c1), E))>);         \
      static_assert(contracts_outer_product_v<decltype(                        \
                        tmech::dcontract(tmech::otimes(a, b), E + E))>);       \
      EXPECT_TRUE(near(T2(tmech::inner_product<S43, S12>(tmech::otimes(a, b), E)), \
                       T2(tmech::inner_product<S43, S12>(X1, E))));            \
      EXPECT_TRUE(near(T2(tmech::dcontract(Y, E)), T2(tmech::dcontract(T4(Y), E)))); \
      EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimes(c3, c1), E)),         \
                       T2(tmech::dcontract(T4(tmech::otimes(c3, c1)), E))));   \
    }                                                                          \
    EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimes(a, b), E)),             \
                     T2(tmech::dcontract(X1, E))));                            \
    EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimesu(a, b), E)),            \
                     T2(tmech::dcontract(X2, E))));                            \
    EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimesl(a, b), E)),            \
                     T2(tmech::dcontract(X3, E))));                            \
    EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimesu(a, b), E)),            \
                     T2(a * E * tmech::trans(b))));                            \
    EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimesl(a, b), E)),            \
                     T2(a * tmech::trans(E) * tmech::trans(b))));              \
    EXPECT_TRUE(near(T2(tmech::dcontract(E, tmech::otimes(a, b))),             \
                     T2(tmech::dcontract(E, X1))));                            \
    EXPECT_TRUE(near(T2(tmech::dcontract(E, tmech::otimesu(a, b))),            \
                     T2(tmech::dcontract(E, X2))));                            \
    EXPECT_TRUE(near(T2(tmech::dcontract(E, tmech::otimesl(a, b))),            \
                     T2(tmech::dcontract(E, X3))));                            \
    EXPECT_TRUE(near(T4(tmech::dcontract(tmech::otimes(a, b), C)),             \
                     T4(tmech::dcontract(X1, C))));                            \
    EXPECT_TRUE(near(T4(tmech::dcontract(C, tmech::otimes(a, b))),             \
                     T4(tmech::dcontract(C, X1))));                            \
    EXPECT_TRUE(near(T4(tmech::dcontract(C, tmech::otimesu(a, b))),            \
                     T4(tmech::dcontract(C, X2))));                            \
    {                                                                          \
      const T2 f = a + b;                                                      \
      const T2 g = ValueType(2) * b;                                           \
      const T2 h = E - a;                                                      \
      EXPECT_TRUE(near(T2(tmech::dcontract(tmech::otimesu(a + b, ValueType(2) * b), E - a)), \
                       T2(tmech::dcontract(T4(tmech::otimesu(f, g)), h))));    \
      EXPECT_TRUE(near(T2(tmech::dcontract(E - a, tmech::otimesl(a + b, ValueType(2) * b))), \
                       T2(tmech::dcontract(h, T4(tmech::otimesl(f, g))))));    \
      EXPECT_TRUE(near(T4(tmech::dcontract(tmech::otimes(a + b, g), C + C)),   \
                       T4(tmech::dcontract(T4(tmech::otimes(f, g)), T4(C + C))))); \
      const auto X = tmech::otimesl(a, b);                                     \
      EXPECT_TRUE(near(T2(E + tmech::dcontract(E, X)),                         \
                       T2(E + tmech::dcontract(E, X3))));                      \
    }                                                                          \
    {                                                                          \
      T2 o = E;                                                                \
      o += tmech::dcontract(tmech::otimesu(a, b), o);                          \
      EXPECT_TRUE(near(o, T2(E + T2(tmech::dcontract(X2, E)))));               \
      o = E;                                                                   \
      o -= tmech::dcontract(o, tmech::otimes(a, b));                           \
      EXPECT_TRUE(near(o, T2(E - T2(tmech::dcontract(E, X1)))));               \
      o = a;                                                                   \
      o = tmech::dcontract(tmech::otimesu(o, b), E);                           \
      EXPECT_TRUE(near(o, T2(tmech::dcontract(X2, E))));                       \
      o = E;                                                                   \
      o = tmech::eval(tmech::dcontract(tmech::otimesl(a, b), o));              \
      EXPECT_TRUE(near(o, T2(tmech::dcontract(X3, E))));                       \
      T4 p = C;                                                                \
      p -= tmech::dcontract(tmech::otimes(a, b), p);                           \
      EXPECT_TRUE(near(p, T4(C - T4(tmech::dcontract(X1, C)))));               \
      p = C;                                                                   \
      p = tmech::eval(tmech::dcontract(p, tmech::otimes(a, b)));               \
      EXPECT_TRUE(near(p, T4(tmech::dcontract(C, X1))));                       \
      p = C;                                                                   \
      p = tmech::dcontract(tmech::otimes(a, b), p);                            \
      EXPECT_TRUE(near(p, T4(tmech::dcontract(X1, C))));                       \
      p = C;                                                                   \
      p = tmech::dcontract(p, tmech::otimes(a, b));                            \
      EXPECT_TRUE(near(p, T4(tmech::dcontract(C, X1))));                       \
      /* the target as both a factor and the other operand */                 \
      const auto aliased = [&](auto const &f) {                                \
        T2 x = E;                                                              \
        x = f(x);                                                              \
        return x;                                                              \
      };                                                                       \
      EXPECT_TRUE(near(aliased([&](T2 const &x) { return tmech::dcontract(tmech::otimesu(x, b), x); }), \
                       T2(tmech::dcontract(T4(tmech::otimesu(E, b)), E))));    \
      EXPECT_TRUE(near(aliased([&](T2 const &x) { return tmech::dcontract(tmech::otimesl(a, x), x); }), \
                       T2(tmech::dcontract(T4(tmech::otimesl(a, E)), E))));    \
      EXPECT_TRUE(near(aliased([&](T2 const &x) { return tmech::dcontract(x, tmech::otimesu(x, b)); }), \
                       T2(tmech::dcontract(E, T4(tmech::otimesu(E, b))))));    \
      EXPECT_TRUE(near(aliased([&](T2 const &x) { return tmech::dcontract(x, tmech::otimesl(a, x)); }), \
                       T2(tmech::dcontract(E, T4(tmech::otimesl(a, E))))));    \
      EXPECT_TRUE(near(aliased([&](T2 const &x) { return tmech::dcontract(tmech::otimes(x, x), x); }), \
                       T2(tmech::dcontract(T4(tmech::otimes(E, E)), E))));     \
    }                                                                          \
    {                                                                          \
      /* lazy factors are held by value: the expression outlives them */       \
      const auto make = [&]() {                                                \
        return tmech::dcontract(tmech::otimesu(a + b, ValueType(2) * b), E - a); \
      };                                                                       \
      const auto make4 = [&]() {                                               \
        return tmech::dcontract(C + C, tmech::otimes(a + b, ValueType(2) * b)); \
      };                                                                       \
      const auto expr = make();                                                \
      const auto expr4 = make4();                                              \
      const T2 f = a + b;                                                      \
      const T2 g = ValueType(2) * b;                                           \
      EXPECT_TRUE(near(T2(expr), T2(tmech::dcontract(T4(tmech::otimesu(f, g)), T2(E - a))))); \
      EXPECT_TRUE(near(T4(expr4), T4(tmech::dcontract(T4(C + C), T4(tmech::otimes(f, g)))))); \
    }                                                                          \
  }

// Eager reference for A:B, by loops over evaluated operands (rank 4 or 2 each).
template <typename T, std::size_t Dim, std::size_t RankA, std::size_t RankB>
tmech::tensor<T, Dim, RankA + RankB - 4>
loop_dcontract(tmech::tensor<T, Dim, RankA> const &A,
               tmech::tensor<T, Dim, RankB> const &B) {
  constexpr std::size_t outer_a{RankA == 4 ? Dim * Dim : 1};
  constexpr std::size_t outer_b{RankB == 4 ? Dim * Dim : 1};
  tmech::tensor<T, Dim, RankA + RankB - 4> R;
  for (std::size_t i{0}; i < outer_a; ++i)
    for (std::size_t j{0}; j < outer_b; ++j) {
      T sum{0};
      for (std::size_t k{0}; k < Dim * Dim; ++k)
        sum += A.raw_data()[i * Dim * Dim + k] * B.raw_data()[k * outer_b + j];
      R.raw_data()[i * outer_b + j] = sum;
    }
  return R;
}

// A contraction with a lazy operand (rank 4 or 2) evaluates it once into a temporary;
// the values match the contraction of the evaluated operands, also in chains,
// +=, -= and when the target appears inside the lazy operand.
#define contraction_lazy_operand(ValueType, Dim, Tol)                          \
  TEST(gtest, contraction_lazy_operand_##ValueType##_##Dim) {                  \
    using T2 = tmech::tensor<ValueType, Dim, 2>;                               \
    using T4 = tmech::tensor<ValueType, Dim, 4>;                               \
    const tmech::eye<ValueType, Dim, 2> I;                                     \
    const T2 a = tmech::randn<ValueType, Dim, 2>();                            \
    const T2 E = tmech::randn<ValueType, Dim, 2>();                            \
    const T4 C = tmech::randn<ValueType, Dim, 4>();                            \
    const T4 D = tmech::randn<ValueType, Dim, 4>();                            \
    const auto near = [](auto const &x, auto const &y) {                       \
      return almost_equal_tensor_scaled(x, y, Tol, 0.0);                       \
    };                                                                         \
    const ValueType half{ValueType(1) / ValueType(2)};                         \
    const ValueType third{ValueType(1) / ValueType(3)};                        \
    const auto P = half * (tmech::otimesu(I, I) + tmech::otimesl(I, I)) -      \
                   third * tmech::otimes(I, I);                                \
    const T4 Ps = P;                                                           \
    const T4 S = C + D;                                                        \
    const T2 s = E + a;                                                        \
    const T4 PCP = loop_dcontract(loop_dcontract(Ps, C), Ps);                  \
    EXPECT_TRUE(near(T4(tmech::dcontract(tmech::dcontract(P, C), P)), PCP));   \
    EXPECT_TRUE(near(T4(tmech::dcontract(P, tmech::dcontract(C, P))), PCP));   \
    EXPECT_TRUE(near(T4(tmech::dcontract(P, C)), loop_dcontract(Ps, C)));      \
    EXPECT_TRUE(near(T4(tmech::dcontract(C, P)), loop_dcontract(C, Ps)));      \
    EXPECT_TRUE(near(T2(tmech::dcontract(P, E)), loop_dcontract(Ps, E)));      \
    EXPECT_TRUE(near(T2(tmech::dcontract(E, P)), loop_dcontract(E, Ps)));      \
    EXPECT_TRUE(near(T4(tmech::dcontract(C + D, C)), loop_dcontract(S, C)));   \
    EXPECT_TRUE(near(T4(tmech::dcontract(D, C + D)), loop_dcontract(D, S)));   \
    EXPECT_TRUE(near(T4(tmech::dcontract(C + D, C + D)), loop_dcontract(S, S))); \
    EXPECT_TRUE(near(T2(tmech::dcontract(C + D, E + a)), loop_dcontract(S, s))); \
    EXPECT_TRUE(near(T2(tmech::dcontract(E + a, C + D)), loop_dcontract(s, S))); \
    EXPECT_TRUE(near(T2(tmech::dcontract(C, tmech::dcontract(P, E))),          \
                     loop_dcontract(C, loop_dcontract(Ps, E))));               \
    {                                                                          \
      /* a sum past the unroll limit of 16 tree nodes */                       \
      const auto L = C + D + C + D + C + D + C + D + C;                        \
      const T4 Ls = L;                                                         \
      EXPECT_TRUE(near(T2(tmech::dcontract(L, E)), loop_dcontract(Ls, E)));    \
      EXPECT_TRUE(near(T4(tmech::dcontract(C, L)), loop_dcontract(C, Ls)));    \
      EXPECT_TRUE(near(T4(tmech::dcontract(L, tmech::dcontract(P, L))),        \
                       loop_dcontract(Ls, loop_dcontract(Ps, Ls))));           \
      /* past the limit and holding a contraction, on either side */          \
      const auto M = C + D + C + D + C + D + C + D + tmech::dcontract(C, D);   \
      const T4 Ms = M;                                                         \
      EXPECT_TRUE(near(T2(tmech::dcontract(M, E)), loop_dcontract(Ms, E)));    \
      EXPECT_TRUE(near(T4(tmech::dcontract(D, M)), loop_dcontract(D, Ms)));    \
    }                                                                          \
    EXPECT_TRUE(near(T2((E + a) * E), T2(s * E)));                             \
    EXPECT_TRUE(near(T2(E * (E + a)), T2(E * s)));                             \
    {                                                                          \
      /* a lazy operand that holds a contraction, and a scaled transpose */    \
      const T4 CD = loop_dcontract(C, D);                                      \
      EXPECT_TRUE(near(T4(tmech::dcontract(C + tmech::dcontract(C, D), D)),    \
                       loop_dcontract(T4(C + CD), D)));                        \
      EXPECT_TRUE(near(T2(tmech::dcontract(ValueType(2) * tmech::trans(C), E)), \
                       loop_dcontract(T4(ValueType(2) * tmech::trans(C)), E))); \
    }                                                                          \
    {                                                                          \
      /* the target inside a lazy operand */                                   \
      T4 p = C;                                                                \
      p = tmech::dcontract(p + D, C);                                          \
      EXPECT_TRUE(near(p, loop_dcontract(S, C)));                              \
      p = C;                                                                   \
      p = tmech::dcontract(D, p + D);                                          \
      EXPECT_TRUE(near(p, loop_dcontract(D, S)));                              \
      p = C;                                                                   \
      p += tmech::dcontract(p + D, p);                                         \
      EXPECT_TRUE(near(p, T4(C + loop_dcontract(S, C))));                      \
      p = C;                                                                   \
      p -= tmech::dcontract(p, p - D);                                         \
      EXPECT_TRUE(near(p, T4(C - loop_dcontract(C, T4(C - D)))));              \
      p = C;                                                                   \
      p = tmech::dcontract(tmech::dcontract(P, p), P);                         \
      EXPECT_TRUE(near(p, PCP));                                               \
      p = C;                                                                   \
      p = tmech::eval(tmech::dcontract(p + D, p));                             \
      EXPECT_TRUE(near(p, loop_dcontract(S, C)));                              \
      T2 o = E;                                                                \
      o = tmech::dcontract(C + D, o + a);                                      \
      EXPECT_TRUE(near(o, loop_dcontract(S, s)));                              \
      o = E;                                                                   \
      o += tmech::dcontract(o + a, C + D);                                     \
      EXPECT_TRUE(near(o, T2(E + loop_dcontract(s, S))));                      \
      o = E;                                                                   \
      o = (o + a) * E;                                                         \
      EXPECT_TRUE(near(o, T2(s * E)));                                         \
    }                                                                          \
    {                                                                          \
      /* operands that need a basis change keep their path */                  \
      using S12 = tmech::sequence<1, 2>;                                       \
      using S21 = tmech::sequence<2, 1>;                                       \
      EXPECT_TRUE(near(T4(tmech::inner_product<S12, S12>(C + D, C)),           \
                       T4(tmech::inner_product<S12, S12>(S, C))));             \
      EXPECT_TRUE(near(T4(tmech::inner_product<S21, S12>(C, P)),               \
                       T4(tmech::inner_product<S21, S12>(C, Ps))));            \
    }                                                                          \
    {                                                                          \
      /* lazy operands are held by value: the expression outlives them */      \
      const auto make = [&]() { return tmech::dcontract(C + D, E - a); };      \
      const auto expr = make();                                                \
      EXPECT_TRUE(near(T2(expr), loop_dcontract(S, T2(E - a))));               \
    }                                                                          \
  }

// Operands with more than TMECH_MAX_LOOP_UNROLL_SIZE entries (rank 2 in 17D, rank 6 in 3D)
// match the contraction of the evaluated operands, also with the target inside the operand.
TEST(gtest, contraction_lazy_operand_large) {
  using T2 = tmech::tensor<double, 17, 2>;
  const T2 A = tmech::randn<double, 17, 2>();
  const T2 B = tmech::randn<double, 17, 2>();
  const T2 S = A + B;
  const T2 R = A - B;
  const auto near = [](auto const &x, auto const &y) {
    return almost_equal_tensor_scaled(x, y, 1e-13, 0.0);
  };
  EXPECT_TRUE(near(T2((A + B) * (A - B)), T2(S * R)));
  T2 o = A;
  o = (o + B) * A;
  EXPECT_TRUE(near(o, T2(S * A)));
  using T6 = tmech::tensor<double, 3, 6>;
  using T4 = tmech::tensor<double, 3, 4>;
  using T23 = tmech::tensor<double, 3, 2>;
  const T6 X = tmech::randn<double, 3, 6>();
  const T6 Y = tmech::randn<double, 3, 6>();
  const T23 E = tmech::randn<double, 3, 2>();
  const T6 XY = X + Y;
  EXPECT_TRUE(near(T4(tmech::dcontract(X + Y, E)), T4(tmech::dcontract(XY, E))));
  EXPECT_TRUE(near(T4(tmech::dcontract(E, X - Y)), T4(tmech::dcontract(E, T6(X - Y)))));
}

// Rank 8 in 3D: the contraction holds no copy of its plain operands, and its
// result goes to the heap when read element-wise.
TEST(gtest, contraction_large_result) {
  using T8 = tmech::tensor<double, 3, 8>;
  using T4 = tmech::tensor<double, 3, 4>;
  const T8 A = tmech::randn<double, 3, 8>();
  const T8 B = tmech::randn<double, 3, 8>();
  const T4 C = tmech::randn<double, 3, 4>();
  EXPECT_LT(sizeof(tmech::ddcontract(A, B)), 64u);
  EXPECT_LT(sizeof(tmech::dcontract(C, C)), 2 * sizeof(T4));
  const T8 p = tmech::ddcontract(A, B);
  T8 o = A;
  o += tmech::ddcontract(A, B);
  EXPECT_TRUE(same_values(o, T8(A + p)));
  o = A;
  o -= tmech::ddcontract(o, B);
  EXPECT_TRUE(same_values(o, T8(A - p)));
  o = B;
  o = tmech::eval(tmech::ddcontract(A, o));
  EXPECT_TRUE(same_values(o, p));
  const T4 q = tmech::ddcontract(p, C);
  EXPECT_TRUE(same_values(T4(tmech::ddcontract(tmech::ddcontract(A, B), C)), q));
  EXPECT_TRUE(same_values(T4(C + tmech::ddcontract(tmech::ddcontract(A, B), C)), T4(C + q)));
}

// outer product test — safe with randn
#define outer_product2(ValueType, Dim)                                         \
  TEST(gtest, outer_product2_##ValueType##_##Dim) {                            \
    using SeqL = tmech::sequence<2, 4>;                                        \
    using SeqR = tmech::sequence<1, 3>;                                        \
    tmech::tensor<ValueType, Dim, 2> a, b;                                     \
    tmech::tensor<ValueType, Dim, 4> c;                                        \
    a = tmech::abs(tmech::randn<ValueType, Dim, 2>());                         \
    b = tmech::abs(tmech::randn<ValueType, Dim, 2>());                         \
    c.fill(0);                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            c(i, j, k, l) = a(j, l) * b(i, k);                                 \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::outer_product<SeqL, SeqR>(a, b), c, 5e-7));     \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::outer_product<SeqL, SeqR>(tmech::abs(a), b), c, \
                        5e-7));                                                \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::outer_product<SeqL, SeqR>(a, tmech::abs(b)), c, \
                        5e-7));                                                \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::outer_product<SeqL, SeqR>(      \
                                            tmech::abs(a), tmech::abs(b)),     \
                                        c, 5e-7));                             \
  }

#define outer_product4(ValueType, Dim)                                         \
  TEST(gtest, outer_product4_##ValueType##_##Dim) {                            \
    using SeqL = tmech::sequence<7, 8, 3, 6>;                                  \
    using SeqR = tmech::sequence<5, 4, 1, 2>;                                  \
    tmech::tensor<ValueType, Dim, 4> a, b;                                     \
    tmech::tensor<ValueType, Dim, 8> c;                                        \
    a = tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    b = tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    c.fill(0);                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            for (std::size_t m{0}; m < Dim; ++m) {                             \
              for (std::size_t n{0}; n < Dim; ++n) {                           \
                for (std::size_t r{0}; r < Dim; ++r) {                         \
                  for (std::size_t q{0}; q < Dim; ++q) {                       \
                    c(i, j, k, l, m, n, r, q) = a(r, q, k, n) * b(m, l, i, j); \
                  }                                                            \
                }                                                              \
              }                                                                \
            }                                                                  \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::outer_product<SeqL, SeqR>(a, b), c, 5e-7));     \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::outer_product<SeqL, SeqR>(tmech::abs(a), b), c, \
                        5e-7));                                                \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::outer_product<SeqL, SeqR>(a, tmech::abs(b)), c, \
                        5e-7));                                                \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::outer_product<SeqL, SeqR>(      \
                                            tmech::abs(a), tmech::abs(b)),     \
                                        c, 5e-7));                             \
  }

// otimes, otimesu and otimesl against explicit loops: assignment, construction,
// += and -=, a lazy operand, a full adaptor as result and vector operands
#define otimes_family(ValueType, Dim)                                          \
  TEST(gtest, otimes_family_##ValueType##_##Dim) {                             \
    using T1 = tmech::tensor<ValueType, Dim, 1>;                               \
    using T2 = tmech::tensor<ValueType, Dim, 2>;                               \
    using T3 = tmech::tensor<ValueType, Dim, 3>;                               \
    using T4 = tmech::tensor<ValueType, Dim, 4>;                               \
    T1 u, v;                                                                   \
    T2 a, b, uv;                                                               \
    T3 ua;                                                                     \
    T4 c, ref, ref_u, ref_l, ref_lazy;                                         \
    u = tmech::randn<ValueType, Dim, 1>();                                     \
    v = tmech::randn<ValueType, Dim, 1>();                                     \
    a = tmech::randn<ValueType, Dim, 2>();                                     \
    b = tmech::randn<ValueType, Dim, 2>();                                     \
    c = tmech::randn<ValueType, Dim, 4>();                                     \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        uv(i, j) = u(i) * v(j);                                                \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          ua(i, j, k) = u(i) * a(j, k);                                        \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            ref(i, j, k, l) = a(i, j) * b(k, l);                               \
            ref_u(i, j, k, l) = a(i, k) * b(j, l);                             \
            ref_l(i, j, k, l) = a(i, l) * b(j, k);                             \
            ref_lazy(i, j, k, l) = (a(i, l) + b(i, l)) * b(j, k);              \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    T4 res;                                                                    \
    res = tmech::otimes(a, b);                                                 \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, ref));                         \
    res = tmech::otimesu(a, b);                                                \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, ref_u));                       \
    res = tmech::otimesl(a, b);                                                \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, ref_l));                       \
    T4 constructed{tmech::otimesu(a, b)};                                      \
    EXPECT_TRUE(almost_equal_tensor_scaled(constructed, ref_u));               \
    /* construction and eval skip the zero fill only where every entry */      \
    /* is written */                                                           \
    static_assert(tmech::detail::evaluate_writes_all<                          \
                  decltype(tmech::otimes(a, b)), T4 &>::value);                \
    static_assert(!tmech::detail::evaluate_writes_all<                         \
                  decltype(tmech::dcontract(c, c)), T4 &>::value);             \
    const T4 constructed_o = tmech::otimes(a, b);                              \
    EXPECT_TRUE(almost_equal_tensor_scaled(constructed_o, ref));               \
    const T4 evaluated_l{tmech::eval(tmech::otimesl(a, b))};                   \
    EXPECT_TRUE(almost_equal_tensor_scaled(evaluated_l, ref_l));               \
    res = c;                                                                   \
    res += tmech::otimes(a, b);                                                \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, T4(c + ref)));                 \
    res = c;                                                                   \
    res -= tmech::otimesu(a, b);                                               \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, T4(c - ref_u)));               \
    res = c;                                                                   \
    res += tmech::otimesl(a, b);                                               \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, T4(c + ref_l)));               \
    res = tmech::otimesl(a + b, b);                                            \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, ref_lazy));                    \
    res = c + tmech::otimes(a, b);                                             \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, T4(c + ref)));                 \
    std::array<ValueType, Dim * Dim * Dim * Dim> storage{};                    \
    tmech::adaptor<ValueType, Dim, 4, tmech::full<Dim>> view(storage.data());  \
    view = tmech::otimesu(a, b);                                               \
    EXPECT_TRUE(almost_equal_tensor_scaled(T4(view), ref_u));                  \
    T2 uv_res;                                                                 \
    uv_res = tmech::otimes(u, v);                                              \
    EXPECT_TRUE(almost_equal_tensor_scaled(uv_res, uv));                       \
    T3 ua_res;                                                                 \
    ua_res = tmech::otimes(u, a);                                              \
    EXPECT_TRUE(almost_equal_tensor_scaled(ua_res, ua));                       \
  }

// sequences that repeat a position are no permutation: they keep the index-wise
// path, here o(i,j,k,l) = a(i,j) * b(j,k) as before
#define outer_product_repeated_index(ValueType, Dim)                           \
  TEST(gtest, outer_product_repeated_index_##ValueType##_##Dim) {              \
    using T2 = tmech::tensor<ValueType, Dim, 2>;                               \
    using T4 = tmech::tensor<ValueType, Dim, 4>;                               \
    using SeqL = tmech::sequence<1, 2>;                                        \
    using SeqR = tmech::sequence<2, 3>;                                        \
    static_assert(!tmech::detail::outer_product_is_flat_v<                     \
                  T4, T2, T2, tmech::sequence<0, 1>, tmech::sequence<1, 2>>);  \
    static_assert(!tmech::detail::outer_product_is_flat_v<                     \
                  T4, T2, T2, tmech::sequence<0, 1>, tmech::sequence<2, 4>>);  \
    static_assert(tmech::detail::outer_product_is_flat_v<                      \
                  T4, T2, T2, tmech::sequence<0, 2>, tmech::sequence<1, 3>>);  \
    T2 a, b;                                                                   \
    T4 c, ref, res;                                                            \
    a = tmech::randn<ValueType, Dim, 2>();                                     \
    b = tmech::randn<ValueType, Dim, 2>();                                     \
    static_assert(!tmech::detail::evaluate_writes_all<                         \
                  decltype(tmech::outer_product<SeqL, SeqR>(a, b)),            \
                  T4 &>::value);                                               \
    c = tmech::randn<ValueType, Dim, 4>();                                     \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            ref(i, j, k, l) = a(i, j) * b(j, k);                               \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    res.fill(ValueType(-1));                                                   \
    res = tmech::outer_product<SeqL, SeqR>(a, b);                              \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, ref));                         \
    res = c;                                                                   \
    res += tmech::outer_product<SeqL, SeqR>(a, b);                             \
    EXPECT_TRUE(almost_equal_tensor_scaled(res, T4(c + ref)));                 \
  }

// a full adaptor as target of inv() equals the tensor result
#define adaptor_full_inverse(ValueType, Dim)                                   \
  TEST(gtest, adaptor_full_inverse_##ValueType##_##Dim) {                      \
    using T2 = tmech::tensor<ValueType, Dim, 2>;                               \
    T2 A, ref;                                                                 \
    A = tmech::randn<ValueType, Dim, 2>() +                                    \
        static_cast<ValueType>(2 * Dim) * tmech::eye<ValueType, Dim, 2>();     \
    ref = tmech::inv(A);                                                       \
    std::array<ValueType, Dim * Dim> storage{};                                \
    tmech::adaptor<ValueType, Dim, 2, tmech::full<Dim>> view(storage.data());  \
    view = tmech::inv(A);                                                      \
    EXPECT_TRUE(almost_equal_tensor_scaled(T2(view), ref));                    \
  }

// trace of a second oder tensor — safe with randn
#define Trace(ValueType, Dim)                                                  \
  TEST(gtest, trace_##ValueType##_##Dim) {                                     \
    tmech::tensor<ValueType, Dim, 2> a;                                        \
    a = tmech::randn<ValueType, Dim, 2>();                                     \
    ValueType sum{0};                                                          \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      sum += a(i, i);                                                          \
    }                                                                          \
    EXPECT_EQ(tmech::trace(a), sum);                                           \
  }

// Levi-Civita symbol values — directly checks the sign convention so a flip
// cannot hide behind the cross-product identity below.
#define leviCivitaSymbol(ValueType)                                            \
  TEST(gtest, leviCivitaSymbol_##ValueType) {                                  \
    tmech::levi_civita<ValueType, 3> e;                                        \
    /* even permutations of (0,1,2) are +1 */                                  \
    EXPECT_EQ(e(0, 1, 2), ValueType(1));                                       \
    EXPECT_EQ(e(1, 2, 0), ValueType(1));                                       \
    EXPECT_EQ(e(2, 0, 1), ValueType(1));                                       \
    /* odd permutations are -1 */                                             \
    EXPECT_EQ(e(0, 2, 1), ValueType(-1));                                      \
    EXPECT_EQ(e(1, 0, 2), ValueType(-1));                                      \
    EXPECT_EQ(e(2, 1, 0), ValueType(-1));                                      \
    /* any repeated index is 0 */                                             \
    EXPECT_EQ(e(0, 0, 1), ValueType(0));                                       \
    EXPECT_EQ(e(1, 1, 1), ValueType(0));                                       \
    EXPECT_EQ(e(2, 2, 0), ValueType(0));                                       \
  }

// cross product — safe with randn.  With tmech's contraction convention the
// free index of `x * levi * y` is the middle slot, so the cross product
// (a x b)_i = e_ijk a_j b_k is reproduced by reversing the operands:
// cross(a, b) == b * levi * a.
#define crossProduct(ValueType, Dim)                                           \
  TEST(gtest, crossProduct_##ValueType##_##Dim) {                              \
    tmech::tensor<ValueType, Dim, 1> a, b;                                     \
    a = tmech::randn<ValueType, Dim, 1>();                                     \
    b = tmech::randn<ValueType, Dim, 1>();                                     \
    tmech::levi_civita<ValueType, Dim> levi;                                   \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::cross(a, b), b *levi *a, 5e-6));      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::cross(tmech::abs(a), b),        \
                                        b * levi * tmech::abs(a), 5e-6));      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::cross(a, tmech::abs(b)),        \
                                        tmech::abs(b) *levi *a, 5e-6));        \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::cross(tmech::abs(a), tmech::abs(b)),            \
                        tmech::abs(b) * levi * tmech::abs(a), 5e-6));          \
  }

// transposition — safe with randn
#define transposition_second_order_tensors(ValueType, Dim)                     \
  TEST(gtest, transposition_second_order_tensors_##ValueType##_##Dim) {        \
    tmech::tensor<ValueType, Dim, 2> a, b;                                     \
    a = tmech::abs(tmech::randn<ValueType, Dim, 2>());                         \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        b(i, j) = a(j, i);                                                     \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::trans(a), b, 5e-6));            \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::trans(tmech::abs(a)), b, 5e-6));      \
  }

#define transposition_fourth_order_tensors(ValueType, Dim)                     \
  TEST(gtest, transposition_fourth_order_tensors_##ValueType##_##Dim) {        \
    tmech::tensor<ValueType, Dim, 4> a, b;                                     \
    a = tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            b(i, j, k, l) = a(k, l, i, j);                                     \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::trans(a), b, 5e-6));            \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::trans(tmech::abs(a)), b, 5e-6));      \
  }

#define left_transposition_fourth_order_tensors(ValueType, Dim)                \
  TEST(gtest, left_transposition_fourth_order_tensors_##ValueType##_##Dim) {   \
    tmech::tensor<ValueType, Dim, 4> a, b;                                     \
    a = tmech::abs(tmech::randn<ValueType, Dim, 4>());                         \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        for (std::size_t k{0}; k < Dim; ++k) {                                 \
          for (std::size_t l{0}; l < Dim; ++l) {                               \
            b(i, j, k, l) = a(j, i, k, l);                                     \
          }                                                                    \
        }                                                                      \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::transl(a), b, 5e-6));           \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::transl(tmech::abs(a)), b, 5e-6));     \
  }

// DoubleContractionLeft — safe with randn
#define DoubleContractionLeft(ValueType, Dim, RankLHS, RankRHS)                \
  TEST(gtest,                                                                  \
       DoubleContractionLeft_##ValueType##_##Dim##_##RankLHS##_##RankRHS) {    \
    tmech::tensor<ValueType, Dim, RankLHS> B, C1, C2;                          \
    tmech::tensor<ValueType, Dim, RankRHS> A;                                  \
    A.randn();                                                                 \
    B.randn();                                                                 \
    C1 = tmech::dcontract(B, A);                                               \
    tmech::detail::double_contraction::apply(C2, B, A);                        \
    EXPECT_EQ(true, almost_equal_tensor_scaled(C1, C2, test_tol_v<ValueType>));       \
  }

#define DoubleContractionRight(ValueType, Dim, RankLHS, RankRHS)               \
  TEST(gtest,                                                                  \
       DoubleContractionRight_##ValueType##_##Dim##_##RankLHS##_##RankRHS) {   \
    tmech::tensor<ValueType, Dim, RankLHS> B, C1, C2;                          \
    tmech::tensor<ValueType, Dim, RankRHS> A;                                  \
    A.randn();                                                                 \
    B.randn();                                                                 \
    C1 = tmech::dcontract(A, B);                                               \
    tmech::detail::double_contraction::apply(C2, A, B);                        \
    EXPECT_EQ(true, almost_equal_tensor_scaled(C1, C2, test_tol_v<ValueType>));       \
  }

#define SingleContraction(ValueType, Dim, RankLHS, RankRHS)                    \
  TEST(gtest, SingleContraction_##ValueType##_##Dim##_##RankLHS##_##RankRHS) { \
    tmech::tensor<ValueType, Dim, RankLHS> B, C1, C2;                          \
    tmech::tensor<ValueType, Dim, RankRHS> A;                                  \
    A.randn();                                                                 \
    B.randn();                                                                 \
    C1 = A * B;                                                                \
    tmech::detail::single_contraction::apply(C2, A, B);                        \
    EXPECT_EQ(true, almost_equal_tensor_scaled(C1, C2, 5e-6));                        \
  }

#define signDecomposition(ValueType, Dim)                                      \
  TEST(gtest, signDecomposition_##ValueType##_##Dim) {                         \
    auto A = test_helpers::well_conditioned_spd_rank2<ValueType, Dim>();       \
    auto signA{tmech::sign(A, 5e-12f, 15)};                                    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(signA.N(), tmech::sqrt(A *A), 5e-5));  \
    EXPECT_EQ(true, almost_equal_tensor_scaled(signA.S() * signA.N(), A, 5e-5));      \
  }

#define signDecompositionEvaluate(ValueType, Dim)                              \
  TEST(gtest, signDecompositionEvaluate_##ValueType##_##Dim) {                 \
    auto A = test_helpers::well_conditioned_spd_rank2<ValueType, Dim>();       \
    auto signA{tmech::sign(A * 2, 5e-12f, 15)};                                \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(signA.N(), 2 * tmech::sqrt(A * A), 5e-5));   \
    EXPECT_EQ(true, almost_equal_tensor_scaled(signA.S() * signA.N(), 2 * A, 5e-5));  \
  }

#define positive_and_negavtive_decomposition(ValueType, Dim)                   \
  TEST(gtest, positive_and_negavtive_decomposition_##ValueType##_##Dim) {      \
    auto A = test_helpers::well_conditioned_spd_rank2<ValueType, Dim>();       \
    auto A_pos_neg = tmech::positive_negative_decomposition(A);                \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(                                             \
                  A, A_pos_neg.negative() + A_pos_neg.positive(), 5e-7));      \
  }

#define symmetric_eigenvalue_problem(ValueType, TensorFunction,                \
                                     LambdaFunction)                           \
  TEST(gtest, SymmetricEigenvalueProblem_##TensorFunction##_##ValueType##_3) { \
    tmech::tensor<ValueType, 3, 2> A{                                          \
        2.0306f, 0.162f, 2.0208f, 0.162f, 1.245f, 0, 2.0208f, 0, 2.561f};      \
    tmech::tensor<ValueType, 3, 1> Vec1{7.482647933407099e-01f,                \
                                        -1.209568822617077e-01f,               \
                                        -6.522800255107561e-01f};              \
    tmech::tensor<ValueType, 3, 1> Vec2{                                       \
        -6.824020025926589e-02f,                                               \
        -9.920557437763156e-01f,                                               \
        1.056819582946706e-01f,                                                \
    };                                                                         \
    tmech::tensor<ValueType, 3, 1> Vec3{6.598811060451425e-01f,                \
                                        3.456636911723016e-02f,                \
                                        7.505745079675242e-01f};               \
    ValueType lambda1{2.428338209898600e-01f},                                 \
        lambda2{1.256143438774842e+00f}, lambda3{4.337622740235298e+00f};      \
    tmech::tensor<ValueType, 3, 2> B =                                         \
        LambdaFunction(lambda1) * tmech::otimes(Vec1, Vec1) +                  \
        LambdaFunction(lambda2) * tmech::otimes(Vec2, Vec2) +                  \
        LambdaFunction(lambda3) * tmech::otimes(Vec3, Vec3);                   \
    EXPECT_EQ(true, almost_equal_tensor_scaled(B, tmech::TensorFunction(A), 5e-5));   \
  }

// Symmetric part — safe with randn
#define symmetricPart(ValueType, Dim)                                          \
  TEST(gtest, symmetricPart_##ValueType##_##Dim) {                             \
    tmech::tensor<ValueType, Dim, 2> A, B;                                     \
    A.randn();                                                                 \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        B(i, j) = (A(i, j) + A(j, i)) * static_cast<ValueType>(0.5);           \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::sym(A), B, 5e-7));              \
  }

#define symmetricPartEvaluate(ValueType, Dim)                                  \
  TEST(gtest, symmetricPartEvaluate_##ValueType##_##Dim) {                     \
    tmech::tensor<ValueType, Dim, 2> A, B;                                     \
    A.randn();                                                                 \
    const ValueType a{2};                                                      \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        B(i, j) = (a * A(i, j) + a * A(j, i)) * static_cast<ValueType>(0.5);   \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::sym(a *A), B, 5e-7));           \
  }

// pow — STABILIZED: fixed matrix
#define powFunction(ValueType, Dim)                                            \
  TEST(gtest, powFunction_##ValueType##_##Dim) {                               \
    constexpr double tol = test_tol_v<ValueType>;                              \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A, 1), A, tol));            \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A, 2), A *A, tol));         \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A, 3), A *A *A, tol));      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A, 4), A *A *A *A, tol));   \
  }

#define powFunctionEvaluate(ValueType, Dim)                                    \
  TEST(gtest, powFunctionEvaluate_##ValueType##_##Dim) {                       \
    constexpr double tol = test_tol_v<ValueType>;                              \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A + A, 1), A + A, tol));    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A + A, 2),                  \
                                        (A + A) * (A + A), tol));              \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A + A, 3),                  \
                                        (A + A) * (A + A) * (A + A), tol));    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::pow(A + A, 4),                  \
                                        (A + A) * (A + A) * (A + A) * (A + A), \
                                        tol));                                 \
  }

// skew symmetric — deterministic input to avoid platform-specific randomness
#define skewSymmetricPart(ValueType, Dim)                                      \
  TEST(gtest, skewSymmetricPart_##ValueType##_##Dim) {                         \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    tmech::tensor<ValueType, Dim, 2> B;                                         \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        B(i, j) = (A(i, j) - A(j, i)) * static_cast<ValueType>(0.5);           \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::skew(A), B, test_rel_tol_v<ValueType>));             \
  }

#define skewSymmetricPartEvaluate(ValueType, Dim)                              \
  TEST(gtest, skewSymmetricPartEvaluate_##ValueType##_##Dim) {                 \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    tmech::tensor<ValueType, Dim, 2> B;                                         \
    const ValueType a{2};                                                      \
    for (std::size_t i{0}; i < Dim; ++i) {                                     \
      for (std::size_t j{0}; j < Dim; ++j) {                                   \
        B(i, j) = (a * A(i, j) - a * A(j, i)) * static_cast<ValueType>(0.5);   \
      }                                                                        \
    }                                                                          \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::skew(a *A), B, test_rel_tol_v<ValueType>));           \
  }

// deviatoric — deterministic input to avoid platform-specific randomness
#define deviatoricPart(ValueType, Dim)                                         \
  TEST(gtest, deviatoricPart_##ValueType##_##Dim) {                            \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::dev(A), A - tmech::vol(A), test_rel_tol_v<ValueType>));    \
  }

#define deviatoricPartEvaluate(ValueType, Dim)                                 \
  TEST(gtest, deviatoricPartEvaluate_##ValueType##_##Dim) {                    \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    const ValueType a{2};                                                      \
    EXPECT_EQ(true, almost_equal_tensor_scaled(tmech::dev(a *A),                      \
                                        a *A - a * tmech::vol(A), test_rel_tol_v<ValueType>));      \
  }

// volumetric — deterministic input to avoid platform-specific randomness
#define volumetricPart(ValueType, Dim)                                         \
  TEST(gtest, volumetricPart_##ValueType##_##Dim) {                            \
    auto A = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    tmech::tensor<ValueType, Dim, 2> B;                                         \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(tmech::vol(A), A - tmech::dev(A), test_rel_tol_v<ValueType>));    \
    EXPECT_EQ(true, almost_equal_tensor_scaled(                                       \
                        tmech::vol(tmech::abs(A)),                             \
                        tmech::abs(A) - tmech::dev(tmech::abs(A)), test_rel_tol_v<ValueType>));     \
  }

// derivatives polar decomposition — STABILIZED: fixed well-conditioned F
#define derivatives_polar_decomposition_eigen(ValueType, Dim)                  \
  TEST(gtest, derivatives_polar_decomposition_eigen_##ValueType##_##Dim) {     \
    auto F = test_helpers::well_conditioned_defgrad<ValueType, Dim>();         \
    auto Fpolar = tmech::polar_decomposition(F);                               \
    auto lambda_R = [](auto const &t) {                                        \
      return tmech::eval(tmech::polar_decomposition(t).R());                   \
    };                                                                         \
    auto lambda_U = [](auto const &t) {                                        \
      return tmech::eval(tmech::polar_decomposition(t).U());                   \
    };                                                                         \
    auto lambda_V = [](auto const &t) {                                        \
      return tmech::eval(tmech::polar_decomposition(t).V());                   \
    };                                                                         \
    auto F_R_numdif =                                                          \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lambda_R, F);     \
    auto F_U_numdif =                                                          \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lambda_U, F);     \
    auto F_V_numdif =                                                          \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lambda_V, F);     \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(Fpolar.R().derivative(), F_R_numdif, 5e-5)); \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(Fpolar.V().derivative(), F_V_numdif, 5e-5)); \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(Fpolar.U().derivative(), F_U_numdif, 5e-5)); \
  }

#define derivatives_polar_decomposition_newton(ValueType, Dim)                 \
  TEST(gtest, derivatives_polar_decomposition_newton_##ValueType##_##Dim) {    \
    auto F = test_helpers::well_conditioned_defgrad<ValueType, Dim>();         \
    auto Fpolar = tmech::polar_decomposition(F, true, 5e-12, 50);              \
    auto lambda_R = [](auto const &t) {                                        \
      return tmech::eval(tmech::polar_decomposition(t, true, 5e-12, 50).R());  \
    };                                                                         \
    auto lambda_U = [](auto const &t) {                                        \
      return tmech::eval(tmech::polar_decomposition(t, true, 5e-12, 50).U());  \
    };                                                                         \
    auto lambda_V = [](auto const &t) {                                        \
      return tmech::eval(tmech::polar_decomposition(t, true, 5e-12, 50).V());  \
    };                                                                         \
    auto F_R_numdif =                                                          \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lambda_R, F);     \
    auto F_U_numdif =                                                          \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lambda_U, F);     \
    auto F_V_numdif =                                                          \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lambda_V, F);     \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(Fpolar.R().derivative(), F_R_numdif, 5e-5)); \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(Fpolar.V().derivative(), F_V_numdif, 5e-5)); \
    EXPECT_EQ(true,                                                            \
              almost_equal_tensor_scaled(Fpolar.U().derivative(), F_U_numdif, 5e-5)); \
  }

//==========================================================================
// Symdiff scalar tests — deterministic (no randn)
//==========================================================================

#define productRuleScalar(ValueType)                                           \
  TEST(gtest, productRuleScalar_##ValueType) {                                 \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{x * x};                                                             \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_EQ(df(f_var), ValueType(10));                                       \
  }

#define sumRuleScalar(ValueType)                                               \
  TEST(gtest, sumRuleScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{x + x};                                                             \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_EQ(df(f_var), ValueType(2));                                        \
  }

#define minRuleScalar(ValueType)                                               \
  TEST(gtest, minRuleScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{x - x};                                                             \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_EQ(df(f_var), ValueType(0));                                        \
  }

#define expVarScalar(ValueType)                                                \
  TEST(gtest, expVarScalar_##ValueType) {                                      \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::exp(x)};                                                       \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var),                           \
                               std::exp(std::get<0>(f_var)));                  \
  }

#define expFuncScalar(ValueType)                                               \
  TEST(gtest, expFuncScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::exp(x * x)};                                                   \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        ValueType(2) * std::get<0>(f_var) *                                    \
            std::exp(std::get<0>(f_var) * std::get<0>(f_var)));                \
  }

#define logVarScalar(ValueType)                                                \
  TEST(gtest, logVarScalar_##ValueType) {                                      \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::log(x)};                                                       \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var),                           \
                               ValueType(1) / std::get<0>(f_var));             \
  }

#define logFuncScalar(ValueType)                                               \
  TEST(gtest, logFuncScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::log(x * x + x)};                                               \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) /               \
         ((std::get<0>(f_var) * std::get<0>(f_var)) + std::get<0>(f_var))));  \
  }

#define sqrtVarScalar(ValueType)                                               \
  TEST(gtest, sqrtVarScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::sqrt(x)};                                                      \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var),                           \
                               (ValueType(1) /                                 \
                                (ValueType(2) * sqrt(std::get<0>(f_var)))));   \
  }

#define sqrtFuncScalar(ValueType)                                              \
  TEST(gtest, sqrtFuncScalar_##ValueType) {                                    \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::sqrt(x * x + x)};                                              \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) /               \
         (ValueType(2) * sqrt(((std::get<0>(f_var) * std::get<0>(f_var)) +    \
                               std::get<0>(f_var))))));                        \
  }

#define absVarScalar(ValueType)                                                \
  TEST(gtest, absVarScalar_##ValueType) {                                      \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::abs(x)};                                                       \
    auto f_var{std::make_tuple(-ValueType(5))};                                \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        std::get<0>(f_var) / std::abs(std::get<0>(f_var)));                    \
  }

#define absFuncScalar(ValueType)                                               \
  TEST(gtest, absFuncScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::abs(x * x + x)};                                               \
    auto f_var{std::make_tuple(-ValueType(5))};                                \
    auto df = symdiff::derivative<1>(f, x);                                    \
    const auto expected =                                                      \
        ((((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) *              \
          ((std::get<0>(f_var) * std::get<0>(f_var)) + std::get<0>(f_var))) / \
         std::abs(((std::get<0>(f_var) * std::get<0>(f_var)) +                \
                   std::get<0>(f_var))));                                      \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var), expected);                \
  }                                                                            \

#define cosVarScalar(ValueType)                                                \
  TEST(gtest, cosVarScalar_##ValueType) {                                      \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::cos(x)};                                                       \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var),                           \
                               (-std::sin(std::get<0>(f_var))));               \
  }

#define cosFuncScalar(ValueType)                                               \
  TEST(gtest, cosFuncScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::cos(x * x + x)};                                               \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (-((((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) *            \
            sin(((std::get<0>(f_var) * std::get<0>(f_var)) +                  \
                 std::get<0>(f_var)))))));                                     \
  }

#define sinVarScalar(ValueType)                                                \
  TEST(gtest, sinVarScalar_##ValueType) {                                      \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::sin(x)};                                                       \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var),                           \
                               std::cos(std::get<0>(f_var)));                  \
  }

#define sinFuncScalar(ValueType)                                               \
  TEST(gtest, sinFuncScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::sin(x * x + x)};                                               \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        ((((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) *              \
          cos(((std::get<0>(f_var) * std::get<0>(f_var)) +                    \
               std::get<0>(f_var))))));                                        \
  }

#define tanVarScalar(ValueType)                                                \
  TEST(gtest, tanVarScalar_##ValueType) {                                      \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::tan(x)};                                                       \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        std::pow(ValueType(1) / std::cos(std::get<0>(f_var)), ValueType(2))); \
  }

#define tanFuncScalar(ValueType)                                               \
  TEST(gtest, tanFuncScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::tan(x * x + x)};                                               \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) *               \
         std::pow(ValueType(1) /                                               \
                      std::cos(((std::get<0>(f_var) * std::get<0>(f_var)) +   \
                                std::get<0>(f_var))),                          \
                  ValueType(2))));                                             \
  }

#define powVaraScalar(ValueType)                                               \
  TEST(gtest, powVaraScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    symdiff::constant<ValueType, 1> c(2, "c");                                 \
    auto f{std::pow(x, c)};                                                    \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(ValueType, df(f_var),                           \
                               ValueType(2) * std::get<0>(f_var));             \
  }

#define powFuncaScalar(ValueType)                                              \
  TEST(gtest, powFuncaScalar_##ValueType) {                                    \
    symdiff::variable<ValueType, 0> x;                                         \
    symdiff::constant<ValueType, 1> c;                                         \
    auto f{std::pow(x * x + x, c)};                                            \
    auto f_var{std::make_tuple(-ValueType(0.5), ValueType(2))};                \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (ValueType(2) * ((std::get<0>(f_var) * std::get<0>(f_var)) +          \
                         std::get<0>(f_var))) *                                \
            ((ValueType(2) * std::get<0>(f_var)) + ValueType(1)));             \
  }

#define powVarbScalar(ValueType)                                               \
  TEST(gtest, powVarbScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    symdiff::constant<ValueType, 1> c(2, "c");                                 \
    auto f{std::pow(c, x)};                                                    \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        std::pow(ValueType(2), std::get<0>(f_var)) * std::log(ValueType(2))); \
  }

#define powFuncbScalar(ValueType)                                              \
  TEST(gtest, powFuncbScalar_##ValueType) {                                    \
    symdiff::variable<ValueType, 0> x;                                         \
    symdiff::constant<ValueType, 1> c(2, "c");                                 \
    auto f{std::pow(c, x * x + x)};                                            \
    auto f_var{std::make_tuple(-ValueType(0.5))};                              \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (std::pow(ValueType(2), std::get<0>(f_var) * std::get<0>(f_var) +     \
                               std::get<0>(f_var)) *                           \
         ((((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) *              \
           log(ValueType(2))))));                                              \
  }

#define powVarcScalar(ValueType)                                               \
  TEST(gtest, powVarcScalar_##ValueType) {                                     \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::pow(x, x)};                                                    \
    auto f_var{std::make_tuple(ValueType(5))};                                 \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        std::pow(std::get<0>(f_var), (std::get<0>(f_var) - ValueType(1))) *   \
            ((std::log(std::get<0>(f_var)) * std::get<0>(f_var)) +             \
             std::get<0>(f_var)));                                              \
  }

#define powFunccScalar(ValueType)                                              \
  TEST(gtest, powFunccScalar_##ValueType) {                                    \
    symdiff::variable<ValueType, 0> x;                                         \
    auto f{std::pow(x * x + x, x * x + x)};                                    \
    auto f_var{std::make_tuple(ValueType(0.5))};                               \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_SCALAR_NEAR_DEFAULT(                                                \
        ValueType, df(f_var),                                                  \
        (std::pow(((std::get<0>(f_var) * std::get<0>(f_var)) +                \
                   std::get<0>(f_var)),                                        \
                  (((std::get<0>(f_var) * std::get<0>(f_var)) +               \
                    std::get<0>(f_var)) -                                      \
                   ValueType(1))) *                                            \
         (((((ValueType(2) * std::get<0>(f_var)) + ValueType(1)) *            \
            std::log(((std::get<0>(f_var) * std::get<0>(f_var)) +             \
                      std::get<0>(f_var)))) *                                  \
           ((std::get<0>(f_var) * std::get<0>(f_var)) + std::get<0>(f_var))) +\
          (((std::get<0>(f_var) * std::get<0>(f_var)) + std::get<0>(f_var)) * \
           ((ValueType(2) * std::get<0>(f_var)) + ValueType(1))))));          \
  }

//==========================================================================
// Symdiff tensor tests — STABILIZED: fixed matrices for sensitive operations
//==========================================================================

#define productRuleTensor(ValueType, Dim, Rank)                                \
  TEST(gtest, productRuleTensor_##ValueType##_##Dim##_##Rank) {                \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    symdiff::variable<tmech::tensor<ValueType, Dim, Rank>, 0> x;               \
    tmech::eye<ValueType, Dim, 2> I;                                           \
    auto f{x * x};                                                             \
    auto f_var{std::make_tuple(a)};                                            \
    auto df = symdiff::derivative<1>(f, x);                                    \
    EXPECT_EQ(                                                                 \
        df(f_var),                                                             \
        (tmech::basis_change<tmech::sequence<1, 3, 4, 2>>(                     \
             tmech::inner_product<tmech::sequence<2>, tmech::sequence<1>>(     \
                 tmech::otimesu(I, I), x(f_var))) +                            \
         tmech::inner_product<tmech::sequence<2>, tmech::sequence<1>>(         \
             x(f_var), tmech::otimesu(I, I))));                                \
  }

#define addRuleTensor(ValueType, Dim, Rank)                                    \
  TEST(gtest, addRuleTensor_##ValueType##_##Dim##_##Rank) {                    \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    symdiff::variable<tmech::tensor<ValueType, Dim, Rank>, 0> x;               \
    auto f{x + x};                                                             \
    auto f_var{std::make_tuple(a)};                                            \
    auto df = symdiff::derivative<1>(f, x);                                    \
    auto lamb = [](auto const &T) { return T + T; };                           \
    auto df_num =                                                              \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lamb, a);         \
    EXPECT_EQ(true, almost_equal_tensor_scaled(df(f_var), df_num, 5e-7));             \
  }

#define minRuleTensor(ValueType, Dim, Rank)                                    \
  TEST(gtest, minRuleTensor_##ValueType##_##Dim##_##Rank) {                    \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    symdiff::variable<tmech::tensor<ValueType, Dim, Rank>, 0> x;               \
    auto f{x - x};                                                             \
    auto f_var{std::make_tuple(a)};                                            \
    auto df = symdiff::derivative<1>(f, x);                                    \
    auto lamb = [](auto const &T) { return T - T; };                           \
    auto df_num =                                                              \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lamb, a);         \
    EXPECT_EQ(true, almost_equal_tensor_scaled(df(f_var), df_num, 5e-7));             \
  }

// lambdaTensor — STABILIZED: fixed matrix for inv/cof/adj
#define lambdaTensor(ValueType, Dim, Rank, Lambda)                             \
  TEST(gtest, lambdaTensor_##ValueType##_##Dim##_##Rank##_##Lambda) {          \
    auto a = test_helpers::well_conditioned_nonsym_rank2<ValueType, Dim>();    \
    symdiff::variable<tmech::tensor<ValueType, Dim, Rank>, 0> x;               \
    auto f{tmech::Lambda(x)};                                                  \
    auto f_var{std::make_tuple(a)};                                            \
    auto df = symdiff::derivative<1>(f, x);                                    \
    auto lamb = [](auto const &x) { return tmech::Lambda(x); };                \
    auto df_num =                                                              \
        tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(lamb, a);         \
    EXPECT_EQ(true, almost_equal_tensor_scaled(df(f_var), df_num, 5e-6));             \
  }

// lambdaTensorSym — uses fixed SPD matrix (already stable)
#define lambdaTensorSym_3(ValueType, Rank, Lambda)                             \
  TEST(gtest, lambdaTensorSym_3_##ValueType##_##Rank##_##Lambda) {             \
    using Sym2x2 = std::tuple<tmech::sequence<1, 2>, tmech::sequence<2, 1>>;   \
    using Sym4x4 =                                                             \
        std::tuple<tmech::sequence<1, 2, 3, 4>, tmech::sequence<2, 1, 3, 4>,   \
                   tmech::sequence<1, 2, 4, 3>, tmech::sequence<2, 1, 4, 3>>;  \
    symdiff::variable<tmech::tensor<ValueType, 3, Rank>, 0> x;                 \
    tmech::tensor<ValueType, 3, Rank> a{2.0306, 0.162,  2.0208, 0.162, 1.245,  \
                                        0,      2.0208, 0,      2.561};        \
    auto f{tmech::Lambda(x)};                                                  \
    auto f_var{std::make_tuple(a)};                                            \
    auto df = symdiff::derivative<1>(f, x);                                    \
    auto lamb = [](auto const &x) { return tmech::Lambda(x); };                \
    auto df_num = tmech::num_diff_sym_central<Sym2x2, Sym4x4>(lamb, a, 5e-6);  \
    EXPECT_EQ(true, almost_equal_tensor_scaled(df(f_var), df_num, 5e-6));             \
  }

//==========================================================================
// Assignment from a tensor or adaptor: every kind of operand gives its values
//==========================================================================
template <std::size_t Dim, std::size_t Rank> void check_assign_storage_operand() {
  using tensor_t = tmech::tensor<double, Dim, Rank>;
  constexpr std::size_t N{tensor_t::size()};
  tensor_t C;
  test_helpers::seeded_randn(C);
  tensor_t const Cc{C};
  auto const equals_C = [&](tensor_t const &o) {
    return std::equal(o.begin(), o.end(), C.begin());
  };
  tensor_t o;
  EXPECT_EQ(&(o = C), &o);
  EXPECT_TRUE(equals_C(o));
  o.fill(0);
  o = Cc;
  EXPECT_TRUE(equals_C(o));
  o.fill(0);
  o = tensor_t{C};
  EXPECT_TRUE(equals_C(o));
  o.fill(0);
  tensor_t moved{C};
  o = std::move(moved);
  EXPECT_TRUE(equals_C(o));

  // another value type converts element by element
  tmech::tensor<float, Dim, Rank> Cf;
  for (std::size_t i{0}; i < N; ++i)
    Cf.raw_data()[i] = static_cast<float>(C.raw_data()[i]);
  tmech::tensor<float, Dim, Rank> const Cfc{Cf};
  auto const equals_Cf = [&](tensor_t const &t) {
    for (std::size_t i{0}; i < N; ++i)
      if (t.raw_data()[i] != static_cast<double>(Cf.raw_data()[i]))
        return false;
    return true;
  };
  o.fill(0);
  o = Cf;
  EXPECT_TRUE(equals_Cf(o));
  o.fill(0);
  o = Cfc;
  EXPECT_TRUE(equals_Cf(o));

  // self-assignment keeps the values
  o = C;
  tensor_t &self{o};
  o = self;
  EXPECT_TRUE(equals_C(o));
  o = std::as_const(o);
  EXPECT_TRUE(equals_C(o));

  // an adaptor over the same values
  std::array<double, N> buf{};
  std::copy(C.begin(), C.end(), buf.begin());
  tmech::adaptor<double, Dim, Rank, tmech::full<Dim>> view{buf.data()};
  o.fill(0);
  o = view;
  EXPECT_TRUE(equals_C(o));
  o.fill(0);
  o = std::as_const(view);
  EXPECT_TRUE(equals_C(o));
}

TEST(gtest, assignStorageOperandRank2) {
  check_assign_storage_operand<1, 2>();
  check_assign_storage_operand<2, 2>();
  check_assign_storage_operand<3, 2>();
}

TEST(gtest, assignStorageOperandRank4) {
  check_assign_storage_operand<1, 4>();
  check_assign_storage_operand<2, 4>();
  check_assign_storage_operand<3, 4>();
}

//==========================================================================
// Adaptor tests (all use fixed data — already stable)
//==========================================================================
// adaptor<full> = expression gives the tensor result (aliasing via tmech::eval, as for tensor)
TEST(gtest, adaptorFullAssignmentMatchesTensor) {
  tmech::tensor<double, 3, 2> a, b;
  a.randn();
  b.randn();
  tmech::tensor<double, 3, 2> const I{tmech::eye<double, 3, 2>()};
  tmech::tensor<double, 3, 4> const C{2.0 * tmech::otimes(I, I) + tmech::otimesu(I, I)};
  double xa[9], xb[9], y[9];
  tmech::adaptor<double, 3, 2, tmech::full<3>> va{xa}, vb{xb}, vy{y};
  va = a;
  vb = b;
  auto const check = [&](auto const &expected) {
    tmech::tensor<double, 3, 2> const got{vy};
    EXPECT_EQ(true, tmech::almost_equal(got, tmech::tensor<double, 3, 2>{expected}, 1e-14));
  };
  vy = va + 2.0 * vb;
  check(a + 2.0 * b);
  vy = va * vb;
  check(a * b);
  vy = tmech::trans(va) * vb - va;
  check(tmech::trans(a) * b - a);
  vy = tmech::dcontract(C, va);
  check(tmech::dcontract(C, a));
  vy = va;
  vy = tmech::eval(vy * vb); // the target is an operand
  check(a * b);
  vy = va;
  vy = vy + vy;
  check(2.0 * a);
}


// The target is also an operand: wrapped in tmech::eval, the result must equal
// evaluating into a fresh tensor. SAFE forms need no eval.
template <typename T, std::size_t Dim> void check_contraction_alias() {
  using T1 = tmech::tensor<T, Dim, 1>;
  using T2 = tmech::tensor<T, Dim, 2>;
  using T4 = tmech::tensor<T, Dim, 4>;
  using tmech::dcontract;
  using tmech::otimes;
  using tmech::otimesl;
  using tmech::otimesu;
  using tmech::trans;
  using L2 = tmech::sequence<2>;
  using L34 = tmech::sequence<3, 4>;
  using R12 = tmech::sequence<1, 2>;
  const T1 v0{tmech::randn<T, Dim, 1>()};
  const T2 o0{tmech::randn<T, Dim, 2>()}, s{tmech::randn<T, Dim, 2>()},
      a{tmech::randn<T, Dim, 2>()}, b{tmech::randn<T, Dim, 2>()};
  const T4 O0{tmech::randn<T, Dim, 4>()}, A{tmech::randn<T, Dim, 4>()};
  const double tol{test_tol_v<T>};
#define TMECH_ALIAS_CHECK(Type, init, expr, rhs)                               \
  {                                                                            \
    Type ref;                                                                  \
    {                                                                          \
      Type X{init};                                                            \
      ref = expr;                                                              \
    }                                                                          \
    Type X{init};                                                              \
    X = rhs;                                                                   \
    EXPECT_TRUE(almost_equal_tensor_scaled(X, ref, tol)) << #expr;             \
  }
#define EVAL(Type, init, ...)                                                  \
  TMECH_ALIAS_CHECK(Type, init, (__VA_ARGS__), tmech::eval(__VA_ARGS__))
#define SAFE(Type, init, ...)                                                  \
  TMECH_ALIAS_CHECK(Type, init, (__VA_ARGS__), __VA_ARGS__)
  // left operand
  EVAL(T2, o0, X * s)
  EVAL(T1, v0, X * o0)
  EVAL(T2, o0, dcontract(X, A))
  EVAL(T4, O0, dcontract(X, A))
  EVAL(T4, O0, tmech::inner_product<L34, R12>(X, A))
  EVAL(T4, O0, X * s)
  // right operand
  EVAL(T2, o0, s * X)
  EVAL(T1, v0, o0 * X)
  EVAL(T2, o0, dcontract(A, X))
  EVAL(T4, O0, dcontract(A, X))
  EVAL(T2, o0, tmech::inner_product<L2, L2>(s, X))
  EVAL(T4, O0, s * X)
  // both operands
  EVAL(T2, o0, X * X)
  EVAL(T4, O0, dcontract(X, X))
  // one operand is an expression of the target
  EVAL(T2, o0, (X + a) * X)
  EVAL(T2, o0, X * (X + a))
  EVAL(T2, o0, X * trans(X))
  EVAL(T2, o0, trans(X) * X)
  EVAL(T2, o0, (X * s) * X)
  EVAL(T2, o0, dcontract(otimes(a, b), X))
  EVAL(T2, o0, dcontract(X, otimesu(a, b)))
  EVAL(T2, o0, dcontract(otimesl(a, b), X))
  EVAL(T4, O0, dcontract(otimes(a, b), X))
  EVAL(T4, O0, dcontract(X + A, X))
  // operands evaluated or copied first
  SAFE(T2, o0, trans(X) * s)
  SAFE(T2, o0, (X + a) * s)
  SAFE(T2, o0, (s * X) * a)
  SAFE(T2, o0, a + s * X)
  SAFE(T4, O0, otimes(dcontract(X, a), b))
  // directly evaluated functions
  if constexpr (Dim > 1) { // inv needs dimension 2 or 3
    SAFE(T2, o0, tmech::inv(X))
  }
  SAFE(T2, o0, tmech::adj(X))
  SAFE(T2, o0, tmech::cof(X))
  SAFE(T2, o0, tmech::pow(X, 2))
#undef SAFE
#undef EVAL
#undef TMECH_ALIAS_CHECK
  // the target as left operand, outside the macros
  T2 ref, o{o0};
  ref = o0 * s;
  o = tmech::eval(o * s);
  EXPECT_TRUE(almost_equal_tensor_scaled(o, ref, tol));
  // a contraction added to the target is evaluated first
  o = o0;
  ref = o0 + s * o0;
  o += s * o;
  EXPECT_TRUE(almost_equal_tensor_scaled(o, ref, tol));
}

TEST(gtest, contractionAliasDouble1) { check_contraction_alias<double, 1>(); }
TEST(gtest, contractionAliasDouble2) { check_contraction_alias<double, 2>(); }
TEST(gtest, contractionAliasDouble3) { check_contraction_alias<double, 3>(); }
TEST(gtest, contractionAliasFloat1) { check_contraction_alias<float, 1>(); }
TEST(gtest, contractionAliasFloat2) { check_contraction_alias<float, 2>(); }
TEST(gtest, contractionAliasFloat3) { check_contraction_alias<float, 3>(); }

// An adaptor as target or operand shares memory with the other side.
TEST(gtest, contractionAliasAdaptor) {
  tmech::tensor<double, 3, 2> const a{tmech::randn<double, 3, 2>()},
      s{tmech::randn<double, 3, 2>()};
  tmech::tensor<double, 3, 4> const C{tmech::randn<double, 3, 4>()};
  double x[9];
  tmech::adaptor<double, 3, 2, tmech::full<3>> va{x};
  tmech::tensor<double, 3, 2> ref;
  va = a;
  va = tmech::eval(s * va);
  ref = s * a;
  EXPECT_TRUE(almost_equal_tensor_scaled(tmech::tensor<double, 3, 2>{va}, ref));
  va = a;
  va = tmech::eval(tmech::dcontract(C, va));
  ref = tmech::dcontract(C, a);
  EXPECT_TRUE(almost_equal_tensor_scaled(tmech::tensor<double, 3, 2>{va}, ref));
  tmech::tensor<double, 3, 2> o{a};
  tmech::adaptor<double, 3, 2, tmech::full<3>> vo{o.raw_data()};
  o = tmech::eval(vo * s);
  ref = a * s;
  EXPECT_TRUE(almost_equal_tensor_scaled(o, ref));
}

TEST(gtest, adaptorVoigt2Dsecond) {
  double ptr[3]{1, 2, 3};
  tmech::adaptor<double, 2, 2, tmech::voigt<2>> a(ptr);
  tmech::tensor<double, 2, 2> b{1, 3, 3, 2};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorVoigt3Dsecond) {
  double ptr[6]{1, 2, 3, 4, 5, 6};
  tmech::adaptor<double, 3, 2, tmech::voigt<3>> a(ptr);
  tmech::tensor<double, 3, 2> b{1, 6, 5, 6, 2, 4, 5, 4, 3};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorVoigt2DsecondShear) {
  double ptr[3]{1, 2, 3 * 2};
  tmech::adaptor<double, 2, 2, tmech::voigt<2, true>> a(ptr);
  tmech::tensor<double, 2, 2> b{1, 3, 3, 2};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorVoigt3DsecondShear) {
  double ptr[6]{1, 2, 3, 4 * 2, 5 * 2, 6 * 2};
  tmech::adaptor<double, 3, 2, tmech::voigt<3, true>> a(ptr);
  tmech::tensor<double, 3, 2> b{1, 6, 5, 6, 2, 4, 5, 4, 3};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorVoigt2Dfourth) {
  double ptr[9]{1111, 1122, 1112, 2211, 2222, 2212, 1211, 1222, 1212};
  tmech::adaptor<double, 2, 4, tmech::voigt<2>> a(ptr);
  tmech::tensor<double, 2, 4> b{1111, 1112, 1112, 1122, 1211, 1212, 1212, 1222,
                                1211, 1212, 1212, 1222, 2211, 2212, 2212, 2222};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorVoigt3Dfourth) {
  double ptr[36]{1111, 1122, 1133, 1123, 1113, 1112, 2211, 2222, 2233,
                 2223, 2213, 2212, 3311, 3322, 3333, 3323, 3313, 3312,
                 2311, 2322, 2333, 2323, 2313, 2312, 1311, 1322, 1333,
                 1323, 1313, 1312, 1211, 1222, 1233, 1223, 1213, 1212};
  tmech::adaptor<double, 3, 4, tmech::voigt<3>> a(ptr);
  tmech::tensor<double, 3, 4> b{
      1111, 1112, 1113, 1112, 1122, 1123, 1113, 1123, 1133, 1211, 1212, 1213,
      1212, 1222, 1223, 1213, 1223, 1233, 1311, 1312, 1313, 1312, 1322, 1323,
      1313, 1323, 1333, 1211, 1212, 1213, 1212, 1222, 1223, 1213, 1223, 1233,
      2211, 2212, 2213, 2212, 2222, 2223, 2213, 2223, 2233, 2311, 2312, 2313,
      2312, 2322, 2323, 2313, 2323, 2333, 1311, 1312, 1313, 1312, 1322, 1323,
      1313, 1323, 1333, 2311, 2312, 2313, 2312, 2322, 2323, 2313, 2323, 2333,
      3311, 3312, 3313, 3312, 3322, 3323, 3313, 3323, 3333};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

//==========================================================================
// Mandel notation adaptor tag (isometric √2-weighted packing)
//==========================================================================

// Explicit packing: 2D {11, 22, √2·12}
TEST(gtest, adaptorMandel2Dsecond) {
  const double s = std::sqrt(2.0);
  double ptr[3]{1, 2, s * 3};
  tmech::adaptor<double, 2, 2, tmech::mandel<2>> a(ptr);
  tmech::tensor<double, 2, 2> b{1, 3, 3, 2};
  EXPECT_EQ(true, almost_equal_tensor_scaled(a, b, 1e-14));
}

// Explicit packing: 3D {11, 22, 33, √2·23, √2·13, √2·12} (Voigt ordering)
TEST(gtest, adaptorMandel3Dsecond) {
  const double s = std::sqrt(2.0);
  double ptr[6]{1, 2, 3, s * 4, s * 5, s * 6};
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> a(ptr);
  tmech::tensor<double, 3, 2> b{1, 6, 5, 6, 2, 4, 5, 4, 3};
  EXPECT_EQ(true, almost_equal_tensor_scaled(a, b, 1e-14));
}

// Round-trip: assign a symmetric tensor, read it back unchanged (rank 2 & 4,
// 2D & 3D).
TEST(gtest, adaptorMandelRoundtrip) {
  // rank-2, 3D
  tmech::tensor<double, 3, 2> A{1.1, 0.6, 0.5, 0.6, 2.2, 0.4,
                                0.5, 0.4, 3.3};
  double m2[6];
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> a2(m2);
  a2 = A;
  tmech::tensor<double, 3, 2> A_back;
  A_back = a2;
  EXPECT_EQ(true, almost_equal_tensor_scaled(A, A_back, 1e-14));

  // rank-2, 2D
  tmech::tensor<double, 2, 2> A2d{1.5, 0.9, 0.9, 2.5};
  double m2d[3];
  tmech::adaptor<double, 2, 2, tmech::mandel<2>> a2d(m2d);
  a2d = A2d;
  tmech::tensor<double, 2, 2> A2d_back;
  A2d_back = a2d;
  EXPECT_EQ(true, almost_equal_tensor_scaled(A2d, A2d_back, 1e-14));

  // rank-4, 3D: minor+major symmetric isotropic elasticity tensor
  const auto d = [](std::size_t i, std::size_t j) { return i == j ? 1.0 : 0.0; };
  const double lam = 1.3, mu = 0.7;
  tmech::tensor<double, 3, 4> D;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l)
          D(i, j, k, l) =
              lam * d(i, j) * d(k, l) + mu * (d(i, k) * d(j, l) + d(i, l) * d(j, k));
  double m4[36];
  tmech::adaptor<double, 3, 4, tmech::mandel<3>> a4(m4);
  a4 = D;
  tmech::tensor<double, 3, 4> D_back;
  D_back = a4;
  EXPECT_EQ(true, almost_equal_tensor_scaled(D, D_back, 1e-14));
}

// Isometry: A:B == mandel(A)·mandel(B). This is the property Voigt fails.
TEST(gtest, adaptorMandelIsometry) {
  tmech::tensor<double, 3, 2> A{1.1, 0.6, 0.5, 0.6, 2.2, 0.4, 0.5, 0.4, 3.3};
  tmech::tensor<double, 3, 2> B{2.0, -0.3, 1.2, -0.3, -1.0, -0.8,
                                1.2, -0.8, 0.7};
  double mA[6], mB[6];
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> aA(mA);
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> aB(mB);
  aA = A;
  aB = B;
  double dot = 0.0;
  for (int i = 0; i < 6; ++i) dot += mA[i] * mB[i];
  double AB = 0.0;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j) AB += A(i, j) * B(i, j);
  EXPECT_NEAR(dot, AB, 1e-13);
}

// Rank-4 operator equivalence: mandel(𝔻:X) == mandel4(𝔻)·mandel2(X).
TEST(gtest, adaptorMandelRank4Operator) {
  const auto d = [](std::size_t i, std::size_t j) { return i == j ? 1.0 : 0.0; };
  const double lam = 1.3, mu = 0.7;
  tmech::tensor<double, 3, 4> D;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l)
          D(i, j, k, l) =
              lam * d(i, j) * d(k, l) + mu * (d(i, k) * d(j, l) + d(i, l) * d(j, k));
  tmech::tensor<double, 3, 2> X{1.1, 0.6, 0.5, 0.6, 2.2, 0.4, 0.5, 0.4, 3.3};

  tmech::tensor<double, 3, 2> DX = tmech::dcontract(D, X);

  double m4[36], mX[6];
  tmech::adaptor<double, 3, 4, tmech::mandel<3>> a4(m4);
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> aX(mX);
  a4 = D;
  aX = X;
  double y[6];
  for (int a = 0; a < 6; ++a) {
    double s = 0.0;
    for (int b = 0; b < 6; ++b) s += m4[a * 6 + b] * mX[b];
    y[a] = s;
  }
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> aY(y);
  tmech::tensor<double, 3, 2> Yt;
  Yt = aY;
  EXPECT_EQ(true, almost_equal_tensor_scaled(DX, Yt, 1e-13));
}

// Solve equivalence: the Mandel-space dense LU solution of M·x = r unpacks to
// the tensor solution of 𝔻:X = R. This is the whole point of the √2 scaling.
TEST(gtest, adaptorMandelSolveEquivalence) {
  const auto d = [](std::size_t i, std::size_t j) { return i == j ? 1.0 : 0.0; };
  const double lam = 1.3, mu = 0.7;
  tmech::tensor<double, 3, 4> D;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l)
          D(i, j, k, l) =
              lam * d(i, j) * d(k, l) + mu * (d(i, k) * d(j, l) + d(i, l) * d(j, k));
  tmech::tensor<double, 3, 2> X{1.1, 0.6, 0.5, 0.6, 2.2, 0.4, 0.5, 0.4, 3.3};
  tmech::tensor<double, 3, 2> R = tmech::dcontract(D, X);  // solve D:Z = R -> Z == X

  double M[6][6], r[6];
  {
    double m4[36], mR[6];
    tmech::adaptor<double, 3, 4, tmech::mandel<3>> a4(m4);
    tmech::adaptor<double, 3, 2, tmech::mandel<3>> aR(mR);
    a4 = D;
    aR = R;
    for (int a = 0; a < 6; ++a) {
      for (int b = 0; b < 6; ++b) M[a][b] = m4[a * 6 + b];
      r[a] = mR[a];
    }
  }
  // partial-pivoted Gaussian elimination on the packed 6x6 system
  for (int c = 0; c < 6; ++c) {
    int piv = c;
    for (int rr = c + 1; rr < 6; ++rr)
      if (std::abs(M[rr][c]) > std::abs(M[piv][c])) piv = rr;
    for (int cc = 0; cc < 6; ++cc) std::swap(M[c][cc], M[piv][cc]);
    std::swap(r[c], r[piv]);
    for (int rr = 0; rr < 6; ++rr) {
      if (rr == c) continue;
      const double f = M[rr][c] / M[c][c];
      for (int cc = c; cc < 6; ++cc) M[rr][cc] -= f * M[c][cc];
      r[rr] -= f * r[c];
    }
  }
  double z[6];
  for (int a = 0; a < 6; ++a) z[a] = r[a] / M[a][a];
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> aZ(z);
  tmech::tensor<double, 3, 2> Z;
  Z = aZ;
  EXPECT_EQ(true, almost_equal_tensor_scaled(Z, X, 1e-12));
}

// Free-function packer agrees with the adaptor path.
TEST(gtest, convertTensorToMandel) {
  tmech::tensor<double, 3, 2> A{1.1, 0.6, 0.5, 0.6, 2.2, 0.4, 0.5, 0.4, 3.3};
  double m_free[6], m_adap[6];
  tmech::convert_tensor_to_mandel(A, m_free);
  tmech::adaptor<double, 3, 2, tmech::mandel<3>> a(m_adap);
  a = A;
  double err = 0.0;
  for (int i = 0; i < 6; ++i) err += std::abs(m_free[i] - m_adap[i]);
  EXPECT_NEAR(err, 0.0, 1e-14);
}

TEST(gtest, adaptorFull2Dfirst) {
  double ptr[4]{1, 2};
  tmech::adaptor<double, 2, 1, tmech::full<2>> a(ptr);
  tmech::tensor<double, 2, 1> b{1, 2};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorFull3Dfirst) {
  double ptr[3]{1, 2, 3};
  tmech::adaptor<double, 3, 1, tmech::full<3>> a(ptr);
  tmech::tensor<double, 3, 1> b{1, 2, 3};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorFull2Dsecond) {
  double ptr[4]{11, 12, 21, 22};
  tmech::adaptor<double, 2, 2, tmech::full<2>> a(ptr);
  tmech::tensor<double, 2, 2> b{11, 12, 21, 22};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorFull3Dsecond) {
  double ptr[9]{11, 12, 13, 21, 22, 23, 31, 32, 33};
  tmech::adaptor<double, 3, 2, tmech::full<3>> a(ptr);
  tmech::tensor<double, 3, 2> b{11, 12, 13, 21, 22, 23, 31, 32, 33};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorFull2Dfourth) {
  double ptr[16]{1111, 1112, 1121, 1122, 1211, 1212, 1221, 1222,
                 2111, 2112, 2121, 2122, 2211, 2212, 2221, 2222};
  tmech::adaptor<double, 2, 4, tmech::full<2>> a(ptr);
  tmech::tensor<double, 2, 4> b{1111, 1112, 1121, 1122, 1211, 1212, 1221, 1222,
                                2111, 2112, 2121, 2122, 2211, 2212, 2221, 2222};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

TEST(gtest, adaptorFull3Dfourth) {
  double ptr[81]{
      1111, 1112, 1113, 1121, 1122, 1123, 1131, 1132, 1133, 1211, 1212, 1213,
      1221, 1222, 1223, 1231, 1232, 1233, 1311, 1312, 1313, 1321, 1322, 1323,
      1331, 1332, 1333, 2111, 2112, 2113, 2121, 2122, 2123, 2131, 2132, 2133,
      2211, 2212, 2213, 2221, 2222, 2223, 2231, 2232, 2233, 2311, 2312, 2313,
      2321, 2322, 2323, 2331, 2332, 2333, 3111, 3112, 3113, 3121, 3122, 3123,
      3131, 3132, 3133, 3211, 3212, 3213, 3221, 3222, 3223, 3231, 3232, 3233,
      3311, 3312, 3313, 3321, 3322, 3323, 3331, 3332, 3333};
  tmech::adaptor<double, 3, 4, tmech::full<3>> a(ptr);
  tmech::tensor<double, 3, 4> b{
      1111, 1112, 1113, 1121, 1122, 1123, 1131, 1132, 1133, 1211, 1212, 1213,
      1221, 1222, 1223, 1231, 1232, 1233, 1311, 1312, 1313, 1321, 1322, 1323,
      1331, 1332, 1333, 2111, 2112, 2113, 2121, 2122, 2123, 2131, 2132, 2133,
      2211, 2212, 2213, 2221, 2222, 2223, 2231, 2232, 2233, 2311, 2312, 2313,
      2321, 2322, 2323, 2331, 2332, 2333, 3111, 3112, 3113, 3121, 3122, 3123,
      3131, 3132, 3133, 3211, 3212, 3213, 3221, 3222, 3223, 3231, 3232, 3233,
      3311, 3312, 3313, 3321, 3322, 3323, 3331, 3332, 3333};
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(a, b, std::numeric_limits<double>::epsilon()));
}

//==========================================================================
// Standalone tests — STABILIZED where needed
//==========================================================================

TEST(gtest, exponential_map) {
  tmech::tensor<double, 3, 2> A{9.064107e-01, -4.649874e-01, 4.431378e-01,
                                1.557860e+00, 2.493285e-01,  -3.458549e-01,
                                1.747649e+00, -3.824761e-01, -8.110930e-01};

  tmech::tensor<double, 3, 2> Aexp{
      2.333496383103521e+00, -9.424245337660712e-01, 6.174107765089896e-01,
      2.458154759604529e+00, 7.615487934000856e-01,  1.403592316302926e-01,
      1.701192794766057e+00, -7.849258234991792e-01, 8.233614408596337e-01};
  const auto func_exp = [](auto const &tensor) { return tmech::exp(tensor); };
  EXPECT_EQ(true, almost_equal_tensor_scaled(Aexp, tmech::exp(A), 5e-7));
  EXPECT_EQ(true, almost_equal_tensor_scaled(
                      tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(
                          func_exp, A),
                      tmech::exp(A).derivative(), 5e-7));
}

// symdiff numdiff tests — STABILIZED: fixed matrices
TEST(gtest, symdiff_numdiff_tensor_det) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::det(tensor); };
  auto dA = tmech::cof(A);
  auto dA_num = tmech::num_diff_central(func, A);
  auto dA_ana = symdiff::derivative<1>(tmech::det(Avar), Avar);
  EXPECT_EQ(true, almost_equal_tensor_scaled(dA, dA_num, 5e-6));
  EXPECT_EQ(true, almost_equal_tensor_scaled(dA, dA_ana(std::make_tuple(A)), 5e-6));
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_trace) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::trace(tensor); };
  auto dA_num = tmech::num_diff_central(func, A);
  auto dA_ana = symdiff::derivative<1>(tmech::trace(Avar), Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_norm) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) {
    return std::sqrt(tmech::dcontract(tensor, tensor));
  };
  auto s_func = std::sqrt(
      tmech::inner_product<tmech::sequence<1, 2>, tmech::sequence<1, 2>>(Avar,
                                                                         Avar));
  auto dA_num = tmech::num_diff_central(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_inv) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::inv(tensor); };
  auto s_func = tmech::inv(Avar);
  auto dA_num = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_dcontract_2_2) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) {
    return tmech::dcontract(tensor, tensor);
  };
  auto s_func = tmech::dcontract(Avar, Avar);
  auto dA_num = tmech::num_diff_central(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_dcontract_4_2) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  symdiff::variable<tmech::tensor<double, 3, 4>, 1> Bvar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  tmech::tensor<double, 3, 4> B;
  test_helpers::seeded_randn<double, 3, 4>(B);
  auto func = [&](auto const &tensor) { return tmech::dcontract(B, tensor); };
  auto s_func = tmech::dcontract(Bvar, Avar);
  auto dA_num = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A, B)), 5e-5));
}

TEST(gtest, symdiff_numdiff_tensor_dcontract_4_4) {
  symdiff::variable<tmech::tensor<double, 3, 4>, 0> Avar;
  symdiff::variable<tmech::tensor<double, 3, 4>, 1> Bvar;
  tmech::tensor<double, 3, 4> A;
  tmech::tensor<double, 3, 4> B;
  test_helpers::seeded_randn<double, 3, 4>(A);
  test_helpers::seeded_randn<double, 3, 4>(B);
  auto func = [&](auto const &tensor) { return tmech::dcontract(B, tensor); };
  auto s_func = tmech::dcontract(Bvar, Avar);
  auto dA_num =
      tmech::num_diff_central<tmech::sequence<1, 2, 3, 4, 5, 6, 7, 8>>(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A, B)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_dcontract_2_4) {
  symdiff::variable<tmech::tensor<double, 3, 4>, 0> Avar;
  symdiff::variable<tmech::tensor<double, 3, 2>, 1> Bvar;
  tmech::tensor<double, 3, 4> A;
  tmech::tensor<double, 3, 2> B;
  A.randn();
  B.randn();
  auto func = [&](auto const &tensor) { return tmech::dcontract(B, tensor); };
  auto s_func = tmech::dcontract(Bvar, Avar);
  auto dA_num =
      tmech::num_diff_central<tmech::sequence<1, 2, 3, 4, 5, 6>>(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A, B)), 5e-6));
}

TEST(gtest, symdiff_numdiff_tensor_trans_2) {
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> Avar;
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::trans(tensor); };
  auto s_func = tmech::trans(Avar);
  auto dA_num = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(func, A);
  auto dA_ana = symdiff::derivative<1>(s_func, Avar);
  EXPECT_EQ(true,
            almost_equal_tensor_scaled(dA_num, dA_ana(std::make_tuple(A)), 5e-6));
}

TEST(gtest, numdiff_tensor_det) {
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::det(tensor); };
  auto dA = tmech::cof(A);
  auto dA_num = tmech::num_diff_central(func, A);
  EXPECT_EQ(true, almost_equal_tensor_scaled(dA, dA_num, 5e-6));
}

TEST(gtest, numdiff_tensor_trace) {
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::trace(tensor); };
  auto dA = tmech::eye<double, 3, 2>();
  auto dA_num = tmech::num_diff_central(func, A);
  EXPECT_EQ(true, almost_equal_tensor_scaled(dA, dA_num, 5e-6));
}

TEST(gtest, numdiff_tensor_inv_2) {
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &tensor) { return tmech::inv(tensor); };
  auto dA = -tmech::otimesu(tmech::inv(A), tmech::trans(tmech::inv(A)));
  auto dA_num = tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(func, A);
  EXPECT_EQ(true, almost_equal_tensor_scaled(dA, dA_num, 5e-6));
}

//==========================================================================
// num_diff_central stencil size: higher-order central differences
//==========================================================================

TEST(gtest, numdiffStencilWeights) {
  constexpr auto w1 = tmech::detail::numdiff_stencil<2>::weights();
  constexpr auto w2 = tmech::detail::numdiff_stencil<5>::weights();
  constexpr auto w3 = tmech::detail::numdiff_stencil<7>::weights();
  EXPECT_EQ(w1[0], 0.5);
  EXPECT_DOUBLE_EQ(w2[0], 2.0 / 3.0);
  EXPECT_DOUBLE_EQ(w2[1], -1.0 / 12.0);
  EXPECT_DOUBLE_EQ(w3[0], 3.0 / 4.0);
  EXPECT_DOUBLE_EQ(w3[1], -3.0 / 20.0);
  EXPECT_DOUBLE_EQ(w3[2], 1.0 / 60.0);
}

// Halving h divides the error by 2^(2k): 4, 16 and 64.
TEST(gtest, numdiffStencilConvergenceOrder) {
  auto f = [](double x) { return std::exp(x) * std::sin(2 * x); };
  const double x0 = 0.7;
  const double exact = std::exp(x0) * (std::sin(2 * x0) + 2 * std::cos(2 * x0));
  const double h = 0.1;
  const auto err = [&](double d) { return std::abs(d - exact); };
  EXPECT_NEAR(err(tmech::num_diff_central<void, 2>(f, x0, h)) /
                  err(tmech::num_diff_central<void, 2>(f, x0, h / 2)),
              4.0, 0.2);
  EXPECT_NEAR(err(tmech::num_diff_central<void, 5>(f, x0, h)) /
                  err(tmech::num_diff_central<void, 5>(f, x0, h / 2)),
              16.0, 0.8);
  EXPECT_NEAR(err(tmech::num_diff_central<void, 7>(f, x0, h)) /
                  err(tmech::num_diff_central<void, 7>(f, x0, h / 2)),
              64.0, 3.0);
}

// The higher-order default steps have to pay off without the caller passing h.
TEST(gtest, numdiffStencilDefaultStep) {
  auto f = [](double x) { return std::exp(x) * std::sin(2 * x); };
  const double x0 = 0.7;
  const double exact = std::exp(x0) * (std::sin(2 * x0) + 2 * std::cos(2 * x0));
  EXPECT_NEAR((tmech::num_diff_central<void, 5>(f, x0)), exact, 2e-11);
  EXPECT_NEAR((tmech::num_diff_central<void, 7>(f, x0)), exact, 2e-12);
}

// The default is the two-point rule with h = 1e-7, bit for bit.
TEST(gtest, numdiffStencilDefaultIsTwoPoint) {
  auto f = [](double x) { return x * x * x; };
  const double h = 1e-7;
  const double x0 = 1.3;
  EXPECT_EQ(tmech::num_diff_central(f, x0),
            (f(x0 + h) - f(x0 - h)) * (1.0 / (2 * h)));

  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto g = [](auto const &t) { return t(0, 0) * t(1, 1) * t(2, 2); };
  auto dg = tmech::num_diff_central(g, A);
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t j = 0; j < 3; ++j) {
      auto Ap = A;
      auto Am = A;
      Ap(i, j) += h;
      Am(i, j) -= h;
      EXPECT_EQ(dg(i, j), (g(Ap) - g(Am)) * (1.0 / (2 * h)));
    }
  }
}

// tensor-wrt-scalar with a cubic coefficient: g(s)=s^3*A, dg/ds=3s^2*A. The
// 5-point stencil is exact for a cubic, the 2-point one is not.
TEST(gtest, numdiffStencilTensorWrtScalar) {
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  const double s0 = 1.1;
  auto g = [&](double s) {
    return tmech::tensor<double, 3, 2>(std::pow(s, 3) * A);
  };
  tmech::tensor<double, 3, 2> exact = 3.0 * s0 * s0 * A;
  auto d2 = tmech::num_diff_central<void, 2>(g, s0, 1e-2);
  auto d5 = tmech::num_diff_central<void, 5>(g, s0, 1e-2);
  EXPECT_LT(tmech::norm(d5 - exact), tmech::norm(d2 - exact) * 1e-6);
}

// 1/det(A) is not polynomial in any entry: d/dA = -cof(A)/det(A)^2.
TEST(gtest, numdiffStencilTensorInverseDet) {
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &t) { return 1.0 / tmech::det(t); };
  const double J = tmech::det(A);
  tmech::tensor<double, 3, 2> exact = (-1.0 / (J * J)) * tmech::cof(A);
  EXPECT_TENSOR_NEAR(exact, (tmech::num_diff_central<void, 5>(func, A)), 1e-11,
                     1e-11);
  EXPECT_TENSOR_NEAR(exact, (tmech::num_diff_central<void, 7>(func, A)), 1e-11,
                     1e-11);
}

// d inv(A)_ij / dA_kl = -inv_ik inv_lj, also with the result indices permuted.
TEST(gtest, numdiffStencilTensorWrtTensorPermutation) {
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  auto func = [](auto const &t) { return tmech::inv(t); };
  const tmech::tensor<double, 3, 2> Ai = tmech::inv(A);
  tmech::tensor<double, 3, 4> ijkl, ikjl;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l) {
          ijkl(i, j, k, l) = -Ai(i, k) * Ai(l, j);
          ikjl(i, k, j, l) = ijkl(i, j, k, l);
        }
  using Natural = tmech::sequence<1, 2, 3, 4>;
  using Swapped = tmech::sequence<1, 3, 2, 4>;
  EXPECT_TENSOR_NEAR(ijkl, (tmech::num_diff_central<Natural, 5>(func, A)),
                     1e-11, 1e-11);
  EXPECT_TENSOR_NEAR(ijkl, (tmech::num_diff_central<Natural, 7>(func, A)),
                     1e-11, 1e-11);
  EXPECT_TENSOR_NEAR(ikjl, (tmech::num_diff_central<Swapped, 5>(func, A)),
                     1e-11, 1e-11);
  EXPECT_TENSOR_NEAR(ikjl, (tmech::num_diff_central<Swapped, 7>(func, A)),
                     1e-11, 1e-11);
}

// All stencil sizes of the symmetric variant match the analytic derivative.
TEST(gtest, numdiffStencilSymMatchesAnalytic) {
  using Sym2x2 = std::tuple<tmech::sequence<1, 2>, tmech::sequence<2, 1>>;
  using Sym4x4 =
      std::tuple<tmech::sequence<1, 2, 3, 4>, tmech::sequence<2, 1, 3, 4>,
                 tmech::sequence<1, 2, 4, 3>, tmech::sequence<2, 1, 4, 3>>;
  symdiff::variable<tmech::tensor<double, 3, 2>, 0> x;
  tmech::tensor<double, 3, 2> a{2.0306, 0.162,  2.0208, 0.162, 1.245,
                                0,      2.0208, 0,      2.561};
  auto df = symdiff::derivative<1>(tmech::log(x), x);
  auto ana = df(std::make_tuple(a));
  auto lamb = [](auto const &t) { return tmech::log(t); };
  EXPECT_TENSOR_NEAR(
      (tmech::num_diff_sym_central<Sym2x2, Sym4x4, 2>(lamb, a)), ana, 5e-6,
      5e-6);
  EXPECT_TENSOR_NEAR(
      (tmech::num_diff_sym_central<Sym2x2, Sym4x4, 5>(lamb, a)), ana, 1e-10,
      1e-10);
  EXPECT_TENSOR_NEAR(
      (tmech::num_diff_sym_central<Sym2x2, Sym4x4, 7>(lamb, a)), ana, 1e-10,
      1e-10);
}

// Each sample differs from the argument only in the perturbed symmetric pair:
// no drift is carried over from earlier samples.
TEST(gtest, numdiffStencilSymRestoresBasePoint) {
  using Sym2x2 = std::tuple<tmech::sequence<1, 2>, tmech::sequence<2, 1>>;
  tmech::tensor<double, 3, 2> a{2.0306, 0.162,  2.0208, 0.162, 1.245,
                                0.1,    2.0208, 0.1,    2.561};
  std::size_t max_changed = 0;
  auto func = [&](auto const &t) {
    std::size_t changed = 0;
    for (std::size_t i = 0; i < 9; ++i)
      changed += t.raw_data()[i] != a.raw_data()[i];
    max_changed = std::max(max_changed, changed);
    return tmech::trace(t);
  };
  tmech::num_diff_sym_central<Sym2x2, std::tuple<>, 7>(func, a);
  EXPECT_EQ(max_changed, 2u);
}

//==========================================================================
// Test instantiations
//==========================================================================

absFunction(double, 2, 1);
absFunction(double, 2, 2);
absFunction(double, 2, 4);
absFunction(double, 3, 1);
absFunction(double, 3, 2);
absFunction(double, 3, 4);
absFunction(float, 2, 1);
absFunction(float, 2, 2);
absFunction(float, 2, 4);
absFunction(float, 3, 1);
absFunction(float, 3, 2);
absFunction(float, 3, 4);

absFunctionEvaluate(double, 2, 1);
absFunctionEvaluate(double, 2, 2);
absFunctionEvaluate(double, 2, 4);
absFunctionEvaluate(double, 3, 1);
absFunctionEvaluate(double, 3, 2);
absFunctionEvaluate(double, 3, 4);
absFunctionEvaluate(float, 2, 1);
absFunctionEvaluate(float, 2, 2);
absFunctionEvaluate(float, 2, 4);
absFunctionEvaluate(float, 3, 1);
absFunctionEvaluate(float, 3, 2);
absFunctionEvaluate(float, 3, 4);

inv_function_2(double, 2);
inv_function_2(double, 3);
inv_function_2(float, 2);
inv_function_2(float, 3);

inv_function_4(double, 2);
inv_function_4(double, 3);
inv_function_4(float, 2);
inv_function_4(float, 3);

inv_full_function_4(double, 2);
inv_full_function_4(double, 3);
inv_full_function_4(float, 2);
inv_full_function_4(float, 3);

// Issue #14 — partial-pivoted LU robustness instantiations.
inv_anisotropic_voigt_4(double, 3);
inv_anisotropic_voigt_4(double, 2);
inv_anisotropic_voigt_4(float, 3);
inv_anisotropic_voigt_4(float, 2);

inv_pivoting_required_4(double, 3);
inv_pivoting_required_4(double, 2);
inv_pivoting_required_4(float, 3);
inv_pivoting_required_4(float, 2);

inv_anisotropic_2(double, 3);
inv_anisotropic_2(double, 2);
inv_anisotropic_2(float, 3);
inv_anisotropic_2(float, 2);

inv_voigt_map_1423_anisotropic_4(double, 3);
inv_voigt_map_1423_anisotropic_4(double, 2);
inv_voigt_map_1423_anisotropic_4(float, 3);
inv_voigt_map_1423_anisotropic_4(float, 2);

inv_voigt_map_1324_anisotropic_4(double, 3);
inv_voigt_map_1324_anisotropic_4(double, 2);
inv_voigt_map_1324_anisotropic_4(float, 3);
inv_voigt_map_1324_anisotropic_4(float, 2);

inv_voigt_map_2341_anisotropic_4(double, 3);
inv_voigt_map_2341_anisotropic_4(double, 2);
inv_voigt_map_2341_anisotropic_4(float, 3);
inv_voigt_map_2341_anisotropic_4(float, 2);

compareEqualOperator(double, 2, 1);
compareEqualOperator(double, 2, 2);
compareEqualOperator(double, 2, 4);
compareEqualOperator(double, 3, 1);
compareEqualOperator(double, 3, 2);
compareEqualOperator(double, 3, 4);
compareEqualOperator(float, 2, 1);
compareEqualOperator(float, 2, 2);
compareEqualOperator(float, 2, 4);
compareEqualOperator(float, 3, 1);
compareEqualOperator(float, 3, 2);
compareEqualOperator(float, 3, 4);
compareEqualOperator(complexd, 2, 1);
compareEqualOperator(complexd, 2, 2);
compareEqualOperator(complexd, 2, 4);
compareEqualOperator(complexd, 3, 1);
compareEqualOperator(complexd, 3, 2);
compareEqualOperator(complexd, 3, 4);
compareEqualOperator(complexf, 2, 1);
compareEqualOperator(complexf, 2, 2);
compareEqualOperator(complexf, 2, 4);
compareEqualOperator(complexf, 3, 1);
compareEqualOperator(complexf, 3, 2);
compareEqualOperator(complexf, 3, 4);

compareEqualOperatorFunction(double, 2, 1, abs);
compareEqualOperatorFunction(double, 2, 2, abs);
compareEqualOperatorFunction(double, 2, 4, abs);
compareEqualOperatorFunction(double, 3, 1, abs);
compareEqualOperatorFunction(double, 3, 2, abs);
compareEqualOperatorFunction(double, 3, 4, abs);
compareEqualOperatorFunction(float, 2, 1, abs);
compareEqualOperatorFunction(float, 2, 2, abs);
compareEqualOperatorFunction(float, 2, 4, abs);
compareEqualOperatorFunction(float, 3, 1, abs);
compareEqualOperatorFunction(float, 3, 2, abs);
compareEqualOperatorFunction(float, 3, 4, abs);

compareEqualOperatorFunction(double, 2, 2, inv);
compareEqualOperatorFunction(double, 2, 4, inv);
compareEqualOperatorFunction(double, 3, 2, inv);
compareEqualOperatorFunction(double, 3, 4, inv);
compareEqualOperatorFunction(float, 2, 2, inv);
compareEqualOperatorFunction(float, 2, 4, inv);
compareEqualOperatorFunction(float, 3, 2, inv);
compareEqualOperatorFunction(float, 3, 4, inv);

compareEqualOperatorEvaluate(double, 2, 1);
compareEqualOperatorEvaluate(double, 2, 2);
compareEqualOperatorEvaluate(double, 2, 4);
compareEqualOperatorEvaluate(double, 3, 1);
compareEqualOperatorEvaluate(double, 3, 2);
compareEqualOperatorEvaluate(double, 3, 4);
compareEqualOperatorEvaluate(float, 2, 1);
compareEqualOperatorEvaluate(float, 2, 2);
compareEqualOperatorEvaluate(float, 2, 4);
compareEqualOperatorEvaluate(float, 3, 1);
compareEqualOperatorEvaluate(float, 3, 2);
compareEqualOperatorEvaluate(float, 3, 4);
compareEqualOperatorEvaluate(complexd, 2, 1);
compareEqualOperatorEvaluate(complexd, 2, 2);
compareEqualOperatorEvaluate(complexd, 2, 4);
compareEqualOperatorEvaluate(complexd, 3, 1);
compareEqualOperatorEvaluate(complexd, 3, 2);
compareEqualOperatorEvaluate(complexd, 3, 4);
compareEqualOperatorEvaluate(complexf, 2, 1);
compareEqualOperatorEvaluate(complexf, 2, 2);
compareEqualOperatorEvaluate(complexf, 2, 4);
compareEqualOperatorEvaluate(complexf, 3, 1);
compareEqualOperatorEvaluate(complexf, 3, 2);
compareEqualOperatorEvaluate(complexf, 3, 4);

compareGreaterOperator(double, 2, 1);
compareGreaterOperator(double, 2, 2);
compareGreaterOperator(double, 2, 4);
compareGreaterOperator(double, 3, 1);
compareGreaterOperator(double, 3, 2);
compareGreaterOperator(double, 3, 4);
compareGreaterOperator(float, 2, 1);
compareGreaterOperator(float, 2, 2);
compareGreaterOperator(float, 2, 4);
compareGreaterOperator(float, 3, 1);
compareGreaterOperator(float, 3, 2);
compareGreaterOperator(float, 3, 4);

compareGreaterOperatorEvaluate(double, 2, 1);
compareGreaterOperatorEvaluate(double, 2, 2);
compareGreaterOperatorEvaluate(double, 2, 4);
compareGreaterOperatorEvaluate(double, 3, 1);
compareGreaterOperatorEvaluate(double, 3, 2);
compareGreaterOperatorEvaluate(double, 3, 4);
compareGreaterOperatorEvaluate(float, 2, 1);
compareGreaterOperatorEvaluate(float, 2, 2);
compareGreaterOperatorEvaluate(float, 2, 4);
compareGreaterOperatorEvaluate(float, 3, 1);
compareGreaterOperatorEvaluate(float, 3, 2);
compareGreaterOperatorEvaluate(float, 3, 4);

compareGreaterEqualOperator(double, 2, 1);
compareGreaterEqualOperator(double, 2, 2);
compareGreaterEqualOperator(double, 2, 4);
compareGreaterEqualOperator(double, 3, 1);
compareGreaterEqualOperator(double, 3, 2);
compareGreaterEqualOperator(double, 3, 4);
compareGreaterEqualOperator(float, 2, 1);
compareGreaterEqualOperator(float, 2, 2);
compareGreaterEqualOperator(float, 2, 4);
compareGreaterEqualOperator(float, 3, 1);
compareGreaterEqualOperator(float, 3, 2);
compareGreaterEqualOperator(float, 3, 4);

compareGreaterEqualOperatorEvaluate(double, 2, 1);
compareGreaterEqualOperatorEvaluate(double, 2, 2);
compareGreaterEqualOperatorEvaluate(double, 2, 4);
compareGreaterEqualOperatorEvaluate(double, 3, 1);
compareGreaterEqualOperatorEvaluate(double, 3, 2);
compareGreaterEqualOperatorEvaluate(double, 3, 4);
compareGreaterEqualOperatorEvaluate(float, 2, 1);
compareGreaterEqualOperatorEvaluate(float, 2, 2);
compareGreaterEqualOperatorEvaluate(float, 2, 4);
compareGreaterEqualOperatorEvaluate(float, 3, 1);
compareGreaterEqualOperatorEvaluate(float, 3, 2);
compareGreaterEqualOperatorEvaluate(float, 3, 4);

compareLessOperator(double, 2, 1);
compareLessOperator(double, 2, 2);
compareLessOperator(double, 2, 4);
compareLessOperator(double, 3, 1);
compareLessOperator(double, 3, 2);
compareLessOperator(double, 3, 4);
compareLessOperator(float, 2, 1);
compareLessOperator(float, 2, 2);
compareLessOperator(float, 2, 4);
compareLessOperator(float, 3, 1);
compareLessOperator(float, 3, 2);
compareLessOperator(float, 3, 4);

compareLessOperatorEvaluate(double, 2, 1);
compareLessOperatorEvaluate(double, 2, 2);
compareLessOperatorEvaluate(double, 2, 4);
compareLessOperatorEvaluate(double, 3, 1);
compareLessOperatorEvaluate(double, 3, 2);
compareLessOperatorEvaluate(double, 3, 4);
compareLessOperatorEvaluate(float, 2, 1);
compareLessOperatorEvaluate(float, 2, 2);
compareLessOperatorEvaluate(float, 2, 4);
compareLessOperatorEvaluate(float, 3, 1);
compareLessOperatorEvaluate(float, 3, 2);
compareLessOperatorEvaluate(float, 3, 4);

compareLessEqualOperator(double, 2, 1);
compareLessEqualOperator(double, 2, 2);
compareLessEqualOperator(double, 2, 4);
compareLessEqualOperator(double, 3, 1);
compareLessEqualOperator(double, 3, 2);
compareLessEqualOperator(double, 3, 4);
compareLessEqualOperator(float, 2, 1);
compareLessEqualOperator(float, 2, 2);
compareLessEqualOperator(float, 2, 4);
compareLessEqualOperator(float, 3, 1);
compareLessEqualOperator(float, 3, 2);
compareLessEqualOperator(float, 3, 4);

compareLessEqualOperatorEvaluate(double, 2, 1);
compareLessEqualOperatorEvaluate(double, 2, 2);
compareLessEqualOperatorEvaluate(double, 2, 4);
compareLessEqualOperatorEvaluate(double, 3, 1);
compareLessEqualOperatorEvaluate(double, 3, 2);
compareLessEqualOperatorEvaluate(double, 3, 4);
compareLessEqualOperatorEvaluate(float, 2, 1);
compareLessEqualOperatorEvaluate(float, 2, 2);
compareLessEqualOperatorEvaluate(float, 2, 4);
compareLessEqualOperatorEvaluate(float, 3, 1);
compareLessEqualOperatorEvaluate(float, 3, 2);
compareLessEqualOperatorEvaluate(float, 3, 4);

compareNoEqualOperator(double, 2, 1);
compareNoEqualOperator(double, 2, 2);
compareNoEqualOperator(double, 2, 4);
compareNoEqualOperator(double, 3, 1);
compareNoEqualOperator(double, 3, 2);
compareNoEqualOperator(double, 3, 4);
compareNoEqualOperator(float, 2, 1);
compareNoEqualOperator(float, 2, 2);
compareNoEqualOperator(float, 2, 4);
compareNoEqualOperator(float, 3, 1);
compareNoEqualOperator(float, 3, 2);
compareNoEqualOperator(float, 3, 4);
compareNoEqualOperator(complexd, 2, 1);
compareNoEqualOperator(complexd, 2, 2);
compareNoEqualOperator(complexd, 2, 4);
compareNoEqualOperator(complexd, 3, 1);
compareNoEqualOperator(complexd, 3, 2);
compareNoEqualOperator(complexd, 3, 4);
compareNoEqualOperator(complexf, 2, 1);
compareNoEqualOperator(complexf, 2, 2);
compareNoEqualOperator(complexf, 2, 4);
compareNoEqualOperator(complexf, 3, 1);
compareNoEqualOperator(complexf, 3, 2);
compareNoEqualOperator(complexf, 3, 4);

compareNoEqualOperatorEvaluate(double, 2, 1);
compareNoEqualOperatorEvaluate(double, 2, 2);
compareNoEqualOperatorEvaluate(double, 2, 4);
compareNoEqualOperatorEvaluate(double, 3, 1);
compareNoEqualOperatorEvaluate(double, 3, 2);
compareNoEqualOperatorEvaluate(double, 3, 4);
compareNoEqualOperatorEvaluate(float, 2, 1);
compareNoEqualOperatorEvaluate(float, 2, 2);
compareNoEqualOperatorEvaluate(float, 2, 4);
compareNoEqualOperatorEvaluate(float, 3, 1);
compareNoEqualOperatorEvaluate(float, 3, 2);
compareNoEqualOperatorEvaluate(float, 3, 4);
compareNoEqualOperatorEvaluate(complexd, 2, 1);
compareNoEqualOperatorEvaluate(complexd, 2, 2);
compareNoEqualOperatorEvaluate(complexd, 2, 4);
compareNoEqualOperatorEvaluate(complexd, 3, 1);
compareNoEqualOperatorEvaluate(complexd, 3, 2);
compareNoEqualOperatorEvaluate(complexd, 3, 4);
compareNoEqualOperatorEvaluate(complexf, 2, 1);
compareNoEqualOperatorEvaluate(complexf, 2, 2);
compareNoEqualOperatorEvaluate(complexf, 2, 4);
compareNoEqualOperatorEvaluate(complexf, 3, 1);
compareNoEqualOperatorEvaluate(complexf, 3, 2);
compareNoEqualOperatorEvaluate(complexf, 3, 4);

adjFunction(double, 2);
adjFunction(double, 3);
adjFunction(float, 2);
adjFunction(float, 3);

adjFunctionEvaluate(double, 2);
adjFunctionEvaluate(double, 3);
adjFunctionEvaluate(float, 2);
adjFunctionEvaluate(float, 3);

cofFunction(double, 2);
cofFunction(double, 3);
cofFunction(float, 2);
cofFunction(float, 3);

cofFunctionEvaluate(double, 2);
cofFunctionEvaluate(double, 3);
cofFunctionEvaluate(float, 2);
cofFunctionEvaluate(float, 3);

basisChange2(double, 2);
basisChange2(double, 3);
basisChange2(float, 2);
basisChange2(float, 3);
basisChange2(complexd, 2);
basisChange2(complexd, 3);
basisChange2(complexf, 2);
basisChange2(complexf, 3);

basisChangeEvaluate2(double, 2);
basisChangeEvaluate2(double, 3);
basisChangeEvaluate2(float, 2);
basisChangeEvaluate2(float, 3);
basisChangeEvaluate2(complexd, 2);
basisChangeEvaluate2(complexd, 3);
basisChangeEvaluate2(complexf, 2);
basisChangeEvaluate2(complexf, 3);

basisChange4(double, 2);
basisChange4(double, 3);
basisChange4(float, 2);
basisChange4(float, 3);
basisChange4(complexd, 2);
basisChange4(complexd, 3);
basisChange4(complexf, 2);
basisChange4(complexf, 3);

basisChangeEvaluate4(double, 2);
basisChangeEvaluate4(double, 3);
basisChangeEvaluate4(float, 2);
basisChangeEvaluate4(float, 3);
basisChangeEvaluate4(complexd, 2);
basisChangeEvaluate4(complexd, 3);
basisChangeEvaluate4(complexf, 2);
basisChangeEvaluate4(complexf, 3);

dotProduct(double, 1);
dotProduct(double, 2);
dotProduct(double, 3);
dotProduct(float, 1);
dotProduct(float, 2);
dotProduct(float, 3);
dotProduct(complexd, 1);
dotProduct(complexd, 2);
dotProduct(complexd, 3);
dotProduct(complexf, 1);
dotProduct(complexf, 2);
dotProduct(complexf, 3);

inner_product2(double, 1);
inner_product2(double, 2);
inner_product2(double, 3);
inner_product2(float, 1);
inner_product2(float, 2);
inner_product2(float, 3);
inner_product2(complexd, 1);
inner_product2(complexd, 2);
inner_product2(complexd, 3);
inner_product2(complexf, 1);
inner_product2(complexf, 2);
inner_product2(complexf, 3);

inner_product4(double, 1);
inner_product4(double, 2);
inner_product4(double, 3);
inner_product4(float, 1);
inner_product4(float, 2);
inner_product4(float, 3);
inner_product4(complexd, 1);
inner_product4(complexd, 2);
inner_product4(complexd, 3);
inner_product4(complexf, 1);
inner_product4(complexf, 2);
inner_product4(complexf, 3);

inner_product_lazy(double, 2);
inner_product_lazy(double, 3);
inner_product_lazy(float, 2);
inner_product_lazy(float, 3);
inner_product_lazy(complexd, 2);
inner_product_lazy(complexd, 3);
inner_product_lazy(complexf, 2);
inner_product_lazy(complexf, 3);
contraction_in_place(double, 1);
contraction_in_place(double, 2);
contraction_in_place(double, 3);
contraction_in_place(float, 3);
contraction_in_place(complexd, 2);
contraction_in_place(complexf, 3);
contraction_outer_product(double, 1, 1e-14);
contraction_outer_product(double, 2, 1e-14);
contraction_outer_product(double, 3, 1e-14);
contraction_outer_product(float, 3, 1e-5);
contraction_outer_product(complexd, 3, 1e-14);
contraction_lazy_operand(double, 1, 1e-14);
contraction_lazy_operand(double, 2, 1e-14);
contraction_lazy_operand(double, 3, 1e-14);
contraction_lazy_operand(float, 3, 1e-5);
contraction_lazy_operand(complexd, 3, 1e-14);

outer_product2(double, 1);
outer_product2(double, 2);
outer_product2(double, 3);
outer_product2(float, 1);
outer_product2(float, 2);
outer_product2(float, 3);
outer_product2(complexd, 1);
outer_product2(complexd, 2);
outer_product2(complexd, 3);
outer_product2(complexf, 1);
outer_product2(complexf, 2);
outer_product2(complexf, 3);

outer_product4(double, 1);
outer_product4(double, 2);
outer_product4(double, 3);
outer_product4(float, 1);
outer_product4(float, 2);
outer_product4(float, 3);
outer_product4(complexd, 1);
outer_product4(complexd, 2);
outer_product4(complexd, 3);
outer_product4(complexf, 1);
outer_product4(complexf, 2);
outer_product4(complexf, 3);

otimes_family(double, 1);
otimes_family(double, 2);
otimes_family(double, 3);
otimes_family(float, 1);
otimes_family(float, 2);
otimes_family(float, 3);
otimes_family(complexd, 1);
otimes_family(complexd, 2);
otimes_family(complexd, 3);
otimes_family(complexf, 1);
otimes_family(complexf, 2);
otimes_family(complexf, 3);

outer_product_repeated_index(double, 1);
outer_product_repeated_index(double, 2);
outer_product_repeated_index(double, 3);
outer_product_repeated_index(float, 1);
outer_product_repeated_index(float, 2);
outer_product_repeated_index(float, 3);
adaptor_full_inverse(double, 2);
adaptor_full_inverse(double, 3);
adaptor_full_inverse(float, 2);
adaptor_full_inverse(float, 3);

transposition_second_order_tensors(double, 1);
transposition_second_order_tensors(double, 2);
transposition_second_order_tensors(double, 3);
transposition_second_order_tensors(float, 1);
transposition_second_order_tensors(float, 2);
transposition_second_order_tensors(float, 3);
transposition_second_order_tensors(complexf, 1);
transposition_second_order_tensors(complexf, 2);
transposition_second_order_tensors(complexf, 3);
transposition_second_order_tensors(complexd, 1);
transposition_second_order_tensors(complexd, 2);
transposition_second_order_tensors(complexd, 3);

transposition_fourth_order_tensors(double, 1);
transposition_fourth_order_tensors(double, 2);
transposition_fourth_order_tensors(double, 3);
transposition_fourth_order_tensors(float, 1);
transposition_fourth_order_tensors(float, 2);
transposition_fourth_order_tensors(float, 3);
transposition_fourth_order_tensors(complexf, 1);
transposition_fourth_order_tensors(complexf, 2);
transposition_fourth_order_tensors(complexf, 3);
transposition_fourth_order_tensors(complexd, 1);
transposition_fourth_order_tensors(complexd, 2);
transposition_fourth_order_tensors(complexd, 3);

left_transposition_fourth_order_tensors(double, 1);
left_transposition_fourth_order_tensors(double, 2);
left_transposition_fourth_order_tensors(double, 3);
left_transposition_fourth_order_tensors(float, 1);
left_transposition_fourth_order_tensors(float, 2);
left_transposition_fourth_order_tensors(float, 3);
left_transposition_fourth_order_tensors(complexf, 1);
left_transposition_fourth_order_tensors(complexf, 2);
left_transposition_fourth_order_tensors(complexf, 3);
left_transposition_fourth_order_tensors(complexd, 1);
left_transposition_fourth_order_tensors(complexd, 2);
left_transposition_fourth_order_tensors(complexd, 3);

powFunction(double, 2);
powFunction(double, 3);
powFunction(float, 2);
powFunction(float, 3);
powFunction(complexd, 2);
powFunction(complexd, 3);
powFunction(complexf, 2);
powFunction(complexf, 3);

powFunctionEvaluate(double, 2);
powFunctionEvaluate(double, 3);
powFunctionEvaluate(float, 2);
powFunctionEvaluate(float, 3);
powFunctionEvaluate(complexd, 2);
powFunctionEvaluate(complexd, 3);
powFunctionEvaluate(complexf, 2);
powFunctionEvaluate(complexf, 3);

leviCivitaSymbol(double);
leviCivitaSymbol(float);
leviCivitaSymbol(complexf);
leviCivitaSymbol(complexd);
crossProduct(double, 3);
crossProduct(float, 3);
crossProduct(complexf, 3);
crossProduct(complexd, 3);

symmetricPart(float, 2);
symmetricPart(float, 3);
symmetricPart(double, 2);
symmetricPart(double, 3);
symmetricPart(complexf, 2);
symmetricPart(complexf, 3);
symmetricPart(complexd, 2);
symmetricPart(complexd, 3);

symmetricPartEvaluate(float, 2);
symmetricPartEvaluate(float, 3);
symmetricPartEvaluate(double, 2);
symmetricPartEvaluate(double, 3);
symmetricPartEvaluate(complexf, 2);
symmetricPartEvaluate(complexf, 3);
symmetricPartEvaluate(complexd, 2);
symmetricPartEvaluate(complexd, 3);

skewSymmetricPart(float, 2);
skewSymmetricPart(float, 3);
skewSymmetricPart(double, 2);
skewSymmetricPart(double, 3);
skewSymmetricPart(complexf, 2);
skewSymmetricPart(complexf, 3);
skewSymmetricPart(complexd, 2);
skewSymmetricPart(complexd, 3);

skewSymmetricPartEvaluate(float, 2);
skewSymmetricPartEvaluate(float, 3);
skewSymmetricPartEvaluate(double, 2);
skewSymmetricPartEvaluate(double, 3);
skewSymmetricPartEvaluate(complexf, 2);
skewSymmetricPartEvaluate(complexf, 3);
skewSymmetricPartEvaluate(complexd, 2);
skewSymmetricPartEvaluate(complexd, 3);

Trace(float, 1);
Trace(float, 2);
Trace(float, 3);
Trace(double, 1);
Trace(double, 2);
Trace(double, 3);
Trace(complexf, 1);
Trace(complexf, 2);
Trace(complexf, 3);
Trace(complexd, 1);
Trace(complexd, 2);
Trace(complexd, 3);

deviatoricPart(float, 2);
deviatoricPart(float, 3);
deviatoricPart(double, 2);
deviatoricPart(double, 3);
deviatoricPart(complexf, 2);
deviatoricPart(complexf, 3);
deviatoricPart(complexd, 2);
deviatoricPart(complexd, 3);

deviatoricPartEvaluate(float, 2);
deviatoricPartEvaluate(float, 3);
deviatoricPartEvaluate(double, 2);
deviatoricPartEvaluate(double, 3);
deviatoricPartEvaluate(complexf, 2);
deviatoricPartEvaluate(complexf, 3);
deviatoricPartEvaluate(complexd, 2);
deviatoricPartEvaluate(complexd, 3);

volumetricPart(float, 1);
volumetricPart(float, 2);
volumetricPart(float, 3);
volumetricPart(double, 1);
volumetricPart(double, 2);
volumetricPart(double, 3);
volumetricPart(complexf, 1);
volumetricPart(complexf, 2);
volumetricPart(complexf, 3);
volumetricPart(complexd, 1);
volumetricPart(complexd, 2);
volumetricPart(complexd, 3);

DoubleContractionLeft(double, 2, 2, 4);
DoubleContractionLeft(double, 3, 2, 4);
DoubleContractionLeft(float, 2, 2, 4);
DoubleContractionLeft(float, 3, 2, 4);
DoubleContractionLeft(complexd, 2, 2, 4);
DoubleContractionLeft(complexd, 3, 2, 4);
DoubleContractionLeft(complexf, 2, 2, 4);
DoubleContractionLeft(complexf, 3, 2, 4);

DoubleContractionRight(double, 2, 2, 4);
DoubleContractionRight(double, 3, 2, 4);
DoubleContractionRight(float, 2, 2, 4);
DoubleContractionRight(float, 3, 2, 4);
DoubleContractionRight(complexd, 2, 2, 4);
DoubleContractionRight(complexd, 3, 2, 4);
DoubleContractionRight(complexf, 2, 2, 4);
DoubleContractionRight(complexf, 3, 2, 4);

DoubleContractionRight(double, 2, 4, 4);
DoubleContractionRight(double, 3, 4, 4);
DoubleContractionRight(float, 2, 4, 4);
DoubleContractionRight(float, 3, 4, 4);
DoubleContractionRight(complexd, 2, 4, 4);
DoubleContractionRight(complexd, 3, 4, 4);
DoubleContractionRight(complexf, 2, 4, 4);
DoubleContractionRight(complexf, 3, 4, 4);

SingleContraction(double, 2, 2, 2);
SingleContraction(double, 3, 2, 2);
SingleContraction(float, 2, 2, 2);
SingleContraction(float, 3, 2, 2);
SingleContraction(complexd, 2, 2, 2);
SingleContraction(complexd, 3, 2, 2);
SingleContraction(complexf, 2, 2, 2);
SingleContraction(complexf, 3, 2, 2);

symmetric_eigenvalue_problem(double, sqrt, std::sqrt);
symmetric_eigenvalue_problem(float, sqrt, std::sqrt);
symmetric_eigenvalue_problem(double, log, std::log);
symmetric_eigenvalue_problem(float, log, std::log);
symmetric_eigenvalue_problem(double, exp_sym, std::exp);
symmetric_eigenvalue_problem(float, exp_sym, std::exp);
symmetric_eigenvalue_problem(double, negative, negative_value);
symmetric_eigenvalue_problem(float, negative, negative_value);
symmetric_eigenvalue_problem(double, positive, positive_value);
symmetric_eigenvalue_problem(float, positive, positive_value);

signDecomposition(double, 2);
signDecomposition(double, 3);
signDecomposition(float, 2);
signDecomposition(float, 3);
signDecompositionEvaluate(double, 2);
signDecompositionEvaluate(double, 3);
signDecompositionEvaluate(float, 2);
signDecompositionEvaluate(float, 3);

positive_and_negavtive_decomposition(double, 2);
positive_and_negavtive_decomposition(double, 3);
positive_and_negavtive_decomposition(float, 2);
positive_and_negavtive_decomposition(float, 3);

derivatives_polar_decomposition_eigen(double, 2);
derivatives_polar_decomposition_eigen(double, 3);

derivatives_polar_decomposition_newton(double, 2);
derivatives_polar_decomposition_newton(double, 3);

productRuleScalar(double);
sumRuleScalar(double);
minRuleScalar(double);
expVarScalar(double);
expFuncScalar(double);
logVarScalar(double);
logFuncScalar(double);
sqrtVarScalar(double);
sqrtFuncScalar(double);
absVarScalar(double);
absFuncScalar(double);
cosVarScalar(double);
cosFuncScalar(double);
sinVarScalar(double);
sinFuncScalar(double);
tanVarScalar(double);
tanFuncScalar(double);
powVaraScalar(double);
powFuncaScalar(double);
powVarbScalar(double);
powFuncbScalar(double);
powVarcScalar(double);
powFunccScalar(double);

productRuleScalar(float);
sumRuleScalar(float);
minRuleScalar(float);
expVarScalar(float);
expFuncScalar(float);
logVarScalar(float);
logFuncScalar(float);
sqrtVarScalar(float);
sqrtFuncScalar(float);
absVarScalar(float);
absFuncScalar(float);
cosVarScalar(float);
cosFuncScalar(float);
sinVarScalar(float);
sinFuncScalar(float);
tanVarScalar(float);
tanFuncScalar(float);
powVaraScalar(float);
powFuncaScalar(float);
powVarbScalar(float);
powFuncbScalar(float);
powVarcScalar(float);
powFunccScalar(float);

productRuleTensor(double, 3, 2);
productRuleTensor(double, 2, 2);
addRuleTensor(double, 3, 2);
addRuleTensor(double, 2, 2);
minRuleTensor(double, 3, 2);
minRuleTensor(double, 2, 2);

lambdaTensor(double, 3, 2, inv);
lambdaTensor(double, 2, 2, inv);
lambdaTensor(double, 3, 2, cof);
lambdaTensor(double, 2, 2, cof);
lambdaTensor(double, 3, 2, adj);
lambdaTensor(double, 2, 2, adj);
lambdaTensor(double, 3, 2, vol);
lambdaTensor(double, 2, 2, vol);
lambdaTensorSym_3(double, 2, dev);
lambdaTensorSym_3(double, 2, sqrt);
lambdaTensorSym_3(double, 2, exp_sym);
lambdaTensorSym_3(double, 2, log);
lambdaTensorSym_3(double, 2, positive);
lambdaTensorSym_3(double, 2, negative);

//==========================================================================
// Direct coverage for previously untested subsystems:
//   GEMM (single contraction), the eigen-decomposition public API, randu,
//   the symdiff Newton solver, and inverse edge cases.
//==========================================================================

// --- GEMM / single contraction: analytically known 3x3 product ---
TEST(gtest, gemm_single_contraction_3x3_known) {
  tmech::tensor<double, 3, 2> A{1, 2, 3, 4, 5, 6, 7, 8, 9};
  tmech::tensor<double, 3, 2> B{9, 8, 7, 6, 5, 4, 3, 2, 1};
  tmech::tensor<double, 3, 2> expected{30,  24,  18, 84, 69,
                                       54,  138, 114, 90};
  tmech::tensor<double, 3, 2> C = A * B;
  EXPECT_TRUE(tmech::almost_equal(C, expected, 5e-7));
}

// --- GEMM: identity is neutral for both operand orders, dim 2 and 3 ---
TEST(gtest, gemm_identity_is_neutral) {
  tmech::tensor<double, 2, 2> A2{1.5, -2.0, 0.25, 3.0};
  tmech::tensor<double, 2, 2> C2 = A2 * tmech::eye<double, 2, 2>();
  EXPECT_TRUE(tmech::almost_equal(C2, A2, 5e-7));

  auto A3 = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  tmech::tensor<double, 3, 2> C3 = tmech::eye<double, 3, 2>() * A3;
  EXPECT_TRUE(tmech::almost_equal(C3, A3, 5e-7));
}

// --- Eigen-decomposition public API: spectral reconstruction + sorting ---
TEST(gtest, eigen_decomposition_reconstructs_symmetric_3x3) {
  tmech::tensor<double, 3, 2> A =
      tmech::sym(test_helpers::well_conditioned_rank2<double, 3>());
  auto eig = tmech::eigen_decomposition(A);
  const auto [eigval, eigvec] = eig.decompose();

  // A == sum_i lambda_i (n_i (x) n_i)
  tmech::tensor<double, 3, 2> R =
      eigval[0] * tmech::otimes(eigvec[0], eigvec[0]);
  for (std::size_t i = 1; i < 3; ++i) {
    R += eigval[i] * tmech::otimes(eigvec[i], eigvec[i]);
  }
  EXPECT_TRUE(tmech::almost_equal(R, A, 5e-6));

  // eigenvalues are returned in a monotonic (sorted) order
  const bool ascending =
      (eigval[0] <= eigval[1]) && (eigval[1] <= eigval[2]);
  const bool descending =
      (eigval[0] >= eigval[1]) && (eigval[1] >= eigval[2]);
  EXPECT_TRUE(ascending || descending);
}

// --- near-repeated eigenvalues: the analytic 3x3 path lost accuracy there (issue #37) ---
namespace near_repeated {
inline tmech::tensor<double, 3, 2> stretch_plus(double a, double c, std::size_t k, std::size_t l, double h) {
  tmech::tensor<double, 3, 2> F;
  F(0, 0) = a;
  F(1, 1) = a;
  F(2, 2) = c;
  F(k, l) += h;
  return F;
}
// every F whose F F^T has two eigenvalues split by 1e-14 ... 1e-9
inline std::vector<tmech::tensor<double, 3, 2>> cases() {
  std::vector<tmech::tensor<double, 3, 2>> out;
  for (double h : {1e-7, 1e-6, 1e-5})
    for (std::size_t k = 0; k < 3; ++k)
      for (std::size_t l = 0; l < 3; ++l) {
        out.push_back(stretch_plus(1.15, 1.0, k, l, h));
        out.push_back(stretch_plus(1.24, 1.0, k, l, h));
        out.push_back(stretch_plus(1.18, 0.9516, k, l, h));
      }
  out.push_back(stretch_plus(1.2, 1.2, 0, 0, 0.0)); // all three equal
  out.push_back(stretch_plus(1.15, 1.0, 0, 0, 0.0)); // exactly a pair
  return out;
}
inline tmech::tensor<double, 3, 2> fd_log_V(tmech::tensor<double, 3, 2> const &F, std::size_t k, std::size_t l, double h) {
  tmech::tensor<double, 3, 2> Fp{F}, Fm{F};
  Fp(k, l) += h;
  Fm(k, l) -= h;
  tmech::tensor<double, 3, 2> const lp{tmech::log(tmech::tensor<double, 3, 2>{tmech::polar_decomposition(Fp).V()})};
  tmech::tensor<double, 3, 2> const lm{tmech::log(tmech::tensor<double, 3, 2>{tmech::polar_decomposition(Fm).V()})};
  return tmech::tensor<double, 3, 2>{(lp - lm) / (2 * h)};
}
} // namespace near_repeated

TEST(gtest, eigen_decomposition_near_repeated_eigenpairs_are_accurate) {
  for (auto const &F : near_repeated::cases()) {
    for (auto const &A : {tmech::tensor<double, 3, 2>{tmech::trans(F) * F}, tmech::tensor<double, 3, 2>{F * tmech::trans(F)}}) {
      auto eig = tmech::eigen_decomposition(A);
      const auto [lam, v] = eig.decompose();
      tmech::tensor<double, 3, 2> sum;
      for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 1>{A * v[i] - lam[i] * v[i]}), 1e-13 * tmech::norm(A));
        sum += tmech::otimes(v[i], v[i]);
      }
      EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{sum - tmech::eye<double, 3, 2>()}), 1e-14);
      // the eigenbases are projectors that sum to the identity, whatever the split
      auto eig2 = tmech::eigen_decomposition(A);
      eig2.decompose_eigenbasis();
      const auto basis = eig2.eigenbasis();
      tmech::tensor<double, 3, 2> basis_sum;
      for (auto i : eig2.non_repeated_eigenvalues_index()) {
        EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{basis[i] * basis[i] - basis[i]}), 1e-13);
        basis_sum += basis[i];
      }
      EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{basis_sum - tmech::eye<double, 3, 2>()}), 1e-13);
    }
  }
}

TEST(gtest, isotropic_tensor_functions_near_repeated_eigenvalues) {
  for (auto const &F : near_repeated::cases()) {
    tmech::tensor<double, 3, 2> const b{F * tmech::trans(F)};
    tmech::tensor<double, 3, 2> const s{tmech::sqrt(b)};
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{s * s - b}), 1e-13 * tmech::norm(b));
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{s - tmech::trans(s)}), 1e-14);
    tmech::tensor<double, 3, 2> const l{tmech::log(b)};
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{tmech::tensor<double, 3, 2>{tmech::exp_sym(l)} - b}), 1e-12 * tmech::norm(b));
  }
}

TEST(gtest, polar_decomposition_near_repeated_stretches) {
  for (auto const &F : near_repeated::cases()) {
    auto pol = tmech::polar_decomposition(F);
    tmech::tensor<double, 3, 2> const V{pol.V()}, R{pol.R()}, U{pol.U()};
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{V - tmech::trans(V)}), 1e-13);
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{V * V - F * tmech::trans(F)}), 1e-13 * tmech::norm(F));
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{R * U - F}), 1e-13 * tmech::norm(F));
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{tmech::trans(R) * R - tmech::eye<double, 3, 2>()}), 1e-13);
  }
}

// the symptom of issue #37: a central difference of ln V with h = 1e-7 across exactly repeated stretches
TEST(gtest, log_strain_finite_difference_is_stable_at_repeated_stretches) {
  for (auto const &[a, c] : {std::pair{1.15, 1.0}, std::pair{1.24, 1.0}, std::pair{1.18, 0.9516}}) {
    auto const F = near_repeated::stretch_plus(a, c, 0, 0, 0.0);
    auto pol = tmech::polar_decomposition(F);
    tmech::tensor<double, 3, 2> const V{pol.V()};
    auto lg = tmech::log(V);
    tmech::tensor<double, 3, 2> const value{lg};
    tmech::tensor<double, 3, 4> const chain{tmech::dcontract(tmech::tensor<double, 3, 4>{lg.derivative()}, tmech::tensor<double, 3, 4>{pol.V().derivative()})};
    for (double h : {1e-6, 1e-7, 1e-8}) {
      tmech::tensor<double, 3, 4> fd;
      for (std::size_t k = 0; k < 3; ++k)
        for (std::size_t l = 0; l < 3; ++l) {
          auto const d = near_repeated::fd_log_V(F, k, l, h);
          for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j < 3; ++j)
              fd(i, j, k, l) = d(i, j);
        }
      EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 4>{chain - fd}) / tmech::norm(chain), 1e-6) << "a = " << a << " h = " << h;
    }
  }
}

// --- issue #37 follow-up: any scale, any sign, rotated frames, both dimensions, repeat calls ---
namespace near_repeated {
inline tmech::tensor<double, 3, 2> rotation() {
  double const s14{std::sqrt(14.0)};
  tmech::tensor<double, 3, 1> const n{1.0 / s14, 2.0 / s14, 3.0 / s14};
  double const c{std::cos(0.7)}, s{std::sin(0.7)};
  tmech::tensor<double, 3, 2> K;
  K(0, 1) = -n(2); K(0, 2) = n(1); K(1, 0) = n(2); K(1, 2) = -n(0); K(2, 0) = -n(1); K(2, 1) = n(0);
  return tmech::tensor<double, 3, 2>{c * tmech::eye<double, 3, 2>() + s * K + (1 - c) * tmech::otimes(n, n)};
}
inline tmech::tensor<double, 3, 2> rotated_diag(double l0, double l1, double l2) {
  auto const R = rotation();
  tmech::tensor<double, 3, 2> D;
  D(0, 0) = l0; D(1, 1) = l1; D(2, 2) = l2;
  return tmech::tensor<double, 3, 2>{R * D * tmech::trans(R)};
}
} // namespace near_repeated

TEST(gtest, eigen_decomposition_rotated_near_repeated_any_scale_and_sign) {
  for (double delta : {1e-6, 1e-8, 1e-10, 1e-12, 1e-14, 0.0}) {
    for (double scale : {1.0, -1.0, 1e-10, 1e10}) {
      tmech::tensor<double, 3, 2> const A{scale * near_repeated::rotated_diag(1.0, 1.0 + delta, 2.0)};
      auto eig = tmech::eigen_decomposition(A);
      const auto [lam, v] = eig.decompose();
      tmech::tensor<double, 3, 2> sum;
      for (std::size_t i = 0; i < 3; ++i) {
        EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 1>{A * v[i] - lam[i] * v[i]}), 1e-14 * tmech::norm(A)) << delta << " " << scale;
        EXPECT_NEAR(tmech::norm(v[i]), 1.0, 1e-14);
        sum += tmech::otimes(v[i], v[i]);
      }
      EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{sum - tmech::eye<double, 3, 2>()}), 1e-14);
      std::array<double, 3> expected{scale, scale * (1.0 + delta), 2.0 * scale};
      std::sort(expected.begin(), expected.end());
      std::array<double, 3> got{lam[0], lam[1], lam[2]};
      std::sort(got.begin(), got.end());
      for (std::size_t i = 0; i < 3; ++i)
        EXPECT_NEAR(got[i], expected[i], 1e-14 * std::fabs(scale)) << delta << " " << scale;
    }
  }
}

TEST(gtest, eigen_decomposition_decompose_is_idempotent) {
  tmech::tensor<double, 3, 2> A3;
  A3(0, 0) = 3; A3(1, 1) = 1; A3(2, 2) = 2;
  auto eig3 = tmech::eigen_decomposition(A3);
  const auto [l1, v1] = eig3.decompose();
  std::array<double, 3> const first{l1[0], l1[1], l1[2]};
  const auto [l2, v2] = eig3.decompose();
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(l2[i], first[i]);
    EXPECT_NEAR(tmech::norm(v2[i]), 1.0, 1e-15);
    EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 1>{A3 * v2[i] - l2[i] * v2[i]}), 1e-15);
  }
  tmech::tensor<double, 2, 2> A2;
  A2(0, 0) = 2; A2(1, 1) = 1;
  auto eig2 = tmech::eigen_decomposition(A2);
  eig2.decompose();
  const auto [m, w] = eig2.decompose();
  EXPECT_DOUBLE_EQ(m[0], 1.0);
  EXPECT_DOUBLE_EQ(m[1], 2.0);
  EXPECT_NEAR(tmech::norm(w[0]), 1.0, 1e-15);
  EXPECT_NEAR(tmech::norm(w[1]), 1.0, 1e-15);
  tmech::tensor<double, 3, 2> const Z;
  auto eigz = tmech::eigen_decomposition(Z);
  eigz.decompose();
  const auto [lz, vz] = eigz.decompose();
  for (std::size_t i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(lz[i], 0.0);
    EXPECT_NEAR(tmech::norm(vz[i]), 1.0, 1e-15);
  }
}

// log(sA) = log(s) I + log(A), so d log(sA)/d(sA) = (1/s) d log(A)/dA at every scale
TEST(gtest, isotropic_tensor_function_derivative_is_scale_invariant) {
  tmech::tensor<double, 3, 2> const A{1e-8 * near_repeated::rotated_diag(1.0, 2.0, 3.0)};
  tmech::tensor<double, 3, 2> const B{1e8 * A};
  tmech::tensor<double, 3, 4> const dA{tmech::log(A).derivative()};
  tmech::tensor<double, 3, 4> const dB{tmech::log(B).derivative()};
  EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 4>{dA - 1e8 * dB}) / tmech::norm(dA), 1e-12);
}

// a wide spectrum must not merge its close pair: the divided difference (ln 2 - ln 1)/(2 - 1) is exact
TEST(gtest, isotropic_tensor_function_derivative_wide_spectrum) {
  tmech::tensor<double, 3, 2> A;
  A(0, 0) = 1; A(1, 1) = 2; A(2, 2) = 1e8;
  tmech::tensor<double, 3, 4> const D{tmech::log(A).derivative()};
  EXPECT_NEAR(D(0, 0, 0, 0), 1.0, 1e-14);
  EXPECT_NEAR(D(1, 1, 1, 1), 0.5, 1e-14);
  EXPECT_NEAR(D(2, 2, 2, 2), 1e-8, 1e-22);
  EXPECT_NEAR(D(0, 1, 0, 1), 0.5 * std::log(2.0), 1e-14);
}

// exp near zero: f(lambda_i) - f(lambda_j) cancels although the eigenvalues are well separated
TEST(gtest, isotropic_tensor_function_derivative_exp_near_zero) {
  tmech::tensor<double, 3, 2> const A{1e-9 * near_repeated::rotated_diag(1.0, 2.0, 3.0)};
  tmech::tensor<double, 3, 2> const H{tmech::sym(near_repeated::rotated_diag(0.3, -1.1, 0.7))};
  tmech::tensor<double, 3, 4> const D{tmech::exp(A).derivative()};
  tmech::tensor<double, 3, 2> const expected{H + 0.5 * (A * H + H * A)};
  EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 2>{tmech::dcontract(D, H) - expected}) / tmech::norm(H), 1e-12);
}

// second derivative at near-repeated eigenvalues against a central difference of the
// first: second divided differences of close eigenvalues must not cancel
TEST(gtest, isotropic_tensor_function_second_derivative_near_repeated) {
  tmech::tensor<double, 3, 2> H;
  H(0, 0) = 0.3; H(1, 1) = -1.1; H(2, 2) = 0.7;
  H(0, 1) = H(1, 0) = 0.5; H(0, 2) = H(2, 0) = -0.2; H(1, 2) = H(2, 1) = 0.4;
  double const h{1e-5};
  for (double base : {1.0, 5.0}) for (double gap : {1e-7, 1e-10}) {
    tmech::tensor<double, 3, 2> const A{near_repeated::rotated_diag(base, base + gap, 2.0 * base + 1.0)};
    tmech::tensor<double, 3, 2> const Ap{A + h * H}, Am{A - h * H};
    auto check = [&](auto make, char const *name) {
      tmech::tensor<double, 3, 4> const fd{(tmech::tensor<double, 3, 4>{make(Ap).derivative()} - tmech::tensor<double, 3, 4>{make(Am).derivative()}) / (2 * h)};
      tmech::tensor<double, 3, 6> const D2{make(A).second_derivative()};
      tmech::tensor<double, 3, 4> const action{tmech::dcontract(D2, H)};
      EXPECT_LT(tmech::norm(tmech::tensor<double, 3, 4>{action - fd}) / tmech::norm(fd), 1e-7) << name << " base = " << base << " gap = " << gap;
    };
    check([](tmech::tensor<double, 3, 2> const &X) { return tmech::log(X); }, "log");
    check([](tmech::tensor<double, 3, 2> const &X) { return tmech::exp_sym(X); }, "exp");
    check([](tmech::tensor<double, 3, 2> const &X) { return tmech::sqrt(X); }, "sqrt");
  }
}

// higher orders in single precision follow the double-precision result
TEST(gtest, isotropic_tensor_function_higher_order_float) {
  tmech::tensor<double, 3, 2> const A{near_repeated::rotated_diag(1.3, 1.3 + 1e-3, 2.4)};
  tmech::tensor<float, 3, 2> Af;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      Af(i, j) = static_cast<float>(A(i, j));
  auto const d3 = tmech::log(A).derivative<3>();
  auto const f3 = tmech::log(Af).derivative<3>();
  auto const d4 = tmech::exp_sym(A).derivative<4>();
  auto const f4 = tmech::exp_sym(Af).derivative<4>();
  double diff3{0}, norm3{0}, diff4{0}, norm4{0};
  for (std::size_t i = 0; i < d3.size(); ++i) {
    diff3 = std::max(diff3, std::fabs(d3.raw_data()[i] - static_cast<double>(f3.raw_data()[i])));
    norm3 = std::max(norm3, std::fabs(d3.raw_data()[i]));
  }
  for (std::size_t i = 0; i < d4.size(); ++i) {
    diff4 = std::max(diff4, std::fabs(d4.raw_data()[i] - static_cast<double>(f4.raw_data()[i])));
    norm4 = std::max(norm4, std::fabs(d4.raw_data()[i]));
  }
  EXPECT_LT(diff3, 1e-4 * norm3);
  EXPECT_LT(diff4, 1e-4 * norm4);
  float const scalar{tmech::confluent_divided_difference(tmech::isotropic_sqrt{}, std::array<float, 5>{2.f, 2.001f, 2.002f, 2.5f, 3.f})};
  double const reference{tmech::confluent_divided_difference(tmech::isotropic_sqrt{}, std::array<double, 5>{2., static_cast<double>(2.001f), static_cast<double>(2.002f), 2.5, 3.})};
  EXPECT_NEAR(static_cast<double>(scalar), reference, 1e-4 * std::fabs(reference));
}

TEST(gtest, eigen_decomposition_2D_negative_and_near_repeated) {
  tmech::tensor<double, 2, 2> N;
  N(0, 0) = -1; N(1, 1) = -2;
  {
    auto eig = tmech::eigen_decomposition(N);
    const auto [lam, v] = eig.decompose();
    EXPECT_DOUBLE_EQ(lam[0], -2.0);
    EXPECT_DOUBLE_EQ(lam[1], -1.0);
    EXPECT_NEAR(std::fabs(v[0](1)), 1.0, 1e-15);
    EXPECT_NEAR(std::fabs(v[1](0)), 1.0, 1e-15);
  }
  for (double b : {1e-7, 1e-9, 1e-12}) {
    tmech::tensor<double, 2, 2> A;
    A(0, 0) = 1; A(1, 1) = 1; A(0, 1) = b; A(1, 0) = b;
    auto eig = tmech::eigen_decomposition(A);
    const auto [lam, v] = eig.decompose();
    EXPECT_NEAR(lam[0], 1.0 - b, 3e-16) << b;
    EXPECT_NEAR(lam[1], 1.0 + b, 3e-16) << b;
    for (std::size_t i = 0; i < 2; ++i)
      EXPECT_LT(tmech::norm(tmech::tensor<double, 2, 1>{A * v[i] - lam[i] * v[i]}), 1e-15) << b;
    tmech::tensor<double, 2, 2> const L{tmech::log(A)};
    EXPECT_NEAR(L(0, 1), b, 3e-16 + 1e-6 * b) << b;
  }
}

// --- randu: generated values respect the requested [a, b) bounds ---
TEST(gtest, randu_within_bounds) {
  tmech::tensor<double, 3, 2> A = tmech::randu<double, 3, 2>(0.0, 1.0);
  for (std::size_t i = 0; i < A.size(); ++i) {
    const double v = A.raw_data()[i];
    EXPECT_TRUE(std::isfinite(v));
    EXPECT_GE(v, 0.0);
    EXPECT_LE(v, 1.0);
  }
}

// --- symdiff Newton solver: a 2-equation nonlinear system converges ---
namespace test_newton {
struct nonlinear_system {
  using value_type = double;
  template <typename VectorX>
  inline auto operator()(VectorX const &X) {
    symdiff::variable<value_type, 0> x1;
    symdiff::variable<value_type, 1> x2;
    symdiff::real<value_type, 1, 0, 1> _1;
    symdiff::real<value_type, 4, 0, 1> _4;
    auto R1 = x1 * x1 + x2 * x2 - _4;
    auto R2 = x1 * x1 - x2 + _1;
    auto J11 = symdiff::derivative<1>(R1, x1);
    auto J12 = symdiff::derivative<1>(R1, x2);
    auto J21 = symdiff::derivative<1>(R2, x1);
    auto J22 = symdiff::derivative<1>(R2, x2);
    auto R = std::make_tuple(R1(X), R2(X));
    auto J = std::make_tuple(std::make_tuple(J11(X), J12(X)),
                             std::make_tuple(J21(X), J22(X)));
    return std::make_tuple(J, R);
  }
};
} // namespace test_newton

TEST(gtest, symdiff_general_newton_raphson_converges) {
  test_newton::nonlinear_system sys;
  auto X = std::make_tuple(1.0, 2.0);
  const auto [iter, norm, x_new] =
      tmech::general_newton_raphson_iterate(sys, X, 1e-10, std::size_t{50});
  const double x1 = std::get<0>(x_new);
  const double x2 = std::get<1>(x_new);
  // residuals must vanish at the converged solution
  EXPECT_NEAR(x1 * x1 + x2 * x2 - 4.0, 0.0, 1e-8);
  EXPECT_NEAR(x1 * x1 - x2 + 1.0, 0.0, 1e-8);
  EXPECT_LT(norm, 1e-8);
  (void)iter;
}

// --- inverse edge cases: identity, round-trip, and A * inv(A) == I ---
TEST(gtest, inverse_identity_and_roundtrip_3x3) {
  tmech::tensor<double, 3, 2> I = tmech::eye<double, 3, 2>();
  EXPECT_TRUE(tmech::almost_equal(tmech::inv(I), I, 5e-7));

  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 3>();
  tmech::tensor<double, 3, 2> Ainv = tmech::inv(A);
  tmech::tensor<double, 3, 2> Ainvinv = tmech::inv(Ainv);
  EXPECT_TRUE(tmech::almost_equal(Ainvinv, A, 5e-6));

  tmech::tensor<double, 3, 2> AAinv = A * tmech::inv(A);
  EXPECT_TRUE(tmech::almost_equal(AAinv, I, 5e-6));
}

TEST(gtest, inverse_identity_and_roundtrip_2x2) {
  tmech::tensor<double, 2, 2> I = tmech::eye<double, 2, 2>();
  auto A = test_helpers::well_conditioned_nonsym_rank2<double, 2>();
  tmech::tensor<double, 2, 2> AAinv = A * tmech::inv(A);
  EXPECT_TRUE(tmech::almost_equal(AAinv, I, 5e-6));
}

// --- try_inv / try_invf: singular rank-4 operands (issue #52) ---
namespace try_inverse {

template <typename T, std::size_t Dim> using t4 = tmech::tensor<T, Dim, 4>;

// minor symmetric identity with the (0,0,0,0) entry, a Voigt pivot, set to p
template <typename T, std::size_t Dim> t4<T, Dim> minor_diagonal(T const p) {
  auto const I{tmech::eye<T, Dim, 2>()};
  t4<T, Dim> A{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * T(0.5)};
  A(0, 0, 0, 0) = p;
  return A;
}

// identity of the full (invf) convention with the (0,0,0,0) pivot set to p
template <typename T, std::size_t Dim> t4<T, Dim> full_diagonal(T const p) {
  auto const I{tmech::eye<T, Dim, 2>()};
  t4<T, Dim> A{tmech::otimesu(I, I)};
  A(0, 0, 0, 0) = p;
  return A;
}

// try_* runs the same factorization as inv / invf, so the entries are identical
template <typename T, std::size_t Dim>
void expect_identical(t4<T, Dim> const &A, t4<T, Dim> const &B) {
  EXPECT_TRUE(std::equal(A.raw_data(), A.raw_data() + Dim * Dim * Dim * Dim, B.raw_data()));
}

template <typename T, std::size_t Dim> void pivot_boundary() {
  using limits = std::numeric_limits<T>;
  // 2^(max_exponent - 1) is the largest finite power of two
  T const smallest_regular{std::ldexp(T(1), 1 - limits::max_exponent)};
  T const largest_singular{std::ldexp(T(1), -limits::max_exponent)};

  for (T const p : {T(0), -T(0), limits::denorm_min(), largest_singular,
                    -largest_singular, limits::quiet_NaN()}) {
    EXPECT_FALSE(tmech::try_inv(minor_diagonal<T, Dim>(p)).has_value()) << p;
    EXPECT_FALSE(tmech::try_invf(full_diagonal<T, Dim>(p)).has_value()) << p;
  }
  for (T const p : {smallest_regular, -smallest_regular, limits::min(),
                    limits::epsilon()}) {
    auto const minor{tmech::try_inv(minor_diagonal<T, Dim>(p))};
    ASSERT_TRUE(minor.has_value()) << p;
    EXPECT_EQ(T(1) / p, (*minor)(0, 0, 0, 0));
    auto const full{tmech::try_invf(full_diagonal<T, Dim>(p))};
    ASSERT_TRUE(full.has_value()) << p;
    EXPECT_EQ(T(1) / p, (*full)(0, 0, 0, 0));
  }
}

template <typename T, std::size_t Dim> void singular_and_regular() {
  auto const I{tmech::eye<T, Dim, 2>()};
  t4<T, Dim> const IIsym{(tmech::otimesu(I, I) + tmech::otimesl(I, I)) * T(0.5)};
  t4<T, Dim> const II{tmech::otimesu(I, I)};
  t4<T, Dim> const IxI{tmech::otimes(I, I)};
  T const eps{std::is_same_v<T, float> ? T(1e-5) : T(1e-12)};
  using s12 = tmech::sequence<1, 2>;
  using s34 = tmech::sequence<3, 4>;
  using s14 = tmech::sequence<1, 4>;
  using s23 = tmech::sequence<2, 3>;
  using sf = tmech::sequence<1, 3, 4, 2>;
  using sn = tmech::sequence<1, 2, 3, 4>;

  // major and minor symmetric: isotropic stiffness is regular, I x I is not
  t4<T, Dim> const C{T(4) * IIsym + T(3) * IxI};
  t4<T, Dim> const C_outer{tmech::basis_change<sf>(C)};
  auto const C_inv{tmech::try_inv(C)};
  ASSERT_TRUE(C_inv.has_value());
  expect_identical<T, Dim>(*C_inv, t4<T, Dim>{tmech::inv(C)});
  EXPECT_TRUE(tmech::almost_equal(tmech::dcontract(*C_inv, C), IIsym, eps));
  auto const C_explicit{tmech::try_inv(C, s12(), s34())};
  ASSERT_TRUE(C_explicit.has_value());
  expect_identical<T, Dim>(*C_explicit, *C_inv);
  auto const C_perm{tmech::try_inv(C_outer, s14(), s23())};
  ASSERT_TRUE(C_perm.has_value());
  expect_identical<T, Dim>(*C_perm, t4<T, Dim>{tmech::inv(C_outer, s14(), s23())});
  EXPECT_FALSE(tmech::try_inv(IxI).has_value());
  EXPECT_FALSE(tmech::try_inv(t4<T, Dim>{tmech::basis_change<sf>(IxI)}, s14(), s23()).has_value());

  // minor symmetric, major asymmetric
  t4<T, Dim> M{C};
  M(0, 0, 1, 1) += T(1);
  auto const M_inv{tmech::try_inv(M)};
  ASSERT_TRUE(M_inv.has_value());
  expect_identical<T, Dim>(*M_inv, t4<T, Dim>{tmech::inv(M)});
  t4<T, Dim> M_singular{C};
  for (std::size_t k = 0; k < Dim; ++k)
    for (std::size_t l = 0; l < Dim; ++l)
      M_singular(0, 0, k, l) = T(0);
  EXPECT_FALSE(tmech::try_inv(M_singular).has_value());

  // full: II is regular, IIsym is only invertible on symmetric tensors
  t4<T, Dim> const F{C + T(2) * II};
  auto const F_inv{tmech::try_invf(F)};
  ASSERT_TRUE(F_inv.has_value());
  expect_identical<T, Dim>(*F_inv, t4<T, Dim>{tmech::invf(F)});
  EXPECT_TRUE(tmech::almost_equal(tmech::dcontract(*F_inv, F), II, eps));
  auto const F_id{tmech::try_invf(F, sn())};
  ASSERT_TRUE(F_id.has_value());
  expect_identical<T, Dim>(*F_id, *F_inv);
  t4<T, Dim> const F_outer{tmech::basis_change<sf>(F)};
  using back = tmech::sequence<1, 4, 2, 3>;
  auto const F_perm{tmech::try_invf(F_outer, back())};
  ASSERT_TRUE(F_perm.has_value());
  expect_identical<T, Dim>(*F_perm, t4<T, Dim>{tmech::invf(F_outer, back())});
  EXPECT_TRUE(tmech::try_inv(IIsym).has_value());
  EXPECT_FALSE(tmech::try_invf(IIsym).has_value());
  EXPECT_FALSE(tmech::try_invf(IIsym, sn()).has_value());
  EXPECT_FALSE(tmech::try_invf(t4<T, Dim>{tmech::basis_change<sf>(IIsym)}, back()).has_value());

  // lazy and temporary operands
  auto const lazy{tmech::try_inv(C + C)};
  ASSERT_TRUE(lazy.has_value());
  EXPECT_TRUE(tmech::almost_equal(*lazy, t4<T, Dim>{T(0.5) * *C_inv}, eps));
  EXPECT_FALSE(tmech::try_inv(C - C).has_value());
  EXPECT_FALSE(tmech::try_invf(F - F).has_value());

  // invertible although the determinant underflows
  T const tiny{std::sqrt(std::numeric_limits<T>::min())};
  EXPECT_TRUE(tmech::try_inv(t4<T, Dim>{tiny * IIsym}).has_value());
  EXPECT_TRUE(tmech::try_invf(t4<T, Dim>{tiny * II}).has_value());
}

// 0.1 + 0.2 != 0.3: singular only up to round-off, so there is a value
template <std::size_t Dim> void near_singular() {
  auto A{minor_diagonal<double, Dim>(1.0)};
  A(0, 0, 1, 1) = 0.1 + 0.2;
  A(1, 1, 0, 0) = 1.0;
  A(1, 1, 1, 1) = 0.3;
  auto const A_inv{tmech::try_inv(A)};
  ASSERT_TRUE(A_inv.has_value());
  EXPECT_GT(std::abs((*A_inv)(0, 0, 0, 0)), 1e15);
  EXPECT_TRUE(std::isfinite((*A_inv)(0, 0, 0, 0)));
  expect_identical<double, Dim>(*A_inv, t4<double, Dim>{tmech::inv(A)});
}

// a 1x1x1x1 tensor takes the closed form, with the same pivot boundary
template <typename T> void dimension_one() {
  using limits = std::numeric_limits<T>;
  using s13 = tmech::sequence<1, 3>;
  using s24 = tmech::sequence<2, 4>;
  using sn = tmech::sequence<1, 2, 3, 4>;
  t4<T, 1> A;
  for (T const p : {T(0), -T(0), limits::denorm_min(), limits::quiet_NaN()}) {
    A(0, 0, 0, 0) = p;
    EXPECT_FALSE(tmech::try_inv(A).has_value()) << p;
    EXPECT_FALSE(tmech::try_inv(A, s13(), s24()).has_value()) << p;
    EXPECT_FALSE(tmech::try_invf(A).has_value()) << p;
    EXPECT_FALSE(tmech::try_invf(A, sn()).has_value()) << p;
  }
  A(0, 0, 0, 0) = T(4);
  for (auto const &A_inv : {tmech::try_inv(A), tmech::try_inv(A, s13(), s24()),
                            tmech::try_invf(A), tmech::try_invf(A, sn())}) {
    ASSERT_TRUE(A_inv.has_value());
    EXPECT_EQ(T(0.25), (*A_inv)(0, 0, 0, 0));
  }
}

} // namespace try_inverse

TEST(gtest, try_inv_near_singular_is_inverted) {
  try_inverse::near_singular<2>();
  try_inverse::near_singular<3>();
}

TEST(gtest, try_inv_dim1) {
  try_inverse::dimension_one<double>();
  try_inverse::dimension_one<float>();
}

TEST(gtest, try_inv_pivot_boundary) {
  try_inverse::pivot_boundary<double, 2>();
  try_inverse::pivot_boundary<double, 3>();
  try_inverse::pivot_boundary<float, 2>();
  try_inverse::pivot_boundary<float, 3>();
}

TEST(gtest, try_inv_singular_and_regular) {
  try_inverse::singular_and_regular<double, 2>();
  try_inverse::singular_and_regular<double, 3>();
  try_inverse::singular_and_regular<float, 2>();
  try_inverse::singular_and_regular<float, 3>();
}

// --- second derivative of isotropic tensor functions at every eigenvalue multiplicity (issue #40) ---
namespace second_derivative {
template <std::size_t Dim> using t2 = tmech::tensor<double, Dim, 2>;
template <std::size_t Dim> using t4 = tmech::tensor<double, Dim, 4>;
template <std::size_t Dim> using t6 = tmech::tensor<double, Dim, 6>;

struct log_f {
  template <typename A> static auto apply(A const &a) { return tmech::log(a); }
  static double second(double l) { return -1.0 / (l * l); }
};
struct sqrt_f {
  template <typename A> static auto apply(A const &a) { return tmech::sqrt(a); }
  static double second(double l) { return -0.25 / (l * std::sqrt(l)); }
};
struct exp_f {
  template <typename A> static auto apply(A const &a) { return tmech::exp_sym(a); }
  static double second(double l) { return std::exp(l); }
};

// Q diag(lambda) Q^T with a rotation that aligns no eigenvector with a basis vector
template <std::size_t Dim> t2<Dim> spectral(std::array<double, Dim> const &lambda) {
  t2<Dim> D;
  for (std::size_t i = 0; i < Dim; ++i)
    D(i, i) = lambda[i];
  t2<Dim> Q{tmech::eye<double, Dim, 2>()};
  Q(0, 0) = std::cos(0.4);
  Q(0, 1) = -std::sin(0.4);
  Q(1, 0) = std::sin(0.4);
  Q(1, 1) = std::cos(0.4);
  if constexpr (Dim == 3) {
    t2<Dim> R{tmech::eye<double, Dim, 2>()};
    R(1, 1) = std::cos(0.7);
    R(1, 2) = -std::sin(0.7);
    R(2, 1) = std::sin(0.7);
    R(2, 2) = std::cos(0.7);
    Q = t2<Dim>{Q * R};
  }
  return t2<Dim>{Q * D * tmech::trans(Q)};
}

// max |D2 - central difference of derivative()| over symmetric perturbations, relative to max |difference|;
// at a repeated eigenvalue the step splits it and derivative() loses eps/split there, so take h = 1e-4
template <typename F, std::size_t Dim> double fd_error(t2<Dim> const &A, double const h = 1e-6) {
  t6<Dim> const D2{F::apply(A).second_derivative()};
  double err{0}, scale{0};
  for (std::size_t k = 0; k < Dim; ++k)
    for (std::size_t m = 0; m < Dim; ++m) {
      t2<Dim> dA;
      dA(k, m) += h / 2;
      dA(m, k) += h / 2;
      t4<Dim> const fd{(t4<Dim>{F::apply(t2<Dim>{A + dA}).derivative()} - t4<Dim>{F::apply(t2<Dim>{A - dA}).derivative()}) / (2 * h)};
      for (std::size_t a = 0; a < Dim; ++a)
        for (std::size_t b = 0; b < Dim; ++b)
          for (std::size_t c = 0; c < Dim; ++c)
            for (std::size_t d = 0; d < Dim; ++d) {
              err = std::max(err, std::abs(D2(a, b, c, d, k, m) - fd(a, b, c, d)));
              scale = std::max(scale, std::abs(fd(a, b, c, d)));
            }
    }
  return err / scale;
}

template <std::size_t Dim> double max_abs(t6<Dim> const &X) {
  double r{0};
  for (std::size_t i = 0; i < X.size(); ++i)
    r = std::max(r, std::abs(X.raw_data()[i]));
  return r;
}

template <typename F, std::size_t Dim> double relative_difference(t2<Dim> const &A, t2<Dim> const &B) {
  t6<Dim> const DA{F::apply(A).second_derivative()}, DB{F::apply(B).second_derivative()};
  return max_abs<Dim>(t6<Dim>{DA - DB}) / max_abs<Dim>(DA);
}

// at A = lambda I: f(A + H) = f(lambda) I + f'(lambda) H + f''(lambda) H H / 2 + O(H^3), so D2[H, H] = f'' H H
template <typename F, std::size_t Dim> double isotropic_point_error(double lambda) {
  t2<Dim> H;
  for (std::size_t i = 0; i < Dim; ++i)
    for (std::size_t j = 0; j < Dim; ++j)
      H(i, j) = 0.1 * static_cast<double>(1 + i + 2 * j) + 0.1 * static_cast<double>(1 + j + 2 * i);
  t2<Dim> const A{lambda * tmech::eye<double, Dim, 2>()};
  t6<Dim> const D2{F::apply(A).second_derivative()};
  t2<Dim> const got{tmech::dcontract(t4<Dim>{tmech::dcontract(D2, H)}, H)};
  t2<Dim> const expected{F::second(lambda) * H * H};
  return tmech::norm(t2<Dim>{got - expected}) / tmech::norm(expected);
}
} // namespace second_derivative

TEST(gtest, isotropic_tensor_function_second_derivative_distinct_eigenvalues) {
  using namespace second_derivative;
  EXPECT_LT((fd_error<log_f, 3>(spectral<3>({1.5, 1.2, 0.8}))), 1e-7);
  EXPECT_LT((fd_error<sqrt_f, 3>(spectral<3>({1.5, 1.2, 0.8}))), 1e-7);
  EXPECT_LT((fd_error<log_f, 2>(spectral<2>({1.5, 0.8}))), 1e-7);
  EXPECT_LT((fd_error<sqrt_f, 2>(spectral<2>({1.5, 0.8}))), 1e-7);
  EXPECT_LT((fd_error<exp_f, 3>(spectral<3>({-2.0, -0.5, 0.3}), 1e-4)), 1e-7);
  EXPECT_LT((fd_error<exp_f, 3>(spectral<3>({1e-3, -1e-3, 0.0}), 1e-4)), 1e-7);
}

TEST(gtest, isotropic_tensor_function_second_derivative_repeated_pair) {
  using namespace second_derivative;
  EXPECT_LT((fd_error<log_f, 3>(spectral<3>({1.5, 1.5, 0.8}), 1e-4)), 1e-6);
  EXPECT_LT((fd_error<log_f, 3>(spectral<3>({0.8, 1.5, 1.5}), 1e-4)), 1e-6);
  EXPECT_LT((fd_error<sqrt_f, 3>(spectral<3>({1.5, 1.5, 0.8}), 1e-4)), 1e-6);
  EXPECT_LT((fd_error<sqrt_f, 3>(spectral<3>({0.8, 1.5, 1.5}), 1e-4)), 1e-6);
  EXPECT_LT((fd_error<exp_f, 3>(spectral<3>({-1.0, -1.0, 0.5}), 1e-4)), 1e-6);
}

TEST(gtest, isotropic_tensor_function_second_derivative_float_matches_double) {
  using namespace second_derivative;
  for (auto const &A : {spectral<3>({1.5, 1.2, 0.8}), spectral<3>({1.5, 1.5, 0.8}), spectral<3>({1.3, 1.3, 1.3})}) {
    tmech::tensor<float, 3, 2> Af;
    for (std::size_t i = 0; i < 3; ++i)
      for (std::size_t j = 0; j < 3; ++j)
        Af(i, j) = static_cast<float>(A(i, j));
    tmech::tensor<float, 3, 6> const Df{tmech::log(Af).second_derivative()};
    t6<3> const D{tmech::log(A).second_derivative()};
    t6<3> diff;
    for (std::size_t i = 0; i < D.size(); ++i)
      diff.raw_data()[i] = D.raw_data()[i] - static_cast<double>(Df.raw_data()[i]);
    EXPECT_LT(max_abs<3>(diff), 1e-4 * max_abs<3>(D));
  }
}

TEST(gtest, isotropic_tensor_function_second_derivative_all_equal) {
  using namespace second_derivative;
  EXPECT_LT((isotropic_point_error<log_f, 3>(1.3)), 1e-12);
  EXPECT_LT((isotropic_point_error<sqrt_f, 3>(1.3)), 1e-12);
  EXPECT_LT((isotropic_point_error<log_f, 2>(1.3)), 1e-12);
  EXPECT_LT((isotropic_point_error<sqrt_f, 2>(1.3)), 1e-12);
}

TEST(gtest, isotropic_tensor_function_second_derivative_continuous_near_repeated) {
  using namespace second_derivative;
  for (double const gap : {1e-4, 1e-6, 1e-9}) {
    EXPECT_LT((relative_difference<log_f, 3>(spectral<3>({1.5, 1.5, 0.8}), spectral<3>({1.5, 1.5 + gap, 0.8}))), 10 * gap + 1e-7) << gap;
    EXPECT_LT((relative_difference<log_f, 3>(spectral<3>({1.3, 1.3, 1.3}), spectral<3>({1.3, 1.3 + gap, 1.3 + 2 * gap}))), 10 * gap + 1e-7) << gap;
    EXPECT_LT((relative_difference<sqrt_f, 2>(spectral<2>({1.3, 1.3}), spectral<2>({1.3, 1.3 + gap}))), 10 * gap + 1e-7) << gap;
  }
  EXPECT_LT((fd_error<log_f, 3>(spectral<3>({1.5, 1.5 + 1e-5, 0.8}))), 1e-5);
}

TEST(gtest, isotropic_tensor_function_second_derivative_symmetries) {
  using namespace second_derivative;
  for (auto const &A : {spectral<3>({1.5, 1.2, 0.8}), spectral<3>({1.5, 1.5, 0.8}), spectral<3>({1.3, 1.3, 1.3})}) {
    t6<3> const D2{tmech::log(A).second_derivative()};
    double const s{max_abs<3>(D2)};
    EXPECT_LT(max_abs<3>(t6<3>{D2 - tmech::basis_change<tmech::sequence<2, 1, 3, 4, 5, 6>>(D2)}), 1e-13 * s);
    EXPECT_LT(max_abs<3>(t6<3>{D2 - tmech::basis_change<tmech::sequence<1, 2, 4, 3, 5, 6>>(D2)}), 1e-13 * s);
    EXPECT_LT(max_abs<3>(t6<3>{D2 - tmech::basis_change<tmech::sequence<1, 2, 3, 4, 6, 5>>(D2)}), 1e-13 * s);
    EXPECT_LT(max_abs<3>(t6<3>{D2 - tmech::basis_change<tmech::sequence<1, 2, 5, 6, 3, 4>>(D2)}), 1e-13 * s);
  }
}

// --- isotropic tensor functions of a functor object with parameters ---
namespace stateful_function {
using second_derivative::t2;
using second_derivative::t4;
using second_derivative::t6;

// Seth-Hill strain of the eigenvalues x of C: (x^(m/2) - 1)/m, ln(x)/2 for m = 0
struct seth_hill {
  double m;
  double apply(double x) const { return m == 0 ? std::log(x) / 2 : (std::pow(x, m / 2) - 1) / m; }
  double derivative(double x) const { return std::pow(x, m / 2 - 1) / 2; }
  double second_derivative(double x) const { return (m / 2 - 1) * std::pow(x, m / 2 - 2) / 2; }
};

template <int TwiceM> struct seth_hill_f {
  template <typename A> static auto apply(A const &a) { return tmech::isotropic_tensor_function(a, seth_hill{TwiceM / 2.0}); }
  static double second(double x) { return seth_hill{TwiceM / 2.0}.second_derivative(x); }
};

template <std::size_t Dim> double rel(t2<Dim> const &a, t2<Dim> const &b) { return tmech::norm(t2<Dim>{a - b}) / tmech::norm(b); }
template <std::size_t Dim> double rel(t4<Dim> const &a, t4<Dim> const &b) { return tmech::norm(t4<Dim>{a - b}) / tmech::norm(b); }
} // namespace stateful_function

TEST(gtest, isotropic_tensor_function_functor_object_values) {
  using namespace stateful_function;
  t2<3> const A{second_derivative::spectral<3>({1.5, 1.2, 0.8})}, I{tmech::eye<double, 3, 2>()};
  EXPECT_LT(rel<3>(t2<3>{tmech::isotropic_tensor_function(A, seth_hill{0})}, t2<3>{0.5 * tmech::log(A)}), 1e-14);
  EXPECT_LT(rel<3>(t2<3>{tmech::isotropic_tensor_function(A, seth_hill{1})}, t2<3>{tmech::sqrt(A) - I}), 1e-14);
  EXPECT_LT(rel<3>(t2<3>{tmech::isotropic_tensor_function(A, seth_hill{2})}, t2<3>{0.5 * (A - I)}), 1e-14);
  EXPECT_LT(rel<3>(t2<3>{tmech::isotropic_tensor_function(A, seth_hill{-2})}, t2<3>{0.5 * (I - tmech::inv(A))}), 1e-14);
  // a copy keeps the parameter
  auto const f{tmech::isotropic_tensor_function(A, seth_hill{1})};
  auto g{f};
  EXPECT_LT(rel<3>(t2<3>{g}, t2<3>{tmech::sqrt(A) - I}), 1e-14);
}

TEST(gtest, isotropic_tensor_function_functor_object_derivatives) {
  using namespace stateful_function;
  using second_derivative::fd_error;
  using second_derivative::spectral;
  for (auto const &A : {spectral<3>({1.5, 1.2, 0.8}), spectral<3>({1.5, 1.5, 0.8}), spectral<3>({1.3, 1.3, 1.3})}) {
    auto ln{tmech::log(A)};
    auto e0{tmech::isotropic_tensor_function(A, seth_hill{0})};
    EXPECT_LT(rel<3>(t4<3>{e0.derivative()}, t4<3>{0.5 * ln.derivative()}), 1e-14);
    t6<3> const d2{e0.second_derivative()}, d2_ln{0.5 * ln.second_derivative()};
    EXPECT_LT(second_derivative::max_abs<3>(t6<3>{d2 - d2_ln}), 1e-14 * second_derivative::max_abs<3>(d2_ln));
    // Green-Lagrange: derivative I^sym/2, no second derivative
    auto e2{tmech::isotropic_tensor_function(A, seth_hill{2})};
    t4<3> const Is{0.5 * (tmech::otimesu(tmech::eye<double, 3, 2>(), tmech::eye<double, 3, 2>()) +
                          tmech::otimesl(tmech::eye<double, 3, 2>(), tmech::eye<double, 3, 2>()))};
    EXPECT_LT(rel<3>(t4<3>{e2.derivative()}, t4<3>{0.5 * Is}), 1e-14);
    EXPECT_LT(second_derivative::max_abs<3>(t6<3>{e2.second_derivative()}), 1e-14);
  }
  EXPECT_LT((fd_error<seth_hill_f<3>, 3>(spectral<3>({1.5, 1.2, 0.8}))), 1e-7);
  EXPECT_LT((fd_error<seth_hill_f<-4>, 3>(spectral<3>({1.5, 1.2, 0.8}))), 1e-7);
  EXPECT_LT((fd_error<seth_hill_f<1>, 3>(spectral<3>({1.5, 1.5, 0.8}), 1e-4)), 1e-6);
  EXPECT_LT((fd_error<seth_hill_f<6>, 2>(spectral<2>({1.5, 0.8}))), 1e-7);
  EXPECT_LT((second_derivative::isotropic_point_error<seth_hill_f<3>, 3>(1.3)), 1e-12);
}

// A rank-8 by rank-2 double contraction has 729 GEMV rows; it must compile
// and agree with a plain loop over the contracted indices.
TEST(gtest, dcontract_rank8_rank2_matches_loop) {
  using T8 = tmech::tensor<double, 3, 8>;
  using T2 = tmech::tensor<double, 3, 2>;
  T8 A;
  T2 B;
  test_helpers::seeded_randn(A);
  test_helpers::seeded_randn(B);

  const tmech::tensor<double, 3, 6> C = tmech::dcontract(A, B);

  const double *a = A.raw_data();
  const double *b = B.raw_data();
  const double *c = C.raw_data();
  for (std::size_t r = 0; r < 729; ++r) {
    double ref = 0.0;
    for (std::size_t k = 0; k < 9; ++k) {
      ref += a[r * 9 + k] * b[k];
    }
    EXPECT_NEAR(c[r], ref, 1e-12);
  }
}

// --- symdiff end-to-end: a constitutive stress -> consistent tangent ---
// Differentiate a linear-elastic stress law symbolically and check the
// resulting fourth-order tangent against the closed-form modulus
//   C = lambda (I (x) I) + mu (I (ox) I + I (o|) I).
TEST(gtest, symdiff_linear_elastic_tangent_matches_analytical) {
  using T2 = tmech::tensor<double, 3, 2>;
  using T4 = tmech::tensor<double, 3, 4>;
  const double lam = 150.0, muv = 200.0;

  symdiff::variable<T2, 0> eps;
  symdiff::constant<double, 0> lambda(lam, "lambda");
  symdiff::constant<double, 1> mu(muv, "mu");
  symdiff::real<double, 2, 0, 1> two;
  symdiff::constant<T2, 2> I("I");
  I = tmech::eye<double, 3, 2>();

  auto sig = lambda * tmech::trace(tmech::as_sym(eps)) * I
           + two * mu * tmech::as_sym(eps);
  auto C = symdiff::derivative(sig, eps);

  const auto Id = tmech::eye<double, 3, 2>();
  T4 C_ref = lam * tmech::otimes(Id, Id)
           + muv * (tmech::otimesu(Id, Id) + tmech::otimesl(Id, Id));

  const T2 e = tmech::sym(test_helpers::well_conditioned_rank2<double, 3>());
  T4 C_val = C(std::make_tuple(e));
  EXPECT_TRUE(tmech::almost_equal(C_val, C_ref, 5e-6));

  // the stress itself must reproduce the closed-form law
  T2 sig_val = sig(std::make_tuple(e));
  T2 sig_ref = lam * tmech::trace(tmech::sym(e)) * Id + 2.0 * muv * tmech::sym(e);
  EXPECT_TRUE(tmech::almost_equal(sig_val, sig_ref, 5e-6));
}

// --- experimental multi-variable Newton solver; the Jacobian has a zero
// diagonal pivot at the start point, exercising the partial-pivoted LU path ---
TEST(gtest, symdiff_experimental_newton_solver_zero_pivot) {
  symdiff::variable<double, 0> x;
  symdiff::variable<double, 1> y;
  symdiff::variable<double, 2> z;
  symdiff::real<double, 1, 0, 1> _1;
  symdiff::real<double, 2, 0, 1> _2;
  symdiff::real<double, 3, 0, 1> _3;
  auto f = symdiff::experimental::make_vector(
      x * x - _2 * x + y * y - z + _1,
      x * y * y - x - _3 * y + y * z + _2,
      x * z * z - _3 * z + y * z * z + x * y);
  auto J = symdiff::experimental::make_jacobi_matrix(f, x, y, z);
  auto solver = symdiff::experimental::newton_solver(J, f);
  std::array<double, 3> d{1, 2, 3};  // df1/dx = 2x-2 = 0 here -> zero pivot
  solver.solve(d);
  EXPECT_NEAR(d[0], 1.0, 1e-6);
  EXPECT_NEAR(d[1], 1.0, 1e-6);
  EXPECT_NEAR(d[2], 1.0, 1e-6);
}

// powFunction(double, 2);
// powFunction(double, 3);
// powFunction(float, 2);
// powFunction(float, 3);

// symmetric_eigenvalue_derivative_problem(double, sqrt);
// symmetric_eigenvalue_derivative_problem(double, log);
// symmetric_eigenvalue_derivative_problem(double, exp_sym);
// symmetric_eigenvalue_derivative_problem(double, negative);
// symmetric_eigenvalue_derivative_problem(double, positive);

// simple_contraction_fourth_second_order_tensors(double, 2);
// simple_contraction_fourth_second_order_tensors(double, 3);
// simple_contraction_fourth_second_order_tensors(float, 2);
// simple_contraction_fourth_second_order_tensors(float, 3);
// simple_contraction_fourth_second_order_tensors(complexd, 2);
// simple_contraction_fourth_second_order_tensors(complexf, 3);

// dcontract_fourth_order_tensors(double, 2);
// dcontract_fourth_order_tensors(double, 3);
// dcontract_fourth_order_tensors(float, 2);
// dcontract_fourth_order_tensors(float, 3);
// dcontract_fourth_order_tensors(complexd, 2);
// dcontract_fourth_order_tensors(complexf, 3);

// dcontract_fourth_second_order_tensors(double, 2);
// dcontract_fourth_second_order_tensors(double, 3);
// dcontract_fourth_second_order_tensors(float, 2);
// dcontract_fourth_second_order_tensors(float, 3);
// dcontract_fourth_second_order_tensors(complexd, 2);
// dcontract_fourth_second_order_tensors(complexf, 3);

// transposition_dcontract_fourth_order_tensors(double, 2);
// transposition_dcontract_fourth_order_tensors(double, 3);
// transposition_dcontract_fourth_order_tensors(float, 2);
// transposition_dcontract_fourth_order_tensors(float, 3);
// transposition_dcontract_fourth_order_tensors(complexd, 2);
// transposition_dcontract_fourth_order_tensors(complexf, 3);

// basis_rearrangement(double, 2);
// basis_rearrangement(double, 3);
// basis_rearrangement(float, 2);
// basis_rearrangement(float, 3);
// basis_rearrangement(complexd, 2);
// basis_rearrangement(complexf, 3);

// Symmetric eigenvalue problem for 2D
// Symmetric eigenvalue problem derivative for 2D
// inverse rank2 and inverse rank 4
// exp nonsymmetric tensors
// polar decomposition
// derivatives polar decomposition

// compound assignment whose right hand side reads the assigned tensor
template <typename TensorA, typename TensorB>
void expect_tensor_identical(TensorA const &actual, TensorB const &expected) {
  for (std::size_t i{0}; i < TensorA::size(); ++i) {
    EXPECT_EQ(actual.raw_data()[i], expected.raw_data()[i]) << "entry " << i;
  }
}

template <typename T, std::size_t Dim, std::size_t Rank>
void check_mul_assign() {
  using Tensor = tmech::tensor<T, Dim, Rank>;
  Tensor const a{tmech::randn<T, Dim, Rank>()};
  tmech::tensor<T, Dim, 2> const b{tmech::randn<T, Dim, 2>()};

  auto check = [&](auto const &rhs) {
    Tensor const expected{tmech::eval(a * rhs)};
    Tensor c{a};
    c *= rhs;
    expect_tensor_identical(c, expected);
  };
  check(b);
  check(b + b);
  check(tmech::trans(b));
  check(b * b);
  tmech::tensor<T, Dim, 2> data{b};
  tmech::adaptor<T, Dim, 2, tmech::full<Dim>> const view(data.raw_data());
  check(view);

  Tensor c{a};
  c *= tmech::eye<T, Dim, 2>();
  expect_tensor_identical(c, a);

  if constexpr (Rank == 2) {
    Tensor const square{tmech::eval(a * a)};
    c = a;
    c *= c;
    expect_tensor_identical(c, square);

    Tensor const with_trans{tmech::eval(a * tmech::trans(a))};
    c = a;
    c *= tmech::trans(c);
    expect_tensor_identical(c, with_trans);
  }
}

template <typename T, std::size_t Dim, std::size_t Rank>
void check_add_sub_assign_contraction() {
  using Tensor = tmech::tensor<T, Dim, Rank>;
  Tensor const a{tmech::randn<T, Dim, Rank>()};
  tmech::tensor<T, Dim, 2> const b{tmech::randn<T, Dim, 2>()};

  Tensor const ab{tmech::eval(a * b)};
  Tensor const sum{a + ab};
  Tensor c{a};
  c += c * b;
  expect_tensor_identical(c, sum);

  Tensor const ba{tmech::eval(b * a)};
  Tensor const difference{a - ba};
  c = a;
  c -= b * c;
  expect_tensor_identical(c, difference);
}

#define compound_assign_alias(ValueType, Dim)                                  \
  TEST(gtest, mul_assign_##ValueType##_##Dim) {                                \
    check_mul_assign<ValueType, Dim, 2>();                                     \
    check_mul_assign<ValueType, Dim, 4>();                                     \
  }                                                                            \
  TEST(gtest, add_sub_assign_contraction_##ValueType##_##Dim) {                \
    check_add_sub_assign_contraction<ValueType, Dim, 2>();                     \
    check_add_sub_assign_contraction<ValueType, Dim, 4>();                     \
  }

compound_assign_alias(double, 1);
compound_assign_alias(double, 2);
compound_assign_alias(double, 3);
compound_assign_alias(float, 1);
compound_assign_alias(float, 2);
compound_assign_alias(float, 3);

// cof and adj of a 1x1 tensor are [1], including a singular one
TEST(gtest, cofAdjDim1) {
  for (double const v : {2.0, -3.0, 0.0}) {
    tmech::tensor<double, 1, 2> a, c, d;
    a(0, 0) = v;
    c = tmech::cof(a);
    d = tmech::adj(a);
    EXPECT_EQ(1.0, c(0, 0));
    EXPECT_EQ(1.0, d(0, 0));
    c = tmech::cof(a + a);
    d = tmech::adj(a + a);
    EXPECT_EQ(1.0, c(0, 0));
    EXPECT_EQ(1.0, d(0, 0));
  }
}

TEST(gtest, cofAdjDim2And3Values) {
  tmech::tensor<double, 2, 2> a, cof2, adj2;
  a = {1, 2, 3, 4};
  cof2 = {4, -3, -2, 1};
  adj2 = {4, -2, -3, 1};
  EXPECT_EQ(true, tmech::almost_equal(tmech::cof(a), cof2, 1e-14));
  EXPECT_EQ(true, tmech::almost_equal(tmech::adj(a), adj2, 1e-14));
  tmech::tensor<double, 3, 2> b, cof3, adj3;
  b = {1, 2, 3, 0, 4, 5, 1, 0, 6};
  cof3 = {24, 5, -4, -12, 3, 2, -2, -5, 4};
  adj3 = {24, -12, -2, 5, 3, -5, -4, 2, 4};
  EXPECT_EQ(true, tmech::almost_equal(tmech::cof(b), cof3, 1e-14));
  EXPECT_EQ(true, tmech::almost_equal(tmech::adj(b), adj3, 1e-14));
}

// det and inv of a 1x1 tensor, plain, expression and rank-4 arguments
TEST(gtest, detInvDim1) {
  for (double const v : {2.0, -3.0}) {
    tmech::tensor<double, 1, 2> a, b;
    a(0, 0) = v;
    EXPECT_EQ(v, tmech::det(a));
    EXPECT_EQ(2 * v, tmech::det(a + a));
    b = tmech::inv(a);
    EXPECT_DOUBLE_EQ(1 / v, b(0, 0));
    b = tmech::inv(a + a);
    EXPECT_DOUBLE_EQ(1 / (2 * v), b(0, 0));
    b = tmech::invf(a);
    EXPECT_DOUBLE_EQ(1 / v, b(0, 0));

    tmech::tensor<double, 1, 4> A, B;
    A(0, 0, 0, 0) = v;
    B = tmech::inv(A);
    EXPECT_DOUBLE_EQ(1 / v, B(0, 0, 0, 0));
    B = tmech::invf(A);
    EXPECT_DOUBLE_EQ(1 / v, B(0, 0, 0, 0));
    B = tmech::inv(A, tmech::sequence<1, 3>(), tmech::sequence<2, 4>());
    EXPECT_DOUBLE_EQ(1 / v, B(0, 0, 0, 0));
  }
}

// a singular tensor is a precondition violation, as in 2D and 3D
TEST(gtest, invDim1Singular) {
  tmech::tensor<double, 1, 2> a, b;
  a(0, 0) = 0;
  EXPECT_DEBUG_DEATH(b = tmech::inv(a), "");
#ifdef NDEBUG
  EXPECT_TRUE(std::isinf(b(0, 0)));
#endif
}

TEST(gtest, detInvDim2And3Values) {
  tmech::tensor<double, 2, 2> a, inv2, r2;
  a = {1, 2, 3, 4};
  inv2 = {-2, 1, 1.5, -0.5};
  EXPECT_DOUBLE_EQ(-2, tmech::det(a));
  r2 = tmech::inv(a);
  EXPECT_EQ(true, tmech::almost_equal(r2, inv2, 1e-14));
  tmech::tensor<double, 3, 2> b, inv3, r3;
  b = {1, 2, 3, 0, 4, 5, 1, 0, 6};
  inv3 = {24, -12, -2, 5, 3, -5, -4, 2, 4};
  inv3 = inv3 / 22.;
  EXPECT_DOUBLE_EQ(22, tmech::det(b));
  r3 = tmech::inv(b);
  EXPECT_EQ(true, tmech::almost_equal(r3, inv3, 1e-14));
}

TEST(gtest, symdiffDim1) {
  symdiff::variable<tmech::tensor<double, 1, 2>, 0> X;
  tmech::tensor<double, 1, 2> a;
  a(0, 0) = 2;
  auto const data = std::make_tuple(a);

  EXPECT_DOUBLE_EQ(2, tmech::det(X)(data));

  auto const det = [](auto const &t) { return tmech::det(t); };
  auto const d_det = symdiff::derivative<1>(tmech::det(X), X)(data);
  EXPECT_EQ(true, tmech::almost_equal(tmech::num_diff_central(det, a), d_det, 1e-8));

  auto const inv = [](auto const &t) { return tmech::inv(t); };
  auto const d_inv = symdiff::derivative<1>(tmech::inv(X), X)(data);
  EXPECT_EQ(true, tmech::almost_equal(
                      tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(inv, a),
                      d_inv, 1e-8));

  auto const cof = [](auto const &t) { return tmech::cof(t); };
  auto const d_cof = symdiff::derivative<1>(tmech::cof(X), X)(data);
  EXPECT_EQ(true, tmech::almost_equal(
                      tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(cof, a),
                      d_cof, 1e-8));

  auto const adj = [](auto const &t) { return tmech::adj(t); };
  auto const d_adj = symdiff::derivative<1>(tmech::adj(X), X)(data);
  EXPECT_EQ(true, tmech::almost_equal(
                      tmech::num_diff_central<tmech::sequence<1, 2, 3, 4>>(adj, a),
                      d_adj, 1e-8));
}

#endif // TST_GTEST_H
