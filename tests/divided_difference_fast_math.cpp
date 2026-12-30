// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
// Built with and without -ffast-math: the non-finite guards of the divided differences must hold.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <type_traits>
#include <cstring>
#include <limits>
#include <vector>

namespace {
// Fast-math lets the compiler assume a floating-point value is never NaN or infinite, so
// non-finite values are made from bits read at run time, and tested through their bits.
template <typename T> using bits_t = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <typename T> constexpr bits_t<T> magnitude{~bits_t<T>{0} >> 1};
template <typename T> constexpr bits_t<T> exponent{
    static_cast<bits_t<T>>(magnitude<T> >> (std::numeric_limits<T>::digits - 1) << (std::numeric_limits<T>::digits - 1))};

template <typename T> bool is_finite(T value) {
    bits_t<T> bits;
    std::memcpy(&bits, &value, sizeof(bits));
    volatile bits_t<T> const opaque{bits};
    return (opaque & exponent<T>) != exponent<T>;
}

// NaN, +inf and -inf; long double converts the double values, whatever its layout.
template <typename T> T nonfinite(std::size_t which) {
    if constexpr (std::is_same_v<T, long double>) {
        return static_cast<long double>(nonfinite<double>(which));
    } else {
        static volatile bits_t<T> const patterns[] = {
            static_cast<bits_t<T>>(exponent<T> | bits_t<T>{1} << (std::numeric_limits<T>::digits - 2)),
            exponent<T>, static_cast<bits_t<T>>(exponent<T> | ~magnitude<T>)};
        const bits_t<T> bits{patterns[which]};
        T value;
        std::memcpy(&value, &bits, sizeof(bits));
        return value;
    }
}

template <typename T> T opaque(T value) {
    volatile T const v{value};
    return v;
}

char const* const names[] = {"nan", "inf", "-inf"};

// An exp-like function whose series scale is a run-time value: which < 3 selects a
// non-finite scale, which == 3 the scale 1.
struct scaled_function {
    std::size_t which;
    template <typename T> T apply(T x) const { return std::exp(x); }
    template <typename T> T derivative(T x) const { return std::exp(x); }
    template <typename T> T second_derivative(T x) const { return std::exp(x); }
};
} // namespace

namespace tmech {
template <>
struct isotropic_series_traits<scaled_function> {
    template <typename T> static T normalized_derivative(scaled_function const&, T, std::size_t) { return T(1); }
    template <typename T> static T scale(scaled_function const& f, T) {
        return f.which < 3 ? nonfinite<T>(f.which) : opaque(T(1));
    }
    template <typename T> static T ratio(scaled_function const&, std::size_t order) {
        return T(1)/static_cast<T>(order+1);
    }
    template <typename T> static constexpr T radius(scaled_function const&) { return T(1); }
};
} // namespace tmech

template <typename T> void check_finite_value() {
    for (const T x : {T(0), T(1), -T(1), std::numeric_limits<T>::max(), std::numeric_limits<T>::lowest(),
                      std::numeric_limits<T>::denorm_min()})
        EXPECT_TRUE(tmech::detail::finite_value(opaque(x)));
    for (std::size_t which = 0; which < 3; ++which) {
        SCOPED_TRACE(names[which]);
        EXPECT_FALSE(tmech::detail::finite_value(nonfinite<T>(which)));
    }
}

template <typename T> void check_cluster_series() {
    const T points[]{opaque(T(0)), opaque(T(0.125)), opaque(T(0.25))};
    EXPECT_TRUE(tmech::detail::isotropic_cluster_series(scaled_function{3}, points, 3).has_value());
    for (std::size_t which = 0; which < 3; ++which) {
        SCOPED_TRACE(names[which]);
        EXPECT_FALSE(tmech::detail::isotropic_cluster_series(scaled_function{which}, points, 3).has_value());
    }
}

template <typename T> void check_slow_variation() {
    const T one{opaque(T(1))}, tolerance{opaque(T(0.01))};
    EXPECT_TRUE(tmech::detail::isotropic_slow_variation(one, one, one, tolerance));
    for (std::size_t which = 0; which < 3; ++which) {
        SCOPED_TRACE(names[which]);
        const T x{nonfinite<T>(which)};
        EXPECT_FALSE(tmech::detail::isotropic_slow_variation(x, one, one, tolerance));
        EXPECT_FALSE(tmech::detail::isotropic_slow_variation(one, x, one, tolerance));
        EXPECT_FALSE(tmech::detail::isotropic_slow_variation(one, one, x, tolerance));
    }
}

// exp overflows at the nodes, the normalized results do not.
template <typename T> void check_exp_overflow() {
    const T limit{std::numeric_limits<T>::max_exponent*std::log(T(2))};
    const T large{opaque(limit + T(1))};
    const T first{tmech::isotropic_divided_difference_traits<tmech::isotropic_exp>::first(
        tmech::isotropic_exp{}, opaque(T(0)), large)};
    EXPECT_TRUE(is_finite(first));
    EXPECT_NEAR(std::log(first), large - std::log(large), T(1e-3));
    // exp(x/2) overflows too, x - log(order!) is in range.
    const T huge{opaque(T(2)*limit + T(10))};
    const std::size_t order{std::is_same_v<T, float> ? 40u : 175u};
    const T coefficient{tmech::isotropic_series_traits<tmech::isotropic_exp>::normalized_derivative(
        tmech::isotropic_exp{}, huge, order)};
    EXPECT_TRUE(is_finite(coefficient));
    EXPECT_NEAR(std::log(coefficient), huge - std::lgamma(static_cast<T>(order) + T(1)), T(1e-2));
}

// exp(x) overflows, exp(x/2) does not: the split form, at orders known at compile time.
template <typename T> void check_exp_split() {
    const T x{opaque(std::numeric_limits<T>::max_exponent*std::log(T(2)) + T(0.25))};
    const T second{tmech::isotropic_series_traits<tmech::isotropic_exp>::normalized_derivative(
        tmech::isotropic_exp{}, x, 2)};
    EXPECT_TRUE(is_finite(second));
    EXPECT_NEAR(std::log(second), x - std::log(T(2)), T(1e-3));
    const T fifth{tmech::isotropic_series_traits<tmech::isotropic_exp>::normalized_derivative(
        tmech::isotropic_exp{}, x, 5)};
    EXPECT_TRUE(is_finite(fifth));
    EXPECT_NEAR(std::log(fifth), x - std::log(T(120)), T(1e-3));
}

template <typename T> void check_confluent_points() {
    for (std::size_t which = 0; which < 3; ++which) {
        SCOPED_TRACE(names[which]);
        const std::vector<T> points{opaque(T(1)), nonfinite<T>(which)};
        EXPECT_THROW(tmech::confluent_divided_difference(tmech::isotropic_exp{}, points), std::invalid_argument);
    }
}

TEST(DividedDifferenceFastMath, FiniteValue) {
    check_finite_value<double>();
    check_finite_value<float>();
    check_finite_value<long double>();
}

TEST(DividedDifferenceFastMath, ClusterSeriesRejectsNonfiniteScale) {
    check_cluster_series<double>();
    check_cluster_series<float>();
    check_cluster_series<long double>();
}

TEST(DividedDifferenceFastMath, SlowVariationRejectsNonfiniteValues) {
    check_slow_variation<double>();
    check_slow_variation<float>();
    check_slow_variation<long double>();
}

TEST(DividedDifferenceFastMath, ExpOverflowIsNormalized) {
    check_exp_overflow<double>();
    check_exp_overflow<float>();
}

TEST(DividedDifferenceFastMath, ExpSplitAtConstantOrder) {
    check_exp_split<double>();
    check_exp_split<float>();
}

TEST(DividedDifferenceFastMath, ConfluentRejectsNonfinitePoints) {
    check_confluent_points<double>();
    check_confluent_points<float>();
    check_confluent_points<long double>();
}
