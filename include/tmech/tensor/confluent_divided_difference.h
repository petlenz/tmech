/***************************************************************************
 * Copyright (c) 2025-2026 Peter Lenz                                        *
 * Distributed under the BSD 3-Clause License; see LICENSE.                 *
 ***************************************************************************/
#ifndef TMECH_CONFLUENT_DIVIDED_DIFFERENCE_H
#define TMECH_CONFLUENT_DIVIDED_DIFFERENCE_H

// Public names for the scalar functors used by native isotropic tensors.
using isotropic_log = detail::log;
using isotropic_exp = detail::exp;
using isotropic_sqrt = detail::sqrt_;

// The function object follows the native apply/derivative/second_derivative
// interface and may supply derivative(x, order) for orders greater than two.
// This also permits parameterized functions without a central registry.
template <typename Function, typename Value>
inline Value isotropic_scalar_derivative(Function const& function,
                                         Value x, std::size_t order) {
    if (order == 0) return function.apply(x);
    if (order == 1) return function.derivative(x);
    if (order == 2) return function.second_derivative(x);
    if constexpr (detail::has_isotropic_higher_derivative<Function, Value>::value)
        return function.derivative(x, order);
    else
        throw std::invalid_argument("function does not provide higher scalar derivatives");
}

// [f; x, ..., x], with order + 1 equal points. Built-in normalized
// recurrences avoid forming an overflowing derivative and factorial.
template <typename Function, typename Value>
inline Value confluent_derivative(Function const& function, Value x,
                                  std::size_t order) {
    if constexpr (detail::has_isotropic_series<Function, Value>::value)
        return function.normalized_derivative(x, order);
    Value factorial{1};
    for (std::size_t j = 2; j <= order; ++j)
        factorial *= static_cast<Value>(j);
    return isotropic_scalar_derivative(function, x, order) / factorial;
}

namespace detail {
template <typename Function, typename Value>
inline Value confluent_divided_difference_range(Function const& function,
    Value const* points, std::size_t lo, std::size_t hi, Value relative_tolerance) {
    if (lo == hi)
        return isotropic_scalar_derivative(function, points[lo], 0);
    if (hi-lo == 1) return isotropic_first_dd(function,points[lo],points[hi]);
    if (hi-lo == 2) return isotropic_second_dd(function,points[lo],points[lo+1],points[hi]);
    Value series;
    if (isotropic_cluster_series(function,points+lo,hi-lo+1,series)) return series;
    const Value span = points[hi] - points[lo];
    const Value scale = std::max(std::abs(points[lo]), std::abs(points[hi]));
    if (span == Value{0} || std::abs(span) <= relative_tolerance * scale)
        return confluent_derivative(function, points[lo]/Value(2)+points[hi]/Value(2), hi - lo);
    return (confluent_divided_difference_range(function, points, lo + 1, hi, relative_tolerance)
          - confluent_divided_difference_range(function, points, lo, hi - 1, relative_tolerance)) / span;
}
} // namespace detail

// Confluent (Hermite) divided difference for an array/vector of real points.
// Sort a copy: callers' eigenpair order and cached data remain unchanged.
// Orders one and two share the native tensor kernels. Built-in clustered
// higher orders use a scaled Taylor series; general higher orders retain
// recursive evaluation. See docs/spectral-migration.md for accuracy limits.
template <typename Function, typename Points>
inline auto confluent_divided_difference(Function const& function, Points points)
    -> typename Points::value_type {
    using Value = typename Points::value_type;
    static_assert(std::is_floating_point<Value>::value, "floating-point points required");
    if (points.empty())
        throw std::invalid_argument("a divided difference needs at least one point");
    for (const Value point : points)
        if (!std::isfinite(point))
            throw std::invalid_argument("divided difference points must be finite");
    std::sort(points.begin(), points.end());
    const Value relative_tolerance = std::sqrt(std::numeric_limits<Value>::epsilon());
    return detail::confluent_divided_difference_range(function, points.data(), 0,
                                                      points.size() - 1, relative_tolerance);
}

#endif
