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

namespace detail {
template <typename Function, typename Value>
inline Value confluent_divided_difference_range(Function const& function,
    Value const* points, std::size_t lo, std::size_t hi, Value relative_tolerance) {
    if (lo == hi) return function.apply(points[lo]);
    if (hi-lo == 1) return isotropic_first_dd(function, points[lo], points[hi]);
    if (hi-lo == 2) return isotropic_second_dd(function, points[lo], points[lo+1], points[hi]);
    if (const auto series = isotropic_cluster_series(function, points+lo, hi-lo+1))
        return *series;
    const Value span = points[hi] - points[lo];
    const Value scale = std::max(std::abs(points[lo]), std::abs(points[hi]));
    if (span == Value{0} || std::abs(span) <= relative_tolerance * scale)
        return isotropic_normalized_derivative(function, points[lo]/Value(2)+points[hi]/Value(2), hi - lo);
    return (confluent_divided_difference_range(function, points, lo + 1, hi, relative_tolerance)
          - confluent_divided_difference_range(function, points, lo, hi - 1, relative_tolerance)) / span;
}

// Divided difference of sorted nodes without input checks. Tensor derivatives
// use it, so non-finite eigenvalues propagate NaN at every order.
template <typename Function, typename Value>
inline Value sorted_confluent_divided_difference(Function const& function,
    Value const* points, std::size_t count) {
    const Value relative_tolerance = std::sqrt(std::numeric_limits<Value>::epsilon());
    return confluent_divided_difference_range(function, points, 0, count - 1, relative_tolerance);
}
} // namespace detail

// [f; x, ..., x], with order + 1 equal points. It takes the path of
// confluent_divided_difference, so both agree bit for bit, also with user
// divided-difference traits. See docs/spectral-migration.md.
template <typename Function, typename Value>
inline Value confluent_derivative(Function const& function, Value x,
                                  std::size_t order) {
    if (order == 0) return function.apply(x);
    // Equal nodes are already sorted: call the kernels without the sort.
    if (order == 1) return isotropic_divided_difference_traits<Function>::first(function, x, x);
    if (order == 2) return isotropic_divided_difference_traits<Function>::second(function, x, x, x);
    constexpr std::size_t stack_points{16};
    if (order < stack_points) {
        std::array<Value, stack_points> points;
        points.fill(x);
        return detail::sorted_confluent_divided_difference(function, points.data(), order + 1);
    }
    const std::vector<Value> points(order + 1, x);
    return detail::sorted_confluent_divided_difference(function, points.data(), points.size());
}

// Confluent (Hermite) divided difference for an array/vector of real points.
// Sort a copy: callers' eigenpair order and cached data remain unchanged.
// Orders one and two share the native tensor kernels. Clustered higher orders
// use a scaled Taylor series when isotropic_series_traits provides one; other
// higher orders use recursive evaluation. See docs/spectral-migration.md.
template <typename Function, typename Points>
inline auto confluent_divided_difference(Function const& function, Points points)
    -> typename Points::value_type {
    using Value = typename Points::value_type;
    static_assert(std::is_floating_point<Value>::value, "floating-point points required");
    if (points.empty())
        throw std::invalid_argument("a divided difference needs at least one point");
    for (const Value point : points)
        if (!detail::finite_value(point))
            throw std::invalid_argument("divided difference points must be finite");
    std::sort(points.begin(), points.end());
    return detail::sorted_confluent_divided_difference(function, points.data(), points.size());
}

#endif
