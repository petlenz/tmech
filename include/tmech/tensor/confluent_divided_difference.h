// Distributed under the BSD 3-Clause License; see LICENSE.
#ifndef TMECH_CONFLUENT_DIVIDED_DIFFERENCE_H
#define TMECH_CONFLUENT_DIVIDED_DIFFERENCE_H

// Public names for the scalar functors used by native isotropic tensors.
using isotropic_log = detail::log;
using isotropic_exp = detail::exp;
using isotropic_sqrt = detail::sqrt_;

// The function object follows the native apply/derivative/second_derivative
// interface and supplies derivative(x, order) for orders greater than two.
// This also permits parameterized functions without a central registry.
template <typename Function, typename Value>
inline Value isotropic_scalar_derivative(Function const& function,
                                         Value x, std::size_t order) {
    if (order == 0) return function.apply(x);
    if (order == 1) return function.derivative(x);
    if (order == 2) return function.second_derivative(x);
    return function.derivative(x, order);
}

// [f; x, ..., x], with order + 1 equal points. Retains the operation order of
// the CAS/Codegen analytic limit, including its higher-order behavior.
template <typename Function, typename Value>
inline Value confluent_derivative(Function const& function, Value x,
                                  std::size_t order) {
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
    const Value span = points[hi] - points[lo];
    const Value scale = std::max(std::abs(points[lo]), std::abs(points[hi]));
    if (span == Value{0} || std::abs(span) <= relative_tolerance * scale)
        return confluent_derivative(function, points[lo], hi - lo);
    return (confluent_divided_difference_range(function, points, lo + 1, hi, relative_tolerance)
          - confluent_divided_difference_range(function, points, lo, hi - 1, relative_tolerance)) / span;
}
} // namespace detail

// Confluent (Hermite) divided difference for an array/vector of real points.
// Sort a copy: callers' eigenpair order and cached data remain unchanged.
// The relative sqrt(epsilon) endpoint band and lower-endpoint analytic limit
// are the established CAS/Codegen contract, distinct from the existing native
// isotropic tensor derivative's value-cancellation regularization.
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
