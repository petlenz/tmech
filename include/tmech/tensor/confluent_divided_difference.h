/***************************************************************************
 * Copyright (c) 2025-2026 Peter Lenz                                        *
 * Distributed under the BSD 3-Clause License; see LICENSE.                 *
 * Numerical routines transferred from NumSim CAS / Codegen with explicit  *
 * copyright-owner authorization. See docs/spectral-migration.md.            *
 ***************************************************************************/
#ifndef TMECH_CONFLUENT_DIVIDED_DIFFERENCE_H
#define TMECH_CONFLUENT_DIVIDED_DIFFERENCE_H

// Included by tmech.h inside namespace tmech, after the scalar functors.
enum class isotropic_function_kind { log, exp, sqrt };

template <typename Value>
inline Value isotropic_scalar_derivative(isotropic_function_kind kind,
                                         Value x, std::size_t order) {
    switch (kind) {
    case isotropic_function_kind::log: return detail::log::derivative(x, order);
    case isotropic_function_kind::exp: return detail::exp::derivative(x, order);
    case isotropic_function_kind::sqrt: return detail::sqrt_::derivative(x, order);
    }
    throw std::invalid_argument("unknown isotropic scalar function");
}

// [f; x, ..., x], with order + 1 equal points. Retains the operation order of
// the CAS/Codegen analytic limit, including its higher-order behavior.
template <typename Value>
inline Value confluent_derivative(isotropic_function_kind kind, Value x,
                                  std::size_t order) {
    Value factorial{1};
    for (std::size_t j = 2; j <= order; ++j)
        factorial *= static_cast<Value>(j);
    return isotropic_scalar_derivative(kind, x, order) / factorial;
}

namespace detail {
template <typename Value>
inline Value confluent_divided_difference_range(isotropic_function_kind kind,
    Value const* points, std::size_t lo, std::size_t hi, Value relative_tolerance) {
    if (lo == hi)
        return isotropic_scalar_derivative(kind, points[lo], 0);
    const Value span = points[hi] - points[lo];
    const Value scale = std::max(std::abs(points[lo]), std::abs(points[hi]));
    if (span == Value{0} || std::abs(span) <= relative_tolerance * scale)
        return confluent_derivative(kind, points[lo], hi - lo);
    return (confluent_divided_difference_range(kind, points, lo + 1, hi, relative_tolerance)
          - confluent_divided_difference_range(kind, points, lo, hi - 1, relative_tolerance)) / span;
}
} // namespace detail

// Confluent (Hermite) divided difference for an array/vector of real points.
// Sort a copy: callers' eigenpair order and cached data remain unchanged.
// The relative sqrt(epsilon) endpoint band and lower-endpoint analytic limit
// are the established CAS/Codegen contract, distinct from the existing native
// isotropic tensor derivative's value-cancellation regularization.
template <typename Points>
inline auto confluent_divided_difference(isotropic_function_kind kind, Points points)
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
    return detail::confluent_divided_difference_range(kind, points.data(), 0,
                                                      points.size() - 1, relative_tolerance);
}

#endif
