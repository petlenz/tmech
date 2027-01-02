/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef ISOTROPIC_DIVIDED_DIFFERENCE_H
#define ISOTROPIC_DIVIDED_DIFFERENCE_H

// Scalar divided-difference kernels of isotropic tensor functions. tmech.h
// includes this header after the scalar functors log, exp and sqrt_.

/**
 * @brief Taylor-series hooks for clustered divided differences of a function.
 *
 * The primary template is empty, so a function without a specialization uses
 * difference quotients and derivative integrals. A specialization provides
 *   template<typename T> static T normalized_derivative(F const&, T x, std::size_t n); // f^(n)(x)/n!
 *   template<typename T> static T scale(F const&, T center);       // unit of the node offsets
 *   template<typename T> static T ratio(F const&, std::size_t n);  // scaled c_(n+1)/c_n
 *   template<typename T> static T radius(F const&);                // largest scaled offset
 */
template <typename Function>
struct isotropic_series_traits {};

namespace detail {

template <typename Function, typename Value, typename = void>
struct has_isotropic_series : std::false_type {};

template <typename Function, typename Value>
struct has_isotropic_series<Function, Value, std::void_t<
    decltype(isotropic_series_traits<Function>::template normalized_derivative<Value>(
        std::declval<Function const&>(), std::declval<Value>(), std::size_t{})),
    decltype(isotropic_series_traits<Function>::template scale<Value>(
        std::declval<Function const&>(), std::declval<Value>())),
    decltype(isotropic_series_traits<Function>::template ratio<Value>(
        std::declval<Function const&>(), std::size_t{})),
    decltype(isotropic_series_traits<Function>::template radius<Value>(
        std::declval<Function const&>()))>> : std::true_type {};

template <typename Function, typename Value, typename = void>
struct has_isotropic_higher_derivative : std::false_type {};

template <typename Function, typename Value>
struct has_isotropic_higher_derivative<Function, Value, std::void_t<
    decltype(std::declval<Function const&>().derivative(std::declval<Value>(), std::size_t{}))>>
    : std::true_type {};

// Confluent limits of any order need derivative(x, order) or series traits.
template <typename Function, typename Value>
struct has_isotropic_confluent_derivatives
    : std::disjunction<has_isotropic_higher_derivative<Function, Value>,
                       has_isotropic_series<Function, Value>> {};

// Insertion sort: well defined for NaN nodes, which only lose their order.
template <typename Value>
inline void isotropic_sort_nodes(Value* nodes, std::size_t count) noexcept {
    for(std::size_t i{1}; i<count; ++i)
        for(std::size_t j{i}; j>0 && nodes[j] < nodes[j-1]; --j)
            std::swap(nodes[j], nodes[j-1]);
}

// f^(n)(x)/n! from f''(x)/2 and the scaled coefficient ratios, without
// forming a factorial that overflows before the quotient does.
template <typename Traits, typename Function, typename Value>
inline Value isotropic_ratio_coefficient(Function const& function, Value x, std::size_t order) {
    if(order == 0) return function.apply(x);
    if(order == 1) return function.derivative(x);
    Value coefficient{function.second_derivative(x)/Value(2)};
    const Value scale{Traits::template scale<Value>(function, x)};
    for(std::size_t n{2}; n<order; ++n)
        coefficient *= Traits::template ratio<Value>(function, n)/scale;
    return coefficient;
}

// f^(n)(x)/n!: the normalized series coefficient when the function has one,
// otherwise the n-th derivative divided by n!.
template <typename Function, typename Value>
inline Value isotropic_normalized_derivative(Function const& function, Value x, std::size_t order) {
    if constexpr (has_isotropic_series<Function, Value>::value) {
        return isotropic_series_traits<Function>::template normalized_derivative<Value>(function, x, order);
    } else {
        if(order == 0) return function.apply(x);
        if(order == 1) return function.derivative(x);
        if(order == 2) return function.second_derivative(x)/Value(2);
        Value factorial{1};
        for(std::size_t j{2}; j<=order; ++j) factorial *= static_cast<Value>(j);
        if constexpr (has_isotropic_higher_derivative<Function, Value>::value)
            return function.derivative(x, order)/factorial;
        else
            throw std::invalid_argument("function does not provide higher scalar derivatives");
    }
}

// A clustered divided difference is a Taylor series with complete homogeneous
// polynomials of the offsets. Dimensionless offsets avoid coefficient overflow
// followed by offset underflow (or the converse). The tail test bounds h_k by
// binomial(order+k,k)*radius^k; it does not stop on an accidentally zero term.
template <typename Function, typename Value>
inline std::optional<Value> isotropic_cluster_series([[maybe_unused]] Function const& function,
                                                     [[maybe_unused]] Value const* points,
                                                     [[maybe_unused]] std::size_t count) {
    if constexpr (!has_isotropic_series<Function, Value>::value) {
        return std::nullopt;
    } else {
        using traits = isotropic_series_traits<Function>;
        const Value center{points[0]/Value(2) + points[count-1]/Value(2)};
        const Value scale{traits::template scale<Value>(function, center)};
        if(!(scale > Value(0)) || !finite_value(scale)) return std::nullopt;
        const Value radius{std::max(std::abs((points[0]-center)/scale),
                                    std::abs((points[count-1]-center)/scale))};
        if(!(radius <= traits::template radius<Value>(function))) return std::nullopt;
        // Equal nodes: all offsets are zero, so the loop below would return the
        // bare coefficient at its first term; skip the 64-term setup.
        if(radius == Value(0) && finite_value(traits::template ratio<Value>(function, count-1)) &&
           finite_value(traits::template ratio<Value>(function, count)))
            return traits::template normalized_derivative<Value>(function, center, count-1);
        constexpr std::size_t terms{64};
        std::array<Value, terms+1> homogeneous{};
        homogeneous[0] = Value(1);
        for(std::size_t i{0}; i<count; ++i){
            const Value offset{(points[i]-center)/scale};
            for(std::size_t k{1}; k<=terms; ++k)
                homogeneous[k] += offset*homogeneous[k-1];
        }
        const std::size_t order{count-1};
        Value sum{1}, ratio{1}, bound{1};
        for(std::size_t k{1}; k<=terms; ++k){
            ratio *= traits::template ratio<Value>(function, order+k-1);
            sum += ratio*homogeneous[k];
            bound *= radius*static_cast<Value>(order+k)/static_cast<Value>(k);
            const Value next_ratio{radius*static_cast<Value>(order+k+1)/static_cast<Value>(k+1)
                *std::abs(traits::template ratio<Value>(function, order+k))};
            if(next_ratio < Value(1) &&
               std::abs(ratio)*bound*next_ratio/(Value(1)-next_ratio)
                   <= std::numeric_limits<Value>::epsilon()*std::abs(sum))
                return traits::template normalized_derivative<Value>(function, center, order)*sum;
        }
        return std::nullopt; // Outside the bounded series budget: use the general path.
    }
}

// Fixed eight-point Gauss--Legendre rule on [0, 1], exact for degree 15.
// Callers integrate only across clusters at most fourth-root(epsilon) wide
// relative to the nodes, where a smooth integrand is resolved to rounding.
// The cost is fixed, also for noisy samples that defeat an error estimate.
template <typename Value, typename Integrand>
inline Value isotropic_unit_gauss_legendre(Integrand const& integrand) {
    constexpr double nodes[]{.18343464249564980494, .52553240991632898582,
                             .79666647741362673959, .96028985649753623168};
    constexpr double weights[]{.36268378337836198297, .31370664587788728734,
                               .22238103445337447054, .10122853629037625915};
    const Value half{Value(1)/Value(2)};
    Value sum{0};
    for(std::size_t i{0}; i<4; ++i){
        const Value delta{half*static_cast<Value>(nodes[i])};
        sum += static_cast<Value>(weights[i])*(integrand(half-delta) + integrand(half+delta));
    }
    return half*sum;
}

// A unit-sized coordinate band alone is not evidence of local behavior:
// functions may vary across many decades on an interval near zero.
template <typename Value>
inline bool isotropic_slow_variation(Value a, Value middle, Value b, Value tolerance) {
    if(!finite_value(a) || !finite_value(middle) || !finite_value(b)) return false;
    const Value magnitude{std::max(std::abs(a), std::max(std::abs(middle), std::abs(b)))};
    return std::max(a, std::max(middle, b)) - std::min(a, std::min(middle, b)) <= tolerance*magnitude;
}

template <typename Function, typename Value>
inline Value isotropic_first_dd(Function const& function, Value a, Value b);

template <typename Function, typename Value>
inline Value isotropic_second_dd(Function const& function, Value a, Value b, Value c);

/**
 * @brief Default first and second divided differences for sorted nodes.
 *
 * Separated nodes use difference quotients. Close nodes whose subtraction
 * cancels use Hermite--Genocchi derivative integrals; series traits, when
 * present, are tried first for the second order.
 */
template <typename Function>
struct isotropic_generic_divided_difference {
    template <typename Value>
    static Value first(Function const& function, Value a, Value b) {
        if(a == b) return function.derivative(a);
        const Value span{b-a};
        const Value scale{std::max(Value(1), std::max(std::abs(a), std::abs(b)))};
        const Value fa{function.apply(a)}, fb{function.apply(b)};
        const Value tolerance{std::sqrt(std::numeric_limits<Value>::epsilon())};
        // Proximity alone is insufficient: tiny nodes can span many decades.
        // Use the derivative integral only when subtraction also loses digits.
        if(span <= tolerance*scale &&
           std::abs(fb-fa) <= tolerance*std::max(std::abs(fa), std::abs(fb)) &&
           (span <= tolerance*std::max(std::abs(a), std::abs(b)) ||
            isotropic_slow_variation(function.derivative(a), function.derivative(a/Value(2)+b/Value(2)),
                                     function.derivative(b), tolerance))){
            return isotropic_unit_gauss_legendre<Value>([&](Value t){
                return function.derivative((Value(1)-t)*a + t*b);
            });
        }
        return (fb-fa)/span;
    }

    template <typename Value>
    static Value second(Function const& function, Value a, Value b, Value c) {
        if(a == c) return isotropic_normalized_derivative(function, a, 2);
        const std::array<Value, 3> points{{a, b, c}};
        if(const auto series = isotropic_cluster_series(function, points.data(), points.size()))
            return *series;
        const Value scale{std::max(Value(1), std::max(std::abs(a), std::abs(c)))};
        const Value left{isotropic_first_dd(function, a, b)}, right{isotropic_first_dd(function, b, c)};
        const Value tolerance{std::sqrt(std::sqrt(std::numeric_limits<Value>::epsilon()))};
        if(c-a <= tolerance*scale &&
           std::abs(right-left) <= tolerance*std::max(std::abs(left), std::abs(right)) &&
           (c-a <= tolerance*std::max(std::abs(a), std::abs(c)) ||
            (isotropic_slow_variation(function.second_derivative(a), function.second_derivative(b),
                                      function.second_derivative(c), tolerance) &&
             isotropic_slow_variation(function.second_derivative(a), function.second_derivative(a/Value(2)+c/Value(2)),
                                      function.second_derivative(c), tolerance)))){
            // Barycentric parametrization of the triangle, Jacobian s.
            return isotropic_unit_gauss_legendre<Value>([&](Value s){
                return s*isotropic_unit_gauss_legendre<Value>([&](Value t){
                    return function.second_derivative((Value(1)-s)*a + s*((Value(1)-t)*b + t*c));
                });
            });
        }
        return (right-left)/(c-a);
    }
};

} // NAMESPACE DETAIL

/**
 * @brief First and second divided differences of a scalar function, the
 * coefficients of the first and second tensor derivatives.
 *
 * A specialization provides static first(f, a, b) and second(f, a, b, c) for
 * sorted, possibly equal nodes. It may derive from
 * detail::isotropic_generic_divided_difference<F> to keep one default kernel.
 */
template <typename Function>
struct isotropic_divided_difference_traits : detail::isotropic_generic_divided_difference<Function> {};

namespace detail {

// Sort the nodes once, so a permuted multiset selects the same operations.
template <typename Function, typename Value>
inline Value isotropic_first_dd(Function const& function, Value a, Value b) {
    if(b < a) std::swap(a, b);
    return isotropic_divided_difference_traits<Function>::first(function, a, b);
}

template <typename Function, typename Value>
inline Value isotropic_second_dd(Function const& function, Value a, Value b, Value c) {
    std::array<Value, 3> nodes{{a, b, c}};
    isotropic_sort_nodes(nodes.data(), nodes.size());
    return isotropic_divided_difference_traits<Function>::second(function, nodes[0], nodes[1], nodes[2]);
}

} // NAMESPACE DETAIL

// Series in offsets relative to the positive center: log and sqrt.
template <>
struct isotropic_series_traits<detail::log> {
    template <typename T>
    static T normalized_derivative(detail::log const& function, T x, std::size_t order){
        return detail::isotropic_ratio_coefficient<isotropic_series_traits>(function, x, order);
    }
    template <typename T> static T scale(detail::log const&, T center){ return center; }
    template <typename T> static T ratio(detail::log const&, std::size_t order){
        return -static_cast<T>(order)/static_cast<T>(order+1);
    }
    template <typename T> static constexpr T radius(detail::log const&){ return T(0.125); }
};

template <>
struct isotropic_series_traits<detail::sqrt_> {
    template <typename T>
    static T normalized_derivative(detail::sqrt_ const& function, T x, std::size_t order){
        return detail::isotropic_ratio_coefficient<isotropic_series_traits>(function, x, order);
    }
    template <typename T> static T scale(detail::sqrt_ const&, T center){ return center; }
    template <typename T> static T ratio(detail::sqrt_ const&, std::size_t order){
        return (T(0.5)-static_cast<T>(order))/static_cast<T>(order+1);
    }
    template <typename T> static constexpr T radius(detail::sqrt_ const&){ return T(0.125); }
};

// Series in absolute offsets: exp.
template <>
struct isotropic_series_traits<detail::exp> {
    template <typename T>
    static T normalized_derivative(detail::exp const&, T x, std::size_t order){
        T coefficient{std::exp(x)};
        if(detail::finite_value(coefficient)){
            for(std::size_t n{2}; n<=order; ++n) coefficient /= static_cast<T>(n);
            return coefficient;
        }
        // Split the exponential before normalizing, so exp(x) may overflow
        // while exp(x)/order! still has a finite result.
        T left{std::exp(x/T(2))}, right{left};
        if(detail::finite_value(left)){
            for(std::size_t n{2}; n<=order; ++n){
                if(left > right) left /= static_cast<T>(n);
                else right /= static_cast<T>(n);
            }
            // Fast-math would multiply the factors before the divisions and overflow.
            volatile T const opaque_left{left}, opaque_right{right};
            return opaque_left*opaque_right;
        }
        return std::exp(x - std::lgamma(static_cast<T>(order) + T(1)));
    }
    template <typename T> static T scale(detail::exp const&, T){ return T(1); }
    template <typename T> static T ratio(detail::exp const&, std::size_t order){
        return T(1)/static_cast<T>(order+1);
    }
    template <typename T> static constexpr T radius(detail::exp const&){ return T(1); }
};

// Closed forms that avoid cancellation of close nodes.
template <>
struct isotropic_divided_difference_traits<detail::log>
    : detail::isotropic_generic_divided_difference<detail::log> {
    template <typename Value>
    static Value first(detail::log const& function, Value a, Value b){
        if(a == b) return function.derivative(a);
        const Value span{b-a};
        if(a > Value(0) && span <= a/Value(2)) return std::log1p(span/a)/span;
        return (std::log(b) - std::log(a))/span;
    }
};

template <>
struct isotropic_divided_difference_traits<detail::exp>
    : detail::isotropic_generic_divided_difference<detail::exp> {
    template <typename Value>
    static Value first(detail::exp const& function, Value a, Value b){
        if(a == b) return function.derivative(a);
        const Value span{b-a};
        const Value endpoint{std::exp(b)};
        if(detail::finite_value(endpoint)) return endpoint*(-std::expm1(-span)/span);
        if(detail::finite_value(span)) return std::exp(b - std::log(span))*(-std::expm1(-span));
        return endpoint;
    }
};

template <>
struct isotropic_divided_difference_traits<detail::sqrt_> {
    template <typename Value>
    static Value first(detail::sqrt_ const&, Value a, Value b){
        // Equal nodes: the same operations with one square root.
        if(a == b){ const Value s{std::sqrt(a)}; return Value(1)/(s + s); }
        return Value(1)/(std::sqrt(a) + std::sqrt(b));
    }
    template <typename Value>
    static Value second(detail::sqrt_ const&, Value a, Value b, Value c){
        if(a == c){
            const Value s{std::sqrt(a)}, d{s+s};
            return ((-Value(1)/d)/d)/d;
        }
        const Value sa{std::sqrt(a)}, sb{std::sqrt(b)}, sc{std::sqrt(c)};
        return ((-Value(1)/(sa+sb))/(sb+sc))/(sa+sc);
    }
};

#endif // ISOTROPIC_DIVIDED_DIFFERENCE_H
