// Distributed under the BSD 3-Clause License; see LICENSE.
#ifndef TMECH_ISOTROPIC_DIVIDED_DIFFERENCE_H
#define TMECH_ISOTROPIC_DIVIDED_DIFFERENCE_H

namespace detail {

template<typename Function, typename Value, typename = void>
struct has_isotropic_series : std::false_type {};
template<typename Function, typename Value>
struct has_isotropic_series<Function, Value, std::void_t<
    decltype(std::declval<Function const&>().normalized_derivative(std::declval<Value>(), std::size_t{})),
    decltype(std::declval<Function const&>().series_scale(std::declval<Value>())),
    decltype(std::declval<Function const&>().template series_ratio<Value>(std::size_t{})),
    decltype(std::declval<Function const&>().template series_radius<Value>())>> : std::true_type {};

template<typename Function, typename Value, typename = void>
struct has_isotropic_higher_derivative : std::false_type {};
template<typename Function, typename Value>
struct has_isotropic_higher_derivative<Function, Value, std::void_t<
    decltype(std::declval<Function const&>().derivative(std::declval<Value>(), std::size_t{}))>> : std::true_type {};

// A clustered divided difference is a Taylor series with complete homogeneous
// polynomials of the offsets. Dimensionless offsets avoid coefficient overflow
// followed by offset underflow (or the converse). The tail test bounds h_k by
// binomial(order+k,k)*radius^k; it does not stop on an accidentally zero term.
template<typename Function, typename Value>
inline bool isotropic_cluster_series(Function const& function, Value const* points,
    std::size_t count, Value& result) {
    if constexpr (!has_isotropic_series<Function, Value>::value) {
        (void)function; (void)points; (void)count; (void)result;
        return false;
    } else {
        const Value center = points[0]/Value(2) + points[count-1]/Value(2);
        const Value scale = function.series_scale(center);
        if (!(scale > Value(0)) || !std::isfinite(scale)) return false;
        const Value radius = std::max(std::abs((points[0]-center)/scale),
                                      std::abs((points[count-1]-center)/scale));
        if (!(radius <= function.template series_radius<Value>())) return false;
        constexpr std::size_t terms = 64;
        std::array<Value, terms+1> homogeneous{};
        homogeneous[0] = Value(1);
        for (std::size_t i=0; i<count; ++i) {
            const Value offset = (points[i]-center)/scale;
            for (std::size_t k=1; k<=terms; ++k)
                homogeneous[k] += offset*homogeneous[k-1];
        }
        const auto order = count-1;
        Value sum{1}, ratio{1}, bound{1};
        for (std::size_t k=1; k<=terms; ++k) {
            ratio *= function.template series_ratio<Value>(order+k-1);
            sum += ratio*homogeneous[k];
            bound *= radius*static_cast<Value>(order+k)/static_cast<Value>(k);
            const Value next_ratio = radius*static_cast<Value>(order+k+1)/static_cast<Value>(k+1)
                *std::abs(function.template series_ratio<Value>(order+k));
            if (next_ratio < Value(1) &&
                std::abs(ratio)*bound*next_ratio/(Value(1)-next_ratio)
                    <= std::numeric_limits<Value>::epsilon()*std::abs(sum)) {
                result = function.normalized_derivative(center, order)*sum;
                return true;
            }
        }
        return false; // Outside the bounded series budget: use the general path.
    }
}

// Embedded Gauss rules for the Hermite--Genocchi integral on [0,1].
// The result is a numerical approximation, with a bounded adaptive budget;
// smoothness and sampling limitations are documented in spectral-migration.md.
template<typename Integrand, typename Value>
inline Value isotropic_integral(Integrand const& integrand, Value a, Value b,
    unsigned depth = 0) {
    constexpr double nodes8[]{.18343464249564980494,.52553240991632898582,
                              .79666647741362673959,.96028985649753623168};
    constexpr double weights8[]{.36268378337836198297,.31370664587788728734,
                                .22238103445337447054,.10122853629037625915};
    constexpr double nodes4[]{.33998104358485626480,.86113631159405257522};
    constexpr double weights4[]{.65214515486254614263,.34785484513745385737};
    const Value center = a/Value(2)+b/Value(2), half=(b-a)/Value(2);
    Value high{0}, low{0}, magnitude{0};
    for (std::size_t i=0; i<4; ++i) {
        const Value delta = half*static_cast<Value>(nodes8[i]);
        const Value left=integrand(center-delta), right=integrand(center+delta);
        high += static_cast<Value>(weights8[i])*(left+right);
        magnitude += static_cast<Value>(weights8[i])*(std::abs(left)+std::abs(right));
    }
    for (std::size_t i=0; i<2; ++i) {
        const Value delta=half*static_cast<Value>(nodes4[i]);
        low += static_cast<Value>(weights4[i])*(integrand(center-delta)+integrand(center+delta));
    }
    if (depth == 8 || !std::isfinite(high) ||
        std::abs(high-low) <= Value(32)*std::numeric_limits<Value>::epsilon()*magnitude)
        return half*high;
    return isotropic_integral(integrand,a,center,depth+1)
         + isotropic_integral(integrand,center,b,depth+1);
}

// A unit-sized coordinate band alone is not evidence of local behavior:
// functions may vary across many decades on an interval near zero.
template<typename Value>
inline bool isotropic_slow_variation(Value a, Value middle, Value b, Value tolerance) {
    if (!std::isfinite(a) || !std::isfinite(middle) || !std::isfinite(b)) return false;
    const Value magnitude=std::max(std::abs(a),std::max(std::abs(middle),std::abs(b)));
    return std::max(a,std::max(middle,b))-std::min(a,std::min(middle,b)) <= tolerance*magnitude;
}

template<typename Function, typename Value>
inline Value isotropic_first_dd(Function const& function, Value a, Value b) {
    if (b<a) std::swap(a,b);
    if (a==b) return function.derivative(a);
    const Value span=b-a;
    const Value scale=std::max(Value(1),std::max(std::abs(a),std::abs(b)));
    const Value fa=function.apply(a), fb=function.apply(b);
    const Value tolerance=std::sqrt(std::numeric_limits<Value>::epsilon());
    // Proximity alone is insufficient: tiny nodes can span many decades.
    // Use the derivative integral only when subtraction also loses digits.
    if (span <= tolerance*scale &&
        std::abs(fb-fa) <= tolerance*std::max(std::abs(fa),std::abs(fb)) &&
        (span <= tolerance*std::max(std::abs(a),std::abs(b)) ||
         isotropic_slow_variation(function.derivative(a),function.derivative(a/Value(2)+b/Value(2)),
                                  function.derivative(b),tolerance))) {
        return isotropic_integral([&](Value t) {
            return function.derivative((Value(1)-t)*a+t*b);
        },Value(0),Value(1));
    }
    return (fb-fa)/span;
}

template<typename Value>
inline Value isotropic_first_dd(log const&, Value a, Value b) {
    if (b<a) std::swap(a,b);
    if (a==b) return log::derivative(a);
    const Value span=b-a;
    if (a>Value(0) && span<=a/Value(2)) return std::log1p(span/a)/span;
    return (std::log(b)-std::log(a))/span;
}
template<typename Value>
inline Value isotropic_first_dd(exp const&, Value a, Value b) {
    if (b<a) std::swap(a,b);
    if (a==b) return exp::derivative(a);
    const Value span=b-a;
    const Value endpoint=std::exp(b);
    if (std::isfinite(endpoint)) return endpoint*(-std::expm1(-span)/span);
    if (std::isfinite(span)) return std::exp(b-std::log(span))*(-std::expm1(-span));
    return endpoint;
}
template<typename Value>
inline Value isotropic_first_dd(sqrt_ const&, Value a, Value b) {
    return Value(1)/(std::sqrt(a)+std::sqrt(b));
}

template<typename Function, typename Value>
inline Value isotropic_second_dd(Function const& function, Value a, Value b, Value c) {
    if (b<a) std::swap(a,b);
    if (c<b) std::swap(b,c);
    if (b<a) std::swap(a,b);
    if (a==c) {
        if constexpr (has_isotropic_series<Function,Value>::value)
            return function.normalized_derivative(a,2);
        else return function.second_derivative(a)/Value(2);
    }
    const std::array<Value,3> points{{a,b,c}};
    Value series;
    if (isotropic_cluster_series(function,points.data(),points.size(),series)) return series;
    const Value scale=std::max(Value(1),std::max(std::abs(a),std::abs(c)));
    const Value left=isotropic_first_dd(function,a,b), right=isotropic_first_dd(function,b,c);
    const Value tolerance=std::sqrt(std::sqrt(std::numeric_limits<Value>::epsilon()));
    if (!has_isotropic_series<Function, Value>::value && c-a <= tolerance*scale &&
        std::abs(right-left) <= tolerance*std::max(std::abs(left),std::abs(right)) &&
        (c-a <= tolerance*std::max(std::abs(a),std::abs(c)) ||
         (isotropic_slow_variation(function.second_derivative(a),function.second_derivative(b),
                                   function.second_derivative(c),tolerance) &&
          isotropic_slow_variation(function.second_derivative(a),function.second_derivative(a/Value(2)+c/Value(2)),
                                   function.second_derivative(c),tolerance)))) {
        // Barycentric parametrization of the triangle, Jacobian s.
        return isotropic_integral([&](Value s) {
            return s*isotropic_integral([&](Value t) {
                return function.second_derivative((Value(1)-s)*a+s*((Value(1)-t)*b+t*c));
            },Value(0),Value(1));
        },Value(0),Value(1));
    }
    return (right-left)/(c-a);
}
template<typename Value>
inline Value isotropic_second_dd(sqrt_ const&, Value a, Value b, Value c) {
    if (b<a) std::swap(a,b);
    if (c<b) std::swap(b,c);
    if (b<a) std::swap(a,b);
    const Value sa=std::sqrt(a), sb=std::sqrt(b), sc=std::sqrt(c);
    return ((-Value(1)/(sa+sb))/(sb+sc))/(sa+sc);
}

} // namespace detail
#endif
