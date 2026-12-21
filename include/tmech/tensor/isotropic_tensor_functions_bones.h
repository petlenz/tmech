/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef ISOTROPIC_TENSOR_FUNCTIONS_BONES_H
#define ISOTROPIC_TENSOR_FUNCTIONS_BONES_H


namespace detail {

struct sqrt_{
    // Arbitrary-order scalar derivative used by confluent divided differences.
    template<typename T>
    static inline T derivative(T const& value, std::size_t order){
        if(order == 0) return apply(value);
        if(order == 1) return derivative(value);
        if(order == 2) return second_derivative(value);
        T coefficient{1};
        for(std::size_t j = 0; j < order; ++j)
            coefficient *= T(0.5) - static_cast<T>(j);
        return coefficient * std::pow(value, T(0.5) - static_cast<T>(order));
    }

    template<typename  T>
    static constexpr inline auto apply(T const& value){
        return std::sqrt(value);
    }

    template<typename  T>
    static constexpr inline auto derivative(T const& value){
        return T(0.5)/std::sqrt(value);
    }

    template<typename  T>
    static constexpr inline auto second_derivative(T const& value){
        return -T(0.25)/std::sqrt(value)/value;
    }
    // Normalized Taylor coefficients reuse the native low-order methods.
    template<typename T> static inline T normalized_derivative(T value, std::size_t order){
        if(order == 0) return apply(value);
        if(order == 1) return derivative(value);
        T coefficient = -T(0.125)/std::sqrt(value)/value;
        for(std::size_t n=2; n<order; ++n)
            coefficient *= series_ratio<T>(n)/series_scale(value);
        return coefficient;
    }
    template<typename T> static constexpr T series_radius(){ return T(0.125); }
    template<typename T> static inline T series_scale(T value){ return value; }
    template<typename T> static inline T series_ratio(std::size_t order){ return (T(0.5)-static_cast<T>(order))/static_cast<T>(order+1); }
};

struct log{
    // Arbitrary-order scalar derivative used by confluent divided differences.
    template<typename T>
    static inline T derivative(T const& value, std::size_t order){
        if(order == 0) return apply(value);
        if(order == 1) return derivative(value);
        if(order == 2) return second_derivative(value);
        T factorial{1};
        for(std::size_t j = 2; j < order; ++j) factorial *= static_cast<T>(j);
        const T sign = (order - 1) % 2 == 0 ? T(1) : T(-1);
        return sign * factorial / std::pow(value, static_cast<T>(order));
    }

    template<typename  T>
    static constexpr inline auto apply(T const& value){
        return std::log(value);
    }

    template<typename  T>
    static constexpr inline auto derivative(T const& value){
        return T(1)/value;
    }

    template<typename  T>
    static constexpr inline auto second_derivative(T const& value){
        return -(T(1)/value)/value;
    }
    // Normalized Taylor coefficients reuse the native low-order methods.
    template<typename T> static inline T normalized_derivative(T value, std::size_t order){
        if(order == 0) return apply(value);
        if(order == 1) return derivative(value);
        T coefficient = -(T(0.5)/value)/value;
        for(std::size_t n=2; n<order; ++n)
            coefficient *= series_ratio<T>(n)/series_scale(value);
        return coefficient;
    }
    template<typename T> static constexpr T series_radius(){ return T(0.125); }
    template<typename T> static inline T series_scale(T value){ return value; }
    template<typename T> static inline T series_ratio(std::size_t order){ return -static_cast<T>(order)/static_cast<T>(order+1); }
};

struct exp{
    // Arbitrary-order scalar derivative used by confluent divided differences.
    template<typename T>
    static inline T derivative(T const& value, std::size_t order){
        if(order == 0) return apply(value);
        if(order == 1) return derivative(value);
        return second_derivative(value);
    }

    template<typename  T>
    static constexpr inline auto apply(T const& value){
        return std::exp(value);
    }

    template<typename  T>
    static constexpr inline auto derivative(T const& value){
        return std::exp(value);
    }

    template<typename  T>
    static constexpr inline auto second_derivative(T const& value){
        return std::exp(value);
    }
    // Normalized Taylor coefficients reuse the native low-order methods.
    template<typename T> static inline T normalized_derivative(T value, std::size_t order){
        if(order == 0) return apply(value);
        if(order == 1) return derivative(value);
        T coefficient = apply(value);
        if(std::isfinite(coefficient)){
            for(std::size_t n=2; n<=order; ++n) coefficient /= static_cast<T>(n);
            return coefficient;
        }
        // Split the exponential before normalizing, so exp(x) may overflow
        // while exp(x)/order! still has a finite result.
        T left = std::exp(value/T(2)), right = left;
        if(std::isfinite(left)){
            for(std::size_t n=2; n<=order; ++n){
                if(left>right) left /= static_cast<T>(n);
                else right /= static_cast<T>(n);
            }
            return left*right;
        }
        return std::exp(value-std::lgamma(static_cast<T>(order)+T(1)));
    }
    template<typename T> static constexpr T series_radius(){ return T(1); }
    template<typename T> static inline T series_scale(T){ return T(1); }
    template<typename T> static inline T series_ratio(std::size_t order){ return T(1)/static_cast<T>(order+1); }
};

struct positive_part{
    template<typename  T>
    static constexpr inline auto apply(T const& value){
        return value >= T(0) ? value : T(0);
    }

    template<typename  T>
    static constexpr inline auto derivative(T const& value){
        return value >= T(0) ? T(1) : T(0);
    }
};

struct negative_part{
    template<typename  T>
    static constexpr inline auto apply(T const& value){
        return value <= T(0) ? value : T(0);
    }

    template<typename  T>
    static constexpr inline auto derivative(T const& value){
        return value <= T(0) ? T(1) : T(0);
    }
};


} // namespace detail

#include "isotropic_divided_difference.h"

namespace detail {

// Adapt externally cached eigenpairs to the same projector interface as the
// native decomposition. Own the pairs so the expression cannot outlive them.
template <typename Value, std::size_t Dim>
struct isotropic_cached_decomposition {
    std::array<Value, Dim> values;
    std::array<tensor<Value, Dim, 2>, Dim> P;
    explicit isotropic_cached_decomposition(eigen_decomposition_result<Value, Dim> const& data)
        : values(data.eigenvalues) {
        for(std::size_t i=0; i<Dim; ++i)
            P[i] = otimes(data.eigenvectors[i], data.eigenvectors[i]);
    }
    void decompose_eigenbasis() const noexcept {}
    auto const& eigenvalues() const noexcept { return values; }
    auto const& projectors() const noexcept { return P; }
};

template <typename Tensor> struct isotropic_tensor_traits {
    using tensor_type = std::decay_t<Tensor>;
    using decomposition_type = eigen_decomposition_wrapper<Tensor>;
};
template <typename Value, std::size_t Dim>
struct isotropic_tensor_traits<eigen_decomposition_result<Value, Dim>> {
    using tensor_type = tensor<Value, Dim, 2>;
    using decomposition_type = isotropic_cached_decomposition<Value, Dim>;
};

template <typename Tensor, typename Func>
class isotropic_tensor_function : public tensor_base<isotropic_tensor_function<Tensor, Func>>
{
    using basetype = tensor_base<isotropic_tensor_function<Tensor, Func>>;
    using data_type_tensor = typename isotropic_tensor_traits<Tensor>::tensor_type;
    static constexpr auto Dim{data_type_tensor::dimension()};
    static constexpr auto Rank{data_type_tensor::rank()};
public:
    using value_type = typename data_type_tensor::value_type;
    using size_type  = std::size_t;

    static_assert(Dim == 2 || Dim == 3, "isotropic_tensor_function: only for Dim = 2, 3");
    static_assert(Rank == 2,            "isotropic_tensor_function: only only for Rank = 2");

    constexpr isotropic_tensor_function(Tensor data)noexcept;

    // a functor object with parameters, e.g. the Seth-Hill strain (x^(m/2) - 1)/m with a runtime m
    constexpr isotropic_tensor_function(Tensor data, Func func)noexcept;

    constexpr isotropic_tensor_function(isotropic_tensor_function const& data)noexcept;

    constexpr inline auto operator()(size_type const i, size_type const j)const noexcept;

    static constexpr inline auto rank()noexcept;

    static constexpr inline auto dimension()noexcept;

    constexpr inline auto derivative()noexcept;

    // Nth Frechet derivative on symmetric directions, rank 2+2*N.
    template <size_type N>
    inline auto derivative();

    constexpr inline auto second_derivative() noexcept { return derivative<2>(); }

    constexpr inline auto evaluate()noexcept;

    constexpr inline auto get_derivative()const noexcept;

    constexpr inline auto raw_data()const noexcept;

private:

    tensor<value_type, Dim, 2> _data;
    typename isotropic_tensor_traits<Tensor>::decomposition_type _eigen_decomposition;
    Func _func;
};

} // NAMESPACE DETAIL

#endif // ISOTROPIC_TENSOR_FUNCTIONS_BONES_H
