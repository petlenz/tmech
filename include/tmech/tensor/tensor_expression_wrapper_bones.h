/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef TENSOR_EXPRESSION_WRAPPER_BONES_H
#define TENSOR_EXPRESSION_WRAPPER_BONES_H

namespace detail {

template<typename _Type>
struct is_scalar_wrapper : std::false_type {};

template<typename _T>
struct is_scalar_wrapper<scalar<_T>> : std::true_type {};

// value*s or value/s, in the operand order of the element-wise expression
template<typename _Operator, typename _Scalar>
struct scale_by {
    _Scalar factor;
    template<typename _Value>
    constexpr inline auto operator()(_Value const __value)const noexcept{
        return _Operator::apply(__value, factor);
    }
};

// True when the expression is a product with flat operands, scaled by a scalar.
template<typename _LHS, typename _RHS, typename _Operator, typename _Result, bool = is_scalar_wrapper<_RHS>::value
         && (std::is_same_v<_Operator, operator_mul> || std::is_same_v<_Operator, operator_div>)>
inline constexpr bool is_scaled_product_v = false;

template<typename _LHS, typename _RHS, typename _Operator, typename _Result>
inline constexpr bool is_scaled_product_v<_LHS, _RHS, _Operator, _Result, true>
        = ::tmech_detail::is_detected<has_evaluate_scaled, _LHS, _Result, scale_by<_Operator, typename _RHS::value_type>>::value;

/**
* @class Binary tensor expression wrapper
* @brief
*
* @tparam _LHS
* @tparam _RHS
* @tparam _Operator
*/
//Scalar needs to be RHS
template<typename _LHS, typename _RHS, typename _Operator>
class tensor_binary_expression_wrapper : public tensor_base<tensor_binary_expression_wrapper<_LHS, _RHS, _Operator>>
{
    using basetype = tensor_base<tensor_binary_expression_wrapper<_LHS, _RHS, _Operator>>;
    using data_type_RHS = typename std::remove_const<typename std::remove_reference<_RHS>::type>::type;
    using data_type_LHS = typename std::remove_const<typename std::remove_reference<_LHS>::type>::type;
public:
    using value_type = typename result_type<typename data_type_LHS::value_type, typename data_type_RHS::value_type>::value_type;
    using size_type = std::size_t;

    tensor_binary_expression_wrapper(data_type_LHS const& __lhs, data_type_RHS const& __rhs)noexcept;

    tensor_binary_expression_wrapper(tensor_binary_expression_wrapper const& __data)noexcept;

    template<typename ..._Indices>
    constexpr inline auto operator()(_Indices... __indices)const noexcept;

    static constexpr inline auto rank()noexcept;

    static constexpr inline auto dimension()noexcept;

    constexpr inline auto evaluate()noexcept;

    /// s*otimes(a,b), otimes(a,b)*s and otimes(a,b)/s go straight into the result.
    template<typename _Result, typename U = data_type_LHS, std::enable_if_t<is_scaled_product_v<U, data_type_RHS, _Operator, _Result&>> * = nullptr>
    constexpr inline auto evaluate(_Result & __result)noexcept{
        const_cast<U&>(_lhs).evaluate_scaled(__result, scale_by<_Operator, typename data_type_RHS::value_type>{_rhs()});
    }

    /// The same, applied as result = _Op::apply(result, product) by tensor::operator+= and -=.
    template<typename _Op, typename _Result, typename U = data_type_LHS, std::enable_if_t<is_scaled_product_v<U, data_type_RHS, _Operator, _Result&>> * = nullptr>
    constexpr inline auto evaluate_compound(_Result & __result)noexcept{
        const_cast<U&>(_lhs).template evaluate_scaled<_Op>(__result, scale_by<_Operator, typename data_type_RHS::value_type>{_rhs()});
    }

    template <typename U = data_type_LHS, typename V = data_type_RHS,
              std::enable_if_t<::tmech_detail::is_detected_v<has_direct_access_t, U>
                            && ::tmech_detail::is_detected_v<has_direct_access_t, V>, int> = 0>
    constexpr inline auto direct_access(std::size_t __idx)const noexcept{
        return _Operator::apply(_lhs.direct_access(__idx), _rhs.direct_access(__idx));
    }

#ifdef TMECH_HAS_XSIMD
    template <typename U = data_type_LHS, typename V = data_type_RHS,
              std::enable_if_t<::tmech_detail::is_detected_v<has_batch_access_t, U>
                            && ::tmech_detail::is_detected_v<has_batch_access_t, V>, int> = 0>
    auto batch_access(std::size_t __idx) const noexcept {
        return _Operator::apply(_lhs.batch_access(__idx), _rhs.batch_access(__idx));
    }
#endif

private:
    _LHS _lhs;
    _RHS _rhs;
};

// only the scaled-product evaluate is known to write every entry, so only then skip the zero fill
template<typename _LHS, typename _RHS, typename _Operator, typename _Result>
struct evaluate_writes_all<tensor_binary_expression_wrapper<_LHS, _RHS, _Operator>, _Result, void>
    : std::bool_constant<is_scaled_product_v<std::decay_t<_LHS>, std::decay_t<_RHS>, _Operator, _Result>> {};

} // NAMESPACE DETAIL

#endif // TENSOR_EXPRESSION_WRAPPER_BONES_H
