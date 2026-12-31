/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef INNER_PRODUCT_WRAPPER_MEAT_H
#define INNER_PRODUCT_WRAPPER_MEAT_H


namespace detail {

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::inner_product_wrapper(_LHS __lhs, _RHS __rhs)noexcept:
    _lhs(__lhs),
    _rhs(__rhs),
    _data(),
    _lhs_temp(),
    _rhs_temp()
{}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::inner_product_wrapper(inner_product_wrapper const& __data)noexcept:
    basetype(__data),
    _lhs(__data._lhs),
    _rhs(__data._rhs),
    _data(),
    _lhs_temp(),
    _rhs_temp()
{}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename ...Indicies>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::operator()(Indicies ... __indicies)const noexcept{
    return _data(__indicies...);
};

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::dimension()noexcept{
    return data_type_RHS::dimension();
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::rank()noexcept{
    return (RankLHS + RankRHS) - (SizeLHS + SizeRHS);
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate()noexcept{
    evaluate_imp(_data);
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template <typename _Result>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate(_Result & __result)const noexcept{
    // The kernel writes the result while it reads operands in place, so a target that
    // shares memory with one of them (o = s*o) gets the result through a temporary.
    if(result_overlaps_operand(__result)){
        evaluate_through_temp(__result);
        return;
    }
    evaluate_imp(__result);
}

// Out of line, so that the direct path above is inlined as before.
template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template <typename _Result>
void inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate_through_temp(_Result & __result)const noexcept{
    tensor<value_type, dimension(), rank()> temp;
    evaluate_imp(temp);
    __result = temp;
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename _Result>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate_imp(_Result & __result)const noexcept{
    constexpr bool basis_change_lhs{!std::is_same_v<add_value_sequence_t<sequence_t<RankLHS-1>,1>, new_basis_lhs>};
    constexpr bool basis_change_rhs{!std::is_same_v<add_value_sequence_t<sequence_t<RankRHS-1>,1>, new_basis_rhs>};
    constexpr bool raw_data_lhs{is_detected<has_raw_data, data_type_LHS>::value};
    constexpr bool raw_data_rhs{is_detected<has_raw_data, data_type_RHS>::value};

    if constexpr (raw_data_lhs && !basis_change_lhs){
        evaluate::apply(_lhs);
    }

    if constexpr (raw_data_rhs && !basis_change_rhs){
        evaluate::apply(_rhs);
    }

    if constexpr (basis_change_lhs || !raw_data_lhs){
        const_cast<decltype(_lhs_temp)&>(_lhs_temp).template change_basis_view<new_basis_lhs>() = _lhs;
    }

    if constexpr (basis_change_rhs || !raw_data_rhs){
        const_cast<decltype(_rhs_temp)&>(_rhs_temp).template change_basis_view<new_basis_rhs>() = _rhs;
    }

    if constexpr ((basis_change_lhs || !raw_data_lhs) && (basis_change_rhs || !raw_data_rhs)){
        evaluate_implementation(__result.raw_data(), _lhs_temp.raw_data(), _rhs_temp.raw_data());
    }else if constexpr (!(basis_change_lhs || !raw_data_lhs) && (basis_change_rhs || !raw_data_rhs)){
        evaluate_implementation(__result.raw_data(), _lhs.raw_data(), _rhs_temp.raw_data());
    }else if constexpr ((basis_change_lhs || !raw_data_lhs) && !(basis_change_rhs || !raw_data_rhs)){
        evaluate_implementation(__result.raw_data(), _lhs_temp.raw_data(), _rhs.raw_data());
    }else if constexpr (!(basis_change_lhs || !raw_data_lhs) && !(basis_change_rhs || !raw_data_rhs)){
        evaluate_implementation(__result.raw_data(), _lhs.raw_data(), _rhs.raw_data());
    }
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::raw_data()const noexcept{
    return _data.raw_data();
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename _LHS_IN, typename _RHS_IN, typename _RESULT>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate_implementation(_RESULT * __result, _LHS_IN const* __lhs, _RHS_IN const* __rhs) noexcept {
    constexpr auto RowsLHS{get_size<sequence_outer_lhs::size()>()};
    constexpr auto ColsLHS{get_size<sequence_inner_lhs::size()>()};
    constexpr auto RowsRHS{get_size<sequence_inner_rhs::size()>()};
    constexpr auto ColsRHS{get_size<sequence_outer_rhs::size()>()};
    gemm_wrapper<value_type_LHS, value_type_RHS, _RESULT, RowsLHS, ColsLHS, RowsRHS, ColsRHS>::evaluate(__lhs, __rhs, __result);
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename _Result>
constexpr inline bool inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::result_overlaps_operand([[maybe_unused]] _Result const& __result)const noexcept{
    // Only operands with their own storage and no evaluation step are read in place in
    // their original order; evaluated or reordered operands are copied first.
    constexpr bool in_place_lhs{std::is_same_v<add_value_sequence_t<sequence_t<RankLHS-1>,1>, new_basis_lhs>
                                && is_detected<has_raw_data, data_type_LHS>::value
                                && !is_detected<has_evaluate, data_type_LHS>::value};
    constexpr bool in_place_rhs{std::is_same_v<add_value_sequence_t<sequence_t<RankRHS-1>,1>, new_basis_rhs>
                                && is_detected<has_raw_data, data_type_RHS>::value
                                && !is_detected<has_evaluate, data_type_RHS>::value};
    if constexpr (in_place_lhs || in_place_rhs){
        bool result{false};
        if constexpr (in_place_lhs){
            result = overlaps<RankLHS>(_lhs, __result);
        }
        if constexpr (in_place_rhs){
            result = result | overlaps<RankRHS>(_rhs, __result); // one branch for both
        }
        return result;
    }else{
        return false;
    }
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<std::size_t _RankOperand, typename _Operand, typename _Result>
constexpr inline bool inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::overlaps(_Operand const& __operand, _Result const& __result)noexcept{
    // Two tensors share memory only if they are the same object; an adaptor on either
    // side may view any memory, so its range is compared.
    if constexpr (is_tensor_class<_Operand>::value && is_tensor_class<_Result>::value){
        if constexpr (std::is_same_v<_Operand, _Result>){
            return static_cast<void const*>(&__operand) == static_cast<void const*>(&__result);
        }else{
            return false;
        }
    }else{
        const std::less<void const*> less;
        auto const* operand{__operand.raw_data()};
        auto const* result{__result.raw_data()};
        return less(operand, result + get_size<rank()>()) && less(result, operand + get_size<_RankOperand>());
    }
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<std::size_t _Size>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::get_size()noexcept{
    if constexpr (_Size == 0){
        return 1ul;
    }else{
        return get_tensor_size<dimension(), _Size>::size;
    }
}
} // NAMESPACE DETAIL

#endif // INNER_PRODUCT_WRAPPER_MEAT_H
