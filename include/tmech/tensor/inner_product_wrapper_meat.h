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
    _data()
{}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::inner_product_wrapper(inner_product_wrapper const& __data)noexcept:
    basetype(__data),
    _lhs(__data._lhs),
    _rhs(__data._rhs),
    _data()
{}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename ...Indicies>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::operator()(Indicies ... __indicies)const noexcept{
    return _data.get()(__indicies...);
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
    evaluate_imp(_data.get());
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template <typename _Result>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate(_Result & __result)const noexcept{
    evaluate_imp(__result);
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename _Result>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate_imp(_Result & __result)const noexcept{
    constexpr bool basis_change_lhs{!std::is_same_v<add_value_sequence_t<sequence_t<RankLHS-1>,1>, new_basis_lhs>};
    constexpr bool basis_change_rhs{!std::is_same_v<add_value_sequence_t<sequence_t<RankRHS-1>,1>, new_basis_rhs>};
    constexpr bool temp_lhs{basis_change_lhs || !is_detected<has_raw_data, data_type_LHS>::value};
    constexpr bool temp_rhs{basis_change_rhs || !is_detected<has_raw_data, data_type_RHS>::value};
    using shortcut = outer_product_contraction<data_type_LHS, data_type_RHS, _SequenceLHS, _SequenceRHS>;

    // A double contraction with an outer product of two rank-2 tensors skips the rank-4 tensor.
    // Otherwise operands with contiguous data in the right order are read in place; only lazy
    // or permuted operands are evaluated into a temporary, before the result is written.
    if constexpr (shortcut::value){
        shortcut::template evaluate<value_type>(__result.raw_data(), _lhs, _rhs);
    }else if constexpr (temp_lhs && temp_rhs){
        tensor<value_type, dimension(), RankLHS> lhs_temp;
        tensor<value_type, dimension(), RankRHS> rhs_temp;
        to_temp<basis_change_lhs, new_basis_lhs>(lhs_temp, _lhs);
        to_temp<basis_change_rhs, new_basis_rhs>(rhs_temp, _rhs);
        evaluate_implementation(__result.raw_data(), lhs_temp.raw_data(), rhs_temp.raw_data());
    }else if constexpr (temp_rhs){
        evaluate::apply(_lhs);
        tensor<value_type, dimension(), RankRHS> rhs_temp;
        to_temp<basis_change_rhs, new_basis_rhs>(rhs_temp, _rhs);
        evaluate_implementation(__result.raw_data(), _lhs.raw_data(), rhs_temp.raw_data());
    }else if constexpr (temp_lhs){
        evaluate::apply(_rhs);
        tensor<value_type, dimension(), RankLHS> lhs_temp;
        to_temp<basis_change_lhs, new_basis_lhs>(lhs_temp, _lhs);
        evaluate_implementation(__result.raw_data(), lhs_temp.raw_data(), _rhs.raw_data());
    }else{
        evaluate::apply(_lhs);
        evaluate::apply(_rhs);
        evaluate_implementation(__result.raw_data(), _lhs.raw_data(), _rhs.raw_data());
    }
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<bool _BasisChange, typename _Basis, typename _Temp, typename _Tensor>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::to_temp(_Temp & __temp, _Tensor const& __tensor) noexcept {
#if defined(__GNUC__) && !defined(__clang__)
    constexpr bool gcc{true};
#else
    constexpr bool gcc{false};
#endif
    // change_basis_view always unrolls. Past the unroll limits g++ does not inline that, and no
    // compiler gains from it for operands read in storage order (sums); clang folds outer products.
    constexpr bool unroll{should_unroll_loop<_Tensor::rank()-1, _Tensor::dimension(), tree_node_count_v<_Tensor>>};
    constexpr bool loop{!unroll && (gcc || is_direct_assignable_v<_Tensor>)};
    if constexpr (!_BasisChange && loop){
        __temp = __tensor;
    }else{
        __temp.template change_basis_view<_Basis>() = __tensor;
    }
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto inner_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::raw_data()const noexcept{
    return _data.get().raw_data();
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
