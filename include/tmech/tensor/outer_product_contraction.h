/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef OUTER_PRODUCT_CONTRACTION_H
#define OUTER_PRODUCT_CONTRACTION_H


namespace detail {

// Which outer product of two rank-2 tensors a type is: 1 otimes (a_ij b_kl),
// 2 otimesu (a_ik b_jl), 3 otimesl (a_il b_jk), 0 anything else.
template <typename _Tensor>
struct outer_product_kind
{
    static constexpr int value{0};
};

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
struct outer_product_kind<outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>>
{
    static constexpr bool rank_two{std::decay_t<_LHS>::rank() == 2 && std::decay_t<_RHS>::rank() == 2};
    template<typename _L, typename _R>
    static constexpr bool is{std::is_same_v<_SequenceLHS, _L> && std::is_same_v<_SequenceRHS, _R>};
    static constexpr int value{!rank_two ? 0
                               : is<sequence<1,2>, sequence<3,4>> ? 1
                               : is<sequence<1,3>, sequence<2,4>> ? 2
                               : is<sequence<1,4>, sequence<2,3>> ? 3 : 0};
};

} // NAMESPACE DETAIL

#endif // OUTER_PRODUCT_CONTRACTION_H
