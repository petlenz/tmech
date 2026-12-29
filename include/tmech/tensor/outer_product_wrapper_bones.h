/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef OUTER_PRODUCT_WRAPPER_BONES_H
#define OUTER_PRODUCT_WRAPPER_BONES_H

namespace detail {

// True when the (0-based) positions of both operands together are a permutation
// of the result's positions, so every result entry is written exactly once.
template <std::size_t _Rank, std::size_t ..._PosLHS, std::size_t ..._PosRHS>
constexpr inline bool outer_product_is_permutation(sequence<_PosLHS...>, sequence<_PosRHS...>)noexcept{
    constexpr std::size_t positions[]{_PosLHS..., _PosRHS...};
    if(sizeof...(_PosLHS) + sizeof...(_PosRHS) != _Rank){
        return false;
    }
    bool seen[_Rank]{};
    for(std::size_t p : positions){
        if(p >= _Rank || seen[p]){
            return false;
        }
        seen[p] = true;
    }
    return true;
}

// The identity has no flat storage, but a product of two identities is known at compile time.
template <typename _Type>
inline constexpr bool is_eye_v = false;

template <typename _T, std::size_t _Dim, std::size_t _Rank>
inline constexpr bool is_eye_v<eye<_T, _Dim, _Rank>> = true;

// Which scaled products go direct. gcc keeps tensor operands on the element-wise
// path, which it unrolls into faster code here; only pairs of identities go direct.
#if defined(__GNUC__) && !defined(__clang__)
template <typename _LHS, typename _RHS>
inline constexpr bool outer_product_scales_direct_v = is_eye_v<_LHS> && is_eye_v<_RHS>;
#else
template <typename _LHS, typename _RHS>
inline constexpr bool outer_product_scales_direct_v = true;
#endif

// The bare product stores a(i)*b(j) as it is.
struct outer_product_unscaled {
    template <typename _Value>
    constexpr inline auto operator()(_Value const __value)const noexcept{
        return __value;
    }
};

// True when both operands allow flat reads (or both are identities), the sequences are a permutation of the
// result's indices and the result exposes flat storage to write into.
template <typename _Result, typename _LHS, typename _RHS, typename _SeqLHS, typename _SeqRHS>
inline constexpr bool outer_product_is_flat_v = ((is_direct_assignable_v<_LHS> && is_direct_assignable_v<_RHS>) || (is_eye_v<_LHS> && is_eye_v<_RHS>))
        && outer_product_is_permutation<_LHS::rank() + _RHS::rank()>(_SeqLHS(), _SeqRHS())
        && ::tmech_detail::is_detected<has_raw_data, _Result&>::value;

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
class outer_product_wrapper : public tensor_base<outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>>
{
    using data_type_RHS  = typename std::remove_const<typename std::remove_reference<_RHS>::type>::type;
    using data_type_LHS  = typename std::remove_const<typename std::remove_reference<_LHS>::type>::type;
    using value_type_LHS = typename data_type_LHS::value_type;
    using value_type_RHS = typename data_type_RHS::value_type;
    using sequence_lhs   = min_value_squence_t<_SequenceLHS, 1>;
    using sequence_rhs   = min_value_squence_t<_SequenceRHS, 1>;
    using basetype       = tensor_base<outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>>;
public:
    using value_type = typename result_type<value_type_LHS, value_type_RHS>::value_type;
    using size_type  = std::size_t;

    static_assert (!tmech::detail::check_duplicated_in_sequence_v<sequence_lhs>, "outer_product_wrapper: duplicated values in lhs sequence");
    static_assert (!tmech::detail::check_duplicated_in_sequence_v<sequence_rhs>, "outer_product_wrapper: duplicated values in rhs sequence");
    static_assert (sequence_lhs::size() != 0, "outer_product_wrapper: lhs sequence is empty");
    static_assert (sequence_rhs::size() != 0, "outer_product_wrapper: rhs sequence is empty");
    static_assert (data_type_LHS::dimension() == data_type_RHS::dimension(), "outer_product_wrapper: dimensions does not match");

    constexpr outer_product_wrapper(data_type_LHS const& __lhs, data_type_RHS const& __rhs)noexcept;

    constexpr outer_product_wrapper(outer_product_wrapper const& __data)noexcept;

    template<typename ...Indicies>
    constexpr inline auto operator()(Indicies ... __indicies)const noexcept;

    static constexpr inline auto dimension()noexcept;

    static constexpr inline auto rank()noexcept;

    constexpr inline auto evaluate()noexcept;

    // evaluate(result) below writes every entry, so a new result need not be zeroed first
    static constexpr bool evaluate_writes_all{true};

    /// Writes the product straight into the flat storage of the result.
    template<typename _Result, std::enable_if_t<outer_product_is_flat_v<_Result, data_type_LHS, data_type_RHS, sequence_lhs, sequence_rhs>> * = nullptr>
    constexpr inline auto evaluate(_Result & __result)noexcept{
        evaluate_flat<void>(__result, outer_product_unscaled{});
    }

    /// Applies result = _Op::apply(result, product) in place, used by tensor::operator+= and -=.
    template<typename _Op, typename _Result, std::enable_if_t<outer_product_is_flat_v<_Result, data_type_LHS, data_type_RHS, sequence_lhs, sequence_rhs>> * = nullptr>
    constexpr inline auto evaluate_compound(_Result & __result)noexcept{
        evaluate_flat<_Op>(__result, outer_product_unscaled{});
    }

    /// As evaluate / evaluate_compound, with __scale applied to every a(i)*b(j).
    template<typename _Op = void, typename _Result, typename _Scale, typename _Left = data_type_LHS, std::enable_if_t<outer_product_scales_direct_v<_Left, data_type_RHS>
             && outer_product_is_flat_v<_Result, _Left, data_type_RHS, sequence_lhs, sequence_rhs>> * = nullptr>
    constexpr inline auto evaluate_scaled(_Result & __result, _Scale const __scale)noexcept{
        evaluate_flat<_Op>(__result, __scale);
    }

private:
    template<typename _Op, typename _Result, typename _Scale>
    constexpr inline auto evaluate_flat(_Result & __result, _Scale const __scale)noexcept;

    _LHS lhs;
    _RHS rhs;
};


} // NAMESPACE DETAIL

#endif // OUTER_PRODUCT_WRAPPER_BONES_H
