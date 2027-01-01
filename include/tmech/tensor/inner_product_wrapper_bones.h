/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef INNER_PRODUCT_WRAPPER_BONES_H
#define INNER_PRODUCT_WRAPPER_BONES_H


#ifndef TMECH_CONTRACTION_STACK_LIMIT
// Largest contraction result, in bytes, kept inside the expression object; a larger
// result that is read element-wise (e.g. in o += dcontract(A, B)) goes to the heap.
//
// - The limit covers only the result. Temporaries for lazy or permuted operands
//   (dcontract(A + B, C)) stay on the stack at any size.
// - The limit changes the layout of the contraction expression, so every translation
//   unit of a program must see the same value.
// - The heap buffer is allocated in noexcept functions: running out of memory ends in
//   std::terminate.
// - An expression object belongs to one thread. Threads that evaluate the same
//   expression object element-wise race on its buffer.
#define TMECH_CONTRACTION_STACK_LIMIT 16384
#endif

namespace detail {

// Result buffer of a contraction that is read element-wise. A copy starts empty,
// as the copy is evaluated again before it is read.
template <typename _Tensor, bool _Heap = (sizeof(_Tensor) > TMECH_CONTRACTION_STACK_LIMIT)>
class contraction_result
{
public:
    constexpr contraction_result()noexcept:_data(){}
    constexpr contraction_result(contraction_result const&)noexcept:_data(){}
    constexpr contraction_result& operator=(contraction_result const&)noexcept = default;
    constexpr inline _Tensor& get()noexcept{return _data;}
    constexpr inline _Tensor const& get()const noexcept{return _data;}
private:
    _Tensor _data;
};

// Large results are allocated at the first element-wise evaluation, so assigning
// straight into a tensor never allocates.
template <typename _Tensor>
class contraction_result<_Tensor, true>
{
public:
    contraction_result()noexcept = default;
    contraction_result(contraction_result const&)noexcept:_data(){}
    contraction_result& operator=(contraction_result const& __other)noexcept{
        if(this != &__other){
            _data = __other._data ? std::make_unique<_Tensor>(*__other._data) : nullptr;
        }
        return *this;
    }
    inline _Tensor& get()noexcept{
        if(!_data){
            _data = std::make_unique<_Tensor>();
        }
        return *_data;
    }
    // Only valid after evaluate(): the non-const get() allocates the buffer.
    inline _Tensor const& get()const noexcept{
        assert(_data && "contraction result read before it was evaluated");
        return *_data;
    }
private:
    std::unique_ptr<_Tensor> _data;
};

template <typename LHS, typename RHS, typename SequenceLHS, typename SequenceRHS>
class inner_product_wrapper : public tensor_base<inner_product_wrapper<LHS, RHS, SequenceLHS, SequenceRHS>>
{
    using data_type_RHS      = typename std::remove_const<typename std::remove_reference<RHS>::type>::type;
    using data_type_LHS      = typename std::remove_const<typename std::remove_reference<LHS>::type>::type;
    using value_type_LHS     = typename data_type_LHS::value_type;
    using value_type_RHS     = typename data_type_RHS::value_type;
    using sequence_inner_lhs = min_value_squence_t<SequenceLHS, 1>;
    using sequence_inner_rhs = min_value_squence_t<SequenceRHS, 1>;
    using basetype           = tensor_base<inner_product_wrapper<LHS, RHS, SequenceLHS, SequenceRHS>>;

    static constexpr auto RankLHS{data_type_LHS::rank()};
    static constexpr auto RankRHS{data_type_RHS::rank()};
    static constexpr auto SizeLHS{SequenceLHS::size()};
    static constexpr auto SizeRHS{SequenceRHS::size()};
    static constexpr auto SizeOuterLoop{(RankLHS + RankRHS) - (SizeLHS + SizeRHS)};

public:
    using value_type = typename result_type<value_type_LHS, value_type_RHS>::value_type;
    using size_type  = std::size_t;

    static_assert (!tmech::detail::check_duplicated_in_sequence_v<sequence_inner_lhs>, "inner_product_wrapper: duplicated values in lhs sequence");
    static_assert (!tmech::detail::check_duplicated_in_sequence_v<sequence_inner_rhs>, "inner_product_wrapper: duplicated values in rhs sequence");
    static_assert (sequence_inner_lhs::size() != 0, "inner_product_wrapper: lhs sequence is empty");
    static_assert (sequence_inner_rhs::size() != 0, "inner_product_wrapper: rhs sequence is empty");
    static_assert (data_type_LHS::dimension() == data_type_RHS::dimension(), "inner_product_wrapper: dimensions does not match");
    static_assert (sequence_inner_lhs::size() == sequence_inner_rhs::size(), "inner_product_wrapper: SequenceLHS::size != SequenceRHS::size");

    constexpr inner_product_wrapper(LHS __lhs, RHS __rhs)noexcept;

    constexpr inner_product_wrapper(inner_product_wrapper const& __data)noexcept;

    template<typename ...Indicies>
    constexpr inline auto operator ()(Indicies ... __indicies)const noexcept;

    static constexpr inline auto dimension()noexcept;

    static constexpr inline auto rank()noexcept;

    constexpr inline auto evaluate()noexcept;

    template <typename _Result>
    constexpr inline auto evaluate(_Result & __result)const noexcept;

    template<typename _Result>
    constexpr inline auto evaluate_imp(_Result & __result)const noexcept;

    constexpr inline auto raw_data()const noexcept;

    constexpr inline auto direct_access(std::size_t __idx)const noexcept{
        return _data.get().direct_access(__idx);
    }

#ifdef TMECH_HAS_XSIMD
    auto batch_access(std::size_t __idx) const noexcept {
        return xsimd::batch<value_type>::load_unaligned(&_data.get().raw_data()[__idx]);
    }
#endif

private:
    template<typename _LHS, typename _RHS, typename _RESULT>
    static constexpr inline auto evaluate_implementation(_RESULT * __result, _LHS const* __lhs, _RHS const* __rhs) noexcept;

    template<size_type _Size>
    static constexpr inline auto get_size()noexcept;

    template<bool _BasisChange, typename _Basis, typename _Temp, typename _Tensor>
    static constexpr inline auto to_temp(_Temp & __temp, _Tensor const& __tensor) noexcept;


private:
    LHS _lhs;
    RHS _rhs;
    contraction_result<tensor<value_type, dimension(), rank()>> _data;

    using sorted_sequence_lhs = bubble_sort_sequence_t<sequence_inner_lhs>;
    using sorted_sequence_rhs = bubble_sort_sequence_t<sequence_inner_rhs>;
    using sequence_outer_lhs  = set_difference_sequence_t<sequence_t<RankLHS-1>, sorted_sequence_lhs>;
    using sequence_outer_rhs  = set_difference_sequence_t<sequence_t<RankRHS-1>, sorted_sequence_rhs>;
    using new_basis_lhs = add_value_sequence_t<append_sequence_end_t<sequence_outer_lhs, sequence_inner_lhs>,1>;
    using new_basis_rhs = add_value_sequence_t<append_sequence_end_t<sequence_inner_rhs, sequence_outer_rhs>,1>;
};

} // NAMESPACE DETAIL

#endif // INNER_PRODUCT_WRAPPER_BONES_H
