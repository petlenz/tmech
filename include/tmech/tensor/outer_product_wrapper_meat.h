/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef OUTER_PRODUCT_WRAPPER_MEAT_H
#define OUTER_PRODUCT_WRAPPER_MEAT_H


namespace detail {

// Flat offset in the result of each operand entry; Pos are the (0-based) result
// positions of the operand's indices, so a permuted product is a table lookup.
template<std::size_t Dim, std::size_t RankResult, std::size_t ...Pos>
constexpr inline auto outer_product_make_offsets()noexcept{
    constexpr std::size_t positions[]{Pos...};
    std::array<std::size_t, get_tensor_size<Dim, sizeof...(Pos)>::size> offsets{};
    for(std::size_t i{0}; i<offsets.size(); ++i){
        std::size_t rest{i};
        for(std::size_t m{sizeof...(Pos)}; m-- > 0;){
            std::size_t stride{1};
            for(std::size_t p{positions[m]+1}; p<RankResult; ++p){
                stride *= Dim;
            }
            offsets[i] += (rest % Dim) * stride;
            rest /= Dim;
        }
    }
    return offsets;
}

template<std::size_t Dim, std::size_t RankResult, typename _Sequence>
struct outer_product_offsets;

template<std::size_t Dim, std::size_t RankResult, std::size_t ...Pos>
struct outer_product_offsets<Dim, RankResult, sequence<Pos...>>
{
    static constexpr std::size_t size{get_tensor_size<Dim, sizeof...(Pos)>::size};

    static constexpr std::array<std::size_t, size> value{outer_product_make_offsets<Dim, RankResult, Pos...>()};

    // true when the entries are stored one after the other in the result
    static constexpr bool contiguous()noexcept{
        for(std::size_t i{0}; i<size; ++i){
            if(value[i] != i){
                return false;
            }
        }
        return true;
    }
};

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::outer_product_wrapper(data_type_LHS const& __lhs, data_type_RHS const& __rhs)noexcept:
    lhs(__lhs),
    rhs(__rhs)
{}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::outer_product_wrapper(outer_product_wrapper const& __data)noexcept:
    basetype(__data),
    lhs(__data.lhs),
    rhs(__data.rhs)
{}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename ...Indicies>
constexpr inline auto outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::operator()(Indicies ... __indicies)const noexcept{
    //return _data(__indicies...);
    return tuple_call(lhs,std::make_tuple(__indicies...),sequence_lhs())*tuple_call(rhs,std::make_tuple(__indicies...),sequence_rhs());
};

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::dimension()noexcept{
    return data_type_RHS::dimension();
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::rank()noexcept{
    return data_type_RHS::rank()+data_type_LHS::rank();
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
constexpr inline auto outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate()noexcept{
    evaluate::apply(lhs);
    evaluate::apply(rhs);

    //using type = typename detail::meta_for_loop_deep<dimension(), rank()-1>::type;
    //auto func{[&](auto ...numbers){_data(numbers...) = tuple_call(lhs,std::make_tuple(numbers...),sequence_lhs())*tuple_call(rhs,std::make_tuple(numbers...),sequence_rhs());}};
    //type::loop(func);
}

template <typename _Op, typename _Value, typename _Product>
constexpr inline auto outer_product_store(_Value & __value, _Product const __product)noexcept{
    if constexpr (std::is_void_v<_Op>){
        __value = __product;
    }else{
        __value = _Op::apply(__value, __product);
    }
}

template <typename _Op, typename _Offsets, typename _Row, typename _Entry, typename _Entries, std::size_t ...J>
constexpr inline auto outer_product_row(_Row * const __row, _Entry const __lhs_entry, _Entries const& __rhs_entries, std::index_sequence<J...>)noexcept{
    (outer_product_store<_Op>(__row[_Offsets::value[J]], __lhs_entry * __rhs_entries[J]), ...);
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename _Op, typename _Result>
constexpr inline auto outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate_flat(_Result & __result)noexcept{
    evaluate::apply(lhs);
    evaluate::apply(rhs);
    using offsets_lhs = outer_product_offsets<dimension(), rank(), sequence_lhs>;
    using offsets_rhs = outer_product_offsets<dimension(), rank(), sequence_rhs>;
    constexpr std::size_t SizeRHS{offsets_rhs::size};

    // rhs entries go to a local buffer: it cannot alias the result, so the compiler vectorises
    using entry_rhs = std::decay_t<decltype(rhs.direct_access(std::size_t{0}))>;
    std::array<entry_rhs, SizeRHS> rhs_entries{};
    for(std::size_t j{0}; j<SizeRHS; ++j){
        rhs_entries[j] = rhs.direct_access(j);
    }

    auto * const result{__result.raw_data()};
    for(std::size_t i{0}; i<offsets_lhs::size; ++i){
        const auto lhs_entry{lhs.direct_access(i)};
        auto * const row{result + offsets_lhs::value[i]};
        if constexpr (offsets_rhs::contiguous()){
            for(std::size_t j{0}; j<SizeRHS; ++j){
                outer_product_store<_Op>(row[j], lhs_entry * rhs_entries[j]);
            }
        }else if constexpr (SizeRHS <= TMECH_MAX_LOOP_UNROLL_SIZE){
            // unrolled, so the permuted offsets are constants
            outer_product_row<_Op, offsets_rhs>(row, lhs_entry, rhs_entries, std::make_index_sequence<SizeRHS>{});
        }else{
            for(std::size_t j{0}; j<SizeRHS; ++j){
                outer_product_store<_Op>(row[offsets_rhs::value[j]], lhs_entry * rhs_entries[j]);
            }
        }
    }
}

} // NAMESPACE DETAIL

#endif // OUTER_PRODUCT_WRAPPER_MEAT_H
