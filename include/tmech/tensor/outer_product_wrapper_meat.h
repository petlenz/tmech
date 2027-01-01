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

// Offsets in an operand of the result entry p*Dim^Inner + m, split into the part of
// the leading result indices (Outer, indexed by p) and of the trailing Inner ones (by m).
template<std::size_t Dim, std::size_t RankResult, std::size_t Inner, bool Outer, std::size_t ...Pos>
constexpr inline auto outer_product_make_split()noexcept{
    constexpr std::size_t positions[]{Pos...};
    constexpr std::size_t first_inner{RankResult - Inner};
    constexpr std::size_t end{Outer ? first_inner : RankResult};
    std::array<std::size_t, get_tensor_size<Dim, (Outer ? RankResult - Inner : Inner)>::size> offsets{};
    for(std::size_t x{0}; x<offsets.size(); ++x){
        std::size_t stride_operand{1};
        for(std::size_t n{sizeof...(Pos)}; n-- > 0;){
            if((positions[n] < first_inner) == Outer){
                std::size_t stride{1};
                for(std::size_t p{positions[n]+1}; p<end; ++p){
                    stride *= Dim;
                }
                offsets[x] += (x / stride % Dim) * stride_operand;
            }
            stride_operand *= Dim;
        }
    }
    return offsets;
}

template<std::size_t Dim, std::size_t RankResult, std::size_t Inner, typename _Sequence>
struct outer_product_split;

template<std::size_t Dim, std::size_t RankResult, std::size_t Inner, std::size_t ...Pos>
struct outer_product_split<Dim, RankResult, Inner, sequence<Pos...>>
{
    static constexpr std::array<std::size_t, get_tensor_size<Dim, RankResult - Inner>::size> outer{outer_product_make_split<Dim, RankResult, Inner, true, Pos...>()};

    static constexpr std::array<std::size_t, get_tensor_size<Dim, Inner>::size> inner{outer_product_make_split<Dim, RankResult, Inner, false, Pos...>()};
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

// eye is one where the two indices of every index pair agree
template<std::size_t Dim, std::size_t Rank>
constexpr inline bool eye_entry_is_one(std::size_t __idx)noexcept{
    for(std::size_t pair{0}; pair<Rank/2; ++pair){
        if(__idx % Dim != (__idx / Dim) % Dim){
            return false;
        }
        __idx /= Dim*Dim;
    }
    return true;
}

// The product of two identities, in the storage order of the result.
template<typename _Value, std::size_t Dim, std::size_t RankLHS, std::size_t RankRHS, typename _SequenceLHS, typename _SequenceRHS>
struct outer_product_of_eyes
{
    using offsets_lhs = outer_product_offsets<Dim, RankLHS+RankRHS, _SequenceLHS>;
    using offsets_rhs = outer_product_offsets<Dim, RankLHS+RankRHS, _SequenceRHS>;
    static constexpr std::size_t size{offsets_lhs::size * offsets_rhs::size};

    static constexpr std::array<_Value, size> make()noexcept{
        std::array<_Value, size> entries{};
        for(std::size_t i{0}; i<offsets_lhs::size; ++i){
            for(std::size_t j{0}; j<offsets_rhs::size; ++j){
                if(eye_entry_is_one<Dim, RankLHS>(i) && eye_entry_is_one<Dim, RankRHS>(j)){
                    entries[offsets_lhs::value[i] + offsets_rhs::value[j]] = _Value(1);
                }else{
                    entries[offsets_lhs::value[i] + offsets_rhs::value[j]] = _Value(0);
                }
            }
        }
        return entries;
    }

    static constexpr std::array<_Value, size> value{make()};
};

template <typename _Op, typename _Value, typename _Product>
constexpr inline auto outer_product_store(_Value & __value, _Product const __product)noexcept{
    if constexpr (std::is_void_v<_Op>){
        __value = __product;
    }else{
        __value = _Op::apply(__value, __product);
    }
}

template <typename _Op, typename _Offsets, typename _Row, typename _Entry, typename _Entries, typename _Scale, std::size_t ...J>
constexpr inline auto outer_product_row(_Row * const __row, _Entry const __lhs_entry, _Entries const& __rhs_entries, _Scale const __scale, std::index_sequence<J...>)noexcept{
    (outer_product_store<_Op>(__row[_Offsets::value[J]], __scale(__lhs_entry * __rhs_entries[J])), ...);
}

// One block of result entries in storage order, unrolled so the gather offsets are constants.
template <typename _Op, typename _InnerLHS, typename _InnerRHS, typename _Row, typename _EntryLHS, typename _EntryRHS, typename _Scale, std::size_t ...M>
constexpr inline auto outer_product_block(_Row * const __row, _EntryLHS const* const __lhs, _EntryRHS const* const __rhs, _Scale const __scale, std::index_sequence<M...>)noexcept{
    (outer_product_store<_Op>(__row[M], __scale(__lhs[_InnerLHS::inner[M]] * __rhs[_InnerRHS::inner[M]])), ...);
}

template <typename _Op, typename _Constants, typename _Value, typename _Scale, std::size_t ...K>
constexpr inline auto outer_product_constants(_Value * const __result, _Scale const __scale, std::index_sequence<K...>)noexcept{
    (outer_product_store<_Op>(__result[K], __scale(_Constants::value[K])), ...);
}

template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
template<typename _Op, typename _Result, typename _Scale>
constexpr inline auto outer_product_wrapper<_LHS, _RHS, _SequenceLHS, _SequenceRHS>::evaluate_flat(_Result & __result, _Scale const __scale)noexcept{
    auto * const result{__result.raw_data()};
    if constexpr (is_eye_v<data_type_LHS> && is_eye_v<data_type_RHS>){
        using value_eyes = std::decay_t<decltype(std::declval<typename data_type_LHS::value_type>() * std::declval<typename data_type_RHS::value_type>())>;
        using eyes = outer_product_of_eyes<value_eyes, dimension(), data_type_LHS::rank(), data_type_RHS::rank(), sequence_lhs, sequence_rhs>;
#if defined(__GNUC__) && !defined(__clang__)
        if constexpr (eyes::size <= TMECH_MAX_LOOP_UNROLL_SIZE){
            // unrolled, so gcc treats the entries as constants; clang is faster with the loop
            outer_product_constants<_Op, eyes>(result, __scale, std::make_index_sequence<eyes::size>{});
            return;
        }
#endif
        for(std::size_t k{0}; k<eyes::size; ++k){
            outer_product_store<_Op>(result[k], __scale(eyes::value[k]));
        }
    }else{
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

        if constexpr (offsets_rhs::contiguous()){
            for(std::size_t i{0}; i<offsets_lhs::size; ++i){
                const auto lhs_entry{lhs.direct_access(i)};
                auto * const row{result + offsets_lhs::value[i]};
                for(std::size_t j{0}; j<SizeRHS; ++j){
                    outer_product_store<_Op>(row[j], __scale(lhs_entry * rhs_entries[j]));
                }
            }
        }else if constexpr (!std::is_void_v<_Op>){
            // compound ops read the result anyway: one scattered row per lhs entry
            // costs less here than the gathers below
            for(std::size_t i{0}; i<offsets_lhs::size; ++i){
                const auto lhs_entry{lhs.direct_access(i)};
                auto * const row{result + offsets_lhs::value[i]};
                if constexpr (SizeRHS <= TMECH_MAX_LOOP_UNROLL_SIZE){
                    // unrolled, so the permuted offsets are constants
                    outer_product_row<_Op, offsets_rhs>(row, lhs_entry, rhs_entries, __scale, std::make_index_sequence<SizeRHS>{});
                }else{
                    for(std::size_t j{0}; j<SizeRHS; ++j){
                        outer_product_store<_Op>(row[offsets_rhs::value[j]], __scale(lhs_entry * rhs_entries[j]));
                    }
                }
            }
        }else{
            // permuted assignment: write the result in storage order, one block of SizeRHS
            // entries at a time, gathering from both operands; scattered stores do not vectorise
            using entry_lhs = std::decay_t<decltype(lhs.direct_access(std::size_t{0}))>;
            std::array<entry_lhs, offsets_lhs::size> lhs_entries{};
            for(std::size_t i{0}; i<offsets_lhs::size; ++i){
                lhs_entries[i] = lhs.direct_access(i);
            }
            using split_lhs = outer_product_split<dimension(), rank(), data_type_RHS::rank(), sequence_lhs>;
            using split_rhs = outer_product_split<dimension(), rank(), data_type_RHS::rank(), sequence_rhs>;
            for(std::size_t p{0}; p<split_lhs::outer.size(); ++p){
                auto * const row{result + p * SizeRHS};
                auto const * const lhs_block{lhs_entries.data() + split_lhs::outer[p]};
                auto const * const rhs_block{rhs_entries.data() + split_rhs::outer[p]};
                if constexpr (SizeRHS <= TMECH_MAX_LOOP_UNROLL_SIZE){
                    outer_product_block<_Op, split_lhs, split_rhs>(row, lhs_block, rhs_block, __scale, std::make_index_sequence<SizeRHS>{});
                }else{
                    for(std::size_t m{0}; m<SizeRHS; ++m){
                        outer_product_store<_Op>(row[m], __scale(lhs_block[split_lhs::inner[m]] * rhs_block[split_rhs::inner[m]]));
                    }
                }
            }
        }
    }
}

} // NAMESPACE DETAIL

#endif // OUTER_PRODUCT_WRAPPER_MEAT_H
