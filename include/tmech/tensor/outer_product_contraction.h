/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef OUTER_PRODUCT_CONTRACTION_H
#define OUTER_PRODUCT_CONTRACTION_H

#include <functional>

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

// Double contraction (last two indices of the left, first two of the right) where one
// operand is an outer product of two rank-2 tensors, evaluated without forming the
// rank-4 tensor. Covered: X:E and E:X for all three products, X:C and C:X for otimes.
template <typename _LHS, typename _RHS, typename _SequenceLHS, typename _SequenceRHS>
struct outer_product_contraction
{
    using size_type = std::size_t;
    static constexpr auto RankLHS{_LHS::rank()};
    static constexpr auto RankRHS{_RHS::rank()};
    static constexpr bool is_dcontract{std::is_same_v<_SequenceRHS, sequence<1,2>>
                                       && std::is_same_v<_SequenceLHS, sequence<RankLHS-1, RankLHS>>};
    static constexpr int kind_lhs{RankLHS == 4 ? outer_product_kind<_LHS>::value : 0};
    static constexpr int kind_rhs{RankRHS == 4 ? outer_product_kind<_RHS>::value : 0};
    static constexpr bool use_lhs{is_dcontract && kind_lhs != 0 && (RankRHS == 2 || (RankRHS == 4 && kind_lhs == 1))};
    static constexpr bool use_rhs{is_dcontract && !use_lhs && kind_rhs != 0 && (RankLHS == 2 || (RankLHS == 4 && kind_rhs == 1))};
    static constexpr bool value{use_lhs || use_rhs};

    template<typename _Value, typename _Result>
    static constexpr inline auto evaluate(_Result * __result, _LHS const& __lhs, _RHS const& __rhs)noexcept{
        if constexpr (use_lhs){
            auto&& a{data<_Value>(__lhs.lhs_operand())};
            auto&& b{data<_Value>(__lhs.rhs_operand())};
            auto&& e{data<_Value>(__rhs)};
            evaluate_lhs<_Value, kind_lhs, RankRHS>(__result, a.raw_data(), b.raw_data(), e.raw_data());
        }else{
            auto&& e{data<_Value>(__lhs)};
            auto&& a{data<_Value>(__rhs.lhs_operand())};
            auto&& b{data<_Value>(__rhs.rhs_operand())};
            evaluate_rhs<_Value, kind_rhs, RankLHS>(__result, e.raw_data(), a.raw_data(), b.raw_data());
        }
    }

private:
    static constexpr size_type Dim{_LHS::dimension()};
    static constexpr size_type Size{Dim*Dim};

    // Plain operands are read in place, lazy ones are evaluated into a temporary.
    template<typename _Value, typename _Tensor>
    static constexpr inline decltype(auto) data(_Tensor const& __tensor)noexcept{
        if constexpr (is_detected<has_raw_data, _Tensor>::value){
            evaluate::apply(__tensor);
            return (__tensor);
        }else{
            return tensor<_Value, _Tensor::dimension(), _Tensor::rank()>(__tensor);
        }
    }

    // r = X:E (rank 2) or X:C (rank 4, otimes only), X built from a and b.
    template<typename _Value, int _Kind, std::size_t _RankOther, typename _Result, typename _A, typename _B, typename _E>
    static constexpr inline auto evaluate_lhs(_Result * __r, _A const* __a, _B const* __b, _E const* __e)noexcept{
        if constexpr (_RankOther == 4){
            // r_ijkl = a_ij t_kl, t = b:C; C is read before r is written
            _Value t[Size];
            gemm<1, Size, Size>(__b, __e, t);
            outer<_Value>(__r, __a, t);
        }else if constexpr (_Kind == 1){
            // r = a (b:E); element n only reads a_n, so r may alias a
            _Value s[1];
            gemm<1, Size, 1>(__b, __e, s);
            for(size_type n{0}; n<Size; ++n){
                __r[n] = __a[n]*s[0];
            }
        }else{
            // otimesu: r = a E b^T, t_kj = E_kl b_jl; otimesl: r = a E^T b^T, t_lj = E_kl b_jk
            _Value t[Size]{};
            for(size_type k{0}; k<Dim; ++k){
                for(size_type l{0}; l<Dim; ++l){
                    for(size_type j{0}; j<Dim; ++j){
                        if constexpr (_Kind == 2){
                            t[k*Dim+j] += __e[k*Dim+l]*__b[j*Dim+l];
                        }else{
                            t[l*Dim+j] += __e[k*Dim+l]*__b[j*Dim+k];
                        }
                    }
                }
            }
            multiply_ab<_Value>(__r, __a, t);
        }
    }

    // r = E:X (rank 2) or C:X (rank 4, otimes only), X built from a and b.
    template<typename _Value, int _Kind, std::size_t _RankOther, typename _Result, typename _E, typename _A, typename _B>
    static constexpr inline auto evaluate_rhs(_Result * __r, _E const* __e, _A const* __a, _B const* __b)noexcept{
        if constexpr (_RankOther == 4){
            // r_ijkl = t_ij b_kl, t = C:a; C is read before r is written
            _Value t[Size];
            gemm<Size, Size, 1>(__e, __a, t);
            outer<_Value>(__r, t, __b);
        }else if constexpr (_Kind == 1){
            // r = (E:a) b; element n only reads b_n, so r may alias b
            _Value s[1];
            gemm<1, Size, 1>(__e, __a, s);
            for(size_type n{0}; n<Size; ++n){
                __r[n] = s[0]*__b[n];
            }
        }else{
            // t = aᵀ E, t_pj = a_ip E_ij; otimesu: r = t b; otimesl: r = bᵀ Eᵀ a, r_kl = t_lj b_jk
            _Value t[Size]{};
            for(size_type i{0}; i<Dim; ++i){
                for(size_type p{0}; p<Dim; ++p){
                    for(size_type j{0}; j<Dim; ++j){
                        t[p*Dim+j] += __a[i*Dim+p]*__e[i*Dim+j];
                    }
                }
            }
            if constexpr (_Kind == 2){
                multiply_ab<_Value>(__r, t, __b);
            }else{
                // r_kl = t_lj b_jk
                _Value r[Size]{};
                for(size_type l{0}; l<Dim; ++l){
                    for(size_type j{0}; j<Dim; ++j){
                        for(size_type k{0}; k<Dim; ++k){
                            r[k*Dim+l] += t[l*Dim+j]*__b[j*Dim+k];
                        }
                    }
                }
                for(size_type n{0}; n<Size; ++n){
                    __r[n] = r[n];
                }
            }
        }
    }

    // The rank-4 results and the otimes:E, E:otimes dot products go through the gemm
    // kernels; the rank-2 products of otimesu and otimesl use loops: measured faster for each.
    template<size_type _Rows, size_type _Inner, size_type _Columns, typename _X, typename _Y, typename _Z>
    static constexpr inline auto gemm(_X const* __x, _Y const* __y, _Z * __z)noexcept{
        gemm_wrapper<_X, _Y, _Z, _Rows, _Inner, _Inner, _Columns>::evaluate(__x, __y, __z);
    }

    // r_ijkl = x_ij y_kl, row by row as y scaled by x_ij.
    template<typename _Value, typename _Result, typename _X, typename _Y>
    static inline auto outer(_Result * __r, _X const* __x, _Y const* __y)noexcept{
        // a rank-4 result overlaps a rank-2 operand only through an adaptor: then go through a local
        const std::less<void const*> less;
        const auto overlaps{[&](auto const* __z){
            return less(static_cast<void const*>(__r), static_cast<void const*>(__z + Size))
                && less(static_cast<void const*>(__z), static_cast<void const*>(__r + Size*Size));}};
        if(overlaps(__x) || overlaps(__y)){
            tensor<_Value, Dim, 4> r;
            outer_rows(r.raw_data(), __x, __y);
            for(size_type n{0}; n<Size*Size; ++n){
                __r[n] = r.raw_data()[n];
            }
        }else{
            outer_rows(__r, __x, __y);
        }
    }

    // The kernel is named directly with typed row pointers: MSVC could not deduce the
    // gemm arguments from the pointer sums.
    template<typename _Out, typename _X, typename _Y>
    static constexpr inline auto outer_rows(_Out * __out, _X const* __x, _Y const* __y)noexcept{
        for(size_type m{0}; m<Size; ++m){
            _X const* x_m{__x + m};
            _Out * out_m{__out + m*Size};
            gemm_wrapper<_Y, _X, _Out, Size, 1, 1, 1>::evaluate(__y, x_m, out_m);
        }
    }

    // r = x y for Dim x Dim matrices, through a local so that r may alias x or y.
    template<typename _Value, typename _Result, typename _X, typename _Y>
    static constexpr inline auto multiply_ab(_Result * __r, _X const* __x, _Y const* __y)noexcept{
        _Value r[Size]{};
        for(size_type i{0}; i<Dim; ++i){
            for(size_type k{0}; k<Dim; ++k){
                for(size_type j{0}; j<Dim; ++j){
                    r[i*Dim+j] += __x[i*Dim+k]*__y[k*Dim+j];
                }
            }
        }
        for(size_type n{0}; n<Size; ++n){
            __r[n] = r[n];
        }
    }
};

} // NAMESPACE DETAIL

#endif // OUTER_PRODUCT_CONTRACTION_H
