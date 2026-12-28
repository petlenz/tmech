/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef NUMERICAL_DIFFERENTIATION_CENTRAL_WRAPPER_BONES_H
#define NUMERICAL_DIFFERENTIATION_CENTRAL_WRAPPER_BONES_H

namespace detail {

// Central first-derivative stencil of half-width k (order 2k), k = _Points/2:
// f'(x) ~= (1/h) sum_j w_j (f(x+jh) - f(x-jh)), w_j = (-1)^(j+1) (k!)^2/(j (k-j)! (k+j)!).
template<std::size_t _Points>
struct numdiff_stencil
{
    static_assert(_Points == 2 || (_Points >= 3 && _Points % 2 == 1),
                  "num_diff_central: unsupported stencil size (2 or an odd number >= 3)");

    static constexpr std::size_t half_width{_Points < 3 ? 1 : _Points/2};

    static constexpr inline auto weights()noexcept{
        std::array<double, half_width> w{};
        double ratio{1.0}; // (k!)^2 / ((k-j)! (k+j)!)
        for(std::size_t j{1}; j <= half_width; ++j){
            ratio *= static_cast<double>(half_width - j + 1) / static_cast<double>(half_width + j);
            w[j-1] = (j % 2 == 1 ? ratio : -ratio) / static_cast<double>(j);
        }
        return w;
    }

    // nodes -k..-1, 1..k, in the order the samples are stored
    static constexpr std::size_t size{2*half_width};

    static constexpr inline int node(std::size_t const n)noexcept{
        const int k{static_cast<int>(half_width)};
        const int i{static_cast<int>(n)};
        return i < k ? i - k : i - k + 1;
    }

    // __f[n] is the value of f at x + node(n)*h
    template<typename _ResultT, typename _ScaleT>
    static constexpr inline _ResultT combine(std::array<_ResultT, size> const& __f, _ScaleT const __inv_h)noexcept{
        constexpr auto w{weights()};
        constexpr std::size_t k{half_width};
        // outermost (smallest) weights first
        _ResultT acc{(__f[2*k-1] - __f[0]) * static_cast<_ScaleT>(w[k-1])};
        for(std::size_t j{k-1}; j > 0; --j){
            const _ResultT term{(__f[k+j-1] - __f[k-j]) * static_cast<_ScaleT>(w[j-1])};
            acc += term;
        }
        return acc * __inv_h;
    }
};


template<typename _Position, std::size_t _Points = 2>
class numdiff_central
{
public:
    using size_type = std::size_t;


    numdiff_central()noexcept{}


    //diff<<i,k,l,1>>(C,c)
    //diff<<1,3,4,2>>(C,c)

    template <typename Function, typename Direction, typename Result, typename T>
    static constexpr inline auto evaluate(Function __func, Direction const& __A, Result & __result, T const __eps)noexcept{
        using output = decltype (__func(__A));

        if constexpr (std::is_fundamental_v<Direction> == true && std::is_fundamental_v<output> == true){
            //scalar wrt scalar
            scalar_wrt_scalar(__func, __A, __result, __eps);
        }else if constexpr (std::is_fundamental_v<Direction> == false && std::is_fundamental_v<output> == true) {
            //scalar wrt tensor
            scalar_wrt_tensor(__func, __A, __result, __eps);
        }else if constexpr (std::is_fundamental_v<Direction> == true && std::is_fundamental_v<output> == false) {
            //tensor wrt to scalar
            tensor_wrt_scalar(__func, __A, __result, __eps);
        }else if constexpr (std::is_fundamental_v<Direction> == false && std::is_fundamental_v<output> == false) {
            //tensor wrt to tensor
            tensor_wrt_tensor(__func, __A, __result, __eps);
        }
    }

private:
    using stencil = numdiff_stencil<_Points>;

    template <typename Function, typename Direction, typename Result, typename T>
    static constexpr inline auto scalar_wrt_scalar(Function __func, Direction const& __A, Result & __result, T const __eps)noexcept{
        const T inv_h{static_cast<T>(1.0)/__eps};
        std::array<T, stencil::size> f{};
        for(std::size_t n{0}; n < stencil::size; ++n){
            f[n] = __func(__A + static_cast<T>(stencil::node(n))*__eps);
        }
        __result = stencil::template combine<T>(f, inv_h);
    }

    template <typename Function, typename Direction, typename Result, typename T>
    static constexpr inline auto tensor_wrt_scalar(Function __func, Direction const& __A, Result & __result, T const __eps)noexcept{
        using output_type = decltype(__func(__A));
        using result_tensor = tensor<T, output_type::dimension(), output_type::rank()>;
        const T inv_h{static_cast<T>(1.0)/__eps};
        std::array<result_tensor, stencil::size> f{};
        for(std::size_t n{0}; n < stencil::size; ++n){
            f[n] = __func(__A + static_cast<T>(stencil::node(n))*__eps);
        }
        __result = stencil::template combine<result_tensor>(f, inv_h);
    }

    template <typename Function, typename Direction, typename Result, typename T>
    static constexpr inline auto scalar_wrt_tensor(Function __func, Direction const& __A, Result & __result, T const __eps)noexcept{
        using direction_loop = typename meta_for_loop_deep<Direction::dimension(), Direction::rank()-1>::type;
        const T inv_h{static_cast<T>(1.0)/__eps};
        //dS/dC_{ij}
        tensor<T, Direction::dimension(), Direction::rank()> D(__A);

        auto diff_kernal = [&](auto ...Numbers){
            std::array<T, stencil::size> f{};
            for(std::size_t n{0}; n < stencil::size; ++n){
                D(Numbers...) = __A(Numbers...) + static_cast<T>(stencil::node(n))*__eps;
                f[n] = __func(D);
                D(Numbers...) = __A(Numbers...);
            }
            __result(Numbers...) = stencil::template combine<T>(f, inv_h);
        };

        direction_loop::loop(diff_kernal);
    }



    template <typename Function, typename Direction, typename Result, typename T>
    static constexpr inline auto tensor_wrt_tensor(Function __func, Direction const& __A, Result & __result, T const __eps)noexcept{
        using Position = min_value_squence_t<_Position, 1>;

        // FIX: Use type aliases instead of constexpr auto FuncRank.
        // MSVC does not treat constexpr auto variables from an enclosing
        // scope as constant expressions inside generic lambdas.
        using output_type = decltype(__func(__A));
        using func_result_tensor =
            tensor<T, Direction::dimension(), output_type::rank()>;
        using direction_loop = typename meta_for_loop_deep<Direction::dimension(), Direction::rank()-1>::type;
        using function_loop =
            typename meta_for_loop_deep<Direction::dimension(),
                                        func_result_tensor::rank() - 1>::type;
        const T inv_h{static_cast<T>(1.0)/__eps};

        static_assert(Position::size() ==
                          (Direction::rank() + func_result_tensor::rank()),
                      "numdiff_central:: number of positions does not match!");

        tensor<T, Direction::dimension(), Direction::rank()> D(__A);

        auto direction_kernal = [&](auto ...ONumbers){
            std::array<func_result_tensor, stencil::size> f{};
            for(std::size_t n{0}; n < stencil::size; ++n){
                D(ONumbers...) = __A(ONumbers...) + static_cast<T>(stencil::node(n))*__eps;
                f[n] = __func(D);
                D(ONumbers...) = __A(ONumbers...);
            }
            const func_result_tensor Blk{stencil::template combine<func_result_tensor>(f, inv_h)};

            auto diff_kernal = [&](auto ...INumbers){
                const auto tuple = std::make_tuple(INumbers..., ONumbers...);
                tuple_call(__result, tuple, Position()) = Blk(INumbers...);
            };

            function_loop::loop(diff_kernal);
        };
        direction_loop::loop(direction_kernal);
    }
};




///**
//* @class inverse_wrapper
//* @brief Wrapper for the determination of the
//* inverse of a tensor expression.
//*
//* @tparam Tensor Tensor expression from which the
//* inverse should be determined.
//*/
//class numerical_differentiation_central_wrapper
//{
//public:
//    using size_type   = std::size_t;

//    template <typename Function, typename Direction, typename Result, typename T>
//    static constexpr inline auto differentiation(Function & __func, Direction const& __A, Result & __result, T const __eps){
//        using output = decltype (__func(__A));

//        if constexpr (std::is_fundamental_v<Direction> == true && std::is_fundamental_v<output> == true){
//            diff_0_0(__func, __A, __result, __eps);
//        }else if constexpr (std::is_fundamental_v<Direction> == false && std::is_fundamental_v<output> == true) {
//            //diff_0_Rank
//            if constexpr (Direction::rank() == 2){
//                diff_0_2(__func, __A, __result, __eps);
//            }else{
//                static_assert (true, "Not implemented until now");
//            }
//        }else if constexpr (std::is_fundamental_v<Direction> == true && std::is_fundamental_v<output> == false) {
//            static_assert (true, "Not implemented until now");
//        }else if constexpr (std::is_fundamental_v<Direction> == false && std::is_fundamental_v<output> == false) {
//            if constexpr (Direction::rank() == 2 && output::rank() == 2){
//                diff_2_2(__func, __A, __result, __eps);
//            }else if constexpr (Direction::rank() == 2 && output::rank() == 4) {
//                diff_4_2(__func, __A, __result, __eps);
//            }else if constexpr (Direction::rank() == 4 && output::rank() == 4) {
//                diff_4_4(__func, __A, __result, __eps);
//            }else{
//                static_assert (true, "Not implemented until now");
//            }
//        }
//    }

//private:
//    template <typename Function, typename Direction, typename Result, typename T>
//    static constexpr inline auto diff_0_0(Function & __func, Direction const& __A, Result & __result, T const __eps){
//        const auto eps_half{__eps*static_cast<T>(0.5)};
//        const auto inv_eps{static_cast<T>(1.0)/__eps};

//        __result = (__func(__A+eps_half) - __func(__A-eps_half))*inv_eps;
//    }

//    template <typename Function, typename Direction, typename Result, typename T>
//    static constexpr inline auto diff_0_2(Function & __func, Direction const& __A, Result & __result, T const __eps){
//        constexpr auto Dim{Direction::dimension()};
//        const auto eps_half{__eps*static_cast<T>(0.5)};
//        const auto inv_eps{static_cast<T>(1.0)/__eps};
//        tensor<T, Dim, 2> Dp(__A), Dm(__A);
//        for(size_type m{0}; m < Dim; ++m){
//            for(size_type n{0}; n < Dim; ++n){
//                Dp(m,n) += eps_half;
//                Dm(m,n) -= eps_half;
//                const auto ap{__func(Dp)};
//                const auto am{__func(Dm)};
//                Dp(m,n) -= eps_half;
//                Dm(m,n) += eps_half;
//                __result(m,n) = (ap - am)*inv_eps;
//            }
//        }
//    }

//    template <typename Function, typename Direction, typename Result, typename T>
//    static constexpr inline auto diff_2_2(Function & __func, Direction const& __A, Result & __result, T const __eps){
//        constexpr auto Dim{Direction::dimension()};
//        const auto eps_half{__eps*static_cast<T>(0.5)};
//        const auto inv_eps{static_cast<T>(1.0)/__eps};
//        tensor<T, Dim, 2> Dp(__A), Dm(__A);
//        for(size_type m{0}; m < Dim; ++m){
//            for(size_type n{0}; n < Dim; ++n){
//                Dp(m,n) += eps_half;
//                Dm(m,n) -= eps_half;
//                const tensor<T, Dim, 2> ap{__func(Dp)};
//                const tensor<T, Dim, 2> am{__func(Dm)};
//                Dp(m,n) -= eps_half;
//                Dm(m,n) += eps_half;
//                for(size_type i{0}; i<Dim; ++i){
//                    for(size_type j{0}; j<Dim; ++j){
//                        __result(i,j,m,n) = (ap(i,j)-am(i,j))*inv_eps;
//                    }
//                }
//            }
//        }
//    }

//    template <typename Function, typename Direction, typename Result, typename T>
//    static constexpr inline auto diff_4_2(Function & __func, Direction const& __A, Result & __result, T const __eps){
//        constexpr auto Dim{Direction::dimension()};
//        const auto eps_half{__eps*static_cast<T>(0.5)};
//        const auto inv_eps{static_cast<T>(1.0)/__eps};
//        tensor<T, Dim, 2> Dp(__A), Dm(__A);
//        for(size_type m{0}; m<Dim; ++m){
//            for(size_type n{0}; n<Dim; ++n){
//                Dp(m,n) += eps_half;
//                Dm(m,n) -= eps_half;
//                const tensor<T, Dim, 4> ap{__func(Dp)};
//                const tensor<T, Dim, 4> am{__func(Dm)};
//                Dp(m,n) -= eps_half;
//                Dm(m,n) += eps_half;
//                for(size_type i{0}; i<Dim; ++i){
//                    for(size_type j{0}; j<Dim; ++j){
//                        for(size_type k{0}; k<Dim; ++k){
//                            for(size_type l{0}; l<Dim; ++l){
//                                __result(i,j,k,l,m,n) = (ap(i,j,k,l)-am(i,j,k,l))*inv_eps;
//                            }
//                        }
//                    }
//                }
//            }
//        }
//    }


//    template <typename Function, typename Direction, typename Result, typename T>
//    static constexpr inline auto diff_4_4(Function & __func, Direction const& __A, Result & __result, T const __eps){
//        constexpr auto Dim{Direction::dimension()};
//        const auto eps_half{__eps*static_cast<T>(0.5)};
//        const auto inv_eps{static_cast<T>(1.0)/__eps};
//        tensor<T, Dim, 4> Dp(__A), Dm(__A);

//        for(size_type m{0}; m<Dim; ++m){
//            for(size_type n{0}; n<Dim; ++n){
//                for(size_type o{0}; o<Dim; ++o){
//                    for(size_type p{0}; p<Dim; ++p){
//                        Dp(m,n,o,p) += eps_half;
//                        Dm(m,n,o,p) -= eps_half;
//                        const tensor<T, Dim, 4> ap{__func(Dp)};
//                        const tensor<T, Dim, 4> am{__func(Dm)};
//                        Dp(m,n,o,p) -= eps_half;
//                        Dm(m,n,o,p) += eps_half;
//                        for(size_type i{0}; i<Dim; ++i){
//                            for(size_type j{0}; j<Dim; ++j){
//                                for(size_type k{0}; k<Dim; ++k){
//                                    for(size_type l{0}; l<Dim; ++l){
//                                        __result(i,j,k,l,m,n,o,p) = (ap(i,j,k,l)-am(i,j,k,l))*inv_eps;
//                                    }
//                                }
//                            }
//                        }
//                    }
//                }
//            }
//        }
//    }
//};


} // NAMESPACE DETAIL

#endif // NUMERICAL_DIFFERENTIATION_CENTRAL_WRAPPER_BONES_H
