/***************************************************************************
* Copyright (c) Peter Lenz                                                 *
*                                                                          *
* Distributed under the terms of the BSD 3-Clause License.                 *
*                                                                          *
* The full license is in the file LICENSE, distributed with this software. *
****************************************************************************/
#ifndef ISOTROPIC_TENSOR_FUNCTIONS_MEAT_H
#define ISOTROPIC_TENSOR_FUNCTIONS_MEAT_H

namespace detail {

/**
* @name Constructors
*/
//@{
/**
* @brief Default constructor
*/
template <typename Tensor, typename Func>
constexpr isotropic_tensor_function<Tensor, Func>::isotropic_tensor_function(Tensor data)noexcept:
    _data(),
    _eigen_decomposition(data),
    _func()
{}

template <typename Tensor, typename Func>
constexpr isotropic_tensor_function<Tensor, Func>::isotropic_tensor_function(Tensor data, Func func)noexcept:
    _data(),
    _eigen_decomposition(data),
    _func(func)
{}

/**
 * @brief Copy constructor
 */
template <typename Tensor, typename Func>
constexpr isotropic_tensor_function<Tensor, Func>::isotropic_tensor_function(isotropic_tensor_function const& data)noexcept:
    basetype(data),
    _data(),
    _eigen_decomposition(data._eigen_decomposition),
    _func(data._func)
{}
//@}


template <typename Tensor, typename Func>
constexpr inline auto isotropic_tensor_function<Tensor, Func>::operator()(size_type const i, size_type const j)const noexcept{
    return _data(i,j);
}

/**
* @name Dimension and rank
*/
/**
* @brief Returns the dimension.
*/
template <typename Tensor, typename Func>
constexpr inline auto isotropic_tensor_function<Tensor, Func>::dimension()noexcept{
    return data_type_tensor::dimension();
}
/**
* @brief Returns the rank.
*/
template <typename Tensor, typename Func>
constexpr inline auto isotropic_tensor_function<Tensor, Func>::rank()noexcept{
    return data_type_tensor::rank();
}
//@}

template <typename Tensor, typename Func>
constexpr inline auto isotropic_tensor_function<Tensor, Func>::raw_data()const noexcept{
    return _data.raw_data();
}

template <typename Tensor, typename Func>
constexpr inline auto isotropic_tensor_function<Tensor, Func>::derivative()noexcept{
    return derivative<1>();
}

template <typename Tensor, typename Func>
template <typename isotropic_tensor_function<Tensor, Func>::size_type N>
inline auto isotropic_tensor_function<Tensor, Func>::derivative(){
    static_assert(N > 0, "tensor derivative order must be positive");
    _eigen_decomposition.decompose_eigenbasis();
    const auto eigenvalues = _eigen_decomposition.eigenvalues();
    const auto& projectors = _eigen_decomposition.projectors();
    if constexpr (N == 1) {
        tensor<value_type, Dim, 4> _deriv;
        for(size_type i{0}; i<Dim; ++i){
            for(size_type j{0}; j<Dim; ++j){
                const auto coefficient = isotropic_first_dd(_func, eigenvalues[i], eigenvalues[j]);
                _deriv += coefficient*0.5*(otimesu(projectors[i], projectors[j]) + otimesl(projectors[i], projectors[j]));
            }
        }
        return _deriv;
    } else if constexpr (N == 2) {
        tensor<value_type, Dim, 6> G;
        for(size_type i{0}; i<Dim; ++i){
            for(size_type j{0}; j<Dim; ++j){
                tensor<value_type, Dim, 2> M;
                for(size_type k{0}; k<Dim; ++k){
                    M += isotropic_second_dd(_func, eigenvalues[i], eigenvalues[k], eigenvalues[j])*projectors[k];
                }
                // G_abcdef = (P_i)_ac (M_ij)_de (P_j)_fb
                G += outer_product<sequence<1,3>, sequence<4,5,6,2>>(projectors[i], otimes(M, projectors[j]));
            }
        }
        // both orders of H and K, symmetric in each
        const tensor<value_type, Dim, 6> GK{G + basis_change<sequence<1,2,5,6,3,4>>(G)};
        const tensor<value_type, Dim, 6> GKs{0.5*(GK + basis_change<sequence<1,2,4,3,5,6>>(GK))};
        tensor<value_type, Dim, 6> _deriv{0.5*(GKs + basis_change<sequence<1,2,3,4,6,5>>(GKs))};
        return _deriv;
    } else {
        constexpr size_type R = 2+2*N;
        tensor<value_type, Dim, R> chain;
        std::array<size_type, N+1> path{};
        // Sum projector chains P_i0 H_1 P_i1 ... H_N P_iN. Each scalar
        // coefficient is computed once per eigenvalue path, before components.
        bool done = false;
        while(!done) {
            std::array<value_type, N+1> nodes{};
            for(size_type j=0; j<=N; ++j) nodes[j] = eigenvalues[path[j]];
            const value_type coefficient = confluent_divided_difference(_func, nodes);
            for(size_type flat=0; flat<chain.size(); ++flat) {
                std::array<size_type, R> index{};
                size_type rest=flat;
                for(size_type j=R; j-->0;) { index[j]=rest%Dim; rest/=Dim; }
                value_type term = coefficient*projectors[path[0]](index[0],index[2]);
                for(size_type j=1; j<N; ++j)
                    term *= projectors[path[j]](index[2*j+1],index[2*j+2]);
                chain.raw_data()[flat] += term*projectors[path[N]](index[2*N+1],index[1]);
            }
            for(size_type j=N+1; j-->0;) {
                if(++path[j] < Dim) break;
                path[j]=0;
                if(j==0) done=true;
            }
        }
        // Project each direction onto symmetric tensors (minor symmetries).
        for(size_type pair=0; pair<N; ++pair) {
            size_type left_stride=1;
            for(size_type j=0; j<R-3-2*pair; ++j) left_stride*=Dim;
            const size_type right_stride=left_stride/Dim;
            for(size_type flat=0; flat<chain.size(); ++flat) {
                const size_type left=(flat/left_stride)%Dim;
                const size_type right=(flat/right_stride)%Dim;
                if(left<right) {
                    const size_type swapped=flat+(right-left)*(left_stride-right_stride);
                    const value_type average=(chain.raw_data()[flat]+chain.raw_data()[swapped])/value_type(2);
                    chain.raw_data()[flat]=average;
                    chain.raw_data()[swapped]=average;
                }
            }
        }
        // Daleckii--Krein sums all N! direction orders, without averaging.
        tensor<value_type, Dim, R> result;
        std::array<size_type, N> permutation{};
        for(size_type j=0; j<N; ++j) permutation[j]=j;
        do {
            for(size_type flat=0; flat<result.size(); ++flat) {
                std::array<size_type, R> index{};
                size_type rest=flat;
                for(size_type j=R; j-->0;) { index[j]=rest%Dim; rest/=Dim; }
                size_type source=index[0]*Dim+index[1];
                for(size_type j=0; j<N; ++j) {
                    source=source*Dim+index[2+2*permutation[j]];
                    source=source*Dim+index[3+2*permutation[j]];
                }
                result.raw_data()[flat] += chain.raw_data()[source];
            }
        } while(std::next_permutation(permutation.begin(),permutation.end()));
        return result;
    }
}

template <typename Tensor, typename Func>
constexpr inline auto isotropic_tensor_function<Tensor, Func>::evaluate()noexcept{
    // f(A) = sum_i f(lambda_i) e_i (x) e_i over every eigenvalue: exact to the accuracy of the
    // eigenpairs, with no repeated-eigenvalue branch (that only concerns the derivatives).
    _eigen_decomposition.decompose_eigenbasis();
    const auto eig_values{_eigen_decomposition.eigenvalues()};
    const auto& projectors{_eigen_decomposition.projectors()};
    _data = _func.apply(eig_values[0])*projectors[0];
    for(size_type i{1}; i<dimension(); ++i){
        _data += _func.apply(eig_values[i])*projectors[i];
    }
}

} // NAMESPACE DETAIL
#endif // ISOTROPIC_TENSOR_FUNCTIONS_MEAT_H
