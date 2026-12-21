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
    _deriv(),
    _eigen_decomposition(data),
    _func()
{}

template <typename Tensor, typename Func>
constexpr isotropic_tensor_function<Tensor, Func>::isotropic_tensor_function(Tensor data, Func func)noexcept:
    _data(),
    _deriv(),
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
    _deriv(),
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
    _eigen_decomposition.decompose_eigenbasis();
    const auto eigenvalues = _eigen_decomposition.eigenvalues();
    const auto& projectors = _eigen_decomposition.projectors();
    _deriv.fill(0);
    for(size_type i{0}; i<Dim; ++i){
        for(size_type j{0}; j<Dim; ++j){
            const auto coefficient = isotropic_first_dd(_func, eigenvalues[i], eigenvalues[j]);
            _deriv += coefficient*0.5*(otimesu(projectors[i], projectors[j]) + otimesl(projectors[i], projectors[j]));
        }
    }
    return _deriv;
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
