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

constexpr std::size_t isotropic_power(std::size_t base, std::size_t exponent) noexcept {
    std::size_t result{1};
    for(std::size_t i{0}; i<exponent; ++i) result *= base;
    return result;
}

constexpr std::size_t isotropic_factorial(std::size_t n) noexcept {
    std::size_t result{1};
    for(std::size_t i{2}; i<=n; ++i) result *= i;
    return result;
}

// First derivative: sum_ij [f; l_i, l_j] sym(P_i (x) P_j).
template <typename Func, typename Value, std::size_t Dim, typename Projectors>
inline auto isotropic_first_derivative(Func const& function, std::array<Value, Dim> const& eigenvalues,
                                       Projectors const& projectors) {
    tensor<Value, Dim, 4> result;
    for(std::size_t i{0}; i<Dim; ++i){
        for(std::size_t j{0}; j<Dim; ++j){
            const Value coefficient{isotropic_first_dd(function, eigenvalues[i], eigenvalues[j])};
            result += coefficient*Value(0.5)*(otimesu(projectors[i], projectors[j]) + otimesl(projectors[i], projectors[j]));
        }
    }
    return result;
}

// Second derivative: projector chains P_i M_ij P_j with M_ij = sum_k [f; l_i, l_k, l_j] P_k,
// summed over both direction orders and symmetric in each direction.
template <typename Func, typename Value, std::size_t Dim, typename Projectors>
inline auto isotropic_second_derivative(Func const& function, std::array<Value, Dim> const& eigenvalues,
                                        Projectors const& projectors) {
    tensor<Value, Dim, 6> G;
    for(std::size_t i{0}; i<Dim; ++i){
        for(std::size_t j{0}; j<Dim; ++j){
            tensor<Value, Dim, 2> M;
            for(std::size_t k{0}; k<Dim; ++k)
                M += isotropic_second_dd(function, eigenvalues[i], eigenvalues[k], eigenvalues[j])*projectors[k];
            // G_abcdef = (P_i)_ac (M_ij)_de (P_j)_fb
            G += outer_product<sequence<1,3>, sequence<4,5,6,2>>(projectors[i], otimes(M, projectors[j]));
        }
    }
    const tensor<Value, Dim, 6> GK{G + basis_change<sequence<1,2,5,6,3,4>>(G)};
    const tensor<Value, Dim, 6> GKs{Value(0.5)*(GK + basis_change<sequence<1,2,4,3,5,6>>(GK))};
    return tensor<Value, Dim, 6>{Value(0.5)*(GKs + basis_change<sequence<1,2,3,4,6,5>>(GKs))};
}

// Divided differences [f; l_i0, ..., l_iN] for every eigenvalue path i0...iN,
// first index most significant. The value depends only on the multiset of
// indices, so each multiset is evaluated once.
template <std::size_t N, typename Func, typename Value, std::size_t Dim>
inline auto isotropic_path_coefficients(Func const& function, std::array<Value, Dim> const& eigenvalues) {
    constexpr std::size_t paths{isotropic_power(Dim, N+1)};
    constexpr std::size_t keys{isotropic_power(N+2, Dim-1)};
    std::array<Value, keys> cache{};
    std::array<bool, keys> cached{};
    std::array<Value, paths> coefficients{};
    std::array<std::size_t, N+1> path{};
    std::array<std::size_t, Dim> counts{};
    counts[0] = N+1;
    for(std::size_t flat{0}; flat<paths; ++flat){
        std::size_t key{0};
        for(std::size_t i{0}; i+1<Dim; ++i) key = key*(N+2) + counts[i];
        if(!cached[key]){
            std::array<Value, N+1> nodes{};
            std::size_t n{0};
            for(std::size_t i{0}; i<Dim; ++i)
                for(std::size_t c{0}; c<counts[i]; ++c) nodes[n++] = eigenvalues[i];
            isotropic_sort_nodes(nodes.data(), nodes.size());
            cache[key] = sorted_confluent_divided_difference(function, nodes.data(), nodes.size());
            cached[key] = true;
        }
        coefficients[flat] = cache[key];
        // Odometer step, last index fastest, keeping the counts current.
        for(std::size_t j{N+1}; j-->0;){
            --counts[path[j]];
            if(++path[j] < Dim){ ++counts[path[j]]; break; }
            path[j] = 0;
            ++counts[0];
        }
    }
    return coefficients;
}

// Strides of a row-major rank-R tensor, last index fastest.
template <std::size_t Dim, std::size_t R>
constexpr std::array<std::size_t, R> isotropic_strides() noexcept {
    std::array<std::size_t, R> strides{};
    std::size_t stride{1};
    for(std::size_t j{R}; j-->0;){ strides[j] = stride; stride *= Dim; }
    return strides;
}

// Projector chains P_i0 H_1 P_i1 ... H_N P_iN in eigenvector coordinates, where
// each projector is diagonal: one entry (i0, iN, i0, i1, i1, i2, ..., iN-1, iN) per path.
template <std::size_t N, typename Value, std::size_t Dim, std::size_t Paths>
inline auto isotropic_assemble_chain(std::array<Value, Paths> const& coefficients) {
    constexpr std::size_t R{2+2*N};
    constexpr auto strides{isotropic_strides<Dim, R>()};
    std::array<std::size_t, N+1> weight{};
    weight[0] = strides[0] + strides[2];
    for(std::size_t j{1}; j<N; ++j) weight[j] = strides[2*j+1] + strides[2*j+2];
    weight[N] = strides[1] + strides[2*N+1];
    tensor<Value, Dim, R> chain;
    std::array<std::size_t, N+1> path{};
    std::size_t position{0};
    for(std::size_t flat{0}; flat<Paths; ++flat){
        chain.raw_data()[position] += coefficients[flat];
        for(std::size_t j{N+1}; j-->0;){
            if(++path[j] < Dim){ position += weight[j]; break; }
            path[j] = 0;
            position -= (Dim-1)*weight[j];
        }
    }
    return chain;
}

// Average each direction pair (indices 2+2p, 3+2p) with its transpose.
template <std::size_t N, typename Value, std::size_t Dim>
inline void isotropic_symmetrize_pairs(tensor<Value, Dim, 2+2*N>& chain) {
    constexpr std::size_t R{2+2*N};
    constexpr auto strides{isotropic_strides<Dim, R>()};
    Value* data{chain.raw_data()};
    for(std::size_t pair{0}; pair<N; ++pair){
        const std::size_t left{strides[2+2*pair]}, right{strides[3+2*pair]};
        const std::size_t outer{isotropic_power(Dim, R)/(left*Dim)};
        for(std::size_t o{0}; o<outer; ++o)
            for(std::size_t x{0}; x<Dim; ++x)
                for(std::size_t y{x+1}; y<Dim; ++y)
                    for(std::size_t in{0}; in<right; ++in){
                        Value& a{data[o*left*Dim + x*left + y*right + in]};
                        Value& b{data[o*left*Dim + y*left + x*right + in]};
                        const Value average{(a + b)/Value(2)};
                        a = average;
                        b = average;
                    }
    }
}

// Daleckii--Krein sums all N! direction orders, without averaging. Zero
// entries are skipped: in eigenvector coordinates the chain is sparse.
template <std::size_t N, typename Value, std::size_t Dim>
inline auto isotropic_permutation_sum(tensor<Value, Dim, 2+2*N> const& chain) {
    constexpr std::size_t R{2+2*N};
    constexpr auto strides{isotropic_strides<Dim, R>()};
    constexpr std::size_t size{isotropic_power(Dim, R)};
    std::array<std::array<std::size_t, N>, isotropic_factorial(N)> permutations{};
    for(std::size_t j{0}; j<N; ++j) permutations[0][j] = j;
    for(std::size_t p{1}; p<permutations.size(); ++p){
        permutations[p] = permutations[p-1];
        std::next_permutation(permutations[p].begin(), permutations[p].end());
    }
    tensor<Value, Dim, R> result;
    std::array<std::size_t, R> index{};
    for(std::size_t flat{0}; flat<size; ++flat){
        const Value value{chain.raw_data()[flat]};
        if(value != Value(0)){
            const std::size_t fixed{index[0]*strides[0] + index[1]*strides[1]};
            for(auto const& order : permutations){
                std::size_t target{fixed};
                for(std::size_t j{0}; j<N; ++j)
                    target += index[2+2*j]*strides[2+2*order[j]] + index[3+2*j]*strides[3+2*order[j]];
                result.raw_data()[target] += value;
            }
        }
        for(std::size_t j{R}; j-->0;){
            if(++index[j] < Dim) break;
            index[j] = 0;
        }
    }
    return result;
}

// Map every index from eigenvector to global coordinates, one index at a
// time: T(.., x, ..) = sum_a v_a(x) T(.., a, ..), at Dim^(R+1) work per index.
template <typename Value, std::size_t Dim, std::size_t R, typename Vectors>
inline void isotropic_rotate_from_eigenbasis(tensor<Value, Dim, R>& data, Vectors const& vectors) {
    constexpr auto strides{isotropic_strides<Dim, R>()};
    constexpr std::size_t size{isotropic_power(Dim, R)};
    std::array<std::array<Value, Dim>, Dim> Q{};
    for(std::size_t x{0}; x<Dim; ++x)
        for(std::size_t a{0}; a<Dim; ++a) Q[x][a] = vectors[a](x);
    Value* values{data.raw_data()};
    for(std::size_t slot{0}; slot<R; ++slot){
        const std::size_t stride{strides[slot]};
        for(std::size_t o{0}; o<size; o+=stride*Dim){
            for(std::size_t in{0}; in<stride; ++in){
                Value* line{values + o + in};
                std::array<Value, Dim> eigen{};
                bool zero{true};
                for(std::size_t a{0}; a<Dim; ++a){ eigen[a] = line[a*stride]; zero = zero && eigen[a] == Value(0); }
                if(zero) continue; // early passes still see the sparse eigenvector form
                for(std::size_t x{0}; x<Dim; ++x){
                    Value sum{0};
                    for(std::size_t a{0}; a<Dim; ++a) sum += Q[x][a]*eigen[a];
                    line[x*stride] = sum;
                }
            }
        }
    }
}

/**
 * @brief Nth derivative of an isotropic tensor function from its eigenpairs,
 * rank 2+2*N, on symmetric directions.
 *
 * Coefficients, symmetrization and the direction sum are evaluated in
 * eigenvector coordinates; one rotation per index maps the result back.
 * Valid for every N > 0; derivative<1> and <2> use specialized forms.
 */
template <std::size_t N, typename Func, typename Value, std::size_t Dim, typename Vectors>
inline auto isotropic_derivative_from_eigenpairs(Func const& function, std::array<Value, Dim> const& eigenvalues,
                                                 Vectors const& eigenvectors) {
    static_assert(N > 0, "tensor derivative order must be positive");
    static_assert(N <= 2 || has_isotropic_confluent_derivatives<Func, Value>::value,
                  "derivative<N> for N > 2 needs derivative(x, order) or isotropic_series_traits");
    auto chain{isotropic_assemble_chain<N, Value, Dim>(isotropic_path_coefficients<N>(function, eigenvalues))};
    isotropic_symmetrize_pairs<N>(chain);
    auto result{isotropic_permutation_sum<N>(chain)};
    isotropic_rotate_from_eigenbasis(result, eigenvectors);
    return result;
}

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
inline auto isotropic_tensor_function<Tensor, Func>::derivative()noexcept{
    static_assert(N > 0, "tensor derivative order must be positive");
    static_assert(N <= 2 || has_isotropic_confluent_derivatives<Func, value_type>::value,
                  "derivative<N> for N > 2 needs derivative(x, order) or isotropic_series_traits");
    _eigen_decomposition.decompose_eigenbasis();
    std::array<value_type, Dim> eigenvalues;
    for(size_type i{0}; i<Dim; ++i) eigenvalues[i] = _eigen_decomposition.eigenvalues()[i];
    if constexpr (N == 1) {
        return isotropic_first_derivative(_func, eigenvalues, _eigen_decomposition.projectors());
    } else if constexpr (N == 2) {
        return isotropic_second_derivative(_func, eigenvalues, _eigen_decomposition.projectors());
    } else {
        return isotropic_derivative_from_eigenpairs<N>(_func, eigenvalues, _eigen_decomposition.eigenvectors());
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
