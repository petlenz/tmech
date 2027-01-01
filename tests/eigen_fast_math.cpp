// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
// Built with -ffast-math: a non-finite input must still give NaN eigenpairs.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <type_traits>
#include <cstring>
#include <limits>

namespace {
// Fast-math lets the compiler assume a floating-point value is never NaN or infinite, so values
// never pass through floating-point variables here: bits go to and from memory, through a volatile.
template <typename T> using bits_t = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

template <typename T> constexpr bits_t<T> magnitude{~bits_t<T>{0} >> 1};
template <typename T> constexpr bits_t<T> exponent{
    static_cast<bits_t<T>>(magnitude<T> >> (std::numeric_limits<T>::digits - 1) << (std::numeric_limits<T>::digits - 1))};

template <typename T> bool is_nan(T const* value) {
    bits_t<T> bits;
    std::memcpy(&bits, value, sizeof(bits));
    volatile bits_t<T> const opaque{bits};
    return (opaque & magnitude<T>) > exponent<T>;
}

template <typename Tensor> bool all_nan(Tensor const& t) {
    for (std::size_t k = 0; k < t.size(); ++k)
        if (!is_nan(t.raw_data() + k)) return false;
    return true;
}

// NaN, +inf and -inf bit patterns, read at run time: the compiler must not see the value.
template <typename T> void set_nonfinite(T* entry, std::size_t which) {
    static volatile bits_t<T> const patterns[] = {
        static_cast<bits_t<T>>(exponent<T> | bits_t<T>{1} << (std::numeric_limits<T>::digits - 2)),
        exponent<T>, static_cast<bits_t<T>>(exponent<T> | ~magnitude<T>)};
    const bits_t<T> bits{patterns[which]};
    std::memcpy(entry, &bits, sizeof(bits));
}

template <typename T, std::size_t Dim> void check_eigenpairs() {
    char const* const names[] = {"nan", "inf", "-inf"};
    for (std::size_t which = 0; which < 3; ++which) {
        for (std::size_t i = 0; i < Dim; ++i) {
            for (std::size_t j = 0; j < Dim; ++j) {
                tmech::tensor<T, Dim, 2> A{tmech::eye<T, Dim, 2>()};
                set_nonfinite(&A(i, j), which);
                SCOPED_TRACE(::testing::Message() << "Dim " << Dim << " entry (" << i << "," << j << ") = " << names[which]);
                auto eig = tmech::eigen_decomposition(A);
                eig.decompose();
                for (std::size_t k = 0; k < Dim; ++k) {
                    EXPECT_TRUE(is_nan(&eig.eigenvalues()[k]));
                    EXPECT_TRUE(all_nan(eig.eigenvectors()[k]));
                }
                const auto ascending = tmech::eigen_decomposition(A).decompose_ascending();
                for (std::size_t k = 0; k < Dim; ++k) {
                    EXPECT_TRUE(is_nan(&ascending.eigenvalues[k]));
                    EXPECT_TRUE(all_nan(ascending.eigenvectors[k]));
                }
                auto basis = tmech::eigen_decomposition(A);
                basis.decompose_eigenbasis();
                for (std::size_t k : basis.non_repeated_eigenvalues_index())
                    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 2>{basis.eigenbasis()[k]}));
                for (std::size_t k = 0; k < Dim; ++k)
                    EXPECT_TRUE(all_nan(basis.projectors()[k]));
            }
        }
    }
}
} // namespace

TEST(EigenFastMath, NonfiniteInputGivesNanEigenpairs) {
    check_eigenpairs<double, 2>();
    check_eigenpairs<double, 3>();
    check_eigenpairs<float, 2>();
    check_eigenpairs<float, 3>();
}
