// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
// Built with -ffast-math: a non-finite input must still give NaN eigenpairs.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {
// std::isnan is folded to false here, so read the bits.
bool is_nan(double value) {
    std::uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7fffffffffffffffu) > 0x7ff0000000000000u;
}

bool is_nan(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7fffffffu) > 0x7f800000u;
}

template <typename Tensor> bool all_nan(Tensor const& t) {
    for (std::size_t k = 0; k < t.size(); ++k)
        if (!is_nan(t.raw_data()[k])) return false;
    return true;
}

template <typename T, std::size_t Dim> void check_eigenpairs() {
    // strtod at run time: the compiler must not see the non-finite value.
    for (char const* text : {"nan", "inf", "-inf"}) {
        for (std::size_t i = 0; i < Dim; ++i) {
            for (std::size_t j = 0; j < Dim; ++j) {
                tmech::tensor<T, Dim, 2> A{tmech::eye<T, Dim, 2>()};
                A(i, j) = static_cast<T>(std::strtod(text, nullptr));
                SCOPED_TRACE(::testing::Message() << "Dim " << Dim << " entry (" << i << "," << j << ") = " << text);
                auto eig = tmech::eigen_decomposition(A);
                eig.decompose();
                for (std::size_t k = 0; k < Dim; ++k) {
                    EXPECT_TRUE(is_nan(eig.eigenvalues()[k]));
                    EXPECT_TRUE(all_nan(eig.eigenvectors()[k]));
                }
                const auto ascending = tmech::eigen_decomposition(A).decompose_ascending();
                for (std::size_t k = 0; k < Dim; ++k) {
                    EXPECT_TRUE(is_nan(ascending.eigenvalues[k]));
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
