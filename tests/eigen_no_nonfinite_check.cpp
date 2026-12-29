// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
// Built with TMECH_EIGEN_NO_NONFINITE_CHECK: the input check is compiled out.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <cmath>
#include <limits>

#ifndef TMECH_EIGEN_NO_NONFINITE_CHECK
#error "this test needs TMECH_EIGEN_NO_NONFINITE_CHECK"
#endif

// The unchecked 3D solver drops the NaN off-diagonal entry and returns finite eigenvalues.
TEST(EigenNoNonfiniteCheck, NanOffDiagonalGivesFiniteEigenvalues) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const tmech::tensor<double,3,2> A{1., nan, 0., nan, 2., 0., 0., 0., 3.};
    const auto d = tmech::eigen_decomposition(A).decompose_ascending();
    for (std::size_t k = 0; k < 3; ++k)
        EXPECT_DOUBLE_EQ(d.eigenvalues[k], k + 1.);
}
