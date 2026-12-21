// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <vector>

namespace {
using Kind = tmech::isotropic_function_kind;
constexpr Kind kinds[]{Kind::log, Kind::exp, Kind::sqrt};

template <std::size_t Dim> void check_decomposition(double separation) {
    tmech::tensor<double, Dim, 2> A;
    A(0,0) = 2.; A(1,1) = 2. + separation;
    if constexpr (Dim == 3) A(2,2) = 4.;
    // Rotate the potentially repeated eigenspace; also test symmetrization.
    const double c = std::cos(.37), s = std::sin(.37);
    tmech::tensor<double, Dim, 2> Q{tmech::eye<double, Dim, 2>()};
    Q(0,0)=c; Q(0,1)=-s; Q(1,0)=s; Q(1,1)=c;
    const tmech::tensor<double, Dim, 2> rotated(Q*A*tmech::trans(Q));
    A = rotated; A(0,1) += .2; A(1,0) -= .2;
    const tmech::tensor<double, Dim, 2> symmetric(tmech::sym(A));
    const auto d = tmech::eigen_decomposition(tmech::sym(A)).decompose_ascending();
    tmech::tensor<double, Dim, 2> rebuilt;
    for (std::size_t i=0; i<Dim; ++i) {
        if(i) EXPECT_LE(d.eigenvalues[i-1], d.eigenvalues[i]);
        EXPECT_NEAR(tmech::norm(d.eigenvectors[i]), 1., 1e-13);
        const tmech::tensor<double, Dim, 1> residual(symmetric*d.eigenvectors[i]-d.eigenvalues[i]*d.eigenvectors[i]);
        EXPECT_LT(tmech::norm(residual), 1e-12);
        rebuilt += d.eigenvalues[i]*tmech::otimes(d.eigenvectors[i], d.eigenvectors[i]);
    }
    EXPECT_LT(tmech::norm(rebuilt-symmetric), 1e-12);
}
}

TEST(SpectralNumerical, OrderedEigenpairsDistinctRepeatedAndNearRepeated) {
    for(double separation: {0., 1e-10, 1.}) {
        check_decomposition<2>(separation);
        check_decomposition<3>(separation);
    }
}

TEST(SpectralNumerical, ScalarHigherDerivativesAndFiniteDifferences) {
    const double x=2., h=1e-5;
    for (auto kind : kinds) {
        for (std::size_t n=1; n<=5; ++n) {
            const double finite_difference = (tmech::isotropic_scalar_derivative(kind,x+h,n-1)
                                           - tmech::isotropic_scalar_derivative(kind,x-h,n-1))/(2*h);
            EXPECT_NEAR(tmech::isotropic_scalar_derivative(kind,x,n),finite_difference,1e-8);
            std::vector<double> points(n+1,x);
            double factorial=1.;
            for(std::size_t j=2;j<=n;++j) factorial*=static_cast<double>(j);
            EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(kind,points),
                             tmech::isotropic_scalar_derivative(kind,x,n)/factorial);
        }
    }
    EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(Kind::log,2.,4),-6./16.);
    EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(Kind::sqrt,4.,3),3./256.);
}

TEST(SpectralNumerical, DistinctMixedAndSinglePoints) {
    const auto dd = [](auto points) { return tmech::confluent_divided_difference(Kind::log,points); };
    EXPECT_NEAR(dd(std::array{2.,5.}),(std::log(5.)-std::log(2.))/3.,1e-15);
    EXPECT_NEAR(dd(std::array{5.,2.,2.}),((std::log(5.)-std::log(2.))/3.-.5)/3.,1e-15);
    EXPECT_DOUBLE_EQ(dd(std::array{2.}), std::log(2.));
    const std::vector<double> original{5.,2.,2.};
    dd(original);
    EXPECT_EQ(original, (std::vector<double>{5.,2.,2.}));
    EXPECT_THROW(dd(std::vector<double>{}), std::invalid_argument);
}

TEST(SpectralNumerical, NearRepeatToleranceAndAnalyticLimitStayUnchanged) {
    const double rel=std::sqrt(std::numeric_limits<double>::epsilon());
    for(auto kind:kinds) {
        EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(kind,std::array{2.+rel,2.,2.+rel/2.}),
                         tmech::confluent_derivative(kind,2.,2));
        const double a=2., b=2.+8.*rel;
        EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(kind,std::array{b,a}),
                         (tmech::isotropic_scalar_derivative(kind,b,0)-tmech::isotropic_scalar_derivative(kind,a,0))/(b-a));
    }
    EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(Kind::exp,std::array{0.,0.,0.}),.5);
}

TEST(SpectralNumerical, FloatToleranceUsesTheValueType) {
    const float relative = std::sqrt(std::numeric_limits<float>::epsilon());
    const float lower = 2.f, near = lower + relative;
    for (auto kind : kinds) {
        EXPECT_FLOAT_EQ(tmech::confluent_divided_difference(kind,std::array{near,lower}),
                        tmech::isotropic_scalar_derivative(kind,lower,1));
        const float far = lower + 8.f*relative;
        EXPECT_FLOAT_EQ(tmech::confluent_divided_difference(kind,std::array{far,lower}),
                        (tmech::isotropic_scalar_derivative(kind,far,0)-tmech::isotropic_scalar_derivative(kind,lower,0))/(far-lower));
    }
}

TEST(SpectralNumerical, RejectsNonfinitePointsBeforeOrderingOrRecursion) {
    for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(tmech::confluent_divided_difference(Kind::exp,std::array{bad}),std::invalid_argument);
        EXPECT_THROW(tmech::confluent_divided_difference(Kind::log,std::array{1.,bad,2.}),std::invalid_argument);
    }
}
