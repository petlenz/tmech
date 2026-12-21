// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <vector>

namespace {
template <typename Check> void for_each_function(Check check) {
    check(tmech::isotropic_log{});
    check(tmech::isotropic_exp{});
    check(tmech::isotropic_sqrt{});
}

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
    for_each_function([&](auto function) {
        for (std::size_t n=1; n<=5; ++n) {
            const double finite_difference = (tmech::isotropic_scalar_derivative(function,x+h,n-1)
                                           - tmech::isotropic_scalar_derivative(function,x-h,n-1))/(2*h);
            EXPECT_NEAR(tmech::isotropic_scalar_derivative(function,x,n),finite_difference,1e-8);
            std::vector<double> points(n+1,x);
            double factorial=1.;
            for(std::size_t j=2;j<=n;++j) factorial*=static_cast<double>(j);
            EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(function,points),
                             tmech::isotropic_scalar_derivative(function,x,n)/factorial);
        }
    });
    EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(tmech::isotropic_log{},2.,4),-6./16.);
    EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(tmech::isotropic_sqrt{},4.,3),3./256.);
}

TEST(SpectralNumerical, DistinctMixedAndSinglePoints) {
    const auto dd = [](auto points) { return tmech::confluent_divided_difference(tmech::isotropic_log{},points); };
    EXPECT_NEAR(dd(std::array{2.,5.}),(std::log(5.)-std::log(2.))/3.,1e-15);
    EXPECT_NEAR(dd(std::array{5.,2.,2.}),((std::log(5.)-std::log(2.))/3.-.5)/3.,1e-15);
    EXPECT_DOUBLE_EQ(dd(std::array{2.}), std::log(2.));
    const std::vector<double> original{5.,2.,2.};
    dd(original);
    EXPECT_EQ(original, (std::vector<double>{5.,2.,2.}));
    EXPECT_THROW(dd(std::vector<double>{}), std::invalid_argument);
}

TEST(SpectralNumerical, NearRepeatsRetainTheirVariationAndApproachTheLimit) {
    const double rel=std::sqrt(std::numeric_limits<double>::epsilon());
    for_each_function([&](auto function) {
        // The midpoint derivative is accurate to O(rel^2) for this symmetric
        // triple. Using the lower endpoint instead loses its O(rel) variation.
        const double midpoint_second=function.second_derivative(2.+rel/2.)/2.;
        EXPECT_NEAR(tmech::confluent_divided_difference(function,std::array{2.+rel,2.,2.+rel/2.}),
                    midpoint_second,1e-14*std::abs(midpoint_second));
        const double a=2., b=2.+8.*rel;
        const double midpoint_first=function.derivative((a+b)/2.);
        EXPECT_NEAR(tmech::confluent_divided_difference(function,std::array{b,a}),
                    midpoint_first,1e-14*std::abs(midpoint_first));
    });
    EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(tmech::isotropic_exp{},std::array{0.,0.,0.}),.5);
}

TEST(SpectralNumerical, FloatNearAndSeparatedPointsMatchWiderPrecision) {
    const float relative = std::sqrt(std::numeric_limits<float>::epsilon());
    const float lower = 2.f, near = lower + relative;
    for_each_function([&](auto function) {
        const float far = lower + 8.f*relative;
        for (float upper : {near,far}) {
            const long double a=lower,b=upper;
            const auto reference=(function.apply(b)-function.apply(a))/(b-a);
            EXPECT_FLOAT_EQ(tmech::confluent_divided_difference(function,std::array{upper,lower}),
                            static_cast<float>(reference));
        }
    });
}

TEST(SpectralNumerical, RejectsNonfinitePointsBeforeOrderingOrRecursion) {
    for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
        EXPECT_THROW(tmech::confluent_divided_difference(tmech::isotropic_exp{},std::array{bad}),std::invalid_argument);
        EXPECT_THROW(tmech::confluent_divided_difference(tmech::isotropic_log{},std::array{1.,bad,2.}),std::invalid_argument);
    }
}

TEST(SpectralNumerical, ClusteredAndSeparatedNodes) {
    using tmech::confluent_divided_difference;
    // Direct subtraction formerly gave -111 instead of approximately 1/2.
    EXPECT_NEAR(confluent_divided_difference(tmech::isotropic_exp{},
                std::array{0., 1e-9, 2e-9}), .5000000005, 1e-15);
    // Symmetric offsets cancel the first series correction, but not the next.
    EXPECT_NEAR(confluent_divided_difference(tmech::isotropic_log{},
                std::array{.99, 1., 1.01}), std::log1p(-1e-4)/2e-4, 1e-15);

    // Equal values at distinct points do not imply a derivative at the midpoint.
    struct Cubic {
        double apply(double x) const { return x*x*x-x; }
        double derivative(double x) const { return 3*x*x-1; }
        double second_derivative(double x) const { return 6*x; }
    };
    EXPECT_DOUBLE_EQ(confluent_divided_difference(Cubic{}, std::array{-1.,1.}), 0.);
}

TEST(SpectralNumerical, ReuseEigenpairsAcrossOrders) {
    using Matrix = tmech::tensor<double,2,2>;
    Matrix A{2.,0.,0.,2.};
    auto f = tmech::log(A);
    const Matrix value{f};
    auto cached = tmech::isotropic_tensor_function(
        tmech::eigen_decomposition(A).decompose_ascending(), tmech::isotropic_log{});
    A(0,0) = 4.; // Subsequent derivatives must use the original decomposition.
    EXPECT_DOUBLE_EQ(value(0,0), std::log(2.));
    EXPECT_DOUBLE_EQ(f.derivative<1>()(0,0,0,0), .5);
    EXPECT_DOUBLE_EQ(f.derivative<2>()(0,0,0,0,0,0), -.25);
    EXPECT_NEAR(f.derivative<4>().raw_data()[0], -.375, 1e-15);
    EXPECT_NEAR(cached.derivative<4>().raw_data()[0], -.375, 1e-15);
}

TEST(SpectralNumerical, ThirdDerivativeMatchesChangeInSecond) {
    using Matrix = tmech::tensor<double,2,2>;
    const Matrix A{2.,.3,.3,1.}, H{.1,.4,.4,-.2};
    const double h = 1e-5;
    const auto plus = tmech::log(Matrix{A+h*H}).second_derivative();
    const auto minus = tmech::log(Matrix{A-h*H}).second_derivative();
    const auto third = tmech::log(A).derivative<3>();
    const tmech::tensor<double,2,6> action{tmech::dcontract(third,H)};
    EXPECT_LT(tmech::norm(action-(plus-minus)/(2*h)), 1e-8);
}
