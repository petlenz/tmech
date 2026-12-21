// Distributed under the BSD 3-Clause License; see LICENSE.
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

namespace {
// A parameterized function outside the built-in set, shared with the native
// isotropic tensor evaluator. There is deliberately no enum/registry entry.
struct scaled_seventh_power {
    double scale;
    template <typename T> T apply(T x) const { return T(scale)*std::pow(x, 7); }
    template <typename T> T derivative(T x) const { return T(scale*7)*std::pow(x, 6); }
    template <typename T> T second_derivative(T x) const { return T(scale*42)*std::pow(x, 5); }
    template <typename T> T derivative(T x, std::size_t order) const {
        if (order > 7) return T{0};
        T coefficient{static_cast<T>(scale)};
        for (std::size_t i=0; i<order; ++i) coefficient *= static_cast<T>(7-i);
        return coefficient*std::pow(x, static_cast<T>(7-order));
    }
};
}

TEST(SpectralNumerical, ScalarInterfaceReusesNativeFunctorMethods) {
    for_each_function([](auto function) {
        for (double x : {.7, 2., 3.1}) {
            EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(function,x,0), function.apply(x));
            EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(function,x,1), function.derivative(x));
            EXPECT_DOUBLE_EQ(tmech::isotropic_scalar_derivative(function,x,2), function.second_derivative(x));
            EXPECT_DOUBLE_EQ(function.derivative(x,1), function.derivative(x));
            EXPECT_DOUBLE_EQ(function.derivative(x,2), function.second_derivative(x));
        }
    });
}

TEST(SpectralNumerical, CustomFunctionSupportsRuntimeHigherOrdersAndNativeTensors) {
    const scaled_seventh_power function{.3};
    const double x=1.2, h=1e-5;
    double factorial=1.;
    for (std::size_t order=0; order<=9; ++order) {
        if (order>1) factorial*=static_cast<double>(order);
        EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(function,std::vector<double>(order+1,x)),
                         tmech::isotropic_scalar_derivative(function,x,order)/factorial);
        if (order) {
            const double fd=(tmech::isotropic_scalar_derivative(function,x+h,order-1)
                            -tmech::isotropic_scalar_derivative(function,x-h,order-1))/(2*h);
            EXPECT_NEAR(tmech::isotropic_scalar_derivative(function,x,order),fd,1e-6);
        }
    }
    const double relative=std::sqrt(std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(tmech::confluent_divided_difference(function,std::array{x+relative,x,x+relative/2}),
                function.second_derivative(x+relative/2)/2,1e-12);
    EXPECT_NEAR(tmech::confluent_divided_difference(function,std::array{1.,2.,3.}), .3*966.,1e-12);
    for (double separation : {0., 1e-10, .5}) {
        tmech::tensor<double,2,2> A;
        A(0,0)=x; A(1,1)=x+separation;
        auto native=tmech::isotropic_tensor_function(A,function);
        const tmech::tensor<double,2,2> value(native);
        const auto first=native.derivative();
        const auto second=native.second_derivative();
        EXPECT_NEAR(value(0,0),function.apply(x),1e-12);
        EXPECT_NEAR(first(0,0,0,0),function.derivative(x),1e-10);
        EXPECT_NEAR(second(0,0,0,0,0,0),function.second_derivative(x),1e-9);
        A(0,0)+=h;
        auto plus_function=tmech::isotropic_tensor_function(A,function);
        const tmech::tensor<double,2,2> plus(plus_function);
        const auto plus_first=plus_function.derivative();
        A(0,0)-=2*h;
        auto minus_function=tmech::isotropic_tensor_function(A,function);
        const tmech::tensor<double,2,2> minus(minus_function);
        const auto minus_first=minus_function.derivative();
        EXPECT_NEAR(first(0,0,0,0),(plus(0,0)-minus(0,0))/(2*h),1e-7);
        EXPECT_NEAR(second(0,0,0,0,0,0),(plus_first(0,0,0,0)-minus_first(0,0,0,0))/(2*h),1e-6);
    }
}
