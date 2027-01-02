// Copyright (c) 2025-2026 Peter Lenz. BSD-3-Clause; see LICENSE.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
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
        if(i) { EXPECT_LE(d.eigenvalues[i-1], d.eigenvalues[i]); }
        EXPECT_NEAR(tmech::norm(d.eigenvectors[i]), 1., 1e-13);
        const tmech::tensor<double, Dim, 1> residual(symmetric*d.eigenvectors[i]-d.eigenvalues[i]*d.eigenvectors[i]);
        EXPECT_LT(tmech::norm(residual), 1e-12);
        rebuilt += d.eigenvalues[i]*tmech::otimes(d.eigenvectors[i], d.eigenvectors[i]);
    }
    EXPECT_LT(tmech::norm(rebuilt-symmetric), 1e-12);
}

// A generic rotation, so no eigenvector is aligned with the coordinate axes.
tmech::tensor<double, 3, 2> rotated_diagonal(double l0, double l1, double l2) {
    const double s14{std::sqrt(14.)};
    const tmech::tensor<double, 3, 1> n{1./s14, 2./s14, 3./s14};
    const double c{std::cos(.7)}, s{std::sin(.7)};
    tmech::tensor<double, 3, 2> K, D;
    K(0,1)=-n(2); K(0,2)=n(1); K(1,0)=n(2); K(1,2)=-n(0); K(2,0)=-n(1); K(2,1)=n(0);
    D(0,0)=l0; D(1,1)=l1; D(2,2)=l2;
    const tmech::tensor<double, 3, 2> R{c*tmech::eye<double, 3, 2>() + s*K + (1-c)*tmech::otimes(n, n)};
    return tmech::tensor<double, 3, 2>{R*D*tmech::trans(R)};
}

tmech::tensor<double, 3, 2> generic_direction() {
    tmech::tensor<double, 3, 2> H;
    H(0,0)=.3; H(1,1)=-1.1; H(2,2)=.7;
    H(0,1)=H(1,0)=.5; H(0,2)=H(2,0)=-.2; H(1,2)=H(2,1)=.4;
    return H;
}

// Largest |T(i) - T(i permuted by slots)| relative to the largest |T(i)|.
template <std::size_t Dim, std::size_t R>
double asymmetry(tmech::tensor<double, Dim, R> const& T, std::array<std::size_t, R> const& slots) {
    double difference{0}, magnitude{0};
    for (std::size_t flat=0; flat<T.size(); ++flat) {
        std::array<std::size_t, R> index{};
        std::size_t rest{flat};
        for (std::size_t j=R; j-->0;) { index[j]=rest%Dim; rest/=Dim; }
        std::size_t swapped{0};
        for (std::size_t j=0; j<R; ++j) swapped = swapped*Dim + index[slots[j]];
        difference = std::max(difference, std::abs(T.raw_data()[flat]-T.raw_data()[swapped]));
        magnitude = std::max(magnitude, std::abs(T.raw_data()[flat]));
    }
    return difference/magnitude;
}

// Functions without series traits or closed-form kernels; they count samples.
struct PlainLog {
    static inline std::size_t first_samples{0}, second_samples{0};
    double apply(double x) const { return std::log(x); }
    double derivative(double x) const { ++first_samples; return 1./x; }
    double second_derivative(double x) const { ++second_samples; return -1./(x*x); }
};

// Second derivative from a central difference of the first, noise about 1e-10.
struct NoisyLog {
    static inline std::size_t second_samples{0};
    double apply(double x) const { return std::log(x); }
    double derivative(double x) const { return 1./x; }
    double second_derivative(double x) const {
        ++second_samples;
        const double h{1e-6*x};
        return (1./(x+h)-1./(x-h))/(2*h);
    }
};

struct Cubic {
    double apply(double x) const { return x*x*x-x; }
    double derivative(double x) const { return 3*x*x-1; }
    double second_derivative(double x) const { return 6*x; }
};

// Log with a user-supplied first divided-difference kernel.
struct KernelLog {
    static inline std::size_t kernel_calls{0};
    double apply(double x) const { return std::log(x); }
    double derivative(double x) const { return 1./x; }
    double second_derivative(double x) const { return -1./(x*x); }
};
}

namespace tmech {
template <>
struct isotropic_divided_difference_traits<KernelLog>
    : detail::isotropic_generic_divided_difference<KernelLog> {
    template <typename Value>
    static Value first([[maybe_unused]] KernelLog const& function, Value a, Value b) {
        ++KernelLog::kernel_calls;
        return isotropic_divided_difference_traits<isotropic_log>::first(isotropic_log{}, a, b);
    }
};
} // namespace tmech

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
    EXPECT_DOUBLE_EQ(confluent_divided_difference(Cubic{}, std::array{-1.,1.}), 0.);
}

TEST(SpectralNumerical, ReuseEigenpairsAcrossOrders) {
    using Matrix = tmech::tensor<double,2,2>;
    Matrix A{2.,0.,0.,2.};
    auto f = tmech::log(A);
    const Matrix value{f};
    auto cached = tmech::isotropic_tensor_function(
        tmech::eigen_decomposition(A).decompose_ascending(), tmech::isotropic_log{});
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

TEST(SpectralNumerical, ThirdDerivative3DMatchesChangeInSecondAndIsSymmetric) {
    using Matrix = tmech::tensor<double,3,2>;
    const Matrix H{generic_direction()};
    const double h = 1e-5;
    for_each_function([&](auto function) {
        for (double gap : {1.5, 1e-6, 0.}) {
            const Matrix A{rotated_diagonal(2., 2.+gap, 3.5)};
            const tmech::tensor<double,3,6> plus{tmech::isotropic_tensor_function(Matrix{A+h*H}, function).second_derivative()};
            const tmech::tensor<double,3,6> minus{tmech::isotropic_tensor_function(Matrix{A-h*H}, function).second_derivative()};
            const auto third = tmech::isotropic_tensor_function(A, function).template derivative<3>();
            const tmech::tensor<double,3,6> action{tmech::dcontract(third, H)};
            const tmech::tensor<double,3,6> difference{(plus-minus)/(2*h)};
            EXPECT_LT(tmech::norm(tmech::tensor<double,3,6>{action-difference})/tmech::norm(difference), 1e-8) << gap;
            // Minor symmetry of every index pair, major symmetry of the directions.
            EXPECT_LT(asymmetry(third, {1,0,2,3,4,5,6,7}), 1e-13) << gap;
            EXPECT_LT(asymmetry(third, {0,1,3,2,4,5,6,7}), 1e-13) << gap;
            EXPECT_LT(asymmetry(third, {0,1,2,3,5,4,6,7}), 1e-13) << gap;
            EXPECT_LT(asymmetry(third, {0,1,2,3,4,5,7,6}), 1e-13) << gap;
            EXPECT_LT(asymmetry(third, {0,1,4,5,2,3,6,7}), 1e-13) << gap;
            EXPECT_LT(asymmetry(third, {0,1,2,3,6,7,4,5}), 1e-13) << gap;
        }
    });
}

TEST(SpectralNumerical, CachedEigenpairsMatchTensorInput3D) {
    using Matrix = tmech::tensor<double,3,2>;
    const Matrix A{rotated_diagonal(1.3, 2.1, 3.7)};
    for_each_function([&](auto function) {
        auto direct = tmech::isotropic_tensor_function(A, function);
        auto cached = tmech::isotropic_tensor_function(
            tmech::eigen_decomposition(A).decompose_ascending(), function);
        const tmech::tensor<double,3,4> d1{direct.derivative()}, c1{cached.derivative()};
        const tmech::tensor<double,3,6> d2{direct.second_derivative()}, c2{cached.second_derivative()};
        const auto d3 = direct.template derivative<3>();
        const auto c3 = cached.template derivative<3>();
        EXPECT_LT(tmech::norm(tmech::tensor<double,3,2>{Matrix{direct}-Matrix{cached}}), 1e-14*tmech::norm(Matrix{direct}));
        EXPECT_LT(tmech::norm(tmech::tensor<double,3,4>{d1-c1}), 1e-14*tmech::norm(d1));
        EXPECT_LT(tmech::norm(tmech::tensor<double,3,6>{d2-c2}), 1e-14*tmech::norm(d2));
        EXPECT_LT(tmech::norm(tmech::tensor<double,3,8>{d3-c3}), 1e-14*tmech::norm(d3));
    });
}

TEST(SpectralNumerical, GeneralOrderPathMatchesFirstAndSecondDerivatives) {
    const auto pairs = tmech::eigen_decomposition(rotated_diagonal(2., 2.+1e-6, 3.5)).decompose_ascending();
    for_each_function([&](auto function) {
        auto f = tmech::isotropic_tensor_function(pairs, function);
        const tmech::tensor<double,3,4> d1{f.derivative()};
        const tmech::tensor<double,3,6> d2{f.second_derivative()};
        const auto g1 = tmech::detail::isotropic_derivative_from_eigenpairs<1>(function, pairs.eigenvalues, pairs.eigenvectors);
        const auto g2 = tmech::detail::isotropic_derivative_from_eigenpairs<2>(function, pairs.eigenvalues, pairs.eigenvectors);
        EXPECT_LT(tmech::norm(tmech::tensor<double,3,4>{d1-g1}), 1e-14*tmech::norm(d1));
        EXPECT_LT(tmech::norm(tmech::tensor<double,3,6>{d2-g2}), 1e-14*tmech::norm(d2));
    });
}

TEST(SpectralNumerical, IntegralFallbackIsAccurateAndBounded) {
    using tmech::confluent_divided_difference;
    // First order: subtraction of close values cancels, the derivative integral does not.
    PlainLog::first_samples = 0;
    const double first = confluent_divided_difference(PlainLog{}, std::array{2., 2.+1e-9});
    EXPECT_GT(PlainLog::first_samples, 0u);
    EXPECT_LE(PlainLog::first_samples, 16u);
    EXPECT_NEAR(first, std::log1p(.5e-9)/1e-9, 1e-15);
    // Second order: the triangle integral against the series of the built-in log.
    const std::array points{2., 2.+1e-5, 2.+2e-5};
    PlainLog::second_samples = 0;
    const double second = confluent_divided_difference(PlainLog{}, points);
    EXPECT_GT(PlainLog::second_samples, 0u);
    EXPECT_LE(PlainLog::second_samples, 64u+5u);
    const double reference = confluent_divided_difference(tmech::isotropic_log{}, points);
    EXPECT_NEAR(second, reference, 1e-14*std::abs(reference));
    // Noisy samples keep the fixed cost; the result keeps the accuracy of the samples.
    NoisyLog::second_samples = 0;
    const double noisy = confluent_divided_difference(NoisyLog{}, std::array{2., 2., 2.+1e-6});
    EXPECT_LE(NoisyLog::second_samples, 64u+5u);
    EXPECT_NEAR(noisy, confluent_divided_difference(tmech::isotropic_log{}, std::array{2., 2., 2.+1e-6}), 1e-8);
    // The same bound holds for the tensor second derivative.
    tmech::tensor<double,3,2> A;
    A(0,0)=2.; A(1,1)=2.+1e-6; A(2,2)=3.;
    NoisyLog::second_samples = 0;
    const tmech::tensor<double,3,6> d2{tmech::isotropic_tensor_function(A, NoisyLog{}).second_derivative()};
    EXPECT_LE(NoisyLog::second_samples, 27u*(64u+5u));
    const tmech::tensor<double,3,6> exact{tmech::log(A).second_derivative()};
    EXPECT_LT(tmech::norm(tmech::tensor<double,3,6>{d2-exact}), 1e-8*tmech::norm(exact));
}

TEST(SpectralNumerical, ExpOverflowBranches) {
    using tmech::confluent_divided_difference;
    // exp(710) overflows; exp(710)/3! does not.
    const double third = confluent_divided_difference(tmech::isotropic_exp{}, std::array{710.,710.,710.,710.});
    EXPECT_NEAR(third, std::exp(710.-std::log(6.)), 1e-12*third);
    // exp(1420/2) overflows too; exp(1420)/200! does not.
    const double high = confluent_divided_difference(tmech::isotropic_exp{}, std::vector<double>(201, 1420.));
    EXPECT_TRUE(std::isfinite(high));
    EXPECT_NEAR(high, std::exp(1420.-std::lgamma(201.)), 1e-11*high);
    // First divided difference with an overflowing endpoint value.
    const double first = confluent_divided_difference(tmech::isotropic_exp{}, std::array{700., 710.});
    const double expected = std::exp(700.+std::log((std::exp(10.)-1.)/10.));
    EXPECT_TRUE(std::isfinite(first));
    EXPECT_NEAR(first, expected, 1e-12*expected);
}

TEST(SpectralNumerical, HigherOrderCapabilityIsCheckedAtCompileTime) {
    // derivative<N> for N > 2 static_asserts on this trait.
    static_assert(!tmech::detail::has_isotropic_confluent_derivatives<Cubic, double>::value);
    static_assert(!tmech::detail::has_isotropic_confluent_derivatives<PlainLog, double>::value);
    static_assert(tmech::detail::has_isotropic_confluent_derivatives<tmech::isotropic_log, double>::value);
    static_assert(tmech::detail::has_isotropic_confluent_derivatives<tmech::isotropic_exp, float>::value);
    static_assert(tmech::detail::has_isotropic_confluent_derivatives<tmech::isotropic_sqrt, double>::value);
    // Orders one and two need only apply, derivative and second_derivative.
    tmech::tensor<double,2,2> A{2.,.3,.3,1.};
    EXPECT_TRUE(std::isfinite(tmech::isotropic_tensor_function(A, Cubic{}).second_derivative()(0,0,0,0,0,0)));
}

TEST(SpectralNumerical, NonfiniteEigenvaluesPropagateAtEveryOrder) {
    auto pairs = tmech::eigen_decomposition(tmech::tensor<double,2,2>{2.,0.,0.,3.}).decompose_ascending();
    pairs.eigenvalues[0] = std::numeric_limits<double>::quiet_NaN();
    auto f = tmech::isotropic_tensor_function(pairs, tmech::isotropic_log{});
    static_assert(noexcept(f.derivative<1>()) && noexcept(f.derivative<3>()));
    EXPECT_TRUE(std::isnan(f.derivative<1>()(0,0,0,0)));
    EXPECT_TRUE(std::isnan(f.derivative<2>()(0,0,0,0,0,0)));
    EXPECT_TRUE(std::isnan(f.derivative<3>().raw_data()[0]));
}

TEST(SpectralNumerical, UserDividedDifferenceKernelIsUsed) {
    const tmech::tensor<double,3,2> A{rotated_diagonal(2., 2.+1e-9, 3.)};
    KernelLog::kernel_calls = 0;
    const tmech::tensor<double,3,4> custom{tmech::isotropic_tensor_function(A, KernelLog{}).derivative()};
    EXPECT_EQ(KernelLog::kernel_calls, 9u);
    const tmech::tensor<double,3,4> native{tmech::log(A).derivative()};
    EXPECT_LT(tmech::norm(tmech::tensor<double,3,4>{custom-native}), 1e-15*tmech::norm(native));
}

namespace {
template <typename Tensor> bool all_nan(Tensor const& t) {
    for (std::size_t k = 0; k < t.size(); ++k)
        if (!std::isnan(t.raw_data()[k])) return false;
    return true;
}

// Symmetric positive definite with distinct eigenvalues, so log and its derivatives are finite.
template <typename T, std::size_t Dim> tmech::tensor<T, Dim, 2> spd_matrix() {
    tmech::tensor<T, Dim, 2> A;
    if constexpr (Dim == 2) {
        A(0,0) = T(4); A(1,1) = T(5); A(0,1) = A(1,0) = T(1);
    } else {
        A(0,0) = T(4); A(1,1) = T(5); A(2,2) = T(6);
        A(0,1) = A(1,0) = T(1); A(0,2) = A(2,0) = T(.5); A(1,2) = A(2,1) = T(-.75);
    }
    return A;
}

// Every eigen entry point gives NaN, never a finite value, for a non-finite input.
template <typename T, std::size_t Dim> void expect_nan_eigenpairs(tmech::tensor<T, Dim, 2> const& A) {
    auto eig = tmech::eigen_decomposition(A);
    eig.decompose();
    for (std::size_t k = 0; k < Dim; ++k) {
        EXPECT_TRUE(std::isnan(eig.eigenvalues()[k]));
        EXPECT_TRUE(all_nan(eig.eigenvectors()[k]));
    }
    const auto ascending = tmech::eigen_decomposition(A).decompose_ascending();
    for (std::size_t k = 0; k < Dim; ++k) {
        EXPECT_TRUE(std::isnan(ascending.eigenvalues[k]));
        EXPECT_TRUE(all_nan(ascending.eigenvectors[k]));
    }
    auto basis = tmech::eigen_decomposition(A);
    basis.decompose_eigenbasis();
    for (std::size_t k : basis.non_repeated_eigenvalues_index())
        EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 2>{basis.eigenbasis()[k]}));
    for (std::size_t k = 0; k < Dim; ++k)
        EXPECT_TRUE(all_nan(basis.projectors()[k]));
    auto f = tmech::log(A);
    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 2>{f}));
    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 4>{f.derivative()}));
    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 6>{f.second_derivative()}));
    EXPECT_TRUE(all_nan(f.template derivative<3>()));
    auto polar = tmech::polar_decomposition(A);
    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 2>{polar.R()}));
    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 2>{polar.U()}));
    EXPECT_TRUE(all_nan(tmech::tensor<T, Dim, 2>{polar.V()}));
}

// A non-finite value in each single position and in each symmetric pair of positions.
template <typename T, std::size_t Dim> void check_nonfinite_positions() {
    const auto finite = spd_matrix<T, Dim>();
    ASSERT_FALSE(all_nan(tmech::tensor<T, Dim, 4>{tmech::log(finite).derivative()}));
    for (T bad : {std::numeric_limits<T>::quiet_NaN(), std::numeric_limits<T>::infinity(),
                  -std::numeric_limits<T>::infinity()}) {
        for (std::size_t i = 0; i < Dim; ++i) {
            for (std::size_t j = 0; j < Dim; ++j) {
                SCOPED_TRACE(::testing::Message() << "Dim " << Dim << " entry (" << i << "," << j << ") = " << bad);
                auto single = finite;
                single(i, j) = bad;
                expect_nan_eigenpairs(single);
                auto pair = finite;
                pair(i, j) = pair(j, i) = bad;
                expect_nan_eigenpairs(pair);
            }
        }
    }
}
} // namespace

TEST(SpectralNumerical, NanOffDiagonalGivesNanEigenpairs) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const tmech::tensor<double,3,2> A3{1., nan, 0., nan, 2., 0., 0., 0., 3.};
    expect_nan_eigenpairs(A3);
    const tmech::tensor<double,2,2> A2{1., nan, nan, 2.};
    expect_nan_eigenpairs(A2);
}

TEST(SpectralNumerical, NonfiniteEntryInEveryPositionGivesNanEigenpairs) {
    check_nonfinite_positions<double, 2>();
    check_nonfinite_positions<double, 3>();
    check_nonfinite_positions<float, 2>();
    check_nonfinite_positions<float, 3>();
}

namespace {
// Log with arbitrary-order derivatives but no series traits or closed forms,
// so only the generic divided-difference kernel applies.
struct GenericLog {
    template <typename T> T apply(T x) const { return std::log(x); }
    template <typename T> T derivative(T x) const { return T(1)/x; }
    template <typename T> T second_derivative(T x) const { return -T(1)/(x*x); }
    template <typename T> T derivative(T x, std::size_t order) const {
        T value{order % 2 == 1 ? T(1) : T(-1)};
        for(std::size_t j{1}; j<order; ++j) value *= static_cast<T>(j);
        return value/std::pow(x, static_cast<T>(order));
    }
};

template <typename Value> std::vector<Value> identity_sample_points() {
    std::vector<Value> points{Value(2), Value(3), Value(0.5), Value(1), Value(7.5), Value(1e-3), Value(1e3),
        std::sqrt(Value(2)), std::sqrt(Value(3)), std::cbrt(Value(5)), std::sqrt(Value(10)), Value(3.14159265358979)};
    for(std::size_t i{0}; i<301; ++i)
        points.push_back(Value(1e-2)*std::pow(Value(1e4), static_cast<Value>(i)/Value(300)));
    return points;
}

// confluent_derivative(f, x, n) and confluent_divided_difference(f, {x,...,x})
// must agree bit for bit; returns the number of points where they differ.
template <typename Value, typename Function>
std::size_t confluent_identity_mismatches(Function const& function, std::size_t order, std::string& first) {
    std::size_t mismatches{0};
    for(const Value x: identity_sample_points<Value>()) {
        const Value derivative{tmech::confluent_derivative(function, x, order)};
        const Value difference{tmech::confluent_divided_difference(function, std::vector<Value>(order+1, x))};
        if(std::memcmp(&derivative, &difference, sizeof(Value)) != 0 && mismatches++ == 0)
            first = std::to_string(x);
        // Above order two the equal-node value is the normalized derivative.
        const Value normalized{order > 2 ? tmech::detail::isotropic_normalized_derivative(function, x, order) : derivative};
        if(std::memcmp(&derivative, &normalized, sizeof(Value)) != 0 && mismatches++ == 0)
            first = std::to_string(x) + " (normalized derivative)";
    }
    return mismatches;
}

template <typename Value> void check_confluent_identity() {
    const auto check = [](auto function, char const* name) {
        for(std::size_t order{0}; order<=6; ++order) {
            std::string first;
            const std::size_t mismatches{confluent_identity_mismatches<Value>(function, order, first)};
            EXPECT_EQ(mismatches, 0u) << name << " (" << sizeof(Value) << "-byte) order " << order
                                      << ", first at x = " << first;
        }
    };
    check(tmech::isotropic_log{}, "log");
    check(tmech::isotropic_exp{}, "exp");
    check(tmech::isotropic_sqrt{}, "sqrt");
    check(GenericLog{}, "generic log");
}
} // namespace

TEST(SpectralNumerical, ConfluentDerivativeIsTheEqualNodeDividedDifferenceBitwise) {
    check_confluent_identity<double>();
    check_confluent_identity<float>();
}

namespace {
// Equal nodes take the early return of the cluster series; orders above 15 use
// heap nodes in confluent_derivative.
template <typename Value, typename Function>
void check_equal_node_series(Function const& function, char const* name) {
    for(std::size_t order{3}; order<=18; ++order) {
        std::size_t mismatches{0};
        for(const Value x: identity_sample_points<Value>()) {
            const std::vector<Value> points(order+1, x);
            const auto series = tmech::detail::isotropic_cluster_series(function, points.data(), points.size());
            ASSERT_TRUE(series.has_value()) << name << " order " << order << ", x = " << x;
            const Value expected{tmech::detail::isotropic_normalized_derivative(function, x, order)};
            const Value derivative{tmech::confluent_derivative(function, x, order)};
            const Value difference{tmech::confluent_divided_difference(function, points)};
            for(const Value value: {*series, derivative, difference})
                mismatches += std::memcmp(&value, &expected, sizeof(Value)) != 0;
        }
        EXPECT_EQ(mismatches, 0u) << name << " (" << sizeof(Value) << "-byte) order " << order;
    }
}
} // namespace

TEST(SpectralNumerical, EqualNodeClusterSeriesIsBitwiseTheConfluentDerivative) {
    check_equal_node_series<double>(tmech::isotropic_log{}, "log");
    check_equal_node_series<double>(tmech::isotropic_exp{}, "exp");
    check_equal_node_series<double>(tmech::isotropic_sqrt{}, "sqrt");
    check_equal_node_series<float>(tmech::isotropic_log{}, "log");
    check_equal_node_series<float>(tmech::isotropic_exp{}, "exp");
    check_equal_node_series<float>(tmech::isotropic_sqrt{}, "sqrt");
}
