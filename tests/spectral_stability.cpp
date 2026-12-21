// Distributed under the BSD 3-Clause License; see LICENSE.
#include <tmech/tmech.h>
#include <gtest/gtest.h>
#include <array>
#include <cstring>
#include <limits>
#include <vector>
#include "spectral_reference_data.h"

namespace {
template <typename Check> void functions(Check check) {
    check(tmech::isotropic_log{}, "log");
    check(tmech::isotropic_exp{}, "exp");
    check(tmech::isotropic_sqrt{}, "sqrt");
}

// Deliberately only the established native function interface: no runtime
// higher derivative method. Values coincide at separated points in both cases.
struct cubic {
    double scale;
    double apply(double x) const { return scale*(x*x*x-x); }
    double derivative(double x) const { return scale*(3*x*x-1); }
    double second_derivative(double x) const { return scale*6*x; }
};
struct quartic {
    double apply(double x) const { return x*x*x*x-x*x; }
    double derivative(double x) const { return 4*x*x*x-2*x; }
    double second_derivative(double x) const { return 12*x*x-2; }
};
struct custom_log {
    double offset = 0.;
    double apply(double x) const { return offset+std::log(x); }
    double derivative(double x) const { return 1./x; }
    double second_derivative(double x) const { return (-1./x)/x; }
};
struct custom_exp {
    double apply(double x) const { return std::exp(x); }
    double derivative(double x) const { return std::exp(x); }
    double second_derivative(double x) const { return std::exp(x); }
};
template <std::size_t Dim> using Matrix = tmech::tensor<double, Dim, 2>;

template <std::size_t Dim>
Matrix<Dim> rotated(std::array<double, Dim> values) {
    Matrix<Dim> D, Q{tmech::eye<double, Dim, 2>()};
    for (std::size_t i=0; i<Dim; ++i) D(i,i)=values[i];
    Q(0,0)=std::cos(.4); Q(0,1)=-std::sin(.4);
    Q(1,0)=std::sin(.4); Q(1,1)=std::cos(.4);
    if constexpr (Dim==3) {
        Matrix<Dim> R{tmech::eye<double, Dim, 2>()};
        R(1,1)=std::cos(.7); R(1,2)=-std::sin(.7);
        R(2,1)=std::sin(.7); R(2,2)=std::cos(.7);
        Q=Matrix<Dim>{Q*R};
    }
    return Matrix<Dim>{Q*D*tmech::trans(Q)};
}

template <std::size_t Dim, typename Function>
void finite_differences(Function function, Matrix<Dim> const& A) {
    Matrix<Dim> direction;
    for (std::size_t i=0; i<Dim; ++i)
        for (std::size_t j=0; j<Dim; ++j)
            direction(i,j)=.03*static_cast<double>(1+i+2*j); // nonsymmetric
    auto native=tmech::isotropic_tensor_function(tmech::sym(A),function);
    const auto first=native.derivative();
    const auto second=native.second_derivative();
    for (double step : {1e-3, 1e-4}) {
        const Matrix<Dim> plus{A+step*direction}, minus{A-step*direction};
        auto p=tmech::isotropic_tensor_function(tmech::sym(plus),function);
        auto m=tmech::isotropic_tensor_function(tmech::sym(minus),function);
        const Matrix<Dim> pv{p}, mv{m};
        const auto pd=p.derivative(), md=m.derivative();
        for (std::size_t a=0; a<Dim; ++a) for (std::size_t b=0; b<Dim; ++b) {
            double action=0.;
            for (std::size_t i=0; i<Dim; ++i) for (std::size_t j=0; j<Dim; ++j)
                action+=first(a,b,i,j)*direction(i,j);
            const double fd=(pv(a,b)-mv(a,b))/(2*step);
            EXPECT_NEAR(action,fd,2e-7*std::max(1.,std::abs(fd)));
            for (std::size_t c=0; c<Dim; ++c) for (std::size_t d=0; d<Dim; ++d) {
                double second_action=0.;
                for (std::size_t i=0; i<Dim; ++i) for (std::size_t j=0; j<Dim; ++j)
                    second_action+=second(a,b,c,d,i,j)*direction(i,j);
                const double fd2=(pd(a,b,c,d)-md(a,b,c,d))/(2*step);
                EXPECT_NEAR(second_action,fd2,2e-7*std::max(1.,std::abs(fd2)));
            }
        }
    }
}
}

TEST(SpectralStability, HighPrecisionReferencesAcrossScalesAndMultiplicities) {
    functions([](auto function, const char* name) {
        for (auto const& test : spectral_reference::cases) {
            if (std::strcmp(name,test.function)) continue;
            std::vector<double> points(test.points.begin(),test.points.begin()+test.count);
            SCOPED_TRACE(::testing::Message()<<name<<" order "<<test.count-1
                         <<" first "<<points.front()<<" last "<<points.back());
            const double actual=tmech::confluent_divided_difference(function,points);
            EXPECT_TRUE(std::isfinite(actual));
            const double relative=test.count<=3 ? 5e-13 : 2e-11;
            const double tolerance=std::max(32*std::numeric_limits<double>::denorm_min(),
                                            relative*std::abs(test.value));
            EXPECT_NEAR(actual,test.value,tolerance);
            std::reverse(points.begin(),points.end());
            EXPECT_DOUBLE_EQ(actual,tmech::confluent_divided_difference(function,points));
            if (points.size()==3) {
                std::sort(points.begin(),points.end());
                do {
                    EXPECT_DOUBLE_EQ(actual,tmech::confluent_divided_difference(function,points));
                } while (std::next_permutation(points.begin(),points.end()));
            }
        }
    });
}

TEST(SpectralStability, EqualValuesAreNotEvidenceOfCoincidentNodes) {
    EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(cubic{2.},std::array{-1.,1.}),0.);
    EXPECT_DOUBLE_EQ(tmech::confluent_divided_difference(quartic{},std::array{-1.,0.,1.}),0.);
    Matrix<2> A{-1.,0.,0.,1.}, H{0.,1.,1.,0.};
    auto native=tmech::isotropic_tensor_function(A,cubic{2.});
    const auto derivative=native.derivative();
    const Matrix<2> action{tmech::dcontract(derivative,H)};
    EXPECT_LT(tmech::norm(action),1e-14);

    // Independent polynomial second derivative: insert H and K into every
    // ordered pair of positions in A^4, then subtract HK+KH for A^2.
    const auto B=rotated<3>({-1.,0.,1.});
    const Matrix<3> J{.1,.2,.3,.2,-.4,.1,.3,.1,.2};
    const Matrix<3> K{.2,-.1,.2,-.1,.3,.4,.2,.4,-.2};
    std::array<Matrix<3>,3> powers{Matrix<3>{tmech::eye<double,3,2>()},B,Matrix<3>{B*B}};
    Matrix<3> expected{-(J*K+K*J)};
    for (std::size_t a=0; a<=2; ++a) for (std::size_t b=0; b<=2-a; ++b) {
        const auto c=2-a-b;
        expected+=powers[a]*J*powers[b]*K*powers[c]+powers[a]*K*powers[b]*J*powers[c];
    }
    auto q=tmech::isotropic_tensor_function(B,quartic{});
    const auto second=q.second_derivative();
    const tmech::tensor<double,3,4> partial{tmech::dcontract(second,K)};
    const Matrix<3> got{tmech::dcontract(partial,J)};
    EXPECT_LT(tmech::norm(Matrix<3>{got-expected}),2e-12);
}

TEST(SpectralStability, GenericFunctionsDistinguishSmallScaleFromCloseNodes) {
    // Independent high-precision reference also present in the generated table.
    const double expected=-1.151292546497023e152;
    EXPECT_NEAR(tmech::confluent_divided_difference(custom_log{},
                    std::array{1e-150,1e-100,1e-50}),expected,5e-14*std::abs(expected));
    // A constant offset must not turn a widely separated interval into a
    // near-node quadrature case. Rounded apply() values at magnitude 1e12
    // limit the separated quotient's accuracy, but not to a 90% error.
    EXPECT_NEAR(tmech::confluent_divided_difference(custom_log{1e12},
                    std::array{1e-150,1e-100,1e-50}),expected,2e-6*std::abs(expected));
    EXPECT_NEAR(tmech::confluent_divided_difference(custom_exp{},
                    std::array{0.,1e-9,2e-9}),.5000000005,5e-15);
    EXPECT_THROW(tmech::confluent_derivative(custom_log{},2.,3),std::invalid_argument);
}

TEST(SpectralStability, NativeAndSharedDerivativesAgreeWithoutCollapsingEigenvalues) {
    functions([](auto function,const char*) {
        for (double gap : {0.,1e-10,1e-7,1e-3,.2}) {
            const Matrix<3> A{1.,0.,0.,0.,1.+gap,0.,0.,0.,1.+2*gap};
            auto native=tmech::isotropic_tensor_function(A,function);
            const auto first=native.derivative();
            const auto second=native.second_derivative();
            for (std::size_t i=0; i<3; ++i) for (std::size_t j=0; j<3; ++j) {
                const double dd=tmech::confluent_divided_difference(function,std::array{A(i,i),A(j,j)});
                EXPECT_NEAR(first(i,j,i,j), (i==j?1.:.5)*dd,2e-13*std::abs(dd));
            }
            for (std::size_t i=0; i<3; ++i)
                EXPECT_NEAR(second(i,i,i,i,i,i),function.second_derivative(A(i,i)),
                            3e-13*std::abs(function.second_derivative(A(i,i))));
        }
    });
    const Matrix<2> A{50.,0.,0.,50.+1e-7};
    const auto first=tmech::exp_sym(A).derivative();
    EXPECT_NEAR(first(1,1,1,1),std::exp(A(1,1)),2e-13*std::exp(A(1,1)));
}

TEST(SpectralStability, RotatedFullTensorDerivativesMatchFiniteDifferences) {
    functions([](auto function,const char*) {
        for (double gap : {0.,1e-10,1e-6,.01}) {
            finite_differences<2>(function,rotated<2>({1.3,1.3+gap}));
            finite_differences<3>(function,rotated<3>({1.3,1.3+gap,1.3+2*gap}));
            finite_differences<3>(function,rotated<3>({1.3,1.3+gap,2.5}));
        }
    });
}

TEST(SpectralStability, FloatCloseNodesRemainAccurate) {
    functions([](auto function,const char*) {
        for (float scale : {1e-3f,1.f,10.f}) for (float gap : {0.f,1e-6f,1e-3f}) {
            const std::array<float,3> points{scale,scale*(1.f+gap),scale*(1.f+2.f*gap)};
            const std::array<double,3> exact_inputs{points[0],points[1],points[2]};
            const double expected=tmech::confluent_divided_difference(function,exact_inputs);
            const float actual=tmech::confluent_divided_difference(function,points);
            EXPECT_NEAR(static_cast<double>(actual),expected,3e-6*std::abs(expected));
        }
    });
}
