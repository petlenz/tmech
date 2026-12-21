// Distributed under the BSD 3-Clause License; see LICENSE.
#include <tmech/tmech.h>
#include <gtest/gtest.h>

namespace {
struct quartic {
    double scale;
    double apply(double x) const { return scale*x*x*x*x; }
    double derivative(double x) const { return 4*scale*x*x*x; }
    double second_derivative(double x) const { return 12*scale*x*x; }
    double derivative(double x, std::size_t n) const {
        double result=scale;
        if(n>4) return 0.;
        for(std::size_t i=0;i<n;++i) result*=static_cast<double>(4-i);
        for(std::size_t i=n;i<4;++i) result*=x;
        return result;
    }
};

template<std::size_t N, std::size_t Dim>
auto contract(tmech::tensor<double,Dim,2+2*N> const& derivative,
              std::array<tmech::tensor<double,Dim,2>,N> const& H) {
    tmech::tensor<double,Dim,2> result;
    for(std::size_t flat=0;flat<derivative.size();++flat) {
        std::array<std::size_t,2+2*N> index{};
        std::size_t rest=flat;
        for(std::size_t j=index.size();j-->0;) { index[j]=rest%Dim; rest/=Dim; }
        double value=derivative.raw_data()[flat];
        for(std::size_t j=0;j<N;++j) value*=H[j](index[2+2*j],index[3+2*j]);
        result(index[0],index[1])+=value;
    }
    return result;
}

template<std::size_t N, std::size_t Dim>
void polynomial_check() {
    using matrix=tmech::tensor<double,Dim,2>;
    matrix A{tmech::eye<double,Dim,2>()};
    // Rotated, repeated and distinct spectra; directions do not commute.
    A(0,0)=1.2; A(1,1)=1.8; A(0,1)=A(1,0)=.4;
    if constexpr(Dim==3) A(2,2)=2.; // repeated eigenvalue
    std::array<matrix,N> H;
    for(std::size_t j=0;j<N;++j) {
        H[j](0,0)=.3+static_cast<double>(j)/7.;
        H[j](1,1)=-.4;
        H[j](0,1)=H[j](1,0)=.2;
        if constexpr(Dim==3) { H[j](0,2)=H[j](2,0)=.13; H[j](2,2)=.1; }
    }
    auto f=tmech::isotropic_tensor_function(A,quartic{1.7});
    const auto D=f.template derivative<N>();
    static_assert(decltype(D)::rank()==2+2*N);
    const auto actual=contract<N>(D,H);
    // Independent polynomial rule: permute the directions among the four
    // factors of A^4; the remaining factor is A for the third derivative.
    matrix expected;
    std::array<std::size_t,4> permutation{0,1,2,3};
    do {
        matrix product{tmech::eye<double,Dim,2>()};
        for(auto j:permutation) {
            if constexpr(N==3) { if(j==3) product=matrix(product*A); else product=matrix(product*H[j]); }
            else product=matrix(product*H[j]);
        }
        expected+=1.7*product;
    } while(std::next_permutation(permutation.begin(),permutation.end()));
    EXPECT_LT(tmech::norm(actual-expected),2e-12);
    // Every direction has minor symmetry and direction orders are mixed symmetric.
    for(std::size_t flat=0;flat<D.size();++flat) {
        std::array<std::size_t,2+2*N> index{};
        std::size_t rest=flat;
        for(std::size_t j=index.size();j-->0;) { index[j]=rest%Dim; rest/=Dim; }
        auto source=[&](auto const& idx) { std::size_t value=0; for(auto v:idx) value=value*Dim+v; return value; };
        for(std::size_t pair=0;pair<N;++pair) {
            auto swapped=index; std::swap(swapped[2+2*pair],swapped[3+2*pair]);
            EXPECT_NEAR(D.raw_data()[flat],D.raw_data()[source(swapped)],2e-13);
        }
        auto swapped=index;
        std::swap(swapped[2],swapped[4]); std::swap(swapped[3],swapped[5]);
        EXPECT_NEAR(D.raw_data()[flat],D.raw_data()[source(swapped)],2e-13);
    }
}

template<std::size_t Dim, typename Function>
void third_finite_difference(Function const& function,double gap) {
    using matrix=tmech::tensor<double,Dim,2>;
    matrix A{2.*tmech::eye<double,Dim,2>()}, H;
    A(1,1)+=gap; A(0,1)=A(1,0)=gap/3.;
    H(0,0)=.2; H(1,1)=-.3; H(0,1)=H(1,0)=.4;
    if constexpr(Dim==3) { A(2,2)=3.; H(1,2)=H(2,1)=.15; }
    auto f=tmech::isotropic_tensor_function(A,function);
    const auto D=f.template derivative<3>();
    const double h=2e-5;
    auto plus=tmech::isotropic_tensor_function(matrix(A+h*H),function);
    auto minus=tmech::isotropic_tensor_function(matrix(A-h*H),function);
    const auto dp=plus.template derivative<2>(), dm=minus.template derivative<2>();
    for(std::size_t flat=0;flat<dp.size();++flat) {
        double contracted=0.;
        for(std::size_t a=0;a<Dim;++a) for(std::size_t b=0;b<Dim;++b)
            contracted+=D.raw_data()[flat*Dim*Dim+a*Dim+b]*H(a,b);
        EXPECT_NEAR(contracted,(dp.raw_data()[flat]-dm.raw_data()[flat])/(2*h),3e-8);
    }
}
}

TEST(SpectralTensorOrders, NoncommutingThirdAndFourthPolynomialDerivatives) {
    polynomial_check<3,2>(); polynomial_check<3,3>();
    polynomial_check<4,2>(); polynomial_check<4,3>();
}
TEST(SpectralTensorOrders, BuiltinThirdDerivativesMatchDifferentiatedSecond) {
    for(double gap:{0.,1e-10,.6}) {
        third_finite_difference<2>(tmech::isotropic_log{},gap);
        third_finite_difference<3>(tmech::isotropic_log{},gap);
        third_finite_difference<2>(tmech::isotropic_sqrt{},gap);
        third_finite_difference<3>(tmech::isotropic_exp{},gap);
    }
}
TEST(SpectralTensorOrders, CachedPairsAndCompatibility) {
    tmech::tensor<double,2,2> A{2.*tmech::eye<double,2,2>()};
    auto native=tmech::isotropic_tensor_function(A,tmech::isotropic_log{});
    const auto cached=[](auto const& matrix) {
        const auto pairs=tmech::eigen_decomposition(matrix).decompose_ascending();
        return tmech::isotropic_tensor_function(pairs,tmech::isotropic_log{});
    }(A);
    auto copy=cached;
    tmech::tensor<double,2,2> value(native), cached_value(copy);
    A(0,0)=4.; // The first value evaluation initialized the shared decomposition.
    EXPECT_DOUBLE_EQ(value(0,0),std::log(2.));
    EXPECT_DOUBLE_EQ(tmech::norm(value-cached_value),0.);
    EXPECT_DOUBLE_EQ(tmech::norm(native.derivative()-native.derivative<1>()),0.);
    EXPECT_DOUBLE_EQ(tmech::norm(native.second_derivative()-native.derivative<2>()),0.);
    EXPECT_DOUBLE_EQ(tmech::norm(native.derivative<3>()-copy.derivative<3>()),0.);
    EXPECT_NEAR(native.derivative<3>().raw_data()[0],.25,1e-15);
    EXPECT_NEAR(native.derivative<4>().raw_data()[0],-.375,1e-15);
    EXPECT_NEAR(native.derivative<5>().raw_data()[0],.75,3e-15);
}
