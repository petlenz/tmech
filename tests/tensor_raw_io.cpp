#include <gtest/gtest.h>
#include <tmech/tmech.h>

#include <complex>
#include <cstring>
#include <sstream>
#include <string>

#ifndef TMECH_HAS_NUMSIM_HOOKS
#error "TMECH_HAS_NUMSIM_HOOKS is not defined"
#endif

// copy of the detection traits of numsim-core's history_property.h
namespace detection {
template <typename T, typename = void>
struct has_numsim_serialize : std::false_type {};
template <typename T>
struct has_numsim_serialize<
    T, std::enable_if_t<std::is_void_v<decltype(numsim_serialize(
           std::declval<std::ostream &>(), std::declval<T const &>(),
           std::declval<T const &>()))>>> : std::true_type {};

template <typename T, typename = void>
struct has_numsim_deserialize : std::false_type {};
template <typename T>
struct has_numsim_deserialize<
    T, std::enable_if_t<std::is_void_v<decltype(numsim_deserialize(
           std::declval<std::istream &>(), std::declval<T &>(),
           std::declval<T &>()))>>> : std::true_type {};
} // namespace detection

// copy of the interim hooks of numsim-materials, which fix the byte layout
namespace interim {
template <typename T, std::size_t Dim, std::size_t Rank>
void serialize(std::ostream& os, tmech::tensor<T, Dim, Rank> const& old_v, tmech::tensor<T, Dim, Rank> const& new_v) {
  for (auto const* value : {&old_v, &new_v})
    os.write(reinterpret_cast<char const*>(value->raw_data()), static_cast<std::streamsize>(sizeof(T) * value->size()));
}
} // namespace interim

namespace {

struct non_trivial {
  non_trivial() = default;
  non_trivial(non_trivial const& other) : value(other.value) {}
  double value{0};
};
static_assert(!std::is_trivially_copyable_v<non_trivial>);

using tensor2 = tmech::tensor<double, 3, 2>;
using adaptor2 = tmech::adaptor<double, 3, 2, tmech::full<3>>;
static_assert(!std::is_trivially_copyable_v<tensor2>);
static_assert(std::is_void_v<decltype(numsim_serialize(std::declval<std::ostream&>(), std::declval<tensor2 const&>(), std::declval<tensor2 const&>()))>);
static_assert(std::is_void_v<decltype(numsim_deserialize(std::declval<std::istream&>(), std::declval<tensor2&>(), std::declval<tensor2&>()))>);
static_assert(detection::has_numsim_serialize<tensor2>::value);
static_assert(detection::has_numsim_deserialize<tensor2>::value);
static_assert(!detection::has_numsim_serialize<adaptor2>::value);
static_assert(!detection::has_numsim_deserialize<adaptor2>::value);
static_assert(!detection::has_numsim_serialize<tmech::tensor<non_trivial, 3, 2>>::value);
static_assert(!detection::has_numsim_deserialize<tmech::tensor<non_trivial, 3, 2>>::value);

template <typename T>
T make_value(std::size_t i, int seed) {
  return static_cast<T>(seed) + static_cast<T>(i) / static_cast<T>(7);
}

template <>
std::complex<double> make_value<std::complex<double>>(std::size_t i, int seed) {
  return {make_value<double>(i, seed), -make_value<double>(i, seed + 1)};
}

template <typename Tensor>
void fill(Tensor& t, int seed) {
  for (std::size_t i = 0; i < t.size(); ++i)
    t.raw_data()[i] = make_value<typename Tensor::value_type>(i, seed);
}

template <typename Tensor>
bool same_bytes(Tensor const& a, Tensor const& b) {
  return std::memcmp(a.raw_data(), b.raw_data(), sizeof(typename Tensor::value_type) * a.size()) == 0;
}

template <typename Tensor>
class TensorRawIo : public ::testing::Test {};

using tensor_types = ::testing::Types<
    tmech::tensor<double, 3, 2>, tmech::tensor<double, 3, 4>, tmech::tensor<float, 2, 2>,
    tmech::tensor<std::complex<double>, 3, 2>, tmech::tensor<double, 3, 1>,
    tmech::tensor<double, 3, 8>, tmech::tensor<double, 3, 9>>;
TYPED_TEST_SUITE(TensorRawIo, tensor_types, );

static_assert(!tmech::tensor<double, 3, 8>::dynamic_memory);
static_assert(tmech::tensor<double, 3, 9>::dynamic_memory);

TYPED_TEST(TensorRawIo, RoundTripAndLayout) {
  using value_type = typename TypeParam::value_type;
  TypeParam old_v, new_v, old_in, new_in;
  fill(old_v, 1);
  fill(new_v, 2);
  fill(old_in, 3);
  fill(new_in, 4);

  std::stringstream stream;
  numsim_serialize(stream, old_v, new_v);
  EXPECT_EQ(stream.str().size(), 2 * sizeof(value_type) * TypeParam::size());

  std::stringstream expected;
  interim::serialize(expected, old_v, new_v);
  EXPECT_TRUE(stream.str() == expected.str());

  numsim_deserialize(stream, old_in, new_in);
  EXPECT_TRUE(same_bytes(old_in, old_v));
  EXPECT_TRUE(same_bytes(new_in, new_v));

  std::stringstream single;
  tmech::write_raw(single, new_v);
  EXPECT_EQ(single.str().size(), sizeof(value_type) * TypeParam::size());
  tmech::read_raw(single, old_in);
  EXPECT_TRUE(same_bytes(old_in, new_v));
}

TYPED_TEST(TensorRawIo, StreamFailureThrows) {
  TypeParam old_v, new_v;
  fill(old_v, 1);
  fill(new_v, 2);

  std::stringstream full;
  numsim_serialize(full, old_v, new_v);
  std::string const bytes = full.str();

  std::stringstream truncated(bytes.substr(0, bytes.size() - 1));
  EXPECT_THROW(numsim_deserialize(truncated, old_v, new_v), std::runtime_error);
  std::stringstream empty;
  EXPECT_THROW(tmech::read_raw(empty, old_v), std::runtime_error);

  std::stringstream failed;
  failed.setstate(std::ios::badbit);
  EXPECT_THROW(tmech::write_raw(failed, old_v), std::runtime_error);
  EXPECT_THROW(numsim_serialize(failed, old_v, new_v), std::runtime_error);
}

} // namespace
