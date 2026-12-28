// try_inv must report a singular operand even when built with -ffast-math
#include <gtest/gtest.h>
#include <tmech/tmech.h>

template <typename T> void singular_is_reported() {
  auto const I{tmech::eye<T, 3, 2>()};
  tmech::tensor<T, 3, 4> const II{tmech::otimesu(I, I)};
  tmech::tensor<T, 3, 4> const IxI{tmech::otimes(I, I)};
  EXPECT_FALSE(tmech::try_inv(IxI).has_value());
  EXPECT_FALSE(tmech::try_invf(IxI).has_value());
  EXPECT_FALSE(tmech::try_inv(tmech::tensor<T, 3, 4>{}).has_value());
  EXPECT_FALSE(tmech::try_invf(tmech::tensor<T, 1, 4>{}).has_value());
  EXPECT_TRUE(tmech::try_inv(II).has_value());
  EXPECT_TRUE(tmech::try_invf(II).has_value());
}

TEST(fast_math, try_inv_reports_singular) {
  singular_is_reported<double>();
  singular_is_reported<float>();
}
