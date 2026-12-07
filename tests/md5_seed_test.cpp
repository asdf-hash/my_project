#include "mc_seed.hpp"
#include "md5.hpp"

#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <string_view>

namespace {

std::string hex(const std::array<std::uint8_t, 16> &digest) {
  std::string text;
  for (const std::uint8_t byte : digest) {
    char pair[3];
    std::snprintf(pair, sizeof(pair), "%02x", byte);
    text += pair;
  }
  return text;
}

struct DigestCase {
  std::string_view input;
  std::string_view digest;
};

class Md5Rfc1321 : public ::testing::TestWithParam<DigestCase> {};

TEST_P(Md5Rfc1321, MatchesTestSuite) { EXPECT_EQ(hex(md5::digest(GetParam().input)), GetParam().digest); }

// The test suite of RFC 1321, appendix A.5.
INSTANTIATE_TEST_SUITE_P(
    Appendix, Md5Rfc1321,
    ::testing::Values(DigestCase{"", "d41d8cd98f00b204e9800998ecf8427e"},
                      DigestCase{"a", "0cc175b9c0f1b6a831c399e269772661"},
                      DigestCase{"abc", "900150983cd24fb0d6963f7d28e17f72"},
                      DigestCase{"message digest", "f96b697d7cb7938d525a2f31aaf161d0"},
                      DigestCase{"abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"},
                      DigestCase{"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
                                 "d174ab98d277d9f5a5611c2c9f419d9f"},
                      DigestCase{"1234567890123456789012345678901234567890123456789012345678901234567890123456"
                                 "7890",
                                 "57edf4a22be3c955ac49da2e2107b67a"}));

TEST(SeedFromText, NumberIsTheSeed) { EXPECT_EQ(mcseed::seedFromText("-1158155726266283476"), -1158155726266283476); }

TEST(SeedFromText, TextHashesLikeJavaString) { EXPECT_EQ(mcseed::seedFromText("hello"), 99162322); }

TEST(SeedFromText, EmptyTextIsZero) { EXPECT_EQ(mcseed::seedFromText(""), 0); }

TEST(SeedFromText, NumberWithTrailingTextHashes) { EXPECT_EQ(mcseed::seedFromText("12a"), 48736); }

} // namespace
