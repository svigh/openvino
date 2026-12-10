// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// PSNR metric (--mode psnr).

#include <gtest/gtest.h>

#include "image_quality_helper.hpp"

namespace {

TEST(SitPSNR, KnownDifferenceGivesExpectedDecibels) {
    // 2x2 normalized image, every pixel off by 0.1 -> MSE = 0.01 -> PSNR = -10 * log10(0.01) = 20 dB.
    std::vector<std::vector<float>> actual{{0.5f, 0.5f, 0.5f, 0.5f}};
    std::vector<std::vector<float>> reference{{0.4f, 0.4f, 0.4f, 0.4f}};

    const float psnr = utils::runPSNRMetric(actual, reference, /*imgHeight=*/2, /*imgWidth=*/2,
                                            /*scaleBorder=*/0, /*normalizedImage=*/true);
    EXPECT_NEAR(psnr, 20.0f, 1e-3f);

    // Same difference on a 0..255 image: 25.5 / 255 = 0.1 -> also 20 dB.
    std::vector<std::vector<float>> actual255{{127.5f, 127.5f, 127.5f, 127.5f}};
    std::vector<std::vector<float>> reference255{{102.0f, 102.0f, 102.0f, 102.0f}};
    EXPECT_NEAR(utils::runPSNRMetric(actual255, reference255, 2, 2, 0, false), 20.0f, 1e-3f);
}

}  // namespace
