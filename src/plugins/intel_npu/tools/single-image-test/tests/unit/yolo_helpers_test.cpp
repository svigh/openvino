// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Box maths and SSD decoding shared by --mode ssd / yolo_v2 / yolo_v3 / yolo_v4.

#include <gtest/gtest.h>

#include "yolo_helpers.hpp"

namespace {

TEST(SitYoloHelpers, BoxIoUForIdenticalPartialAndDisjointBoxes) {
    // utils::Box is centre-based: {x, y, w, h}
    EXPECT_FLOAT_EQ(utils::boxIntersectionOverUnion({0.5f, 0.5f, 0.2f, 0.2f}, {0.5f, 0.5f, 0.2f, 0.2f}), 1.0f);
    // 2x2 boxes shifted by 1 on x: intersection 2, union 6.
    EXPECT_FLOAT_EQ(utils::boxIntersectionOverUnion({0, 0, 2, 2}, {1, 0, 2, 2}), 1.0f / 3.0f);
    EXPECT_FLOAT_EQ(utils::boxIntersectionOverUnion({0, 0, 1, 1}, {5, 5, 1, 1}), 0.0f);
}

TEST(SitYoloHelpers, ParseSSDOutputScalesToImageAndFiltersByConfidence) {
    // [1, 1, N=2, 7] rows of [image_id, label, conf, xmin, ymin, xmax, ymax] with normalized coordinates
    ov::Tensor out(ov::element::f32, ov::Shape{1, 1, 2, 7});
    const std::vector<float> rows{
        0, 3, 0.90f, 0.1f, 0.2f, 0.5f, 0.6f,
        0, 1, 0.05f, 0.0f, 0.0f, 1.0f, 1.0f,  // below threshold
    };
    std::copy(rows.begin(), rows.end(), out.data<float>());

    const auto boxes = utils::parseSSDOutput(out, /*imgWidth=*/100, /*imgHeight=*/200, /*confThresh=*/0.5f);

    ASSERT_EQ(boxes.size(), 1u);
    EXPECT_EQ(boxes[0].idx, 3);
    EXPECT_FLOAT_EQ(boxes[0].left, 10.0f);
    EXPECT_FLOAT_EQ(boxes[0].top, 40.0f);
    EXPECT_FLOAT_EQ(boxes[0].right, 50.0f);
    EXPECT_FLOAT_EQ(boxes[0].bottom, 120.0f);
    EXPECT_FLOAT_EQ(boxes[0].prob, 0.9f);
}

}  // namespace
