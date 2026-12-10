// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// mAP metric building blocks (--mode map): detection decoding, TP/FP matching, VOC average precision.

#include <gtest/gtest.h>

#include "map_metric_helpers.hpp"

namespace {

using utils::Detection;

TEST(SitMapMetric, MatchDetectionsSortsByConfidenceAndCountsTpFp) {
    const std::vector<Detection> groundTruth{{0, 0, 10, 10, 1.0f, /*class=*/1}};
    const std::vector<Detection> predictions{
        {50, 50, 60, 60, 0.8f, 1},  // right class, no overlap        -> FP
        {0, 0, 10, 10, 0.9f, 1},    // right class, perfect overlap   -> TP (ranked first)
        {0, 0, 10, 10, 0.7f, 2},    // other class                    -> ignored
    };

    const auto result = utils::matchDetectionsForClass(predictions, groundTruth, /*class_id=*/1,
                                                       /*iou_threshold=*/0.5f);

    EXPECT_EQ(result.num_ground_truth, 1u);
    EXPECT_EQ(result.tp, (std::vector<int>{1, 0}));
    EXPECT_EQ(result.fp, (std::vector<int>{0, 1}));
    ASSERT_EQ(result.confidences.size(), 2u);
    EXPECT_FLOAT_EQ(result.confidences[0], 0.9f);
    EXPECT_FLOAT_EQ(result.confidences[1], 0.8f);
}

TEST(SitMapMetric, AveragePrecisionUsesVocMaxInterpolation) {
    // One TP then one FP on a single GT: recall reaches 1 at precision 1 -> AP = 1.
    EXPECT_DOUBLE_EQ(utils::calculateAveragePrecision({1.0f, 0.5f}, {1.0f, 1.0f}), 1.0);
    // Half the GT found at precision 0.5 -> AP = 0.5 * 0.5.
    EXPECT_DOUBLE_EQ(utils::calculateAveragePrecision({0.5f}, {0.5f}), 0.25);
    // Nothing detected.
    EXPECT_DOUBLE_EQ(utils::calculateAveragePrecision({}, {}), 0.0);
}

TEST(SitMapMetric, ParsesYoloV10SingleTensorAndDropsPadding) {
    // [batch=1, N=3, 6] rows of [x1, y1, x2, y2, score, class_id]
    ov::Tensor out(ov::element::f32, ov::Shape{1, 3, 6});
    const std::vector<float> rows{
        10, 20, 30, 40, 0.9f, 2,  // valid
        0,  0,  0,  0,  0.0f, 0,  // zero-score padding row
        30, 20, 10, 40, 0.8f, 1,  // x2 < x1, invalid box
    };
    std::copy(rows.begin(), rows.end(), out.data<float>());

    const auto detections = utils::parseDetectionsFromOutputs({{"output0", out}}, /*confidence_threshold=*/0.0f);

    ASSERT_EQ(detections.size(), 1u);
    EXPECT_FLOAT_EQ(detections[0].x_min, 10);
    EXPECT_FLOAT_EQ(detections[0].y_min, 20);
    EXPECT_FLOAT_EQ(detections[0].x_max, 30);
    EXPECT_FLOAT_EQ(detections[0].y_max, 40);
    EXPECT_FLOAT_EQ(detections[0].confidence, 0.9f);
    EXPECT_EQ(detections[0].class_id, 2);
}

}  // namespace
