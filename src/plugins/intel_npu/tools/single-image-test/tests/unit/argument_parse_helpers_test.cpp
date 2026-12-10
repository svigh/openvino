// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Per-layer threshold parsing, used by every comparison mode (--cosim_threshold "logits:0.95;boxes:0.9", ...).

#include <gtest/gtest.h>

#include "argument_parse_helpers.hpp"

namespace {

TEST(SitPerLayerValues, SingleNumberIsAGlobalValue) {
    const auto map = utils::parsePerLayerValues("0.95", /*defaultValue=*/0.5);

    EXPECT_TRUE(utils::isGlobalValue(map));
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(map, "any_layer"), 0.95);
    EXPECT_FALSE(utils::getExplicitValueForLayer(map, "any_layer").has_value());

    // An empty flag keeps the metric default.
    const auto empty = utils::parsePerLayerValues("", 0.5);
    EXPECT_TRUE(utils::isGlobalValue(empty));
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(empty, "any_layer"), 0.5);
}

TEST(SitPerLayerValues, PerLayerListFallsBackToDefaultAndSkipsBadValues) {
    const auto map = utils::parsePerLayerValues(" logits : 0.03;pred_boxes:0.05;3dconv:0.01;broken:abc", 1.0);

    EXPECT_FALSE(utils::isGlobalValue(map));
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(map, "logits"), 0.03);      // whitespace is trimmed
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(map, "pred_boxes"), 0.05);
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(map, "3dconv"), 0.01);      // names may start with a digit
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(map, "unlisted"), 1.0);     // wildcard default
    EXPECT_DOUBLE_EQ(utils::getValueForLayer(map, "broken"), 1.0);       // unparsable value is dropped
    EXPECT_FALSE(utils::getExplicitValueForLayer(map, "unlisted").has_value());
    EXPECT_EQ(utils::getExplicitValueForLayer(map, "logits"), 0.03);
}

}  // namespace
