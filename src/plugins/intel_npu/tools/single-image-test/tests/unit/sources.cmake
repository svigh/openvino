# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Add new test files here; configure fails if a .cpp in this directory is not listed (CHECK_SOURCES_LISTED).
set(OV_NPU_SIT_UNIT_TEST_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/argument_parse_helpers_test.cpp
    ${CMAKE_CURRENT_LIST_DIR}/image_quality_helper_test.cpp
    ${CMAKE_CURRENT_LIST_DIR}/map_metric_helpers_test.cpp
    ${CMAKE_CURRENT_LIST_DIR}/yolo_helpers_test.cpp
)

# SIT sources under test. They are compiled into the test binary directly (main.cpp excluded).
set(OV_NPU_SIT_UNIT_TESTED_SOURCES
    ${OV_NPU_SIT_SOURCE_DIR}/argument_parse_helpers.cpp
    ${OV_NPU_SIT_SOURCE_DIR}/image_quality_helper.cpp
    ${OV_NPU_SIT_SOURCE_DIR}/map_metric_helpers.cpp
    ${OV_NPU_SIT_SOURCE_DIR}/semantic_segmentation_helpers.cpp
    ${OV_NPU_SIT_SOURCE_DIR}/yolo_helpers.cpp
)
