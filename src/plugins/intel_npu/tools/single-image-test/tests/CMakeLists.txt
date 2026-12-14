# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# single-image-test (SIT) tests. Enabled by -DENABLE_INTEL_NPU_SIT_TESTS=ON (defaults to ENABLE_TESTS).
#   ov_npu_sit_unit_tests - gtest over the SIT helper sources (no device, no model files)
#   ov_npu_sit_func_tests - gtest that runs the real single-image-test executable on CPU
# See README.md in this directory for how to build and run them.

# GoogleTest is only provided by thirdparty/dependencies.cmake when ENABLE_TESTS=ON. When only the SIT tests
# are requested, pull in OpenVINO's copy here so the rest of the OpenVINO test suites do not have to be built.
if(NOT TARGET gtest_main)
    add_subdirectory("${OpenVINO_SOURCE_DIR}/thirdparty/gtest" "${CMAKE_CURRENT_BINARY_DIR}/gtest" EXCLUDE_FROM_ALL)
endif()

# Register the tests with CTest even when ENABLE_TESTS=OFF (OpenVINO only enables testing for full test builds).
enable_testing()

set(OV_NPU_SIT_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/..")

add_subdirectory(unit)
add_subdirectory(functional)
