# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME "ov_npu_sit_unit_tests")

include(sources.cmake)

ov_add_test_target(
        NAME ${TARGET_NAME}
        SOURCES
            ${OV_NPU_SIT_UNIT_TEST_SOURCES}
            ${OV_NPU_SIT_UNIT_TESTED_SOURCES}
        INCLUDES
            ${OV_NPU_SIT_SOURCE_DIR}
        LINK_LIBRARIES
            openvino::runtime
            npu_tools_utils
            gflags
            gtest
            gtest_main
        LABELS
            NPU SIT SIT_UNIT
        CHECK_SOURCES_LISTED
)

set_target_properties(${TARGET_NAME} PROPERTIES
                      FOLDER intel_npu_tools/tests
                      CXX_STANDARD ${CMAKE_CXX_STANDARD})

if(CMAKE_COMPILER_IS_GNUCXX OR OV_COMPILER_IS_CLANG)
    target_compile_options(${TARGET_NAME} PRIVATE -Wno-missing-declarations)
endif()

install(TARGETS ${TARGET_NAME}
        RUNTIME DESTINATION tests
        COMPONENT tests
        EXCLUDE_FROM_ALL)
