# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

set(TARGET_NAME "ov_npu_sit_func_tests")

include(sources.cmake)

ov_add_test_target(
        NAME ${TARGET_NAME}
        SOURCES
            ${OV_NPU_SIT_FUNC_TEST_SOURCES}
        DEPENDENCIES
            # building the tests also (re)builds the tool they drive
            single-image-test
        INCLUDES
            ${CMAKE_CURRENT_SOURCE_DIR}
        LINK_LIBRARIES
            openvino::runtime
            gtest
            gtest_main
        DEFINES
            # default tool location; override at run time with the SIT_BINARY environment variable
            SIT_DEFAULT_BINARY="$<TARGET_FILE:single-image-test>"
            # SIT links OpenCV, whose DLLs live in the OpenCV build, not next to the tool; prepended to PATH for SIT
            SIT_RUNTIME_DIRS="$<TARGET_FILE_DIR:opencv_core>"
        LABELS
            NPU SIT SIT_FUNC
        CHECK_SOURCES_LISTED
)

# Runtime plugins the tests load: the IR frontend (reads the generated .xml) and the CPU plugin (runs it).
# Without these a partial rebuild leaves them stale next to a fresh openvino.dll and SIT cannot read the model.
foreach(runtime_dep openvino_ir_frontend openvino_intel_cpu_plugin)
    if(TARGET ${runtime_dep})
        add_dependencies(${TARGET_NAME} ${runtime_dep})
    endif()
endforeach()

set_target_properties(${TARGET_NAME} PROPERTIES
                      FOLDER intel_npu_tools/tests
                      CXX_STANDARD ${CMAKE_CXX_STANDARD})

install(TARGETS ${TARGET_NAME}
        RUNTIME DESTINATION tests
        COMPONENT tests
        EXCLUDE_FROM_ALL)
