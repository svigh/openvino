# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

# Add new test files here; configure fails if a .cpp in this directory is not listed (CHECK_SOURCES_LISTED).
set(OV_NPU_SIT_FUNC_TEST_SOURCES
    ${CMAKE_CURRENT_LIST_DIR}/sit_test_fixture.hpp
    ${CMAKE_CURRENT_LIST_DIR}/sit_test_fixture.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cli_test.cpp
    ${CMAKE_CURRENT_LIST_DIR}/cosim_mode_test.cpp
)
