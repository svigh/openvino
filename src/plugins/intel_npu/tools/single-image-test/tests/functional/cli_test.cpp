// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Command line handling and the reference-generation run (no --run_test).

#include "sit_test_fixture.hpp"

#include <cmath>

namespace sit_test {
namespace {

using SitCli = SitFuncTest;

TEST_F(SitCli, FailsWithoutNetwork) {
    const auto result = runSit({"--device", "CPU"});

    EXPECT_NE(result.exitCode, 0) << result.output;
    EXPECT_NE(result.output.find("Network not specified"), std::string::npos) << result.output;
}

TEST_F(SitCli, ReferenceRunOnCpuDumpsInputAndOutput) {
    const auto model = writeSigmoidModel("sigmoid", {1, 8});
    const std::vector<float> input{-4, -2, -1, -0.5f, 0, 0.5f, 1, 2};
    const auto inputFile = writeFloats("input.bin", input);

    const auto result = runSit(cpuArgs(model, inputFile));
    ASSERT_EQ(result.exitCode, 0) << result.output;

    // Dump names are <network name>_{input,ref_out}_<index>_case_<case>.blob in the working directory.
    const auto dumpedInput = workDir() / "sigmoid_input_0_case_0.blob";
    const auto reference = workDir() / "sigmoid_ref_out_0_case_0.blob";
    ASSERT_TRUE(std::filesystem::exists(dumpedInput)) << result.output;
    ASSERT_TRUE(std::filesystem::exists(reference)) << result.output;

    EXPECT_EQ(readFloats(dumpedInput), input);

    const auto output = readFloats(reference);
    ASSERT_EQ(output.size(), input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        EXPECT_NEAR(output[i], 1.0f / (1.0f + std::exp(-input[i])), 1e-5f) << "element " << i;
    }
}

}  // namespace
}  // namespace sit_test
