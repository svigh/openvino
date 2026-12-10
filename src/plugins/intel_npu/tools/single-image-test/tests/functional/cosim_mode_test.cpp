// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// --run_test --mode cosim: compare a CPU run against a stored reference.
// Template for the other comparison modes: generate a reference, then run with --run_test --mode <mode>.

#include "sit_test_fixture.hpp"

namespace sit_test {
namespace {

class SitCoSim : public SitFuncTest {
protected:
    void SetUp() override {
        SitFuncTest::SetUp();
        if (IsSkipped()) {
            return;
        }
        model = writeSigmoidModel("sigmoid", {1, 8});
        input = writeFloats("input.bin", {-4, -2, -1, -0.5f, 0, 0.5f, 1, 2});

        // First run without --run_test writes sigmoid_ref_out_0_case_0.blob.
        const auto refRun = runSit(cpuArgs(model, input));
        ASSERT_EQ(refRun.exitCode, 0) << refRun.output;
        reference = workDir() / "sigmoid_ref_out_0_case_0.blob";
        ASSERT_TRUE(std::filesystem::exists(reference)) << refRun.output;
    }

    RunResult runCoSim(const std::string& threshold) const {
        auto args = cpuArgs(model, input);
        args.insert(args.end(),
                    {"--run_test", "--mode", "cosim", "--cosim_threshold", threshold, "--ref_dir", workDir().string()});
        return runSit(args);
    }

    std::filesystem::path model, input, reference;
};

TEST_F(SitCoSim, PassesAgainstOwnReference) {
    const auto result = runCoSim("0.99");

    EXPECT_EQ(result.exitCode, 0) << result.output;
    EXPECT_NE(result.output.find("PASSED"), std::string::npos) << result.output;
    EXPECT_TRUE(std::filesystem::exists(workDir() / "sigmoid_kmb_out_0_case_0.blob")) << result.output;
}

TEST_F(SitCoSim, FailsAgainstCorruptedReference) {
    // Sigmoid output is all positive; negating the reference gives cosine similarity -1.
    auto values = readFloats(reference);
    for (auto& v : values) {
        v = -v;
    }
    writeFloats(reference.filename().string(), values);

    const auto result = runCoSim("0.99");

    EXPECT_NE(result.exitCode, 0) << result.output;
    EXPECT_NE(result.output.find("FAILED"), std::string::npos) << result.output;
}

}  // namespace
}  // namespace sit_test
