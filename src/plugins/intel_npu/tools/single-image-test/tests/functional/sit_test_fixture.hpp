// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <gtest/gtest.h>

#include <filesystem>
#include <string>
#include <vector>

namespace sit_test {

struct RunResult {
    int exitCode = -1;
    std::string output;  // stdout + stderr of the tool
};

/**
 * Base fixture for black-box tests of the single-image-test executable.
 *
 * Every test gets a fresh, empty working directory (SIT writes its *.blob dumps into the current directory) and
 * helpers to create a tiny model plus raw input, run the tool and read back the files it produced.
 *
 * The executable is the one built next to this test (SIT_DEFAULT_BINARY); set the SIT_BINARY environment variable
 * to test another build, e.g. a deployed package.
 */
class SitFuncTest : public ::testing::Test {
protected:
    void SetUp() override;
    void TearDown() override;

    static std::filesystem::path sitBinary();

    /// Runs SIT with `args` inside workDir(). On failure, print `result.output` to see what the tool said.
    RunResult runSit(const std::vector<std::string>& args) const;

    /// Writes <name>.xml/.bin: one FP32 input "input" of `shape` -> Sigmoid -> output "output".
    std::filesystem::path writeSigmoidModel(const std::string& name, const std::vector<size_t>& shape) const;

    /// Writes `values` as a raw little-endian FP32 file.
    std::filesystem::path writeFloats(const std::string& fileName, const std::vector<float>& values) const;
    std::vector<float> readFloats(const std::filesystem::path& file) const;

    /// Flags for running `model` on CPU with one raw FP32 input file.
    std::vector<std::string> cpuArgs(const std::filesystem::path& model, const std::filesystem::path& input) const;

    const std::filesystem::path& workDir() const {
        return _workDir;
    }

private:
    std::filesystem::path _workDir;
    std::filesystem::path _previousCwd;
};

}  // namespace sit_test
