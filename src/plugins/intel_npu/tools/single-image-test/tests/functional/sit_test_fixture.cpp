// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sit_test_fixture.hpp"

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>

#include <openvino/core/model.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#include <openvino/op/sigmoid.hpp>
#include <openvino/pass/serialize.hpp>

#ifndef _WIN32
#    include <sys/wait.h>
#endif

namespace fs = std::filesystem;

namespace sit_test {

namespace {

std::string quote(const std::string& s) {
    return "\"" + s + "\"";
}

std::string readText(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

// Prepends the build-time runtime directories (OpenCV) to PATH once, so the child SIT process finds its DLLs
// without the user having to set PATH by hand. Inherited by every process std::system() starts.
void prependRuntimeDirsToPath() {
    static const bool done = [] {
        const std::string dirs = SIT_RUNTIME_DIRS;
        if (dirs.empty()) {
            return true;
        }
        const char* current = std::getenv("PATH");
#ifdef _WIN32
        std::string value = fs::path(dirs).make_preferred().string() + ";" + (current ? current : "");
        _putenv_s("PATH", value.c_str());
#else
        std::string value = dirs + ":" + (current ? current : "");
        setenv("PATH", value.c_str(), 1);
#endif
        return true;
    }();
    (void)done;
}

}  // namespace

void SitFuncTest::SetUp() {
    prependRuntimeDirsToPath();

    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    std::random_device rd;
    _workDir = fs::temp_directory_path() / "ov_npu_sit_func_tests" /
               (std::string(info->test_suite_name()) + "." + info->name() + "_" + std::to_string(rd()));
    fs::create_directories(_workDir);

    _previousCwd = fs::current_path();
    fs::current_path(_workDir);

    if (!fs::exists(sitBinary())) {
        GTEST_SKIP() << "single-image-test not found at " << sitBinary()
                     << " - build the single-image-test target or set SIT_BINARY";
    }
}

void SitFuncTest::TearDown() {
    fs::current_path(_previousCwd);
    // Keep the directory of a failed test for inspection.
    if (!HasFailure()) {
        std::error_code ec;
        fs::remove_all(_workDir, ec);
    } else {
        std::cout << "[ SIT      ] kept working directory " << _workDir.string() << std::endl;
    }
}

fs::path SitFuncTest::sitBinary() {
    if (const char* env = std::getenv("SIT_BINARY"); env != nullptr && *env != '\0') {
        return fs::path(env);
    }
    return fs::path(SIT_DEFAULT_BINARY);
}

RunResult SitFuncTest::runSit(const std::vector<std::string>& args) const {
    const fs::path log = _workDir / "sit_output.log";

    std::ostringstream cmd;
    cmd << quote(sitBinary().string());
    for (const auto& arg : args) {
        cmd << " " << quote(arg);
    }
    cmd << " > " << quote(log.string()) << " 2>&1";

    std::string command = cmd.str();
#ifdef _WIN32
    // cmd.exe strips the first and last quote of the line; wrap so the inner quoting survives.
    command = quote(command);
#endif

    RunResult result;
    const int status = std::system(command.c_str());
#ifdef _WIN32
    result.exitCode = status;
#else
    result.exitCode = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
    result.output = readText(log);

#ifdef _WIN32
    // STATUS_DLL_NOT_FOUND: the tool started but could not load openvino / OpenCV / TBB DLLs.
    if (static_cast<unsigned>(result.exitCode) == 0xC0000135u) {
        result.output += "\n[sit_test] single-image-test could not load a DLL (0xC0000135). Check its dependencies "
                         "with `dumpbin /dependents` and put the missing directories on PATH (already prepended: " +
                         std::string(SIT_RUNTIME_DIRS) + ").";
    }
#endif
    return result;
}

fs::path SitFuncTest::writeSigmoidModel(const std::string& name, const std::vector<size_t>& shape) const {
    auto param = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape(shape));
    param->set_friendly_name("input");
    param->output(0).set_names({"input"});

    auto sigmoid = std::make_shared<ov::op::v0::Sigmoid>(param);
    sigmoid->set_friendly_name("sigmoid");
    sigmoid->output(0).set_names({"output"});

    auto result = std::make_shared<ov::op::v0::Result>(sigmoid);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{param}, name);

    const fs::path xml = _workDir / (name + ".xml");
    const fs::path bin = _workDir / (name + ".bin");
    ov::pass::Serialize(xml.string(), bin.string()).run_on_model(model);
    return xml;
}

fs::path SitFuncTest::writeFloats(const std::string& fileName, const std::vector<float>& values) const {
    const fs::path file = _workDir / fileName;
    std::ofstream out(file, std::ios::binary);
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
    return file;
}

std::vector<float> SitFuncTest::readFloats(const fs::path& file) const {
    const std::string bytes = readText(file);
    std::vector<float> values(bytes.size() / sizeof(float));
    std::copy(bytes.begin(), bytes.begin() + values.size() * sizeof(float), reinterpret_cast<char*>(values.data()));
    return values;
}

std::vector<std::string> SitFuncTest::cpuArgs(const fs::path& model, const fs::path& input) const {
    // File names only: SIT runs inside workDir(), and it names its dumps after --network. With a directory in the
    // path SIT keeps the separator, which turns into a leading '_' (e.g. "_sigmoid_ref_out_0_case_0.blob").
    return {"--network", model.filename().string(), "--input", input.filename().string(),
            "--device",  "CPU", "--ip", "FP32", "--op", "FP32", "--img_as_bin", "--img_bin_precision", "FP32"};
}

}  // namespace sit_test
