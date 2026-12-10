# single-image-test tests

Two GoogleTest binaries, laid out like the NPU plugin's own `tests/unit` and `tests/functional`:

| Target | What it tests | Needs |
|---|---|---|
| `ov_npu_sit_unit_tests` | SIT helper code (`argument_parse_helpers`, `map_metric_helpers`, `yolo_helpers`, `image_quality_helper`), compiled straight into the test binary | nothing: no device, no model files |
| `ov_npu_sit_func_tests` | The real `single-image-test` executable, run as a black box on **CPU** against a tiny Sigmoid model that each test generates | OpenVINO CPU plugin; OpenCV DLLs on `PATH` |

Neither needs an NPU, so both can run on any dev machine or in CI.

## Build

The tests are off by default. They turn on with `ENABLE_TESTS=ON`, or by themselves with
`ENABLE_INTEL_NPU_SIT_TESTS=ON`, which builds only GoogleTest and these two targets:

```bash
cd openvino/build
cmake .. -DENABLE_INTEL_NPU_SIT_TESTS=ON
cmake --build . --config Release --target ov_npu_sit_unit_tests ov_npu_sit_func_tests --parallel 5
```

Building `ov_npu_sit_func_tests` also rebuilds `single-image-test`, so the functional tests always run the current code.
Binaries land in `bin/intel64/Release/`, next to `single-image-test.exe`.

## Run

No environment setup is needed when running from `bin/intel64/Release`. `openvino.dll` and the TBB DLLs sit
next to the binaries. The functional tests prepend the OpenCV `bin` directory of the build (`SIT_RUNTIME_DIRS`,
fixed at configure time) to `PATH` for the `single-image-test` process they start. If you point `SIT_BINARY` at
an exe that needs other DLLs, put those on `PATH` yourself.

Run the binaries directly:

```bash
bin/intel64/Release/ov_npu_sit_unit_tests
bin/intel64/Release/ov_npu_sit_func_tests
bin/intel64/Release/ov_npu_sit_func_tests --gtest_filter='SitCoSim.*'   # one group
```

Or use CTest from the build directory:

```bash
ctest -C Release -L SIT --output-on-failure        # both
ctest -C Release -L SIT_UNIT --output-on-failure   # unit only
```

### Testing another SIT build

The functional tests run the `single-image-test` built next to them. To test another binary, such as a
package or a build deployed on a DUT, set `SIT_BINARY`:

```bash
SIT_BINARY=C:/path/to/single-image-test.exe bin/intel64/Release/ov_npu_sit_func_tests
```

If the binary cannot be found, every functional test is **skipped**, with the path it looked at.

### When a functional test fails

The failure message contains the tool's full stdout/stderr. The test's working directory, with the model,
inputs, `*.blob` dumps and `sit_output.log`, is kept under `%TEMP%/ov_npu_sit_func_tests/<Suite>.<Test>_<n>/`,
and its path is printed. Passing tests clean up after themselves.

Exit code `0xC0000135` (`-1073741515`) means SIT could not load a DLL. To see which ones it needs, run
`dumpbin /dependents single-image-test.exe` and check that each listed DLL is next to the exe or on `PATH`.

## Adding tests

**Unit test** (a helper function):
1. Add `tests/unit/<helper>_test.cpp`, or extend an existing file.
2. List it in `tests/unit/sources.cmake`. Configure fails on unlisted `.cpp` files (`CHECK_SOURCES_LISTED`).
3. If the helper lives in a new SIT `.cpp`, add that file to `OV_NPU_SIT_UNIT_TESTED_SOURCES` in the same file.

The functions in `main.cpp` (`testCoSim`, `computeNRMSE`, `parseDataShapes`, ...) are file-local and cannot be unit
tested. Either test them through the executable (functional), or move the logic into a `*_helpers.cpp` first.
Moving it there is also where new metric code belongs.

**Functional test** (a mode or flag of the tool):
1. Derive from `sit_test::SitFuncTest` (`functional/sit_test_fixture.hpp`). It provides a fresh working directory,
   `writeSigmoidModel()`, `writeFloats()` / `readFloats()`, `cpuArgs()` and `runSit()`.
2. Follow `cosim_mode_test.cpp`: generate a reference (plain run), then run with `--run_test --mode <mode>`
   and check the exit code plus `PASSED` / `FAILED` in the output.
3. List the file in `tests/functional/sources.cmake`.

## What is covered so far

| Area | Tests |
|---|---|
| per-layer thresholds (`--*_threshold a:0.9;b:0.8`) | `SitPerLayerValues.*` (2) |
| mAP: TP/FP matching, VOC AP, YOLOv10 decoding | `SitMapMetric.*` (3) |
| box IoU, SSD decoding | `SitYoloHelpers.*` (2) |
| PSNR | `SitPSNR.*` (1) |
| CLI: missing `--network`, CPU reference dump | `SitCli.*` (2) |
| `--run_test --mode cosim` pass / fail | `SitCoSim.*` (2) |

Next candidates, ranked by how much code depends on them (from the graphify graph of the tool):
* `parseYoloV3V4Output` / YOLO v2 decoding
* the DETR two-tensor path of `parseDetectionsFromOutputs`
* `mean_IoU`
* functional runs of the `nrmse`, `rrmse`, `l2norm`, `raw` and `map` modes
* `--ref_results`, multiple test cases (`;`), `--data_shape` for dynamic models
* `--override_model_batch_size`
