#!/bin/bash --login
set -exo pipefail
export TORCH_MUSA_TESTING_NO_TF32=1
TEST_REPORT_DIR=build/reports/unit_test
mkdir -p ${TEST_REPORT_DIR}
GPU_TYPE=${GPU_TYPE:-S3000}
# Unit tests
start_time=$(date +%s.%N)
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-core-test-failed-results.xml -v tests/unittest/core
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-optim-test-failed-results.xml -v tests/unittest/optim
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-miscs-test-failed-results.xml -v tests/unittest/miscs
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-sparse-test-failed-results.xml -v tests/unittest/sparse
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-amp-test-failed-results.xml -v tests/unittest/amp
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-cuda_compat-test-failed-results.xml -v tests/unittest/cuda_compat
# Run compile test files in separate processes to avoid graph/allocator state leakage.
for test_file in tests/unittest/compile/test_*.py; do
  test_name=$(basename "${test_file}" .py)
  pytest --cache-clear \
    --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-compile-${test_name}.xml \
    -v "${test_file}"
done
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-graph-test-failed-results.xml -v tests/unittest/graph
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-jit-test-failed-results.xml -v tests/unittest/jit
pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-quantized-test-failed-results.xml -v tests/unittest/quantized

pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-profiler-test-failed-results.xml -v tests/unittest/profiler/*.py

find tests/unittest/standalone -name "*.py" | while read -r case;
do
  pytest --last-failed --junitxml=${TEST_REPORT_DIR}/${GPU_TYPE}-standalone-test-failed-results.xml -v ${case}
done

end_time=$(date +%s.%N)
runtime=$(awk "BEGIN {print $end_time - $start_time}")
echo "Total runtime: $runtime seconds"

