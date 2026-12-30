#!/bin/sh
# TMA runtime test runner for 109 (sources the same CUDA 13.5 env as tela tests).
set -u
. /zeekr_data/feature/tela-test/env.sh
chmod +x /tmp/tma_runtime_test
exec /tmp/tma_runtime_test
