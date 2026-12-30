#!/bin/sh
# TMA runtime test v3 runner for 109 (sources CUDA 13.5 env).
set -u
. /zeekr_data/feature/tela-test/env.sh
chmod +x /tmp/tma_runtime_test_v3
exec /tmp/tma_runtime_test_v3
