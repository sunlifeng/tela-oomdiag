#!/bin/sh
# Wrapper to run the TMA runtime test build in the jp7.2.1-thor container on 103.
set -u
NERDCTL=/zeekr_data/build/thor-container/bin/nerdctl
CENV="CONTAINERD_ADDRESS=/zeekr_data/build/thor-container/data/state2/containerd.sock CONTAINERD_SNAPSHOTTER=overlayfs CONTAINERD_NAMESPACE=default PATH=/zeekr_data/build/thor-container/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
echo nvidia | sudo -S -p '' env $CENV "$NERDCTL" run --rm --net=host --name tma-rt-build \
    -v /zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag:/work \
    -v /zeekr_data/build/cu135:/opt/cu135 \
    whitesscott/l4t-jetpack:jp7.2.1-thor /bin/bash /work/run_tma_runtime_build.sh
rc=$?
echo "=== container rc=$rc ==="
exit $rc
