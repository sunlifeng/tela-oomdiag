#!/bin/sh
set -u
NERDCTL=/zeekr_data/build/thor-container/bin/nerdctl
CENV="CONTAINERD_ADDRESS=/zeekr_data/build/thor-container/data/state2/containerd.sock CONTAINERD_SNAPSHOTTER=overlayfs CONTAINERD_NAMESPACE=default PATH=/zeekr_data/build/thor-container/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
echo nvidia | sudo -S -p '' env $CENV "$NERDCTL" rm -f cta2-tmem-build 2>/dev/null
echo "=== building cta_group::2 TMEM test in container ==="
echo nvidia | sudo -S -p '' env $CENV "$NERDCTL" run --rm --net=host --name cta2-tmem-build \
  -v /zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag:/work/src/tela-oomdiag \
  -v /zeekr_data/build/tela-out:/work/tela-out \
  -v /zeekr_data/build/cu135:/opt/cu135 \
  whitesscott/l4t-jetpack:jp7.2.1-thor \
  /bin/bash /work/src/tela-oomdiag/build_cta2_tmem_test.sh
rc=$?
echo "=== container rc=$rc ==="
exit $rc
