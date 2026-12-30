#!/bin/sh
# R0-deep 103 probe: restore graph.h, locate http.cpp, investigate build env
set -u
NATIVE=/zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/native
SRC=$NATIVE/src

echo "############################################################"
echo "# 1. RESTORE graph.h from Track1 backup"
echo "############################################################"
GH="$SRC/models/common/graph.h"
if [ -f "$GH.bak_debuggraphnodes" ]; then
  cp "$GH.bak_debuggraphnodes" "$GH"
  echo "graph.h restored from .bak_debuggraphnodes"
  md5sum "$GH"
  n=$(grep -c 'TELA_DEBUG_GRAPH_NODES' "$GH" 2>/dev/null || echo 0)
  echo "TELA_DEBUG_GRAPH_NODES occurrences after restore: $n"
else
  echo "NO backup found — graph.h may already be clean or needs manual fix"
fi
echo ""

echo "############################################################"
echo "# 2. LOCATE http.cpp (the serve deadlock bug location)"
echo "############################################################"
echo "=== search for http.cpp anywhere in the tree ==="
find "$NATIVE" -name 'http.cpp' 2>/dev/null
echo ""
echo "=== search for the buggy pattern across whole tree ==="
grep -rln 'ref_grant.back\|load_render_refs\|serve_detail::load_request_refs' "$NATIVE" 2>/dev/null | grep -v '.bak' | head -10
echo ""
echo "=== serve dir structure ==="
find "$NATIVE" -type d -name 'serve' 2>/dev/null | head -5
echo ""
echo "=== if http.cpp found, show the bug region ==="
for f in $(find "$NATIVE" -name 'http.cpp' 2>/dev/null | grep -v '.bak' | head -3); do
  echo "--- $f ($(wc -l < "$f") lines) ---"
  grep -n 'ref_grant\|load_render_refs\|back(\[' "$f" 2>/dev/null | head -10
done

echo ""
echo "############################################################"
echo "# 3. BUILD ENVIRONMENT deep probe"
echo "############################################################"
echo "=== /opt/cu135 on HOST? ==="
ls -d /opt/cu135 2>/dev/null && ls /opt/cu135/ 2>/dev/null | head -5 || echo "/opt/cu135 NOT on host"
ls -d /opt/cu135/root/usr/local/cuda-13.5/bin 2>/dev/null && echo "cuda-13.5 bin EXISTS on host" || echo "cuda-13.5 bin NOT on host"
echo ""
echo "=== host cmake/ninja? ==="
which cmake 2>/dev/null || echo "no cmake on host"
which ninja 2>/dev/null || echo "no ninja on host"
which nvcc 2>/dev/null || echo "no nvcc on host"
which ptxas 2>/dev/null || echo "no ptxas on host"
echo ""
echo "=== apt-get available on host? ==="
which apt-get 2>/dev/null
echo "=== sudo works? (nvidia user) ==="
echo nvidia | sudo -S whoami 2>/dev/null
echo ""
echo "=== container runtimes — exhaustive search ==="
find /usr/bin /usr/local/bin /usr/sbin -maxdepth 1 -name 'docker*' -o -name 'podman*' -o -name 'nerdctl*' -o -name 'buildah*' 2>/dev/null
ls -la /usr/bin/docker* /usr/bin/podman* /usr/bin/nerdctl* 2>/dev/null
echo ""
echo "=== systemctl container services? ==="
echo nvidia | sudo -S systemctl list-unit-files 2>/dev/null | grep -iE 'docker|podman|containerd' | head -5
echo ""
echo "=== container image tars saved? ==="
find /zeekr_data -maxdepth 3 -name '*.tar' -o -name '*cuda*image*' -o -name '*container*' 2>/dev/null | head -10
find /zeekr_data/build -maxdepth 2 -name 'Dockerfile' -o -name 'Containerfile' 2>/dev/null | head -5
echo ""
echo "=== install.sh content (may reveal container start) ==="
cat /zeekr_data/build/tela-v0.6.1/tela-0.6.1-oomdiag/install.sh 2>/dev/null | head -40
echo ""
echo "=== build_tela.log (how last build ran) ==="
head -30 /zeekr_data/build/tela-out/v061-oomdiag-tcgen05/build_tela.log 2>/dev/null
echo ""
echo "=== cmake_config.log ==="
head -20 /zeekr_data/build/tela-out/v061-oomdiag-tcgen05/cmake_config.log 2>/dev/null

echo ""
echo "############################################################"
echo "# 4. Verify source tree NOT git (patch -p1 applies to non-git)"
echo "############################################################"
cd "$NATIVE"
git rev-parse HEAD 2>/dev/null && echo "IS git" || echo "NOT git (patch -p1 OK)"
ls -la .git 2>/dev/null || echo "no .git dir"

echo ""
echo "############################################################"
echo "# 5. http.cpp lines 240-260 (the bug) from correct path"
echo "############################################################"
# Try multiple possible paths
for p in "$NATIVE/apps/tela/serve/http.cpp" "$NATIVE/apps/serve/http.cpp" "$SRC/apps/tela/serve/http.cpp" "$SRC/apps/serve/http.cpp" "$SRC/serve/http.cpp"; do
  if [ -f "$p" ]; then
    echo "FOUND: $p"
    sed -n '240,265p' "$p"
    echo ""
    echo "=== grep bug pattern ==="
    grep -n 'ref_grant\|load_render_refs\|back(\[' "$p" | head -5
    break
  fi
done
