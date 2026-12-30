#!/bin/bash
set -uo pipefail
DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq patch >/dev/null 2>&1
cd /work/src/tela-oomdiag || { echo "NO SRC DIR"; exit 2; }

apply_one() {
  local name=$1
  local patchfile=$2
  echo "==================== $name dry-run (fuzz=0) ===================="
  if patch -p1 --dry-run --forward --fuzz=0 < "$patchfile" >"/tmp/${name}.dry.out" 2>&1; then
    echo "$name dry-run CLEAN -> applying"
    patch -p1 --forward --fuzz=0 < "$patchfile" 2>&1 | tail -40
    echo "$name apply rc=$?"
    echo "APPLIED $name"
  else
    echo "$name dry-run fuzz0 FAILED, retry fuzz=3"
    tail -25 "/tmp/${name}.dry.out"
    if patch -p1 --dry-run --forward --fuzz=3 < "$patchfile" >"/tmp/${name}.dry3.out" 2>&1; then
      echo "$name dry-run fuzz3 CLEAN -> applying with fuzz=3"
      patch -p1 --forward --fuzz=3 < "$patchfile" 2>&1 | tail -40
      echo "$name apply rc=$?"
      echo "APPLIED $name (fuzz=3)"
    else
      echo "$name dry-run fuzz3 ALSO FAILED -> SKIP"
      tail -25 "/tmp/${name}.dry3.out"
      echo "SKIPPED $name"
    fi
  fi
}

apply_one p1 p1.patch
apply_one p2 p2.patch
apply_one p3 p3.patch

echo "==================== verify http.cpp ===================="
echo "--- http.cpp around 240-270 ---"
sed -n '238,272p' native/apps/tela/serve/http.cpp
echo "--- grep fix markers ---"
grep -nE 'load_request_refs|serve_detail|load_render_refs' native/apps/tela/serve/http.cpp | head -20
echo "--- grep reject files ---"
find native -name '*.rej' 2>/dev/null
echo "==================== DONE ===================="
