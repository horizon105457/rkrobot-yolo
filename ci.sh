#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONOPTIMIZE
umask 022
case "${1:-check}" in
  check)
    test -f app/yolo_app.cpp
    assets=$(find . -type f \( -name '*.onnx' -o -name '*.rknn' -o -name '*.rkllm' \
        -o -name '*.safetensors' -o -name '*.deb' \) -print -quit)
    test -z "$assets" || { echo "Unexpected model or package in source tree" >&2; exit 1; }
    python3 -B -m unittest discover -s host -p test_convert.py
    grep -q -- '--no-start --no-enable' debian/rules
    grep -qx 'disable rkrobot-yolo.service' 20-rkrobot-yolo.preset
    tmp=$(mktemp -d)
    trap 'rm -rf -- "$tmp"' EXIT
    cp -r tests app "$tmp/"
    if [[ $(uname -m) == x86_64 && -z ${CXX:-} ]] && command -v clang++-18 >/dev/null && [[ -d /usr/lib/gcc/x86_64-linux-gnu/11 ]]; then
      export CXX="clang++-18 --gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11"
    fi
    make -C "$tmp/tests" check
    ;;
  *) exit 2 ;;
esac
