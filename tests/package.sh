#!/bin/bash
# Inspect a trusted staged deb without downloading SDKs or running target code.
set -euo pipefail
export LC_ALL=C
deb=$(realpath -e -- "${1:?expected a staged arm64 deb}")
cd "$(dirname "$0")/.."
root=$PWD
version=$(dpkg-parsechangelog -S Version)
[[ $(dpkg-deb --show --showformat='${Package} ${Version} ${Architecture}' "$deb") == "rkrobot-yolo $version arm64" ]]
depends=$(dpkg-deb -f "$deb" Depends)
for dependency in rockchip-rga-runtime rockchip-rknn-runtime rockchip-npu-access; do
    grep -Eq "(^|, )$dependency( |,|$)" <<< "$depends"
done
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
dpkg-deb -R "$deb" "$stage"
cd "$stage"
cmp "$root/debian/copyright" usr/share/doc/rkrobot-yolo/copyright
# No vendor libraries, SDK headers or model payloads, even under documentation.
test -z "$(find usr -not -type d \
    \( -name '*.so*' -o -name '*.a' -o -name '*.h' -o -name '*.hpp' -o -name '*.rknn' -o -name '*.onnx' \) -print -quit)"
grep -Fx /etc/rkrobot-yolo/config.yaml DEBIAN/conffiles
cmp etc/rkrobot-yolo/config.yaml "$root/config.yaml"
cmp usr/lib/systemd/system/rkrobot-yolo.service "$root/rkrobot-yolo.service"
test -x usr/bin/rkrobot-yolo
readelf -h usr/bin/rkrobot-yolo | grep -E 'Machine:[[:space:]]+AArch64$'
grep -Fx 'disable rkrobot-yolo.service' usr/lib/systemd/system-preset/20-rkrobot-yolo.preset
test -z "$(find . -not -type d ! -path './DEBIAN/*' ! -path './usr/share/doc/rkrobot-yolo/*' \
    ! -path './etc/rkrobot-yolo/config.yaml' ! -path './usr/bin/rkrobot-yolo' \
    ! -path './usr/lib/systemd/system/rkrobot-yolo.service' \
    ! -path './usr/lib/systemd/system-preset/20-rkrobot-yolo.preset' -print)"
dynamic=$(readelf -d usr/bin/rkrobot-yolo)
if grep -Eq 'RPATH|RUNPATH|librkrobot-camera' <<< "$dynamic"; then exit 1; fi
grep -Fq '[librknnrt.so]' <<< "$dynamic"
grep -Fq '[librga.so]' <<< "$dynamic"
