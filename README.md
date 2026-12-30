# RKRobot YOLO for RK3588 and RK3576

Use --platform rk3576 with host/convert.py for RK3576. The converter defaults
to rk3588, including RK3588S. The service and --check read the running device
tree and reject missing, unknown or incompatible targets before opening the NPU.
For offline checks expose the target's NUL-separated compatible property under
/sys/firmware/devicetree/base. RK3576 hardware execution remains unverified.

This repository contains the RKNN detector, model conversion tools and
Debian packaging. Products supply the model, labels, camera pipeline and
downstream consumers separately.
See [host conversion](host/README.md), [build checks](CI.md) and
[contributing](CONTRIBUTING.md).

The detector derives from [camera-yolo](SOURCE-REVISIONS).
No vendor SDK, weights or labels are redistributed here. Build with
GStreamer, librga, RKNN 2.5.0, yaml-cpp and rkrobot-camera-dev (ABI 3).
The [CamIO](https://github.com/horizon105457/camio) headers supply the
types and function signatures at build time. The detector loads the camera
library only if available. Generic pipelines can run without CamIO on the target.

## License

Original project code, including prior project imports, is licensed under
[Apache-2.0](LICENSE). See [package notices](debian/copyright).
This grant covers project-owned code only. Obtain SDKs and runtimes from
their upstream providers under their own terms. Models and datasets require
separate permission. Check the notices shipped with each package version.

## Build the ARM64 package

From a clean [RoboForge](https://github.com/horizon105457/RoboForge)
checkout whose `full` product selects this source
revision and CamIO ABI 3, review the SDK terms below and the product's
prerequisites. Run the following commands at the RoboForge repository root.

```sh
./build.sh prepare full
./build.sh build full rkrobot-yolo
```

This builds the package and its prerequisites without creating an image.
RoboForge fetches its selected commit, so edits in a separate detector
checkout do not affect this build. No model or camera device is required.

## Debian package

Run `bash ci.sh check` for SDK-free checks. See [CI.md](CI.md) for local package checks.
Before downloading SDK inputs, review and accept the
[RKNN terms](https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/LICENSE)
and review [librga](https://github.com/airockchip/librga/blob/2b32edcb97b601b25683e2941d888c8515da6d55/COPYING).
The executable dynamically links both runtimes. Review binary distribution
separately from source publication.
For a release with a checksum manifest, run `sha256sum -c SHA256SUMS`
in its directory before installation. The detector
needs the separate rockchip-rga-runtime, rockchip-rknn-runtime and
rockchip-npu-access packages. The package includes no model or camera selection.

Edit the dpkg conffile `/etc/rkrobot-yolo/config.yaml` after installation.
The default stride is 2. Use `rkrobot-yolo --print-config` to verify changes,
then restart a running detector. Keep local changes if dpkg asks during an
upgrade. Use `--config /path/to/file.yaml` for a separate configuration.

For native development with packaged SDKs, use `dpkg-buildpackage -us -uc -B`.
From this repository, inspect the matching package with
`bash tests/package.sh /path/to/rkrobot-yolo_VERSION_arm64.deb`.
Inference still requires a board and model.

## Model and input

Place model.rknn and manifest.json in the directory selected in
/etc/rkrobot-yolo/config.yaml. Example schema with placeholder values:

```json
{"model":"local-detector","platform":"rk3588","runtime":"2.5.0","dtype":"fp16",
 "npu_cores":1,"format":"xywh-class-scores","labels":["object"],
 "artifacts":{"model.rknn":{"bytes":1,"sha256":"REPLACE_WITH_LOWERCASE_SHA256"}}}
```

Use a trusted, immutable directory per version. Run
`rkrobot-yolo --check --model-dir /absolute/path` before switching
`model.directory` and restarting `rkrobot-yolo.service`.
This verifies metadata and bytes only. Model initialization checks a packed
FP16 NHWC RGB input (640x416 or 640x640, values in [0,1]) and one FP16 output
[1,4+classes,N] with decoded center boxes in pixels and per-class probabilities
over strides 8,16,32. Label order must match conversion. Other output layouts
need a matching decoder. Try --image with a model-sized P6 PPM first.

Set input.pipeline in the trusted YAML or supply --pipeline with one
GStreamer source fragment. The application adds its own appsink. No default
camera is opened. Do not embed credentials in pipelines. For example:

```sh
rkrobot-yolo --pipeline 'videotestsrc num-buffers=1 ! video/x-raw,format=RGB,width=640,height=416'
rkrobot-yolo --pipeline 'v4l2src device=/dev/video0 io-mode=dmabuf ! video/x-raw,format=NV12'
rkrobot-yolo --pipeline 'rkrobotunixfdsrc socket-path=/run/camio/front/video.sock'
```

Use model-sized progressive RGB or progressive linear NV12. Decode compressed
video upstream. Install the source plugins you select. Only the last example
uses the optional CamIO UnixFD plugin. Where available, the optional camera
ABI 3 library registers frame and sensor metadata before streaming. Input
offsets and PTS are separate from producer frame IDs and publication times.
Without producer metadata seq is the local input index, including skipped
frames. The latest-frame policy also applies to finite streams.

Select main for mono or left/right for side-by-side. Use --frame-stride 1 or 2
and --core (0-1 on RK3576, 0-2 on RK3588). The default is the last core. The pad probe selects frames before appsink, which
keeps only the newest selected frame. The main loop pulls one sample, prepares
one reusable tensor, runs blocking RKNN inference, and emits the result.
The source sample is released as soon as preprocessing no longer needs it.
RGA reads directly from representable NV12 DMA-BUF layouts. The counted
packed path copies rows for other supported layouts. RGB letterboxing and
FP16 packing write new pixels.
JSON lines go to stdout. Processing latency starts after the pull and excludes
exposure, transport and time waiting in appsink. For a monotonic publication
timestamp, measure publication-to-result latency on the same host clock.
Periodic stderr statistics count inputs through the last processed frame.
`stride_dropped` counts intentional skips and `sink_dropped` counts skipped
selected frames. This replaces the obsolete pending-tensor `replaced` metric.
Check producer frame IDs separately for upstream gaps.
The service is disabled at installation.
