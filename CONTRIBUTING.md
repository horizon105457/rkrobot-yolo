# Contributing to RKRobot YOLO

Run the [host checks](CI.md) from the repository root before opening a pull
request. They use synthetic input and require neither target hardware nor a
vendor SDK.

```sh
bash ci.sh check
```

Include a reproducer and a regression test for changes to frame layout,
manifest handling or conversion. For changes to the detector or Debian
packaging, report the [RoboForge package build](README.md#build-the-arm64-package)
and any board tests separately. List the tested CamIO ABI and RKNN version.

Keep model bundles, datasets, vendor SDKs, device logs and credentials out
of patches. Preserve source attribution and include the applicable notices
when introducing a third-party dependency.
