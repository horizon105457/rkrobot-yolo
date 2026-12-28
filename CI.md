# RK3588 detector checks and releases

Run `bash ci.sh check` with Python 3, a C++17 compiler with `__fp16` support
and GStreamer development headers. This checks the converter with a mock SDK, CPU input handling and
the disabled service preset. The check also rejects model and Debian package
files in the source tree. See [source history](SOURCE-REVISIONS) for the original import.

GitHub Actions runs only these SDK-free checks. Use the RoboForge build
in README.md to test the full Debian dependency chain. Inspect a trusted package with
`bash tests/package.sh /path/to/rkrobot-yolo_VERSION_arm64.deb` on a Linux host
with dpkg-dev and binutils. This checks metadata, installed files and ELF
dependencies without fetching or loading SDKs. Test configuration with the
RoboForge ARM64 fixtures. Validate inference on hardware separately.
