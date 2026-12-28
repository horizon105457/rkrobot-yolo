# Host conversion for RK3588

Use an isolated development machine with RKNN-Toolkit2 2.5.0 and ONNX.
Run from a scratch directory outside the source checkout. Supply a trusted
local ONNX graph whose input is RGB in [0,1], static NCHW 1x3x416x640 or
1x3x640x640. Export the dense detection head without NMS, with decoded
center boxes in pixels and class probabilities at strides 8, 16, 32.
End-to-end top-k detections are incompatible. Shape checks cannot establish
the meaning of the scores. Keep one UTF-8 label per line in class order.

```sh
python3 /path/to/host/convert.py detector.onnx --labels classes.txt \
  --name detector --revision 1 --notice NOTICE --output bundles/detector-1
```

The new folder contains model.rknn, manifest.json and NOTICE for the FP16
runtime. Supply licensing, provenance and conversion details in NOTICE.
Increment the revision and select a fresh directory on every change.
Check the bundle with the target's --check and a known model-sized PPM.
Validation of real tensor types and decoding requires the NPU.

For a separate quantization experiment, append --dataset samples.txt and
choose another output. Supply the RKNN calibration list with absolute paths
to representative preprocessed inputs (normalized RGB arrays). The default
8-bit quantization can change native I/O types. The converter writes
candidate.json for this experiment. Keep this result out of the FP16 image
recipe. Do not rename the candidate manifest.

Run `python3 -B -m unittest discover -s host` from the repository root for
the offline adapter tests. The vendor API and graph reader are mocked.
No model, training data or SDK belongs in Git or the runtime package.
