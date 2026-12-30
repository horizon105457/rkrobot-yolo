"""Host-only converter for local, trusted inputs. No runtime imports on the board."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import tempfile


def checked(operation, **kwargs):
    result = operation(**kwargs)
    if result not in (0, None):
        raise RuntimeError(f"{operation.__name__} failed ({result})")


def check_shape(image, output, classes):
    if image not in ([1, 3, 416, 640], [1, 3, 640, 640]):
        raise ValueError("expected static NCHW input 640x416 or 640x640")
    boxes = sum((image[2] // stride) * (640 // stride) for stride in (8, 16, 32))
    if output != [1, 4 + classes, boxes]:
        raise ValueError("expected a dense xywh-class-scores output matching labels")


def convert(args, model):
    if version("rknn-toolkit2") != "2.5.0":
        raise ValueError("expected rknn-toolkit2 2.5.0")
    import onnx
    from rknn.api import RKNN
    graph = onnx.load(str(args.source), load_external_data=False).graph
    image, = graph.input
    output, = graph.output

    def dimensions(tensor):
        return [d.dim_value for d in tensor.type.tensor_type.shape.dim]

    check_shape(dimensions(image), dimensions(output), len(args.labels))
    rknn = RKNN()
    try:
        checked(rknn.config, target_platform=args.platform, float_dtype="float16")
        checked(rknn.load_onnx, model=str(args.source.resolve()))
        if args.dataset:
            checked(rknn.build, do_quantization=True, dataset=str(args.dataset.resolve()))
        else:
            checked(rknn.build, do_quantization=False)
        checked(rknn.export_rknn, export_path=str(model))
    finally:
        rknn.release()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, help="dense ONNX detector without NMS")
    p.add_argument("--labels", type=Path, required=True, help="one class per line, in head order")
    p.add_argument("--dataset", type=Path, help="experimental INT8 export only, not a runtime bundle")
    p.add_argument("--platform", choices=("rk3588", "rk3576"), default="rk3588")
    p.add_argument("--name", required=True)
    p.add_argument("--revision", type=int, required=True)
    p.add_argument("--notice", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if not args.name.strip() or args.revision < 1:
        p.error("expected a model identifier and positive revision")
    if args.output.exists() or args.output.is_symlink():
        p.error("select a new output directory")
    notice = args.notice.read_bytes()
    if not notice.strip():
        p.error("empty NOTICE")
    if not args.source.is_file():
        p.error("missing ONNX model")
    args.labels = [line.strip() for line in args.labels.read_text(encoding="utf-8").splitlines()]
    if not 1 <= len(args.labels) <= 4096 or not all(args.labels):
        p.error("expected 1 to 4096 nonempty labels")
    if args.dataset and not args.dataset.read_text(encoding="utf-8").strip():
        p.error("empty calibration list")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        model = bundle / "model.rknn"
        convert(args, model.resolve())
        if not model.stat().st_size:
            raise ValueError("empty model")
        sha = hashlib.sha256()
        with model.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                sha.update(chunk)
        manifest = {
            "model": args.name, "revision": args.revision, "platform": args.platform,
            "runtime": "2.5.0", "npu_cores": 1, "dtype": "fp16",
            "format": "xywh-class-scores", "labels": args.labels,
            "artifacts": {model.name: {"bytes": model.stat().st_size, "sha256": sha.hexdigest()}},
        }
        (bundle / "NOTICE").write_bytes(notice)
        if args.dataset:
            # Quantized boundaries can violate the FP16 native I/O contract.
            # Do not let a candidate be registered as a deployable bundle.
            manifest["dtype"] = "int8"
            record = "candidate.json"
        else:
            record = "manifest.json"
        (bundle / record).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(args.output)


if __name__ == "__main__":
    main()
