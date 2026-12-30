"""Offline test of export, validation and publication without a vendor SDK."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import convert


class ExportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "release"
        (self.root / "notice").write_text("fixture")
        self.args = ["--name", "test", "--revision", "2", "--notice", str(self.root / "notice"),
                     "--output", str(self.out)]
        api = Mock()
        self.tool = Mock()
        self.tool.build.return_value = 0
        self.name = "model.rknn"
        (self.root / "labels").write_text("one\ntwo\n")
        (self.root / "model.onnx").write_bytes(b"fixture")
        self.args += [str(self.root / "model.onnx"), "--labels", str(self.root / "labels")]
        api.RKNN.return_value = self.tool
        self.tool.config.return_value = None
        self.tool.load_onnx.return_value = 0
        self.tool.export_rknn.side_effect = self.export

        def tensor(shape):
            node = Mock()
            node.type.tensor_type.shape.dim = [Mock(dim_value=n) for n in shape]
            return node

        onnx = Mock()
        graph = onnx.load.return_value.graph
        graph.input = [tensor([1, 3, 416, 640])]
        graph.output = [tensor([1, 6, 5460])]
        modules = {"rknn": Mock(), "rknn.api": api, "onnx": onnx}
        version = patch.object(convert, "version", return_value="2.5.0")
        version.start()
        self.addCleanup(version.stop)
        patcher = patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def export(export_path):
        Path(export_path).write_bytes(b"example")
        return 0

    def test_platform(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            convert.main(self.args + ["--platform", "unknown"])
        convert.main(self.args + ["--platform", "rk3576"])
        data = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(data["platform"], "rk3576")
        self.assertEqual(self.tool.config.call_args.kwargs["target_platform"], data["platform"])

    def test_bundle(self):
        convert.main(self.args)
        data = json.loads((self.out / "manifest.json").read_text())
        self.assertEqual(set(p.name for p in self.out.iterdir()), {"manifest.json", "NOTICE", self.name})
        self.assertEqual(data["artifacts"], {self.name: {
            "bytes": 7, "sha256": hashlib.sha256(b"example").hexdigest()}})
        self.assertEqual(data["runtime"], "2.5.0")
        self.assertEqual(data["revision"], 2)
        self.assertEqual(data["platform"], "rk3588")
        self.assertEqual(data["npu_cores"], 1)
        self.assertEqual((self.out / "NOTICE").read_text(), "fixture")
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            convert.main(self.args)
        self.assertEqual(data["labels"], ["one", "two"])
        self.assertEqual(data["dtype"], "fp16")
        self.tool.build.assert_called_once_with(do_quantization=False)
        self.tool.release.assert_called_once()

    def test_int8_is_a_candidate(self):
        dataset = self.root / "list.txt"
        dataset.write_text("/example/sample.npy")
        convert.main(self.args + ["--dataset", str(dataset)])
        self.tool.build.assert_called_once_with(do_quantization=True, dataset=str(dataset.resolve()))
        self.assertFalse((self.out / "manifest.json").exists())
        self.assertEqual(json.loads((self.out / "candidate.json").read_text())["dtype"], "int8")

    def test_shape(self):
        convert.check_shape([1, 3, 640, 640], [1, 84, 8400], 80)
        with self.assertRaises(ValueError):
            convert.check_shape([1, 3, 640, 640], [1, 300, 6], 80)
        with self.assertRaises(ValueError):
            convert.check_shape([1, 3, 416, 640], [1, 84, 5460], 79)

    def test_failed_export(self):
        self.tool.build.__name__ = "build"
        self.tool.build.return_value = 1
        with self.assertRaises(RuntimeError):
            convert.main(self.args)
        self.assertFalse(self.out.exists())
        self.tool.release.assert_called_once()
