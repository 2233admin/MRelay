import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "outputs" / "optional"))
sys.path.insert(0, str(base / "optional"))
import tripo


def reply(**data):
    return io.BytesIO(json.dumps(dict(code=0, data=data)).encode())


@patch.dict(os.environ, {"TRIPO_API_KEY": "test", "TRIPO_REGION": "cn"})
class Provider(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "asset.glb"
        self.request = self.enterContext(patch.object(tripo, "_open"))

    def test_text(self):
        self.request.return_value = reply(task_id="id")
        self.assertEqual(tripo.create("text3d", "石桥", ""), "id")
        req = self.request.call_args.args[0]
        self.assertEqual(req.full_url, "https://openapi.tripo3d.com/v3/generation/text-to-model")
        self.assertEqual(json.loads(req.data)["prompt"], "石桥")
        self.assertEqual(req.get_header("Authorization"), "Bearer test")

    def test_image(self):
        img = self.path.with_suffix(".png")
        img.write_bytes(b"\x89PNG\r\n\x1a\n")
        self.request.side_effect = [reply(file_token="abc"), reply(task_id="id")]
        self.assertEqual(tripo.create("image3d", "local note", img), "id")
        upload, create = [c.args[0] for c in self.request.call_args_list]
        self.assertIn(b'name="file"', upload.data)
        self.assertNotIn(b"local note", create.data)
        self.assertEqual(json.loads(create.data)["input"], "abc")

    def test_poll(self):
        glb = b"glTF\x02\0\0\0\x18\0\0\0\x04\0\0\0JSON{}  "
        self.request.side_effect = [reply(status="running"), reply(status="failed"),
                                    reply(status="success", output={"model_url": "https://cdn.example/file"}),
                                    io.BytesIO(glb)]
        self.assertFalse(tripo.poll("id", self.path))
        with self.assertRaises(tripo.TaskFailed):
            tripo.poll("id", self.path)
        self.assertTrue(tripo.poll("id", self.path))
        self.assertEqual(self.path.read_bytes(), glb)
        self.assertFalse(self.request.call_args.args[0].has_header("Authorization"))

    def test_bad_result(self):
        self.request.side_effect = [reply(status="success", output={"model_url": "https://cdn.example/file"}),
                                    io.BytesIO(b"<html>")]
        with self.assertRaises(ValueError):
            tripo.poll("id", self.path)
        self.assertFalse(list(self.path.parent.iterdir()))


if __name__ == "__main__":
    unittest.main()

