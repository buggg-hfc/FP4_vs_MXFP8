import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from probe_capture import _schema, probe


class ProbeTests(unittest.TestCase):
    def test_npz_schema_with_sidecar_but_no_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root/"mxfp8"
            raw.mkdir()
            np.savez(raw/"activation.npz", codes=np.array([[247,243]], dtype="u1"),
                     scales=np.array([241], dtype="u1"))
            (raw/"meta.json").write_text(json.dumps({"mx_encoding":{"axis":-1,"block_size":32},
                                                      "sample_ids":[87654321]}))
            r = probe(root, 1, "*activation*")
            e = r["files"]["mxfp8"][0]
            self.assertEqual([f["key"] for f in e["schema"]["fields"]], ["/codes","/scales"])
            self.assertEqual(e["schema"]["fields"][0]["shape"], [1,2])
            text = json.dumps(r, allow_nan=False)
            for raw_value in ("247","243","241","87654321"):
                self.assertNotIn(raw_value,text)
            self.assertIn('"metadata": 32', text)

    def test_each_archive_stops_after_eligible_prefix(self):
        buf = io.BytesIO()
        np.save(buf, np.arange(32))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fmt in ("bf16","mxfp8"):
                with zipfile.ZipFile(root/(fmt+".zip"),"w") as z:
                    for name in ("x/a.npy","y/a.npy","z/b.npy","d/c.npy","bad.npy"):
                        z.writestr(name,buf.getvalue() if name!="bad.npy" else b"broken")
            r = probe(root,2)
            for fmt in ("bf16","mxfp8"):
                files = r["files"][fmt]
                self.assertEqual(len(files),2)
                self.assertTrue(files[-1]["path"].endswith("b.npy"))
                self.assertEqual(r["matching_members_visited"][fmt],3)
                self.assertFalse(any("load_error" in e for e in files))

    def test_schema_depth_and_field_budget(self):
        obj = {"codes":np.ones((2,32),dtype=np.uint8), "raw":"private field",
               "shape":[2,32], "extra":{str(i): i for i in range(400)}}
        data = _schema(obj)
        self.assertTrue(data["truncated"])
        self.assertLessEqual(len(data["fields"]),80)
        self.assertNotIn("private field", json.dumps(data))
        self.assertEqual(data["fields"][1]["dtype"], "uint8")
        self.assertEqual(data["fields"][3]["metadata"], [2,32])
