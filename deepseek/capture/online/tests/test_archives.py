import gzip
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from deepseek_numeric.archives import ArchiveError, catalog, stream_groups

try:
    import zstandard
except ImportError:
    zstandard = None


def tar_bytes(files):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w") as archive:
        for name, data in files:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    return output.getvalue()


def zip_bytes(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files:
            archive.writestr(name, data)
    return output.getvalue()


def write_parts(base, name, data):
    for i, offset in enumerate(range(0, len(data), 31)):
        (base / f"{name}.part{i:04}").write_bytes(data[offset:offset+31])


class ArchivesTest(unittest.TestCase):
    def test_split_raw_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            z = zip_bytes([("step_1/rank_0/A.pt", b"measured"*200)])
            write_parts(base, "bf16.zip", z)
            [m] = catalog(base)
            with m.open() as f:
                f.seek(-8, 2)
                self.assertEqual(f.read(), b"measured")
                f.seek(96)
                self.assertEqual(f.read(8), b"measured")
            (base / "bf16.zip.part0002").unlink()
            with self.assertRaisesRegex(ArchiveError, "分卷"):
                catalog(base)

    def test_known_gzip_tar_contains_deflated_zip(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            payload = b"abcdefghijkl"*50000
            data = tar_bytes([("rank0.zip", zip_bytes([("A.pt", payload)]))])
            # Include independently compressed frames and a decoder checkpoint.
            (base / "bf16.tar.gz").write_bytes(gzip.compress(data[:350]) + gzip.compress(data[350:]))
            with patch("deepseek_numeric.archives._CHECKPOINT", 256):
                for members in (catalog(base), iter(stream_groups(base)[0])):
                    for m in members:
                        with m.open() as f:
                            f.seek(483298)
                            self.assertEqual(f.read(12), payload[483298:483310])
                            f.seek(1028)
                            self.assertEqual(f.read(65536), payload[1028:1028+65536])

    @unittest.skipIf(zstandard is None, "zstandard required to create fixture")
    def test_split_zstd_tar_linear_and_checked(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as spool:
            base = Path(tmp)
            z = zip_bytes([("layer_00/activation.pt", b"tensor"), ("layer_00/meta.json", b"{}")])
            raw = tar_bytes([("step_1/A.pt", b"x"*40), ("rank0.zip", z), ("meta.json", b"{}")])
            c = zstandard.ZstdCompressor(write_checksum=True)
            blob = c.compress(raw[:700]) + c.compress(raw[700:])
            write_parts(base, "bf16.tar.zst", blob)
            [g] = stream_groups(base, work_dir=spool)
            self.assertEqual(g.name, "bf16.tar.zst")
            records = []
            for entry in g:
                with entry.open() as f:
                    records.append((entry.name, f.read(), entry.fingerprint))
            self.assertEqual([r[1] for r in records], [b"x"*40,b"tensor",b"{}",b"{}"])
            [h] = stream_groups(base, work_dir=spool, headers_only=True)
            it = iter(h)
            first = next(it)
            with self.assertRaisesRegex(RuntimeError, "headers_only"):
                first.open()
            self.assertEqual(list(Path(spool).iterdir()), [])
            self.assertEqual([first.fingerprint] + [m.fingerprint for m in it], [r[2] for r in records])
            with self.assertRaisesRegex(RuntimeError, "失效"):
                first.open()
            self.assertEqual(list(Path(spool).iterdir()), [])
            [g] = stream_groups(base, work_dir=spool, path_filter=lambda n: n.endswith("meta.json"))
            self.assertEqual([e.name for e in g], [r[0] for r in records if r[0].endswith("meta.json")])
            last = sorted(base.iterdir())[-1]
            last.write_bytes(last.read_bytes()[:-1])
            with self.assertRaisesRegex(ArchiveError, "中断"):
                list(stream_groups(base)[0])


if __name__ == "__main__":
    unittest.main()
