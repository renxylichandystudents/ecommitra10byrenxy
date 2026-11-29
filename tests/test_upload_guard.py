"""Unggahan data latih: validasi batch harus memberi pesan jelas (bukan diam)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sqlalchemy import create_engine

import src.core.filevault as fv
from src.core.filevault import FileVault
from src.core.upload_guard import (
    MAX_FILES,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_LABEL,
    check_upload_batch,
    empty_file_names,
    file_byte_size,
    size_text,
)


class _FakeUpload:
    def __init__(self, name: str, data: bytes, size: int | None = None) -> None:
        self.name = name
        self._data = data
        self.size = len(data) if size is None else size

    def getvalue(self) -> bytes:
        return self._data


class UploadGuardTest(unittest.TestCase):
    def test_empty_selection(self):
        ok, message = check_upload_batch([])
        self.assertFalse(ok)
        self.assertIn("Belum ada file", message)

    def test_empty_bytes_detected(self):
        files = [_FakeUpload("kosong.xlsx", b"")]
        self.assertEqual(empty_file_names(files), ["kosong.xlsx"])
        ok, message = check_upload_batch(files)
        self.assertFalse(ok)
        self.assertIn("kosong.xlsx", message)
        self.assertIn("belum selesai", message.lower())

    def test_ready_batch(self):
        files = [_FakeUpload("trx.csv", b"a,b\n1,2\n"), _FakeUpload("trx2.csv", b"a,b\n3,4\n")]
        ok, message = check_upload_batch(files)
        self.assertTrue(ok)
        self.assertIn("2 file siap", message)
        self.assertIn("trx.csv", message)

    def test_too_many_files(self):
        files = [_FakeUpload(f"f{i}.csv", b"x") for i in range(MAX_FILES + 1)]
        ok, message = check_upload_batch(files)
        self.assertFalse(ok)
        self.assertIn(str(MAX_FILES), message)

    def test_over_streamlit_cloud_limit(self):
        # size dinyatakan besar walau getvalue kecil — meniru atribut size Streamlit.
        big = _FakeUpload("besar.xlsx", b"abc", size=MAX_UPLOAD_BYTES + 1)
        self.assertEqual(file_byte_size(big), MAX_UPLOAD_BYTES + 1)
        ok, message = check_upload_batch([big])
        self.assertFalse(ok)
        self.assertIn(MAX_UPLOAD_LABEL, message)

    def test_size_text_indonesia(self):
        self.assertIn("KB", size_text(2048))

    def test_filled_size_does_not_read_file_bytes(self):
        class _NoRead:
            name = "sales.xlsx"
            size = 4096

            def getvalue(self):
                raise AssertionError("cek pilih-file tidak boleh menyalin isi")

        ok, message = check_upload_batch([_NoRead()])
        self.assertTrue(ok)
        self.assertIn("sales.xlsx", message)
        self.assertEqual(empty_file_names([_NoRead()]), [])

    def test_limit_matches_streamlit_config_note(self):
        # Jangan kembali ke 1 GB: Cloud memotong di maxUploadSize=200.
        self.assertEqual(MAX_UPLOAD_BYTES, 200 * 1024 * 1024)


class FileVaultSkipTest(unittest.TestCase):
    def test_push_reports_oversized_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            team = root / "team"
            team.mkdir()
            (team / "besar.parquet").write_bytes(b"data-latih")
            engine = create_engine(f"sqlite:///{root / 'vault.db'}")
            vault = FileVault(engine, {"team": team})
            original = fv.MAX_FILE_BYTES
            try:
                fv.MAX_FILE_BYTES = 4  # lebih kecil dari isi file
                changed = vault.push()
            finally:
                fv.MAX_FILE_BYTES = original
            self.assertEqual(changed, 0)
            self.assertEqual(getattr(vault, "last_skipped_large", None), ["team/besar.parquet"])


if __name__ == "__main__":
    unittest.main()
