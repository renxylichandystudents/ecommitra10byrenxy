"""Unggahan yang hanya memuat sebagian bulan tidak boleh mengosongkan bulan itu (kasus November 8 Des 2026)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import src.library as lib
from src.core.schemas import SOURCE_SPECS, canonicalize_frame
from src.ingest import clean_order_frame

COLUMNS = ["No. Pesanan", "Waktu Pesanan Dibuat", "Nomor Referensi SKU", "Variasi", "Nama Produk", "Jumlah",
           "Harga Setelah Diskon", "Status Pesanan"]


def _frame(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=COLUMNS)


def _month(prefix: str, day_from: int, day_to: int, status: str = "Selesai") -> list[tuple]:
    return [(f"INV-{prefix}-{d}", f"{prefix}-{d:02d} 10:00", f"SKU-{d % 3}", "", f"Produk {d % 3}", 2, 50000, status)
            for d in range(day_from, day_to + 1)]


class MergeMonthTest(unittest.TestCase):
    def setUp(self):
        self._dir, self._catalog = lib.LIBRARY_DIR, lib.CATALOG_PATH
        self.tmp = tempfile.TemporaryDirectory()
        lib.configure_root(Path(self.tmp.name))

    def tearDown(self):
        lib.LIBRARY_DIR, lib.CATALOG_PATH = self._dir, self._catalog
        self.tmp.cleanup()

    def _upload(self, frame: pd.DataFrame, name: str = "sales.xlsx"):
        return lib.store_upload(frame, clean_order_frame(frame), [name])

    def _orders(self, key: str) -> int:
        return lib._order_count(lib._load_bundle(key)["source"])

    def test_partial_file_keeps_rest_of_month(self):
        self._upload(_frame(_month("2026-11", 1, 30)))
        self.assertEqual(self._orders("2026-11"), 30)
        # File berikutnya hanya membawa 2 pesanan November (statusnya berubah) + Desember.
        partial = _frame([r[:7] + ("Batal",) for r in _month("2026-11", 29, 30)] + _month("2026-12", 1, 5))
        keys, notes = self._upload(partial)
        self.assertEqual(keys, ["2026-11", "2026-12"])
        self.assertEqual(self._orders("2026-11"), 30)
        self.assertIn("tetap disimpan", notes[0])
        source = lib._load_bundle("2026-11")["source"]
        status = source.set_index("No. Pesanan")["Status Pesanan"]
        self.assertEqual(status["INV-2026-11-30"], "Batal")  # baris yang sama memakai status terbaru
        self.assertEqual(status["INV-2026-11-1"], "Selesai")
        orders = lib._load_bundle("2026-11")["orders"]
        self.assertEqual(orders["order_id"].nunique(), 30)
        self.assertEqual(self._orders("2026-12"), 5)

    def test_cumulative_upload_grows_without_duplicates(self):
        self._upload(_frame(_month("2026-12", 1, 3)))
        self._upload(_frame(_month("2026-12", 1, 8)))
        source = lib._load_bundle("2026-12")["source"]
        self.assertEqual(len(source), 8)
        self.assertEqual(self._orders("2026-12"), 8)

    def test_same_file_twice_no_change(self):
        frame = _frame(_month("2026-10", 1, 10))
        self._upload(frame)
        _keys, notes = self._upload(frame)
        self.assertIn("Tidak ada perubahan", notes[0])

    def test_repair_from_archive(self):
        full = _frame(_month("2026-11", 1, 30))
        self._upload(full)
        # Simulasi kerusakan lama: bulan diganti 1 pesanan.
        broken = _frame(_month("2026-11", 30, 30))
        lib._write_month(lib._read_catalog(), "2026-11", broken, clean_order_frame(broken), ["x"], "now")
        catalog = lib._read_catalog()
        lib._write_month(catalog, "2026-11", broken, clean_order_frame(broken), ["x"], "now")
        lib._write_catalog(catalog)
        self.assertEqual(self._orders("2026-11"), 1)
        archive, _ = canonicalize_frame(full, SOURCE_SPECS["transactions"])
        archive["_submitted_at"] = "2026-12-01"
        archive["_source_key"] = "transactions"
        gaps = lib.archive_gaps(archive)
        self.assertEqual([g["key"] for g in gaps], ["2026-11"])
        self.assertEqual(gaps[0]["archive_orders"], 30)
        notes = lib.repair_from_archive(archive)
        self.assertIn("dipulihkan dari arsip", notes[0])
        self.assertEqual(self._orders("2026-11"), 30)
        source = lib._load_bundle("2026-11")["source"]
        self.assertNotIn("_submitted_at", source.columns)
        self.assertNotIn("order_id", source.columns)
        self.assertEqual(lib.archive_gaps(archive), [])


if __name__ == "__main__":
    unittest.main()
