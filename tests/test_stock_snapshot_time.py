"""Riwayat stok: semua unggahan terbaca walau format waktu submit berbeda-beda."""

from __future__ import annotations

import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from src.core.inventory import stock_zero_duration
from src.core.storage import LocalDataStore, _now, normalize_submitted, parse_submitted


class SubmittedTimeTest(unittest.TestCase):
    def test_mixed_formats_all_parsed(self):
        stamps = pd.Series(["2026-11-14T10:00:00+07:00", "2026-11-20 08:00:00", "2026-12-09T07:35:00+00:00",
                            "2026-12-08T07:35:12.123456+00:00"])
        parsed = parse_submitted(stamps)
        self.assertFalse(parsed.isna().any())
        self.assertEqual(parsed.iloc[2], pd.Timestamp("2026-12-09 14:35:00"))

    def test_now_is_wib(self):
        self.assertTrue(_now().endswith("+07:00"))

    def test_text_order_matches_time_after_normalize(self):
        frame = pd.DataFrame({"_submitted_at": ["2026-12-09T14:00:00+07:00", "2026-12-09T08:30:00+00:00"]})
        out = normalize_submitted(frame)
        self.assertEqual(out["_submitted_at"].max(), "2026-12-09T15:30:00+07:00")

    def test_zero_since_uses_first_zero_upload(self):
        rows = []
        stamps = ["2026-12-01T08:00:00+07:00", "2026-12-02 01:00:00", "2026-12-03T01:00:00.5+00:00",
                  "2026-12-04T08:00:00+07:00", "2026-12-05T01:00:00+00:00"]
        stocks = [5, 0, 0, 0, 0]
        for stamp, stock in zip(stamps, stocks):
            rows.append({"sku": "200019988", "stock_dc_cikupa": stock, "_submitted_at": stamp})
            rows.append({"sku": "200019988", "stock_dc_cikupa": 0, "_submitted_at": stamp})  # baris ganda listing lain
        out = stock_zero_duration(pd.DataFrame(rows), today=date(2026, 12, 9))
        self.assertEqual(out.iloc[0]["zero_since"], date(2026, 12, 2))
        self.assertEqual(int(out.iloc[0]["lama_kosong_hari"]), 7)
        self.assertFalse(bool(out.iloc[0]["kosong_sejak_awal"]))

    def test_store_keeps_every_stock_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalDataStore(Path(tmp))
            for day, stock in ((1, 5), (2, 0), (3, 0)):
                frame = pd.DataFrame({"SKU": ["200019988"], "Stok": [stock], "Kode Produk": ["P1"]})
                store.submit_source("stock", frame, submitted_at=f"2026-12-0{day}T08:00:00+07:00")
            saved = store.read_source("stock")
            self.assertEqual(saved["_submitted_at"].nunique(), 3)


if __name__ == "__main__":
    unittest.main()
