"""Katalog library menyimpan tanggal pesanan terakhir tanpa membuka pickle."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import src.library as lib


class CatalogOrderUntilTest(unittest.TestCase):
    def setUp(self):
        self._dir = lib.LIBRARY_DIR
        self._catalog = lib.CATALOG_PATH
        self.tmp = tempfile.TemporaryDirectory()
        lib.configure_root(Path(self.tmp.name))

    def tearDown(self):
        lib.LIBRARY_DIR = self._dir
        lib.CATALOG_PATH = self._catalog
        self.tmp.cleanup()

    def _write(self, months: dict) -> None:
        lib.LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
        lib.CATALOG_PATH.write_text(json.dumps({"months": months, "history": []}), encoding="utf-8")

    def test_latest_month_only(self):
        self._write({
            "2026-10": {"order_until": "2026-10-31"},
            "2026-11": {"label": "November"},
        })
        self.assertIsNone(lib.catalog_order_until("2026-11"))
        self.assertEqual(lib.catalog_order_until(), date(2026, 10, 31))
        lib.remember_order_until("2026-11", date(2026, 11, 20))
        self.assertEqual(lib.catalog_order_until("2026-11"), date(2026, 11, 20))
        self.assertEqual(lib.catalog_order_until(), date(2026, 11, 20))
        lib.remember_order_until("2026-11", date(2026, 11, 20))
        stored = json.loads(lib.CATALOG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(stored["months"]["2026-11"]["order_until"], "2026-11-20")
