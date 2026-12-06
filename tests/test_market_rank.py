"""Papan ranking pasar (Time, Tipe, Sub Kategori) dan sambungannya ke prediksi."""

import io
import unittest

import pandas as pd

from src.core import market_rank as M
from src.core import ranking_kpi as K
from src.core.storage import is_market_board_frame, read_upload_file
from src.core.schemas import SOURCE_SPECS


def _board() -> bytes:
    raw = [
        ["Ranking", "Change of Rank", "Products Name", "Shop Name", "Tipe", "Kategori", "Time", "Sub Kategori", "Sub Kategori 1"],
        [None, 2, "Kloset Duduk One Piece Washdown", "Toko A", "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        [None, None, "Kloset Duduk Soft Close Dual Flush", "Toko B", "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        [3, 1, "Shower Biasa", "Toko C", "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        [None, 4, None, "Toko E", "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        [None, None, "Kloset Duduk Closed Couple", "Toko E", "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        ["My Top3 Products Outside The Top20 Products", None, None, None, None, None, "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        [40, "My Shop", "Kloset Tidy Two Piece [INCLUDE PACKING KAYU]", "Mitra10 Official Store", "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        ["Deleted", None, "Deleted", None, "Sales", "Home & Living", "Januari", "Bathroom", "Toilet Bowls, Seats & Cover"],
        [None, None, "Ariston Water Heater Listrik Anti Bocor 200 Watt", "Ariston Official", "Sales", "Home Appliances", "Februari", "Water Heater", None],
        [None, None, "Modena Pemanas Air Listrik Anti Bocor 200 Watt", "Modena Shop", "Sales", "Home Appliances", "Februari", "Water Heater", None],
        [5, "My Shop", "Heatsafe Pemanas Air Listrik 30 Liter [INCLUDE PACKING KAYU]", "Mitra10 Official Store", "Sales", "Home Appliances", "Februari", "Water Heater", None],
        [80, None, "Kran Tembok Biasa", "Toko Z", "Sales", "Home Appliances", "Februari", "Water Heater", None],
        [1, None, "Kasur Spring", "Toko D", "Units Sold", "Home & Living", "Januari", "-", None],
    ]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as writer:
        pd.DataFrame(raw).to_excel(writer, sheet_name="Lembar1", header=False, index=False)
    return buf.getvalue()


class MarketBoardParseTest(unittest.TestCase):
    def setUp(self):
        self.rows = K.parse_upload(_board(), "papan.xlsx")

    def test_missing_ranks_and_sections(self):
        toilet = self.rows.loc[self.rows["kategori"] == "Toilet Bowls, Seats & Cover"].sort_values("rank")
        self.assertEqual(toilet["rank"].tolist(), [1, 2, 3, 4, 40])
        self.assertEqual(toilet["product"].iloc[0], "Kloset Duduk One Piece Washdown")
        self.assertEqual(toilet["product"].iloc[3], "Kloset Duduk Closed Couple")
        mine = toilet.loc[toilet["ours"]]
        self.assertEqual(mine["rank"].tolist(), [40])
        self.assertEqual(mine["product"].iloc[0], "Kloset Tidy Two Piece [INCLUDE PACKING KAYU]")
        # Blok My Top3 tidak menandai daftar bulan berikutnya sebagai toko sendiri.
        heater = self.rows.loc[self.rows["kategori"] == "Water Heater"]
        self.assertEqual(heater.loc[heater["shop"] == "Ariston Official", "ours"].iloc[0], False)
        self.assertEqual(int(heater.loc[heater["ours"], "rank"].iloc[0]), 5)
        self.assertEqual(heater["grup"].iloc[0], K.EL)
        self.assertEqual(toilet["grup"].iloc[0], K.HL)
        self.assertEqual(set(self.rows["dasar"]), {"Sales", "Qty"})
        self.assertEqual(K.parse_period(toilet["periode"].iloc[0]), K.parse_period("Januari"))
        self.assertNotIn("Deleted", set(self.rows["product"]))
        self.assertGreaterEqual(self.rows["daftar"].nunique(), 3)

    def test_competitor_menu_does_not_collapse_market_board(self):
        frame = read_upload_file(_board(), "papan.xlsx", SOURCE_SPECS["competitors"])
        self.assertTrue(is_market_board_frame(frame))
        self.assertIn("Products Name", frame.columns)
        self.assertIn("Time", frame.columns)


class MarketInsightTest(unittest.TestCase):
    def setUp(self):
        self.rows = K.parse_upload(_board(), "papan.xlsx")
        # Samakan periode dengan id bulan agar tab tren membaca tahun berjalan.
        self.rows["periode"] = self.rows["periode"].map(K.parse_period)

    def test_board_seo_and_forecast(self):
        board = M.mitra_board(self.rows, dasar="Sales")
        feb = board.loc[board["Kategori"] == "Water Heater"].iloc[0]
        self.assertEqual(int(feb["Peringkat Mitra"]), 5)
        self.assertIn("Ariston", feb["Toko peringkat 1"])
        seo = M.seo_suggestions(self.rows, dasar="Sales")
        heat = seo.loc[seo["Produk"].str.startswith("Heatsafe")].iloc[0]
        self.assertIn("anti bocor", heat["Kata kunci yang belum ada"])
        self.assertIn("Anti Bocor", heat["Usulan judul"])
        self.assertIn("[INCLUDE PACKING KAYU]", heat["Usulan judul"])
        catalog = pd.DataFrame([
            {"nama": "Kran Tembok Biasa", "sku": "A", "qty_bulan": 4, "omzet_bulan": 400_000},
            {"nama": "Ariston Water Heater Listrik Anti Bocor 200 Watt", "sku": "B", "qty_bulan": 20, "omzet_bulan": 2_000_000},
            {"nama": "Cat Tembok Interior", "sku": "C", "qty_bulan": 1, "omzet_bulan": 50_000},
        ])
        joined = M.join_forecast(self.rows, catalog, dasar="Sales").set_index("SKU")
        self.assertEqual(joined.loc["A", "Status"], M.TERTINGGAL)
        self.assertEqual(int(joined.loc["A", "Peringkat pasar"]), 80)
        self.assertEqual(joined.loc["B", "Status"], M.SEJALAN)
        self.assertEqual(joined.loc["C", "Status"], M.TAK_TERLIHAT)
        self.assertEqual(M.latest_month(self.rows), K.parse_period("Februari"))


if __name__ == "__main__":
    unittest.main()
