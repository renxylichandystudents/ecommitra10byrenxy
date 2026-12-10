import unittest

import pandas as pd

from src.core import instant as I
from src.core import order_ops as O
from tests.test_instant import RAW

EXTRA = {
    "A1": ("Online Payment", "1300 gr", "2026-10-05 10:30"),
    "A2": ("QRIS", "2600 gr", "2026-10-06 23:59"),
    "A3": ("Online Payment", "1300 gr", "2026-10-06 23:59"),
    "B1": ("QRIS", "60500 gr", "2026-10-07 23:59"),
    "B2": ("Online Payment", "25000 gr", "2026-10-07 23:59"),
}


class OrderOpsTest(unittest.TestCase):
    def setUp(self):
        raw = RAW.copy()
        raw["Metode Pembayaran"] = raw["No. Pesanan"].map(lambda o: EXTRA[o][0])
        raw["Total Berat"] = raw["No. Pesanan"].map(lambda o: EXTRA[o][1])
        raw["Pesanan Harus Dikirimkan Sebelum (Menghindari keterlambatan)"] = raw["No. Pesanan"].map(lambda o: EXTRA[o][2])
        self.orders = I.order_frame(I.instant_lines(raw))

    def test_payment_cancel_rates(self):
        pay = O.payment_table(self.orders).set_index("Metode pembayaran")
        self.assertEqual(pay.loc["Online Payment", "Invoice"], 3)
        self.assertAlmostEqual(pay.loc["Online Payment", "% batal"], 200 / 3)
        self.assertAlmostEqual(pay.loc["Online Payment", "% batal belum bayar"], 100 / 3)
        self.assertEqual(pay.loc["QRIS", "% batal"], 0)

    def test_weight_bins(self):
        weight = O.weight_table(self.orders).set_index("Berat paket")
        self.assertEqual(weight.loc["< 5 kg", "Invoice"], 3)
        self.assertEqual(weight.loc["20–50 kg", "% batal"], 100)
        self.assertEqual(weight.loc["50–100 kg", "Lewat kargo (%)"], 100)

    def test_late_shipping_ignores_cancelled(self):
        ship = O.shipping_summary(self.orders)
        self.assertEqual(ship["dinilai"], 3)
        self.assertEqual(ship["terlambat"], 1)
        self.assertAlmostEqual(ship["median_jam"], 0.5833, places=3)
        self.assertEqual(int(O.late_by(self.orders, "layanan").set_index("Layanan").loc["Instant", "Terlambat"]), 1)


    def test_late_by_month_sums_to_total(self):
        lo, hi = self.orders["day"].min().date(), self.orders["day"].max().date()
        monthly = O.late_by_month(self.orders, lo, hi)
        ship = O.shipping_summary(self.orders)
        self.assertEqual(int(monthly["Pesanan dinilai"].sum()), ship["dinilai"])
        self.assertEqual(int(monthly["Terlambat"].sum()), ship["terlambat"])

    def test_late_by_month_splits_calendar_months(self):
        orders = self.orders.copy()
        shift = pd.Timedelta(days=31)
        moved = orders["order_id"] == orders["order_id"].iloc[0]
        for col in ("day", "order_time", "ship_time", "ship_deadline"):
            orders.loc[moved, col] = orders.loc[moved, col] + shift
        lo, hi = orders["day"].min().date(), orders["day"].max().date()
        monthly = O.late_by_month(orders, lo, hi)
        self.assertEqual(list(monthly["Kunci"]), [str(p) for p in pd.period_range(lo, hi, freq="M")])
        self.assertEqual(int(monthly["Pesanan dinilai"].sum()), O.shipping_summary(orders)["dinilai"])
        long = O.late_service_month(orders, lo, hi)
        pivot = O.late_pivot(long, monthly, "Terlambat").set_index("Layanan")
        self.assertEqual(int(pivot.loc["Total", "Total periode"]), int(monthly["Terlambat"].sum()))


if __name__ == "__main__":
    unittest.main()
