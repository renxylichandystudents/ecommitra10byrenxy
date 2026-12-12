import pandas as pd

from src.core.sales_plan import build_plan, decide, pattern_frame


def _facts(**overrides):
    base = {
        "status_stok": "Aman",
        "di_bawah_ss": False,
        "stok": 20,
        "kekurangan": 0,
        "prediksi_qty": 8,
        "dilihat": 0,
        "klik": 0,
        "ctr_pct": float("nan"),
        "konversi_pct": float("nan"),
        "roas": float("nan"),
        "biaya_iklan": 0,
        "hari_cukup": 40,
        "productivity_label": "",
        "borongan": False,
        "porsi_borongan": 0,
        "max_order": 1,
        "porsi_kembar": 0,
        "adi": 40,
        "cv2": 0.2,
    }
    base.update(overrides)
    return base


def test_empty_stock_holds_ads_even_when_roas_is_high():
    choice = decide(_facts(status_stok="Kosong", kekurangan=12, roas=12, biaya_iklan=1000))
    assert choice["tindakan"] == "Restock, tahan iklan"
    assert "Tahan iklan" in choice["alasan"]


def test_bulk_order_does_not_raise_stock_when_cover_is_safe():
    choice = decide(_facts(borongan=True, porsi_borongan=0.6, max_order=9))
    assert choice["pola"] == "Borongan"
    assert choice["tindakan"] == "Jangan naikkan stok"


def test_bulk_and_empty_stock_restocks_without_following_the_one_order():
    choice = decide(_facts(status_stok="Kurang", kekurangan=4, borongan=True, max_order=20, prediksi_qty=6))
    assert choice["tindakan"] == "Restock, tahan iklan"
    assert "bukan satu pesanan borongan" in choice["alasan"]


def test_low_ctr_fixes_listing_before_ads():
    choice = decide(_facts(dilihat=2500, klik=10, ctr_pct=0.4, roas=9, biaya_iklan=500))
    assert choice["tindakan"] == "Perbaiki nama dan deskripsi"
    assert choice["lever"] == "Listing"


def test_slow_stock_goes_to_flash_not_restock():
    choice = decide(_facts(productivity_label="Dead Stock", stok=30, status_stok="Aman"))
    assert choice["tindakan"] == "Flash sale atau exposure"


def test_twin_dates_prepare_stock_before_the_campaign():
    choice = decide(_facts(porsi_kembar=0.4, adi=20, cv2=0.8))
    assert choice["pola"] == "Lonjakan kampanye"
    assert choice["tindakan"] == "Siapkan stok sebelum kampanye"


def test_safe_stock_and_strong_roas_raises_ads():
    choice = decide(_facts(roas=9, biaya_iklan=1000, adi=2, cv2=0.1))
    assert choice["tindakan"] == "Naikkan iklan"


def test_intermittent_without_a_lever_keeps_the_forecast_as_stock():
    choice = decide(_facts())
    assert choice["pola"] == "Jarang"
    assert choice["tindakan"] == "Siapkan stok sesuai prediksi"
    assert "bukan janji laku besok" in choice["alasan"]


def test_pattern_frame_separates_one_bulk_order_from_a_twin_date_rush():
    orders = pd.DataFrame(
        {
            "item_key": ["bulk", "bulk", "twin", "twin", "twin", "twin"],
            "order_id": ["b1", "b2", "t1", "t2", "t3", "t4"],
            "order_time": [
                "2026-12-12",
                "2026-06-02",
                "2026-11-11",
                "2026-11-11",
                "2026-12-12",
                "2026-06-04",
            ],
            "qty": [12, 2, 1, 1, 2, 1],
            "status": ["Selesai"] * 6,
        }
    )
    frame = pattern_frame(orders).set_index("item_key")
    assert bool(frame.loc["bulk", "borongan"])
    assert not bool(frame.loc["twin", "borongan"])
    assert frame.loc["twin", "porsi_kembar"] >= 0.25


def test_plan_sorts_stockouts_ahead_of_watch_items():
    table = pd.DataFrame(
        [
            {"item_key": "a", "sku": "a", "product_name": "Aman", "m_status": "Aman", "m_qty": 4, "m_sales": 100, "stok": 10, "m_butuh": 8, "di_bawah_ss": False},
            {"item_key": "k", "sku": "k", "product_name": "Kosong", "m_status": "Kosong", "m_qty": 4, "m_sales": 50, "stok": 0, "m_butuh": 6, "di_bawah_ss": True},
        ]
    )
    plan = build_plan(table, orders=None)
    assert plan.iloc[0]["Tindakan"] == "Restock, tahan iklan"
    assert plan.iloc[0]["SKU"] == "k"
