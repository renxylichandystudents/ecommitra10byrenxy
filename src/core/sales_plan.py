"""Satu tindakan sales per SKU dari prediksi, stok, pola permintaan, dan iklan yang sudah ada.

Tidak menghitung ulang prediksi atau safety stock. Prediksi tetap angka penyiapan stok.
Pola memisahkan pesanan borongan dari lonjakan tanggal kembar, lalu memilih satu tuas.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.model_history import ADI_CUT, CV2_CUT

BULK_MIN_QTY = 3
BULK_SHARE = 0.30
TWIN_SHARE = 0.25

# Urutan kerja: yang menahan sales dikerjakan lebih dulu.
RANK = {
    "Restock, tahan iklan": 1,
    "Lengkapi data stok": 2,
    "Perbaiki nama dan deskripsi": 3,
    "Lengkapi deskripsi": 4,
    "Jangan naikkan stok": 5,
    "Siapkan stok sebelum kampanye": 6,
    "Iklan hanya di tanggal kampanye": 7,
    "Turunkan iklan": 8,
    "Flash sale atau exposure": 9,
    "Naikkan iklan": 10,
    "Siapkan stok sesuai prediksi": 11,
    "Pantau": 12,
}


def _num(value, default=np.nan) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _unit(value) -> str:
    number = _num(value)
    if not np.isfinite(number):
        return "—"
    return f"{int(round(number)):,}".replace(",", ".")


def _pct(value) -> str:
    number = _num(value)
    if not np.isfinite(number):
        return "—"
    return f"{number:.1f}%".replace(".", ",")


def _roas(value) -> str:
    number = _num(value)
    if not np.isfinite(number):
        return "—"
    return f"{number:.1f}".replace(".", ",")


def pola_label(adi: float, cv2: float, *, borongan: bool, porsi_kembar: float) -> str:
    """Label pola untuk manajer. Borongan dan tanggal kembar mengalahkan kelas Syntetos–Boylan."""
    if borongan:
        return "Borongan"
    if _num(porsi_kembar, 0.0) >= TWIN_SHARE:
        return "Lonjakan kampanye"
    if not np.isfinite(_num(adi)):
        return "Belum ada riwayat"
    cv = 0.0 if not np.isfinite(_num(cv2)) else float(cv2)
    adi_n = float(adi)
    if adi_n < ADI_CUT and cv < CV2_CUT:
        return "Halus"
    if adi_n < ADI_CUT:
        return "Tidak menentu"
    if cv < CV2_CUT:
        return "Jarang"
    return "Lumpy"


def pattern_frame(orders: pd.DataFrame | None) -> pd.DataFrame:
    """ADI, CV², borongan, dan porsi qty di tanggal kembar per SKU. Pesanan batal tidak dihitung."""
    columns = ["item_key", "adi", "cv2", "borongan", "porsi_borongan", "max_order", "porsi_kembar"]
    if orders is None or orders.empty or not {"item_key", "qty", "order_time"} <= set(orders.columns):
        return pd.DataFrame(columns=columns)
    work = orders
    if "status" in work.columns:
        from src.ingest import cancelled_status_mask

        work = work.loc[~cancelled_status_mask(work["status"]).to_numpy(dtype=bool)]
    qty = pd.to_numeric(work["qty"], errors="coerce")
    times = pd.to_datetime(work["order_time"], errors="coerce")
    work = work.loc[qty.gt(0) & times.notna()].copy()
    if work.empty:
        return pd.DataFrame(columns=columns)
    work["qty"] = pd.to_numeric(work["qty"], errors="coerce")
    work["item_key"] = work["item_key"].astype(str)
    work["day"] = times.loc[work.index].dt.normalize()
    span = max(int((work["day"].max() - work["day"].min()).days) + 1, 1)
    daily = work.groupby(["item_key", "day"], as_index=False)["qty"].sum()
    grouped = daily.groupby("item_key")["qty"]
    out = pd.DataFrame({"hari_laku": grouped.size(), "mean": grouped.mean(), "std": grouped.std(ddof=0), "qty": grouped.sum()})
    out["adi"] = span / out["hari_laku"]
    out["cv2"] = (out["std"] / out["mean"]) ** 2
    order_id = work["order_id"].astype(str) if "order_id" in work.columns else work.index.astype(str)
    per_order = work.assign(_oid=order_id).groupby(["item_key", "_oid"])["qty"].sum()
    maximum = per_order.groupby("item_key").max()
    out["max_order"] = maximum
    out["porsi_borongan"] = maximum / out["qty"]
    out["borongan"] = (out["max_order"] >= BULK_MIN_QTY) & (out["porsi_borongan"] >= BULK_SHARE)
    stamps = work["day"]
    twin = stamps.dt.day.eq(stamps.dt.month)
    twin_qty = work.loc[twin.to_numpy()].groupby("item_key")["qty"].sum()
    out["porsi_kembar"] = twin_qty.reindex(out.index).fillna(0.0) / out["qty"]
    return out.reset_index()


def decide(facts: dict) -> dict:
    """Satu tindakan. Fakta stok dan iklan memakai definisi yang sama dengan sistem pakar."""
    status = str(facts.get("status_stok") or "").split(" · ")[0].replace("Tipis", "Kurang")
    below = bool(facts.get("di_bawah_ss"))
    stock = _num(facts.get("stok"))
    gap = _num(facts.get("kekurangan"))
    views = _num(facts.get("dilihat"), 0.0)
    clicks = _num(facts.get("klik"), 0.0)
    ctr = _num(facts.get("ctr_pct"))
    conversion = _num(facts.get("konversi_pct"))
    roas = _num(facts.get("roas"))
    ad_cost = _num(facts.get("biaya_iklan"), 0.0)
    cover = _num(facts.get("hari_cukup"))
    productivity = str(facts.get("productivity_label") or "")
    borongan = bool(facts.get("borongan"))
    bulk_share = _num(facts.get("porsi_borongan"), 0.0)
    max_order = _num(facts.get("max_order"), 0.0)
    twin_share = _num(facts.get("porsi_kembar"), 0.0)
    adi = _num(facts.get("adi"))
    cv2 = _num(facts.get("cv2"))
    pred = _num(facts.get("prediksi_qty"))
    pola = pola_label(adi, cv2, borongan=borongan, porsi_kembar=twin_share)

    def pack(tindakan: str, lever: str, alasan: str) -> dict:
        return {"pola": pola, "tindakan": tindakan, "lever": lever, "alasan": alasan, "urutan": RANK[tindakan]}

    if status == "Tanpa data stok":
        return pack("Lengkapi data stok", "Stok", "Angka stok Site 10037 belum ada, jadi iklan dan flash sale ditahan sampai stok terunggah.")
    if status in {"Kosong", "Kurang"} or below:
        if borongan:
            return pack(
                "Restock, tahan iklan",
                "Stok",
                f"Stok {status.lower()}. Kebutuhan mengikuti prediksi {_unit(pred)} unit bulan ini, bukan satu pesanan borongan {_unit(max_order)} unit. "
                "Tahan iklan dan flash sale sampai stok masuk.",
            )
        return pack(
            "Restock, tahan iklan",
            "Stok",
            f"Stok {status.lower()}: kurang {_unit(gap)} unit dari prediksi ditambah safety stock. Tahan iklan dan flash sale sampai stok masuk.",
        )
    if productivity in {"Slow-Moving", "Dead Stock"} and np.isfinite(stock) and stock > 0:
        return pack(
            "Flash sale atau exposure",
            "Flash sale",
            f"Produk {productivity.lower()} dengan stok {_unit(stock)} unit. Jadwalkan flash sale atau exposure. Jangan restock.",
        )
    if views > 1000 and np.isfinite(ctr) and ctr < 1:
        return pack(
            "Perbaiki nama dan deskripsi",
            "Listing",
            f"Dilihat {_unit(views)} kali, klik hanya {_pct(ctr)}. Perbaiki nama dan foto dulu. Budget iklan menyusul setelah listing layak.",
        )
    if clicks > 100 and np.isfinite(conversion) and conversion < 2:
        return pack(
            "Lengkapi deskripsi",
            "Listing",
            f"Klik ada tetapi konversi {_pct(conversion)}. Lengkapi deskripsi dan spesifikasi sebelum menaikkan iklan.",
        )
    if borongan:
        return pack(
            "Jangan naikkan stok",
            "Stok",
            f"Satu pesanan mencakup {_pct(bulk_share * 100)} qty ({_unit(max_order)} unit). Itu bukan tren harian. Jangan menaikkan stok dari lonjakan itu.",
        )
    if twin_share >= TWIN_SHARE:
        if status == "Aman" and np.isfinite(roas) and roas >= 8:
            return pack(
                "Iklan hanya di tanggal kampanye",
                "Iklan",
                f"{_pct(twin_share * 100)} qty jatuh di tanggal kembar. Stok aman dan ROAS {_roas(roas)}. Iklan dan flash sale hanya di tanggal itu.",
            )
        return pack(
            "Siapkan stok sebelum kampanye",
            "Stok",
            f"{_pct(twin_share * 100)} qty jatuh di tanggal kembar, termasuk 12.12. Siapkan stok sebelum tanggal itu. Hari sepi di luar kampanye bukan berarti permintaan hilang.",
        )
    if status == "Aman" and np.isfinite(roas) and roas >= 8:
        cover_text = f" Stok cukup sekitar {_unit(cover)} hari." if np.isfinite(cover) else ""
        return pack("Naikkan iklan", "Iklan", f"ROAS {_roas(roas)} dan stok aman.{cover_text} Naikkan budget bertahap selama stok masih cukup.")
    if np.isfinite(roas) and roas < 3 and ad_cost > 0:
        return pack("Turunkan iklan", "Iklan", f"ROAS {_roas(roas)} di bawah 3. Turunkan iklan dan alihkan budget ke SKU yang stoknya aman dan ROAS-nya layak.")
    if pola in {"Jarang", "Lumpy", "Tidak menentu"}:
        jarak = f" Sekali laku tiap {_unit(adi)} hari." if np.isfinite(adi) else ""
        return pack(
            "Siapkan stok sesuai prediksi",
            "Stok",
            f"Pola {pola.lower()}.{jarak} Prediksi bulan ini {_unit(pred)} unit adalah angka stok, bukan janji laku besok. Iklan hanya bila stok aman dan ROAS layak.",
        )
    return pack("Pantau", "Pantau", "Tidak ada tuas yang mendesak. Pertahankan stok sesuai prediksi dan cek lagi setelah unggahan berikutnya.")


def _row_facts(row: pd.Series, pattern: pd.Series | None) -> dict:
    status = str(row.get("m_status", "") or "")
    stock = _num(row.get("stok"))
    need = _num(row.get("m_butuh"))
    gap = need - stock if np.isfinite(need) and np.isfinite(stock) else np.nan
    views = _num(row.get("dilihat"), 0.0)
    clicks = _num(row.get("klik"), 0.0)
    cost = _num(row.get("biaya_iklan"), 0.0)
    ad_sales = _num(row.get("omzet_iklan"), 0.0)
    sold = _num(row.get("terjual_iklan"), 0.0)
    name = str(row.get("product_name") or row.get("item_label") or row.get("sku") or "")
    facts = {
        "produk": name,
        "sku": str(row.get("sku") or ""),
        "status_stok": status,
        "di_bawah_ss": bool(row.get("di_bawah_ss", False)),
        "stok": stock,
        "kekurangan": max(gap, 0.0) if np.isfinite(gap) else np.nan,
        "prediksi_qty": _num(row.get("m_qty")),
        "prediksi_sales": _num(row.get("m_sales")),
        "dilihat": views,
        "klik": clicks,
        "ctr_pct": clicks / views * 100 if views > 0 else np.nan,
        "konversi_pct": sold / clicks * 100 if clicks > 0 else np.nan,
        "roas": ad_sales / cost if cost > 0 else np.nan,
        "biaya_iklan": cost,
        "hari_cukup": _num(row.get("hari_cukup")),
        "productivity_label": row.get("productivity_label", ""),
    }
    if pattern is not None:
        facts.update(
            {
                "adi": pattern.get("adi", np.nan),
                "cv2": pattern.get("cv2", np.nan),
                "borongan": bool(pattern.get("borongan", False)),
                "porsi_borongan": pattern.get("porsi_borongan", 0.0),
                "max_order": pattern.get("max_order", 0.0),
                "porsi_kembar": pattern.get("porsi_kembar", 0.0),
            }
        )
    return facts


def build_plan(table: pd.DataFrame | None, orders: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tabel rencana sales, diurutkan dari tindakan yang paling menahan penjualan."""
    columns = ["item_key", "SKU", "Produk", "Pola", "Prediksi bulan", "Prediksi sales", "Status stok", "Tindakan", "Tuas", "Alasan", "urutan"]
    if table is None or table.empty:
        return pd.DataFrame(columns=columns)
    patterns = pattern_frame(orders).set_index("item_key") if orders is not None else pd.DataFrame()
    rows = []
    for idx, row in table.iterrows():
        key = str(row.get("item_key", idx))
        pattern = patterns.loc[key] if key in patterns.index else None
        choice = decide(_row_facts(row, pattern))
        rows.append(
            {
                "item_key": key,
                "SKU": str(row.get("sku") or ""),
                "Produk": str(row.get("product_name") or row.get("item_label") or row.get("sku") or ""),
                "Pola": choice["pola"],
                "Prediksi bulan": _num(row.get("m_qty")),
                "Prediksi sales": _num(row.get("m_sales")),
                "Status stok": str(row.get("m_status") or "").split(" · ")[0],
                "Tindakan": choice["tindakan"],
                "Tuas": choice["lever"],
                "Alasan": choice["alasan"],
                "urutan": choice["urutan"],
            }
        )
    plan = pd.DataFrame(rows, columns=columns)
    if plan.empty:
        return plan
    return plan.sort_values(["urutan", "Prediksi sales", "item_key"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
