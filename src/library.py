from __future__ import annotations

import json
import zlib
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.activity import ledger_from_raw
from src.core.metrics import order_metrics
from src.ingest import _clean_token, _parse_datetime, map_columns, order_revenue
from src.utils.format import tanggal

LIBRARY_DIR = Path(__file__).resolve().parents[1] / "uploads" / "library"
CATALOG_PATH = LIBRARY_DIR / "catalog.json"


def configure_root(root: Path) -> None:
    """Arahkan penyimpanan bulanan ke folder pengguna (dipakai saat deploy publik)."""
    global LIBRARY_DIR, CATALOG_PATH
    LIBRARY_DIR = Path(root) / "library"
    CATALOG_PATH = LIBRARY_DIR / "catalog.json"

ID_MONTHS = (
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
)


def month_label(key: str) -> str:
    if key == "tanpa-bulan":
        return "Tanpa bulan"
    year, month = key.split("-", 1)
    try:
        name = ID_MONTHS[int(month) - 1]
    except (ValueError, IndexError):
        return key
    return f"{name} {year}"


def year_of(key: str) -> str:
    return key.split("-", 1)[0] if key[:4].isdigit() else "Lainnya"


def _read_catalog() -> dict:
    if not CATALOG_PATH.exists():
        return {"months": {}, "history": []}
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"months": {}, "history": []}
    data.setdefault("months", {})
    data.setdefault("history", [])
    return data


def _write_catalog(catalog: dict) -> None:
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")


def bundle_stamp(keys: list[str]) -> tuple[float, ...]:
    """Waktu ubah file bulan. Dipakai agar cache ikut berubah saat data diganti."""
    stamps: list[float] = []
    for key in keys:
        path = LIBRARY_DIR / f"{key}.pkl"
        try:
            stamps.append(path.stat().st_mtime)
        except OSError:
            stamps.append(0.0)
    try:
        stamps.append(CATALOG_PATH.stat().st_mtime)
    except OSError:
        stamps.append(0.0)
    # Cache Streamlit dipakai bersama semua pengunjung; folder pengguna ikut jadi kunci.
    stamps.append(float(zlib.crc32(str(LIBRARY_DIR).encode("utf-8"))))
    return tuple(stamps)


def catalog_order_until(key: str | None = None) -> date | None:
    """Tanggal pesanan terakhir di katalog (tanpa membuka pickle bulan).

    `key` mengunci satu bulan. Tanpa key, tanggal terbesar di semua bulan yang sudah tercatat.
    """
    months = _read_catalog().get("months", {})
    rows = [months.get(key, {})] if key else list(months.values())
    latest: date | None = None
    for info in rows:
        if not isinstance(info, dict):
            continue
        raw = str(info.get("order_until") or "")[:10]
        if len(raw) < 10:
            continue
        try:
            day = date.fromisoformat(raw)
        except ValueError:
            continue
        if latest is None or day > latest:
            latest = day
    return latest


def remember_order_until(key: str, day: date | None) -> None:
    """Catat tanggal pesanan terakhir satu bulan agar Beranda tidak unpack pickle lagi."""
    if day is None:
        return
    catalog = _read_catalog()
    month = catalog.get("months", {}).get(key)
    if not isinstance(month, dict):
        return
    iso = day.isoformat()
    if month.get("order_until") == iso:
        return
    month["order_until"] = iso
    _write_catalog(catalog)


def list_months() -> list[dict]:
    """Daftar bulan yang sudah tersimpan, terbaru di depan."""
    months = _read_catalog().get("months", {})
    rows = []
    for key, info in months.items():
        rows.append(
            {
                "key": key,
                "label": info.get("label") or month_label(key),
                "rows": int(info.get("rows") or 0),
                "orders": int(info.get("orders") or 0),
                "files": list(info.get("files") or []),
                "updated_at": info.get("updated_at") or "",
            }
        )
    rows.sort(key=lambda item: item["key"], reverse=True)
    return rows


def _unique_order_count(ledger: pd.DataFrame, mask: pd.Series) -> int:
    if ledger.empty or not bool(mask.any()):
        return 0
    ids = ledger.loc[mask, "order_id"].fillna("").astype(str).str.strip()
    ids = ids[~ids.str.lower().isin({"", "nan", "none", "-"})]
    return int(ids.nunique())


def month_status_counts(source: pd.DataFrame | None) -> dict[str, float]:
    """Pesanan, qty, dan sales. QTY serta sales bersih sudah mengurangi retur dan batal."""
    empty = {
        "return_orders": 0,
        "cancel_orders": 0,
        "success_orders": 0,
        "qty_net": 0.0,
        "sales_net": 0.0,
        "qty_return": 0.0,
        "sales_return": 0.0,
        "qty_batal": 0.0,
        "sales_batal": 0.0,
    }
    if source is None or source.empty:
        return empty
    ledger = ledger_from_raw(source)
    if ledger.empty:
        return empty
    cancel = ledger.loc[ledger["is_cancel"]]
    facts = order_metrics(ledger)
    return {
        "return_orders": facts["pesanan_retur"],
        "cancel_orders": facts["pesanan_batal"],
        "success_orders": _unique_order_count(ledger, ledger["is_success"]),
        "qty_net": facts["qty_bersih"],
        "sales_net": facts["sales_bersih"],
        "qty_return": facts["retur_unit"],
        "sales_return": facts["nominal_retur"],
        "qty_batal": float(cancel["qty"].sum()) if not cancel.empty else 0.0,
        "sales_batal": facts["nominal_batal"],
    }


def folder_frame() -> pd.DataFrame:
    """Tabel folder: bulan tersimpan plus return, batal, dan berhasil."""
    columns = [
        "Bulan",
        "Baris",
        "No. Pesanan",
        "Berhasil",
        "QTY bersih",
        "Sales bersih",
        "Unit retur",
        "Sales retur",
        "QTY batal",
        "Sales batal",
        "Pesanan retur",
        "Pesanan batal",
        "File terakhir",
        "Diperbarui",
    ]
    saved = list_months()
    if not saved:
        return pd.DataFrame(columns=columns)
    rows = []
    for item in saved:
        bundle = _load_bundle(item["key"])
        source = bundle.get("source") if isinstance(bundle, dict) else None
        counts = month_status_counts(source if isinstance(source, pd.DataFrame) else None)
        rows.append(
            {
                "Bulan": item["label"],
                "Baris": item["rows"],
                "No. Pesanan": item["orders"],
                "Berhasil": counts["success_orders"],
                "QTY bersih": int(round(counts["qty_net"])),
                "Sales bersih": int(round(counts["sales_net"])),
                "Unit retur": int(round(counts["qty_return"])),
                "Sales retur": int(round(counts["sales_return"])),
                "QTY batal": int(round(counts["qty_batal"])),
                "Sales batal": int(round(counts["sales_batal"])),
                "Pesanan retur": counts["return_orders"],
                "Pesanan batal": counts["cancel_orders"],
                "File terakhir": ", ".join(item["files"]),
                "Diperbarui": tanggal(item["updated_at"], jam=True),
            }
        )
    return pd.DataFrame(rows)


def history_frame() -> pd.DataFrame:
    columns = ["Tanggal perubahan", "Data", "File", "Perubahan"]
    history = _read_catalog().get("history", [])
    if not history:
        return pd.DataFrame(columns=columns)
    rows = []
    for item in history:
        rows.append(
            {
                "Tanggal perubahan": tanggal(item.get("at"), jam=True),
                "Data": item.get("data") or "",
                "File": item.get("files") or "",
                "Perubahan": item.get("change") or "",
            }
        )
    return pd.DataFrame(rows)


def _month_series(source: pd.DataFrame) -> pd.Series:
    table = source.drop(columns=["Nama file"], errors="ignore")
    mapping = map_columns(table)
    if "order_time" not in mapping:
        return pd.Series("tanpa-bulan", index=source.index)
    times = _parse_datetime(table[mapping["order_time"]])
    keys = times.dt.to_period("M").astype(str)
    return keys.where(times.notna(), "tanpa-bulan")


def _order_count(source: pd.DataFrame) -> int:
    table = source.drop(columns=["Nama file"], errors="ignore")
    mapping = map_columns(table)
    if "order_id" not in mapping or source.empty:
        return 0
    ids = table[mapping["order_id"]].map(_clean_token)
    return int(ids[ids.ne("")].nunique())


def _load_bundle(key: str) -> dict | None:
    path = LIBRARY_DIR / f"{key}.pkl"
    if not path.exists():
        return None
    bundle = pd.read_pickle(path)
    if not isinstance(bundle, dict):
        return None
    return bundle


def load_months(keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sources = []
    orders = []
    for key in keys:
        bundle = _load_bundle(key)
        if bundle is None:
            continue
        source = bundle.get("source")
        order = bundle.get("orders")
        if isinstance(source, pd.DataFrame) and not source.empty:
            sources.append(source)
        if isinstance(order, pd.DataFrame) and not order.empty:
            orders.append(order)
    source_raw = pd.concat(sources, ignore_index=True) if sources else pd.DataFrame()
    orders_raw = pd.concat(orders, ignore_index=True) if orders else pd.DataFrame()
    if not source_raw.empty:
        source_raw = source_raw.drop_duplicates().reset_index(drop=True)
    if not orders_raw.empty:
        orders_raw = orders_raw.drop_duplicates().reset_index(drop=True)
    return source_raw, orders_raw


def _fmt_count(value: float) -> str:
    return f"{int(round(float(value))):,}".replace(",", ".")


def _month_facts(source: pd.DataFrame) -> dict[str, float]:
    table = source.drop(columns=["Nama file"], errors="ignore").drop_duplicates()
    ledger = ledger_from_raw(table)
    if ledger.empty:
        return {
            "rows": float(len(table)),
            "orders": 0.0,
            "qty": 0.0,
            "payment": 0.0,
            "cancel_orders": 0.0,
            "cancel_nominal": 0.0,
            "return_qty": 0.0,
            "return_nominal": 0.0,
        }
    cancel = ledger.loc[ledger["is_cancel"]]
    named = ledger["order_id"].fillna("").astype(str).str.strip()
    orders = int(named[named.ne("")].nunique())
    cancel_orders = 0
    if not cancel.empty:
        cancel_ids = cancel["order_id"].fillna("").astype(str).str.strip()
        cancel_orders = int(cancel_ids[cancel_ids.ne("")].nunique())
    return {
        "rows": float(len(table)),
        "orders": float(orders),
        "qty": float(ledger["qty"].sum()),
        "payment": float(order_revenue(ledger)),
        "cancel_orders": float(cancel_orders),
        "cancel_nominal": float(order_revenue(cancel)) if not cancel.empty else 0.0,
        "return_qty": float(ledger["returned_qty"].sum()),
        "return_nominal": float(ledger["return_value"].sum()),
    }


def _fingerprint(source: pd.DataFrame) -> int:
    table = source.drop(columns=["Nama file"], errors="ignore").drop_duplicates()
    if table.empty:
        return 0
    ordered = table.reindex(sorted(table.columns), axis=1).astype(str).fillna("")
    return int(pd.util.hash_pandas_object(ordered, index=False).sum())


def _change_note(label: str, previous_source: pd.DataFrame | None, source_part: pd.DataFrame) -> tuple[str, bool]:
    """Teks perubahan dan apakah isi bulan ini benar-benar berbeda."""
    if previous_source is None or previous_source.empty:
        facts = _month_facts(source_part)
        note = (
            f"{label} ditambahkan. {_fmt_count(facts['rows'])} baris, "
            f"{_fmt_count(facts['orders'])} No. Pesanan."
        )
        return note, True
    if _fingerprint(previous_source) == _fingerprint(source_part):
        return f"{label}: Tidak ada perubahan data", False
    before = _month_facts(previous_source)
    after = _month_facts(source_part)
    labels = (
        ("rows", "Baris", False),
        ("orders", "No. Pesanan", False),
        ("qty", "Jumlah", False),
        ("payment", "Total pembayaran", True),
        ("cancel_orders", "Invoice batal", False),
        ("cancel_nominal", "Nominal batal", True),
        ("return_qty", "Unit retur", False),
        ("return_nominal", "Nominal retur", True),
    )
    parts = []
    for key, title, money in labels:
        old = float(before[key])
        new = float(after[key])
        if abs(old - new) < 0.5:
            continue
        if money:
            parts.append(f"{title} Rp {_fmt_count(old)} menjadi Rp {_fmt_count(new)}")
        else:
            parts.append(f"{title} {_fmt_count(old)} menjadi {_fmt_count(new)}")
    if not parts:
        parts.append("isi sel berubah, jumlah baris dan nilai utama tetap")
    return f"{label} diperbarui. " + ". ".join(parts) + ".", True


_ROW_FIELDS = ("order_id", "sku", "variation", "product_name")
_ARCHIVE_META = ("_submitted_at", "_source_key", "_row_hash", "Nama file")


_EMPTY_TOKENS = {"", "nan", "none", "<na>", "nat", "-", "—", "tidak ada"}


def _norm_token(value: object) -> str:
    """Teks pembanding: sel kosong (NaN, None, pd.NA, "<NA>" dari arsip parquet) jadi "", spasi dirapikan, huruf kecil."""
    try:
        if value is None or (not isinstance(value, str) and pd.isna(value)):
            return ""
    except (TypeError, ValueError):
        pass
    text = " ".join(str(value).split()).lower()
    return "" if text in _EMPTY_TOKENS else text


def _norm_sku(value: object) -> str:
    from src.ingest import _clean_sku

    text = _norm_token(value)
    return "" if not text else _norm_token(_clean_sku(value if isinstance(value, (int, float)) else text))


def _field_values(table: pd.DataFrame, field: str, norm) -> pd.Series:
    """Nilai satu kolom kanonik, diambil dari semua kolom alias yang ada (ekspor lama/baru bisa beda judul kolom)."""
    from src.ingest import COLUMN_ALIASES, _normalize_header

    aliases = set(COLUMN_ALIASES.get(field, ()))
    columns = [column for column in table.columns if _normalize_header(str(column)) in aliases]
    out = pd.Series("", index=table.index, dtype=object)
    for column in columns:
        values = table[column].map(norm).astype(str)
        out = out.where(out.ne(""), values)
    return out


def _row_keys(source: pd.DataFrame) -> pd.Series | None:
    """Kunci satu baris pesanan, sama dengan arsip Data transaksi: No. Pesanan + SKU + variasi.

    Judul produk tidak ikut kunci karena judul listing bisa diganti (SEO) di antara dua ekspor; judul baru
    dipakai hanya bila SKU dan variasi kosong. None bila tidak ada No. Pesanan.
    """
    table = source.drop(columns=["Nama file"], errors="ignore")
    order = _field_values(table, "order_id", _norm_sku)
    if not order.ne("").any():
        return None
    sku = _field_values(table, "sku", _norm_sku)
    sku = sku.where(sku.ne(""), _field_values(table, "parent_sku", _norm_sku))
    variation = _field_values(table, "variation", _norm_token)
    name = _field_values(table, "product_name", _norm_token)
    name = name.where(sku.eq("") & variation.eq(""), "")
    return order + "|" + sku + "|" + variation + "|" + name


def duplicate_rows(source: pd.DataFrame | None) -> int:
    """Baris dengan kunci pesanan yang sama lebih dari sekali (tersimpan ganda)."""
    if source is None or source.empty:
        return 0
    keys = _row_keys(source)
    return 0 if keys is None else int(keys.duplicated().sum())


def merge_month_source(previous: pd.DataFrame | None, incoming: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Gabung isi bulan lama dengan unggahan baru per baris pesanan.

    Baris yang ada di file baru menggantikan baris lama yang sama (status terbaru). Baris lama yang tidak
    ada di file baru tetap disimpan, jadi file yang hanya memuat sebagian bulan (mis. ekspor Desember yang
    membawa beberapa pesanan akhir November) tidak lagi mengosongkan bulan itu. Hasil: (isi bulan, baris
    lama yang dipertahankan).
    """
    if previous is None or previous.empty:
        return incoming, 0
    if incoming is None or incoming.empty:
        return previous, int(len(previous))
    old_keys = _row_keys(previous)
    new_keys = _row_keys(incoming)
    if old_keys is None or new_keys is None:
        return incoming, 0
    keep = previous.loc[~old_keys.isin(set(new_keys.tolist())).to_numpy()]
    # Baris ganda lama (sisa pemulihan sebelumnya) ikut dirapikan: satu kunci = satu baris.
    keep = keep.loc[~_row_keys(keep).duplicated(keep="last").to_numpy()] if not keep.empty else keep
    if keep.empty:
        return incoming, 0
    merged = pd.concat([keep, incoming], ignore_index=True, sort=False)
    return merged.reset_index(drop=True), int(len(keep))


def _orders_from_source(source_part: pd.DataFrame, fallback: pd.DataFrame | None) -> pd.DataFrame:
    from src.ingest import clean_order_frame

    try:
        return clean_order_frame(source_part).reset_index(drop=True)
    except Exception:  # noqa: BLE001 - kolom tidak lengkap: pakai pesanan dari unggahan
        return fallback if isinstance(fallback, pd.DataFrame) else pd.DataFrame()


def _write_month(catalog: dict, key: str, source_part: pd.DataFrame, order_part: pd.DataFrame, filenames: list[str], now: str) -> None:
    until = ""
    if isinstance(order_part, pd.DataFrame) and not order_part.empty and "order_time" in order_part.columns:
        stamp_dt = pd.to_datetime(order_part["order_time"], errors="coerce").max()
        if pd.notna(stamp_dt):
            until = stamp_dt.date().isoformat()
    pd.to_pickle({"source": source_part, "orders": order_part}, LIBRARY_DIR / f"{key}.pkl")
    catalog["months"][key] = {
        "label": month_label(key),
        "rows": int(len(source_part)),
        "orders": _order_count(source_part),
        "files": list(filenames),
        "updated_at": now,
        "order_until": until,
    }


def store_upload(source: pd.DataFrame, orders: pd.DataFrame, filenames: list[str]) -> tuple[list[str], list[str]]:
    """Simpan unggahan per bulan. Bulan yang sudah ada digabung per baris pesanan, bukan diganti seluruhnya."""
    if source is None or source.empty:
        return [], []
    catalog = _read_catalog()
    stamps = _month_series(source)
    order_months = (
        pd.to_datetime(orders["order_time"], errors="coerce").dt.to_period("M").astype(str)
        if orders is not None and not orders.empty and "order_time" in orders.columns
        else pd.Series(dtype=str)
    )
    now = datetime.now().strftime("%d-%m-%Y %H:%M")
    file_text = ", ".join(filenames) if filenames else "Lampiran"
    notes: list[str] = []
    saved_keys: list[str] = []
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    for key in sorted(set(stamps.tolist())):
        source_part = source.loc[stamps.eq(key)].reset_index(drop=True)
        if not order_months.empty and key != "tanpa-bulan":
            order_part = orders.loc[order_months.eq(key)].reset_index(drop=True)
        elif key == "tanpa-bulan":
            order_part = orders.iloc[0:0].copy() if orders is not None else pd.DataFrame()
        else:
            order_part = pd.DataFrame()
        previous = catalog["months"].get(key)
        previous_bundle = _load_bundle(key) if previous else None
        previous_source = None
        if previous_bundle is not None and isinstance(previous_bundle.get("source"), pd.DataFrame):
            previous_source = previous_bundle["source"]
        kept = 0
        if key != "tanpa-bulan" and previous_source is not None and not previous_source.empty:
            source_part, kept = merge_month_source(previous_source, source_part)
            if kept:
                order_part = _orders_from_source(source_part, order_part)
        label = month_label(key)
        change, changed = _change_note(label, previous_source, source_part)
        if kept:
            change += (
                f" {_fmt_count(kept)} baris lama yang tidak ada di file ini tetap disimpan "
                "(digabung per No. Pesanan + SKU, bukan diganti)."
            )
        if changed:
            _write_month(catalog, key, source_part, order_part, filenames, now)
        catalog["history"].insert(
            0,
            {"at": now, "data": label, "files": file_text, "change": change},
        )
        notes.append(change)
        saved_keys.append(key)
    _write_catalog(catalog)
    return saved_keys, notes


def archive_raw(archive: pd.DataFrame | None) -> pd.DataFrame:
    """Arsip menu Data transaksi tanpa kolom bantu (kolom kanonik dan metadata), kembali ke kolom ekspor Shopee."""
    if archive is None or archive.empty:
        return pd.DataFrame()
    from src.core.schemas import SOURCE_SPECS

    canonical = set(SOURCE_SPECS["transactions"].aliases.keys())
    drop = [
        column
        for column in archive.columns
        if column in _ARCHIVE_META or (column in canonical and str(column) == str(column).lower() and " " not in str(column))
    ]
    return archive.drop(columns=drop, errors="ignore").reset_index(drop=True)


def archive_gaps(archive: pd.DataFrame | None) -> list[dict]:
    """Bulan yang No. Pesanan-nya di arsip unggahan lebih banyak daripada di library (isi bulan pernah tertimpa)."""
    raw = archive_raw(archive)
    if raw.empty:
        return []
    catalog = _read_catalog()
    stamps = _month_series(raw)
    gaps: list[dict] = []
    for key in sorted(set(stamps.tolist())):
        if key == "tanpa-bulan":
            continue
        part = raw.loc[stamps.eq(key)]
        archive_orders = _order_count(part)
        bundle = _load_bundle(key) if catalog["months"].get(key) else None
        stored = bundle.get("source") if isinstance(bundle, dict) else None
        library_orders = _order_count(stored) if isinstance(stored, pd.DataFrame) and not stored.empty else 0
        doubled = duplicate_rows(stored) if isinstance(stored, pd.DataFrame) else 0
        if archive_orders > library_orders or doubled:
            gaps.append(
                {
                    "key": key,
                    "label": month_label(key),
                    "library_orders": library_orders,
                    "archive_orders": archive_orders,
                    "library_rows": int(len(stored)) if isinstance(stored, pd.DataFrame) else 0,
                    "archive_rows": int(len(part)),
                    "duplicate_rows": doubled,
                }
            )
    return gaps


def repair_from_archive(archive: pd.DataFrame | None, keys: list[str] | None = None) -> list[str]:
    """Pulihkan bulan yang tertimpa dari arsip unggahan (gabungan semua file yang pernah diunggah)."""
    raw = archive_raw(archive)
    if raw.empty:
        return []
    wanted = set(keys) if keys else {item["key"] for item in archive_gaps(archive)}
    if not wanted:
        return []
    catalog = _read_catalog()
    stamps = _month_series(raw)
    now = datetime.now().strftime("%d-%m-%Y %H:%M")
    notes: list[str] = []
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    for key in sorted(wanted):
        incoming = raw.loc[stamps.eq(key)].reset_index(drop=True)
        if incoming.empty:
            continue
        bundle = _load_bundle(key) if catalog["months"].get(key) else None
        previous_source = bundle.get("source") if isinstance(bundle, dict) else None
        # Arsip memuat versi terbaru tiap baris; baris library yang tidak ada di arsip tetap disimpan.
        merged, _kept = merge_month_source(previous_source, incoming)
        order_part = _orders_from_source(merged, None)
        label = month_label(key)
        change, changed = _change_note(label, previous_source, merged)
        change = change.replace(" diperbarui.", " dipulihkan dari arsip unggahan.", 1)
        if changed:
            files = list((catalog["months"].get(key) or {}).get("files", [])) or ["arsip unggahan"]
            _write_month(catalog, key, merged, order_part, files, now)
        catalog["history"].insert(0, {"at": now, "data": label, "files": "Arsip Data transaksi", "change": change})
        notes.append(change)
    _write_catalog(catalog)
    return notes
