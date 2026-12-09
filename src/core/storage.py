from __future__ import annotations

import csv
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO, StringIO
from pathlib import Path
from typing import BinaryIO

import pandas as pd

from src.core.schemas import (
    SNAPSHOT_SOURCES,
    SOURCE_SPECS,
    SourceSpec,
    canonicalize_frame,
    find_columns,
    normalize_header,
    validation_report,
)
from src.utils.format import tanggal


DEFAULT_DATA_DIR = Path.home() / ".prediksi_shopee"
REGISTRY_NAME = "registry.json"


@dataclass(frozen=True)
class SubmitResult:
    source_key: str
    source_label: str
    rows_received: int
    rows_stored: int
    rows_added: int
    rows_replaced: int
    status: str
    files: tuple[str, ...]
    message: str


WIB = "Asia/Jakarta"


def _now() -> str:
    """Waktu submit selalu WIB (+07:00), baik dari laptop maupun server Cloud (UTC), supaya urutan teks = urutan waktu."""
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo(WIB)).isoformat(timespec="seconds")


def _one_submitted(value: object) -> pd.Timestamp:
    try:
        stamp = pd.Timestamp(str(value).strip())
    except (TypeError, ValueError):
        return pd.NaT
    if pd.isna(stamp):
        return pd.NaT
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")  # nilai lama tanpa zona: dianggap UTC (perilaku lama)
    return stamp.tz_convert(WIB).tz_localize(None)


def parse_submitted(values: pd.Series) -> pd.Series:
    """Waktu submit (format apa pun: ISO dengan/tanpa zona, mikrodetik, spasi) → Timestamp WIB tanpa zona.

    Dibaca per nilai unik, bukan dengan format tebakan dari baris pertama: tebakan itu membuat snapshot berformat
    lain terbaca NaT lalu terbuang, sehingga riwayat stok/replenishment terlihat lebih pendek dari yang diunggah."""
    values = pd.Series(values)
    if values.empty:
        return pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    present = values.notna()
    lookup = {item: _one_submitted(item) for item in pd.unique(values[present])}
    out = values.map(lambda item: lookup.get(item, pd.NaT) if item is not None and not (isinstance(item, float) and pd.isna(item)) else pd.NaT)
    return pd.to_datetime(out, errors="coerce")


def normalize_submitted(frame: pd.DataFrame) -> pd.DataFrame:
    """Samakan teks `_submitted_at` ke ISO WIB (+07:00), jadi max()/sort teks di seluruh aplikasi = urutan waktu."""
    if frame is None or frame.empty or "_submitted_at" not in frame.columns:
        return frame
    parsed = parse_submitted(frame["_submitted_at"])
    text = parsed.dt.strftime("%Y-%m-%dT%H:%M:%S+07:00")
    out = frame.copy()
    out["_submitted_at"] = text.where(parsed.notna(), frame["_submitted_at"].astype(object)).astype(object)
    return out


HEADER_SCAN_ROWS = 30
IDENTITY_FIELDS = ("order_id", "sku", "product_code", "product_name", "shop_name", "date", "views")


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if "\x00" not in text:
            return text
    return data.decode("latin-1")


def _header_score(values: list[object], spec: SourceSpec | None) -> int:
    cells = [str(value).strip() for value in values if str(value).strip() not in {"", "nan", "None"}]
    if spec is None:
        return len(cells)
    return len(find_columns(cells, spec))


def _pick_header(rows: list[list[object]], spec: SourceSpec | None) -> int:
    """Baris header = baris dengan kolom sumber paling banyak dikenali (preamble Shopee dilewati)."""
    best_index, best_score = 0, -1
    for index, row in enumerate(rows[:HEADER_SCAN_ROWS]):
        score = _header_score(row, spec)
        if score > best_score:
            best_index, best_score = index, score
    if spec is not None and best_score <= 0:
        return _pick_header(rows, None)
    return best_index


def _report_period(preamble: list[list[str]]) -> str | None:
    for row in preamble:
        if len(row) >= 2 and normalize_header(row[0]) in {"periode", "periode laporan"} and str(row[1]).strip():
            return str(row[1]).strip()
    return None


def _period_start(text: str) -> str:
    first = str(text).split(" - ")[0].strip()
    parsed = pd.to_datetime(first, dayfirst=True, errors="coerce")
    return parsed.date().isoformat() if pd.notna(parsed) else text


def _read_csv_bytes(data: bytes, spec: SourceSpec | None = None) -> pd.DataFrame:
    text = _decode_text(data)
    lines = text.splitlines()
    rows = list(csv.reader(lines[:HEADER_SCAN_ROWS]))
    header = _pick_header(rows, spec)
    try:
        frame = pd.read_csv(StringIO("\n".join(lines[header:])), dtype=str, keep_default_na=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"CSV tidak bisa dibaca. Error terakhir: {exc}") from exc
    period = _report_period(rows[:header])
    if period and spec is not None and "period" in spec.aliases and "period" not in find_columns(frame.columns, spec):
        frame.insert(0, "Periode Laporan", _period_start(period))
        frame.insert(1, "Periode laporan (teks)", period)
    return frame


def _looks_like_excel(data: bytes, filename: str) -> bool:
    lower = str(filename).lower()
    return lower.endswith((".xlsx", ".xlsm", ".xls")) or data.startswith(b"PK\x03\x04")


_PANE_VALUE = re.compile(rb'((?:activePane|pane)=")(top|bottom)_(left|right)(")')


def _fix_excel_panes(data: bytes) -> bytes:
    """Ekspor Shopee menulis activePane="bottom_left"; openpyxl hanya menerima bottomLeft."""
    if not data.startswith(b"PK\x03\x04"):
        return data
    try:
        source = zipfile.ZipFile(BytesIO(data))
    except zipfile.BadZipFile:
        return data
    out = BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as target:
        for info in source.infolist():
            content = source.read(info.filename)
            if info.filename.startswith("xl/worksheets/") and info.filename.endswith(".xml"):
                content = _PANE_VALUE.sub(lambda m: m.group(1) + m.group(2) + m.group(3).capitalize() + m.group(4), content)
            target.writestr(info, content)
    return out.getvalue()


def _unique_columns(values: list[object]) -> list[str]:
    seen: dict[str, int] = {}
    names: list[str] = []
    for index, value in enumerate(values):
        name = str(value).strip()
        if name in {"", "nan", "None"}:
            name = f"Kolom {index + 1}"
        count = seen.get(name, 0)
        seen[name] = count + 1
        names.append(name if count == 0 else f"{name} ({count + 1})")
    return names


def _parquet_ready(frame: pd.DataFrame) -> pd.DataFrame:
    """Kolom object campuran (angka float + teks '4.900') membuat pyarrow gagal, lalu simpan jatuh ke pickle.

    Pickle transaksi ~40 MB terurai jadi ~250 MB di memori setiap Simpan. Kolom campuran diubah ke teks
    hanya untuk arsip sumber; angka yang sudah bertipe numerik tidak diubah. Prediksi memakai salinan
    library (orders), bukan arsip ini.
    """
    if frame.empty:
        return frame
    mixed: list[str] = []
    for column in frame.columns:
        series = frame[column]
        if series.dtype != object:
            continue
        sample = series.dropna()
        if sample.empty:
            continue
        kinds = set(sample.map(type).unique())
        if len(kinds) > 1 or bytes in kinds or bytearray in kinds:
            mixed.append(column)
    if not mixed:
        return frame
    out = frame.copy()
    for column in mixed:
        out[column] = out[column].astype("string")
    return out


def read_excel_fast(data: bytes, **kwargs):
    """Excel lewat calamine (±7× lebih cepat dari openpyxl); openpyxl tetap jadi cadangan."""
    try:
        return pd.read_excel(BytesIO(data), engine="calamine", **kwargs)
    except Exception:
        return pd.read_excel(BytesIO(_fix_excel_panes(data)), **kwargs)


def _read_excel_bytes(data: bytes, spec: SourceSpec | None = None) -> pd.DataFrame:
    sheets = read_excel_fast(data, sheet_name=None, header=None, dtype=object)
    best: pd.DataFrame | None = None
    best_score = -1
    for raw in sheets.values():
        raw = raw.dropna(how="all")
        if raw.empty:
            continue
        rows = raw.head(HEADER_SCAN_ROWS).values.tolist()
        header = _pick_header(rows, spec)
        score = _header_score(rows[header], spec)
        if score > best_score:
            frame = raw.iloc[header + 1 :].copy()
            frame.columns = _unique_columns(rows[header])
            best, best_score = frame.reset_index(drop=True), score
    return best if best is not None else pd.DataFrame()


def _drop_template_rows(frame: pd.DataFrame, spec: SourceSpec | None) -> pd.DataFrame:
    """Buang baris petunjuk template ("Wajib", "Masukkan stok ...") yang tidak punya identitas data."""
    if spec is None or frame.empty:
        return frame
    mapping = find_columns(frame.columns, spec)
    identity = [mapping[field] for field in IDENTITY_FIELDS if field in mapping]
    if not identity:
        return frame
    filled = frame[identity].apply(lambda col: col.notna() & col.astype(str).str.strip().ne("")).any(axis=1)
    return frame.loc[filled].reset_index(drop=True)


def is_market_board_frame(frame: pd.DataFrame) -> bool:
    """Ekspor papan ranking (Time + Sub Kategori). Bukan daftar 2 baris per produk."""
    names = {normalize_header(column) for column in frame.columns}
    has_rank = bool(names & {"ranking", "rank", "peringkat"})
    has_time = bool(names & {"time", "waktu", "month", "bulan"})
    has_sub = bool(names & {"sub kategori", "sub kategori 1", "subcategory", "sub category"})
    return has_rank and has_time and has_sub


def _collapse_ranked_listing(frame: pd.DataFrame) -> pd.DataFrame:
    """Ekspor peringkat kompetitor Shopee: satu produk = 2 baris (peringkat + toko, lalu nama produk)."""
    if is_market_board_frame(frame):
        return frame
    columns = {normalize_header(column): column for column in frame.columns}
    rank_col, change_col = columns.get("ranking"), columns.get("change of rank")
    name_col, shop_col = columns.get("products name"), columns.get("shop name")
    if not (rank_col and name_col and shop_col):
        return frame
    records: list[dict[str, object]] = []
    current: dict[str, object] | None = None
    block, own_section, position = 0, False, 0
    for _, row in frame.iterrows():
        rank = row[rank_col]
        rank_text = "" if pd.isna(rank) else str(rank).strip()
        if normalize_header(rank_text) == "ranking":
            block += 1
            own_section, position = False, 0
            continue
        if rank_text and not rank_text.replace(".0", "").isdigit():
            own_section = True
            continue
        shop = row[shop_col]
        name = row[name_col]
        change = row[change_col] if change_col else None
        if pd.notna(shop) and str(shop).strip():
            if not own_section:
                position += 1
            current = {
                "Daftar": block or 1,
                "Ranking": rank_text.replace(".0", "") or (None if own_section else str(position)),
                "Change of Rank": None if change is None or pd.isna(change) else str(change).strip(),
                "Shop Name": str(shop).strip(),
                "Products Name": None,
                "Toko sendiri": own_section or str(change).strip().lower() == "my shop",
            }
            records.append(current)
        if pd.notna(name) and str(name).strip() and current is not None and not current["Products Name"]:
            current["Products Name"] = str(name).strip()
    out = pd.DataFrame(records)
    if out.empty:
        return frame
    return out.dropna(subset=["Products Name"]).reset_index(drop=True)


def read_upload_file(source: BinaryIO | bytes, filename: str, spec: SourceSpec | None = None) -> pd.DataFrame:
    data = source if isinstance(source, bytes) else source.read()
    if isinstance(data, str):
        data = data.encode("utf-8")
    if _looks_like_excel(data, filename):
        frame = _read_excel_bytes(data, spec)
    else:
        frame = _read_csv_bytes(data, spec)
    if spec is not None and spec.key == "competitors":
        frame = _collapse_ranked_listing(frame)
    if spec is not None and spec.key == "performance":
        frame = _daily_performance_rows(frame, spec)
    return _drop_template_rows(frame, spec)


def _daily_performance_rows(frame: pd.DataFrame, spec: SourceSpec) -> pd.DataFrame:
    """Buang baris total bulanan dan header berulang dari ekspor performa toko Shopee."""
    from src.core.performance import is_daily_row

    column = find_columns(frame.columns, spec).get("date")
    if column is None or frame.empty:
        return frame
    return frame.loc[is_daily_row(frame, column)].reset_index(drop=True)


def read_many_uploads(files: list[BinaryIO], spec: SourceSpec | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for uploaded in files:
        name = str(getattr(uploaded, "name", "Lampiran"))
        frame = read_upload_file(uploaded, name, spec)
        frame.insert(0, "Nama file", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


class LocalDataStore:
    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else DEFAULT_DATA_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "sources").mkdir(exist_ok=True)

    @property
    def registry_path(self) -> Path:
        return self.root / REGISTRY_NAME

    def _read_registry(self) -> dict:
        if not self.registry_path.exists():
            return {"sources": {}, "history": []}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {"sources": {}, "history": []}
        data.setdefault("sources", {})
        data.setdefault("history", [])
        return data

    def _write_registry(self, registry: dict) -> None:
        self.registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")

    def _source_base(self, source_key: str) -> Path:
        return self.root / "sources" / source_key

    def _source_path(self, source_key: str, fmt: str = "parquet") -> Path:
        suffix = "parquet" if fmt == "parquet" else "pkl"
        return self._source_base(source_key).with_suffix(f".{suffix}")

    def _write_frame(self, source_key: str, frame: pd.DataFrame) -> str:
        parquet = self._source_path(source_key, "parquet")
        try:
            _parquet_ready(frame).to_parquet(parquet, index=False)
            legacy = self._source_path(source_key, "pickle")
            if legacy.exists():
                legacy.unlink()
            return "parquet"
        except Exception:
            frame.to_pickle(self._source_path(source_key, "pickle"))
            return "pickle"

    def read_source(self, source_key: str) -> pd.DataFrame:
        registry = self._read_registry()
        fmt = str(registry.get("sources", {}).get(source_key, {}).get("format", "parquet"))
        primary = self._source_path(source_key, fmt)
        if not primary.exists():
            primary = self._source_path(source_key, "parquet")
        if primary.exists() and primary.suffix == ".parquet":
            try:
                return normalize_submitted(pd.read_parquet(primary))
            except Exception:
                fallback = self._source_path(source_key, "pickle")
                return normalize_submitted(pd.read_pickle(fallback)) if fallback.exists() else pd.DataFrame()
        fallback = self._source_path(source_key, "pickle")
        return normalize_submitted(pd.read_pickle(fallback)) if fallback.exists() else pd.DataFrame()

    def submit_source(
        self,
        source_key: str,
        frame: pd.DataFrame,
        *,
        filenames: list[str] | None = None,
        submitted_at: str | None = None,
    ) -> SubmitResult:
        if source_key not in SOURCE_SPECS:
            raise KeyError(f"Sumber data tidak dikenal: {source_key}")
        spec = SOURCE_SPECS[source_key]
        filenames = list(filenames or [])
        stamp = submitted_at or _now()
        incoming, mapping = canonicalize_frame(frame, spec)
        incoming = incoming.copy()
        incoming["_submitted_at"] = stamp
        incoming["_source_key"] = source_key
        previous = self.read_source(source_key)
        before_rows = int(len(previous))

        if source_key in SNAPSHOT_SOURCES:
            merged = pd.concat([previous, incoming], ignore_index=True) if not previous.empty else incoming
            # Stok adalah snapshot; jangan menimpa submit lama, hanya rapikan duplikasi dalam submit yang sama.
            subset = [key for key in (*spec.dedup_keys, "_submitted_at") if key in merged.columns]
            if subset:
                merged = merged.drop_duplicates(subset=subset, keep="last")
            if spec.site_code and "_submitted_at" in merged.columns:
                # Stok DC ~20 ribu baris per unggahan: simpan 4 snapshot terakhir saja.
                keep = sorted(merged["_submitted_at"].astype(str).unique())[-4:]
                merged = merged.loc[merged["_submitted_at"].astype(str).isin(keep)]
        else:
            merged = pd.concat([previous, incoming], ignore_index=True) if not previous.empty else incoming
            subset = _usable_dedup_keys(merged, spec)
            # All iklan MTD beruntun (01–15, 01–16, …) harus tetap tersimpan terpisah.
            # Cadangan: teks periode laporan bila period_range belum ada di unggahan lama.
            period_text = "Periode laporan (teks)"
            if source_key == "ads_overall" and period_text in merged.columns and period_text not in subset:
                subset = [period_text] + [k for k in subset if k != "period"]
            if subset:
                merged = merged.drop_duplicates(subset=subset, keep="last")
            else:
                # Hanya bila tidak ada kunci dedup. astype(str) pada puluhan ribu baris menyalin seluruh tabel.
                merged["_row_hash"] = pd.util.hash_pandas_object(
                    merged.drop(columns=["_submitted_at", "_row_hash"], errors="ignore").astype(str).fillna(""),
                    index=False,
                ).astype(str)
                merged = merged.drop_duplicates("_row_hash", keep="last")

        fmt = self._write_frame(source_key, merged.reset_index(drop=True))
        registry = self._read_registry()
        report = validation_report(incoming, spec)
        entry = {
            "label": spec.label,
            "rows": int(len(merged)),
            "format": fmt,
            "updated_at": stamp,
            "files": filenames,
            "status": report["status"],
            "required_missing": report["missing_required"],
            "mapping": mapping,
        }
        registry["sources"][source_key] = entry
        registry["history"].insert(
            0,
            {
                "at": stamp,
                "source_key": source_key,
                "source_label": spec.label,
                "files": ", ".join(filenames),
                "rows_received": int(len(incoming)),
                "rows_stored": int(len(merged)),
            },
        )
        self._write_registry(registry)
        after_rows = int(len(merged))
        added = max(after_rows - before_rows, 0)
        replaced = max(int(len(incoming)) - added, 0) if source_key not in SNAPSHOT_SOURCES else 0
        if source_key in SNAPSHOT_SOURCES:
            message = f"{spec.label}: snapshot stok disimpan ({len(incoming)} baris baru)."
        elif before_rows == 0:
            message = f"{spec.label}: {after_rows} baris tersimpan."
        else:
            message = f"{spec.label}: {added} baris baru, {replaced} baris diperbarui/deduplikasi."
        return SubmitResult(
            source_key=source_key,
            source_label=spec.label,
            rows_received=int(len(incoming)),
            rows_stored=after_rows,
            rows_added=added,
            rows_replaced=replaced,
            status=str(report["status"]),
            files=tuple(filenames),
            message=message,
        )

    def source_summaries(self) -> pd.DataFrame:
        registry = self._read_registry()
        rows: list[dict[str, object]] = []
        for spec in SOURCE_SPECS.values():
            info = registry.get("sources", {}).get(spec.key, {})
            if info.get("status") and "rows" in info and "required_missing" in info:
                # Metadata submit cukup; tidak perlu membaca ulang seluruh data tersimpan tiap rerun.
                missing = list(info.get("required_missing") or [])
                report = {"status": info["status"], "missing_required": missing, "found_required": [n for n in spec.required if n not in missing]}
                stored_rows = int(info.get("rows") or 0)
            else:
                frame = self.read_source(spec.key)
                report = validation_report(frame, spec)
                stored_rows = int(info.get("rows") or len(frame))
            rows.append(
                {
                    "Menu": spec.label,
                    "Status": info.get("status") or report["status"],
                    "Baris tersimpan": stored_rows,
                    "Kolom wajib terbaca": len(report["found_required"]),
                    "Kolom wajib hilang": ", ".join(report["missing_required"]) or "-",
                    "File terakhir": ", ".join(info.get("files") or []),
                    "Diperbarui": tanggal(info.get("updated_at"), jam=True),
                    "Kegunaan": spec.utility,
                }
            )
        return pd.DataFrame(rows)

    def snapshot_count(self) -> int:
        stock = self.read_source("stock")
        if stock.empty or "_submitted_at" not in stock.columns:
            return 0
        return int(stock["_submitted_at"].nunique())


def _usable_dedup_keys(frame: pd.DataFrame, spec: SourceSpec) -> list[str]:
    keys = [key for key in spec.dedup_keys if key in frame.columns]
    usable: list[str] = []
    for key in keys:
        values = frame[key].fillna("").astype(str).str.strip()
        if values.ne("").any():
            usable.append(key)
    return usable

