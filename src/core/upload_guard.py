"""Pemeriksaan unggahan data latih sebelum Simpan — pesan jelas, bukan diam.

Batas ukuran mengikuti Streamlit Community Cloud (maxUploadSize di .streamlit/config.toml).
"""

from __future__ import annotations

from typing import Any, Sequence

# Selaras dengan .streamlit/config.toml maxUploadSize = 200 (MB).
MAX_FILES = 50
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
MAX_UPLOAD_LABEL = "200 MB"


def size_text(size: int) -> str:
    return f"{int(size or 0) / 1024:,.1f} KB".replace(",", "X").replace(".", ",").replace("X", ".")


def file_byte_size(item: Any) -> int:
    """Ukuran byte dari objek file Streamlit / BytesIO / bytes."""
    declared = int(getattr(item, "size", 0) or 0)
    if declared > 0:
        return declared
    getvalue = getattr(item, "getvalue", None)
    if callable(getvalue):
        data = getvalue()
        return len(data) if data is not None else 0
    if isinstance(item, (bytes, bytearray)):
        return len(item)
    return 0


def empty_file_names(files: Sequence[Any]) -> list[str]:
    """Nama file yang isinya kosong (belum selesai transfer browser → server).

    Ukuran yang sudah terisi (> 0) cukup sebagai bukti isi ada. Jangan panggil getvalue()
    di sini: itu menyalin seluruh file (Excel pesanan bisa puluhan MB) hanya untuk cek kosong,
    dan itu yang membuat kotak unggah terasa macet begitu file dipilih.
    """
    empty: list[str] = []
    for item in files:
        name = str(getattr(item, "name", "Lampiran") or "Lampiran")
        size = getattr(item, "size", None)
        if isinstance(size, int):
            if size <= 0:
                empty.append(name)
            continue
        getvalue = getattr(item, "getvalue", None)
        if callable(getvalue):
            data = getvalue()
            if not data:
                empty.append(name)
            continue
        if isinstance(item, (bytes, bytearray)) and not item:
            empty.append(name)
    return empty


def check_upload_batch(files: Sequence[Any]) -> tuple[bool, str]:
    """Validasi batch sebelum parse/simpan. True = boleh lanjut; False = jangan simpan."""
    items = list(files or [])
    if not items:
        return False, "Belum ada file dipilih. Pilih CSV/XLSX/XLS dulu, tunggu nama file muncul, lalu tekan Simpan."
    if len(items) > MAX_FILES:
        return False, f"Maksimal {MAX_FILES} file. Yang dipilih {len(items)} file."
    total = sum(file_byte_size(item) for item in items)
    if total > MAX_UPLOAD_BYTES:
        return (
            False,
            f"Total ukuran file {size_text(total)} melebihi batas {MAX_UPLOAD_LABEL} "
            "(batas Streamlit Community Cloud). Pecah unggahan atau kompres file.",
        )
    empty = empty_file_names(items)
    if empty:
        joined = ", ".join(empty[:5])
        more = f" (+{len(empty) - 5} lagi)" if len(empty) > 5 else ""
        return (
            False,
            f"Isi file kosong atau belum selesai diunggah browser: {joined}{more}. "
            "Tunggu transfer selesai (nama file terlihat), lalu pilih ulang bila perlu, kemudian tekan Simpan.",
        )
    names = ", ".join(str(getattr(item, "name", "Lampiran")) for item in items[:5])
    more = f" (+{len(items) - 5} lagi)" if len(items) > 5 else ""
    return True, f"{len(items)} file siap disimpan ({size_text(total)}): {names}{more}."
