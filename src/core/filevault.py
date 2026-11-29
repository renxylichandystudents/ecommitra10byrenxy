"""Brankas file di database: data latih dan hasil analisa tetap ada walau disk server terhapus.

Disk Streamlit Community Cloud bersifat sementara (hilang saat app tidur, restart, atau redeploy).
Folder data tetap dipakai seperti biasa; brankas ini menyalin setiap file yang berubah ke tabel
`file_vault` dan menulis ulang file yang hilang saat proses server baru mulai. Aktif hanya bila
database bukan SQLite (mis. Postgres Supabase lewat DATABASE_URL). Isi file dikompres zlib bila
lebih kecil, agar muat di kuota database gratis; kolom size & sha1 tetap untuk isi asli.
"""

from __future__ import annotations

import hashlib
import os
import threading
import zlib
from datetime import datetime
from pathlib import Path

from sqlalchemy import BigInteger, Column, LargeBinary, MetaData, String, Table, delete, insert, select, update
from sqlalchemy.engine import Engine

MAX_FILE_BYTES = 200 * 1024 * 1024
SKIP_SUFFIXES = (".tmp", ".lock", ".pyc")
PACKED = b"\x00ZL1"

_meta = MetaData()
VAULT = Table(
    "file_vault",
    _meta,
    Column("path", String(512), primary_key=True),
    Column("size", BigInteger, nullable=False),
    Column("sha1", String(40), nullable=False),
    Column("updated_at", String(32), nullable=False),
    Column("data", LargeBinary, nullable=False),
)


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def pack(data: bytes) -> bytes:
    packed = PACKED + zlib.compress(data, 6)
    return packed if len(packed) < len(data) * 0.95 else data


def unpack(data: bytes) -> bytes:
    return zlib.decompress(data[len(PACKED):]) if data.startswith(PACKED) else data


def vault_enabled(engine: Engine) -> bool:
    forced = os.getenv("PREDIKSI_FILE_VAULT", "").strip().lower()
    if forced in {"0", "off", "false"}:
        return False
    if forced in {"1", "on", "true"}:
        return True
    return engine.dialect.name != "sqlite"


class FileVault:
    """Sinkron dua arah sederhana: disk → database setiap ada perubahan, database → disk bila file hilang."""

    def __init__(self, engine: Engine, areas: dict[str, Path], *, read_only: bool = False) -> None:
        self.engine = engine
        self.areas = {name: Path(root) for name, root in areas.items()}
        self.read_only = read_only
        self._seen: dict[str, tuple[int, int]] = {}
        self._hashes: dict[str, str] = {}
        self._lock = threading.Lock()
        _meta.create_all(engine, tables=[VAULT])

    def _local_files(self) -> dict[str, Path]:
        files: dict[str, Path] = {}
        for area, root in self.areas.items():
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if not path.is_file() or path.name.startswith(".") or path.suffix in SKIP_SUFFIXES or "__pycache__" in path.parts:
                    continue
                files[f"{area}/{path.relative_to(root).as_posix()}"] = path
        return files

    def _path_for(self, key: str) -> Path | None:
        area, _, rel = key.partition("/")
        root = self.areas.get(area)
        if root is None or not rel or ".." in Path(rel).parts:
            return None
        return root / rel

    def _local_digest(self, path: Path) -> str:
        """SHA-1 file lokal; dihitung ulang hanya bila ukuran/waktu ubah file berbeda dari terakhir dibaca."""
        memo = self.__dict__.setdefault("_digests", {})
        info = path.stat()
        stamp = (info.st_size, info.st_mtime_ns)
        hit = memo.get(str(path))
        if hit is not None and hit[0] == stamp:
            return hit[1]
        digest = _sha1(path.read_bytes())
        memo[str(path)] = (stamp, digest)
        return digest

    def _remember_digest(self, path: Path, digest: str) -> None:
        try:
            info = path.stat()
        except OSError:
            return
        self.__dict__.setdefault("_digests", {})[str(path)] = ((info.st_size, info.st_mtime_ns), digest)

    def _mark_seen(self, key: str, path: Path) -> None:
        """Catat ukuran/mtime lokal agar push() setelah restore tidak membaca ulang seluruh file."""
        try:
            info = path.stat()
        except OSError:
            return
        self._seen[key] = (info.st_size, info.st_mtime_ns)

    def restore(self, *, refresh: bool = False) -> int:
        """Tulis ulang file yang ada di database tetapi tidak ada di disk. Hasil: jumlah file dipulihkan.

        refresh=True: file di disk yang isinya berbeda dari database juga ditimpa (salinan baca-saja).
        File diambil per batch (bukan 1 query/file) agar cold start Cloud tidak menunggu N+1 round-trip Postgres.
        Setelah restore, `_seen` diisi dari disk supaya push pertama tidak meng-hash ulang semua file."""
        restored = 0
        chunk_size = 25
        with self._lock, self.engine.connect() as conn:
            rows = conn.execute(select(VAULT.c.path, VAULT.c.sha1)).all()
            need: list[str] = []
            for key, digest in rows:
                target = self._path_for(key)
                if target is None:
                    continue
                self._hashes[key] = digest
                if target.exists() and (not refresh or self._local_digest(target) == digest):
                    self._mark_seen(key, target)
                    continue
                need.append(key)
            for start in range(0, len(need), chunk_size):
                chunk = need[start : start + chunk_size]
                data_rows = conn.execute(select(VAULT.c.path, VAULT.c.data).where(VAULT.c.path.in_(chunk))).all()
                by_path = {str(path): blob for path, blob in data_rows}
                for key in chunk:
                    target = self._path_for(key)
                    data = by_path.get(key)
                    if target is None or data is None:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    partial = target.with_name(target.name + ".tmp")
                    partial.write_bytes(unpack(bytes(data)))
                    partial.replace(target)
                    self._remember_digest(target, self._hashes[key])
                    self._mark_seen(key, target)
                    restored += 1
        return restored

    def push(self) -> int:
        """Simpan file baru/berubah ke database dan hapus yang sudah dihapus di disk. Hasil: jumlah perubahan.

        File > MAX_FILE_BYTES dilewati (tidak dikirim). Daftar kunci yang dilewati ada di
        `last_skipped_large` agar UI bisa memberi peringatan, bukan diam.
        """
        changes = 0
        skipped: list[str] = []
        self.last_skipped_large = skipped
        if self.read_only:
            return changes
        with self._lock:
            files = self._local_files()
            # Cek perubahan di disk dulu; database jauh hanya dihubungi bila memang ada yang perlu dikirim/dihapus.
            pending: list[tuple[str, Path, tuple[int, int]]] = []
            for key, path in files.items():
                try:
                    info = path.stat()
                except OSError:
                    continue
                stamp = (info.st_size, info.st_mtime_ns)
                if self._seen.get(key) == stamp:
                    continue
                if info.st_size > MAX_FILE_BYTES:
                    skipped.append(key)
                    continue
                pending.append((key, path, stamp))
            gone = [key for key in self._seen if key not in files]
            if not pending and not gone:
                return 0
            with self.engine.begin() as conn:
                for key, path, stamp in pending:
                    data = path.read_bytes()
                    digest = _sha1(data)
                    self._seen[key] = stamp
                    if self._hashes.get(key) == digest:
                        continue
                    values = {"size": len(data), "sha1": digest, "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"), "data": pack(data)}
                    done = conn.execute(update(VAULT).where(VAULT.c.path == key).values(**values)).rowcount
                    if not done:
                        conn.execute(insert(VAULT).values(path=key, **values))
                    self._hashes[key] = digest
                    changes += 1
                for key in gone:
                    conn.execute(delete(VAULT).where(VAULT.c.path == key))
                    self._seen.pop(key, None)
                    self._hashes.pop(key, None)
                    changes += 1
        return changes

    def summary(self) -> tuple[int, int, int]:
        """(jumlah file, total byte asli, total byte terpakai di database setelah kompresi)."""
        from sqlalchemy import func

        with self.engine.connect() as conn:
            count, total, stored = conn.execute(select(
                func.count(), func.coalesce(func.sum(VAULT.c.size), 0), func.coalesce(func.sum(func.length(VAULT.c.data)), 0)
            )).one()
        return int(count or 0), int(total or 0), int(stored or 0)
