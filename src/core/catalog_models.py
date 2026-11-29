"""Model katalog 2020–2026 yang cocok untuk permintaan harian SKU bahan bangunan.

Dipasang hanya yang bisa dihitung dengan NumPy. PyTorch tidak dimuat di Streamlit Cloud
(batas memori). Rumus Level terkini dan safety stock tidak diubah: model di sini kandidat
yang diukur WAPE/MAPE/RMSE bersama model lama. Yang mengalahkan Moving Average 28 boleh
masuk ensemble; pemenang per segmen ABC-XYZ menjadi prediksi yang dipakai stok, iklan,
ranking, dan laporan.

Acuan:
- NLinear dan DLinear: Zeng dkk., AAAI 2023. Normalisasi nilai terakhir (NLinear) dan
  dekomposisi tren + sisa musiman (DLinear). Lapisan linear jaringan diganti regresi
  kuadrat terkecil per SKU karena bobot bersama butuh PyTorch.
- SparseTSF: Lin dkk., 2024. Subseri per hari dalam minggu (periode 7), 8 siklus.
- CycleNet: Lin dkk., 2024. Siklus 7 hari ditambah sisa level 28 hari terakhir.
- FITS + RevIN: Xu dkk., ICLR 2024 dan Kim dkk., ICLR 2022. Komponen frekuensi rendah
  diperpanjang, setelah deret dikurangi rata-ratanya lalu ditambah kembali.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from src.core.ensemble import DemandMatrix

MODEL_NLINEAR = "NLinear"
MODEL_DLINEAR = "DLinear"
MODEL_SPARSE = "SparseTSF"
MODEL_CYCLE = "CycleNet"
MODEL_FITS = "FITS"

CATALOG_MODELS = (MODEL_NLINEAR, MODEL_DLINEAR, MODEL_SPARSE, MODEL_CYCLE, MODEL_FITS)
LOOKBACK = 28
WEEK = 7
SPARSE_CYCLES = 8
CYCLE_DAYS = 84
FITS_LOOKBACK = 64
DAILY_CAP_FACTOR = 20.0

_SHARED = (
    "Diukur WAPE, MAPE, dan RMSE bersama model lain. Masuk ensemble hanya bila mengalahkan MA28. "
    "Pemenang tiap segmen ABC-XYZ mengisi prediksi yang dipakai stok, iklan, ranking, dan laporan."
)

CATALOG_NOTES = {
    MODEL_NLINEAR: "jangkar nilai terakhir + tren 28 hari (Zeng dkk. 2023), tanpa PyTorch",
    MODEL_DLINEAR: "tren moving average 7 hari + sisa hari yang sama (Zeng dkk. 2023), tanpa PyTorch",
    MODEL_SPARSE: "rata-rata 8 minggu pada hari yang sama (Lin dkk. 2024)",
    MODEL_CYCLE: "siklus 7 hari + sisa level 28 hari (Lin dkk. 2024)",
    MODEL_FITS: "frekuensi rendah diperpanjang, RevIN (Xu dkk. 2024; Kim dkk. 2022)",
}


def candidate_rows() -> list[dict[str, str]]:
    """Baris tabel metodologi untuk model katalog yang benar-benar dihitung."""
    return [
        {
            "Model": MODEL_NLINEAR,
            "Peran": "katalog 2023, linear",
            "Rumus / ide": f"Prediksi = nilai terakhir + tren kuadrat terkecil 28 hari. {_SHARED}",
        },
        {
            "Model": MODEL_DLINEAR,
            "Peran": "katalog 2023, dekomposisi",
            "Rumus / ide": f"Tren (rata-rata bergerak 7 hari) dilanjutkan, sisanya diulang menurut hari. {_SHARED}",
        },
        {
            "Model": MODEL_SPARSE,
            "Peran": "katalog 2024, periode",
            "Rumus / ide": f"Prediksi hari Senin = rata-rata Senin 8 minggu terakhir; sama untuk hari lain. {_SHARED}",
        },
        {
            "Model": MODEL_CYCLE,
            "Peran": "katalog 2024, siklus",
            "Rumus / ide": f"Pola hari (sampai 12 minggu) ditambah selisih level 28 hari terakhir. {_SHARED}",
        },
        {
            "Model": MODEL_FITS,
            "Peran": "katalog 2024, frekuensi",
            "Rumus / ide": f"Deret dikurangi rata-rata, frekuensi rendah diperpanjang, rata-rata ditambah kembali. {_SHARED}",
        },
    ]


def skipped_rows() -> list[dict[str, str]]:
    """Kelompok katalog yang tidak dipasang, dengan alasan yang bisa dibaca manajer."""
    return [
        {
            "Kelompok katalog": "Gambar, video, deteksi (ViT, CNN, YOLO, SAM)",
            "Alasan": "Stok dan iklan memakai transaksi, harga, dan laporan iklan, bukan foto produk.",
            "Pengganti di aplikasi": "Tidak ada. Bukan input keputusan.",
        },
        {
            "Kelompok katalog": "LLM, RAG, dan agent",
            "Alasan": "Chat pembeli tidak masuk data latih. Model bahasa besar tidak muat di Streamlit Cloud.",
            "Pengganti di aplikasi": "Judul dan deskripsi tetap TF-IDF (Sentence-BERT butuh PyTorch).",
        },
        {
            "Kelompok katalog": "Jaringan dalam deret waktu (N-BEATS, TFT, PatchTST, Informer, Mamba, Chronos)",
            "Alasan": "Butuh PyTorch. Paket itu melebihi memori Streamlit Community Cloud.",
            "Pengganti di aplikasi": "NLinear, DLinear, SparseTSF, CycleNet, dan FITS (NumPy).",
        },
        {
            "Kelompok katalog": "Cuaca, protein, robotik",
            "Alasan": "Bukan permintaan bahan bangunan di Shopee.",
            "Pengganti di aplikasi": "Tidak ada.",
        },
        {
            "Kelompok katalog": "EnbPI dan conformal prediction",
            "Alasan": "Sudah dipakai sebagai pengali safety stock per kelas ABC.",
            "Pengganti di aplikasi": "Rumus safety stock tidak diubah.",
        },
        {
            "Kelompok katalog": "XGBoost, LightGBM, Prophet, exponential smoothing",
            "Alasan": "Sudah terpasang sebelum katalog ini.",
            "Pengganti di aplikasi": "Tetap diukur bersama model katalog pada walk-forward yang sama.",
        },
    ]


def _empty(matrix: DemandMatrix) -> np.ndarray:
    return np.zeros(len(matrix.keys), dtype=float)


def _recent_raw(matrix: DemandMatrix, lookback: int) -> tuple[np.ndarray, np.ndarray]:
    """Jendela terakhir beserta hari-dalam-minggu. NaN (stok kosong) dibiarkan, tidak diubah jadi 0."""
    values = matrix.values
    n_sku, n_days = values.shape if values.size else (len(matrix.keys), 0)
    if n_days == 0:
        return np.zeros((n_sku, 1)), np.zeros(1, dtype=int)
    width = min(int(lookback), n_days)
    window = values[:, -width:].astype(float, copy=True)
    if len(matrix.dates) >= width:
        dow = matrix.dates[-width:].dayofweek.to_numpy()
    else:
        dow = np.arange(width) % WEEK
    return window, dow


def _impute_observed(matrix: DemandMatrix, window: np.ndarray) -> np.ndarray:
    """Isi hari tersensor dengan rata-rata permintaan teramati SKU itu, bukan nol."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        observed = np.nanmean(matrix.values, axis=1) if matrix.values.size else np.zeros(window.shape[0])
    observed = np.where(np.isfinite(observed), observed, 0.0)
    return np.where(np.isnan(window), observed[:, None], window)


def _future_dow(matrix: DemandMatrix, horizon: int) -> np.ndarray:
    if len(matrix.dates) == 0:
        start = pd.Timestamp("2020-01-06")
    else:
        start = matrix.dates[-1] + pd.Timedelta(days=1)
    return pd.date_range(start, periods=int(horizon), freq="D").dayofweek.to_numpy()


def _sum_daily(daily: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Jumlah horizon. Nilai non-hingga dibuang. Satu hari tidak boleh > 20× puncak jendela."""
    daily = np.nan_to_num(np.asarray(daily, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if reference.size:
        peak = np.nanmax(np.where(np.isfinite(reference), reference, 0.0), axis=1)
    else:
        peak = np.zeros(daily.shape[0])
    cap = np.maximum(peak, 0.0) * DAILY_CAP_FACTOR
    unlimited = cap <= 0
    daily = np.where(unlimited[:, None], np.clip(daily, 0.0, None), np.clip(daily, 0.0, cap[:, None]))
    return daily.sum(axis=1)


def _linear_continuation(window: np.ndarray, horizon: int) -> np.ndarray:
    """Lanjutan linear: nilai terakhir + tren kuadrat terkecil pada jendela yang sudah dikurangi nilai terakhir."""
    _n, length = window.shape
    last = window[:, -1]
    shifted = window - last[:, None]
    position = np.arange(length, dtype=float)
    centered = position - position.mean()
    variance = float(np.dot(centered, centered)) or 1.0
    slope = (shifted * centered).sum(axis=1) / variance
    level = shifted.mean(axis=1)
    steps = np.arange(1, int(horizon) + 1, dtype=float)
    ahead = (length - 1 + steps) - position.mean()
    return level[:, None] + slope[:, None] * ahead + last[:, None]


def _moving_average(window: np.ndarray, kernel: int = WEEK) -> np.ndarray:
    _n, length = window.shape
    width = kernel if kernel % 2 else kernel + 1
    if length < width:
        width = length if length % 2 else length - 1
    if width < 3:
        return window.copy()
    pad = width // 2
    left = np.repeat(window[:, :1], pad, axis=1)
    right = np.repeat(window[:, -1:], pad, axis=1)
    padded = np.concatenate([left, window, right], axis=1)
    cumulative = np.concatenate([np.zeros((window.shape[0], 1)), np.cumsum(padded, axis=1)], axis=1)
    trend = (cumulative[:, width:] - cumulative[:, :-width]) / width
    return trend[:, :length]


def _weekday_profile(window: np.ndarray, dow: np.ndarray, take: int | None = None) -> np.ndarray:
    """Rata-rata per hari dalam minggu. Hari tanpa amatan memakai rata-rata hari lain SKU itu."""
    n_sku = window.shape[0]
    profile = np.full((n_sku, WEEK), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        for day in range(WEEK):
            columns = np.flatnonzero(np.asarray(dow) == day)
            if take is not None:
                columns = columns[-take:]
            if columns.size:
                profile[:, day] = np.nanmean(window[:, columns], axis=1)
        fallback = np.nanmean(profile, axis=1)
    fallback = np.where(np.isfinite(fallback), fallback, 0.0)
    return np.where(np.isfinite(profile), profile, fallback[:, None])


def forecast_nlinear(matrix: DemandMatrix, horizon: int) -> np.ndarray:
    if matrix.values.size == 0:
        return _empty(matrix)
    raw, _dow = _recent_raw(matrix, LOOKBACK)
    window = _impute_observed(matrix, raw)
    return _sum_daily(_linear_continuation(window, horizon), window)


def forecast_dlinear(matrix: DemandMatrix, horizon: int) -> np.ndarray:
    if matrix.values.size == 0:
        return _empty(matrix)
    raw, dow = _recent_raw(matrix, max(LOOKBACK, WEEK * SPARSE_CYCLES))
    window = _impute_observed(matrix, raw)
    trend = _moving_average(window, WEEK)
    seasonal = _weekday_profile(window - trend, dow)
    daily = _linear_continuation(trend, horizon) + seasonal[:, _future_dow(matrix, horizon)]
    return _sum_daily(daily, window)


def forecast_sparse_tsf(matrix: DemandMatrix, horizon: int) -> np.ndarray:
    if matrix.values.size == 0:
        return _empty(matrix)
    raw, dow = _recent_raw(matrix, WEEK * SPARSE_CYCLES)
    profile = _weekday_profile(raw, dow, take=SPARSE_CYCLES)
    return _sum_daily(profile[:, _future_dow(matrix, horizon)], np.nan_to_num(raw, nan=0.0))


def forecast_cyclenet(matrix: DemandMatrix, horizon: int) -> np.ndarray:
    if matrix.values.size == 0:
        return _empty(matrix)
    raw, dow = _recent_raw(matrix, CYCLE_DAYS)
    profile = _weekday_profile(raw, dow)
    cycle = profile[:, dow]
    observed = np.where(np.isnan(raw), cycle, raw)
    residual_window = min(LOOKBACK, observed.shape[1])
    level = (observed[:, -residual_window:] - cycle[:, -residual_window:]).mean(axis=1)
    daily = profile[:, _future_dow(matrix, horizon)] + level[:, None]
    return _sum_daily(daily, observed)


def forecast_fits(matrix: DemandMatrix, horizon: int) -> np.ndarray:
    if matrix.values.size == 0:
        return _empty(matrix)
    raw, _dow = _recent_raw(matrix, FITS_LOOKBACK)
    window = _impute_observed(matrix, raw)
    _n, length = window.shape
    if length < 8:
        rate = np.clip(window.mean(axis=1), 0.0, None)
        return rate * int(horizon)
    center = window.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(window - center, axis=1)
    keep = max(1, spectrum.shape[1] // 4)
    spectrum[:, keep:] = 0
    n_out = length + int(horizon)
    longer = np.zeros((window.shape[0], n_out // 2 + 1), dtype=np.complex128)
    take = min(keep, longer.shape[1], spectrum.shape[1])
    longer[:, :take] = spectrum[:, :take] * (n_out / length)
    extended = np.fft.irfft(longer, n=n_out, axis=1) + center
    return _sum_daily(extended[:, length : length + int(horizon)], window)


_RUNNERS = (
    (MODEL_NLINEAR, forecast_nlinear),
    (MODEL_DLINEAR, forecast_dlinear),
    (MODEL_SPARSE, forecast_sparse_tsf),
    (MODEL_CYCLE, forecast_cyclenet),
    (MODEL_FITS, forecast_fits),
)


def catalog_forecasts(matrix: DemandMatrix, horizons) -> tuple[dict[int, dict[str, np.ndarray]], dict[str, str]]:
    """Prediksi katalog untuk beberapa horizon. Model yang gagal dicatat, tidak menggagalkan yang lain."""
    wanted = tuple(sorted({max(int(horizon), 1) for horizon in horizons}))
    ready: dict[int, dict[str, np.ndarray]] = {horizon: {} for horizon in wanted}
    failed: dict[str, str] = {}
    for name, runner in _RUNNERS:
        try:
            for horizon in wanted:
                values = np.asarray(runner(matrix, horizon), dtype=float)
                if values.shape != (len(matrix.keys),):
                    raise ValueError(f"bentuk {values.shape}, diharapkan {(len(matrix.keys),)}")
                if not np.isfinite(values).all():
                    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
                ready[horizon][name] = np.clip(values, 0.0, None)
        except Exception as exc:  # noqa: BLE001
            failed[name] = f"tidak dihitung: {exc}"
            for horizon in wanted:
                ready[horizon].pop(name, None)
    return ready, failed
