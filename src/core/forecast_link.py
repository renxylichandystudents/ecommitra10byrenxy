"""Label model produksi yang dipakai bersama oleh stok, iklan, flash sale, gudang, dan kalkulator."""

from __future__ import annotations


def production_model_label(records: dict | None, period: str = "bulan") -> str:
    """Nama model yang menang uji luar sampel pada horizon terdekat dengan periode analisa."""
    if not isinstance(records, dict) or not records:
        return ""
    from src.models.evaluate import HORIZONS, PERIOD_TO_HORIZON

    preferred = PERIOD_TO_HORIZON.get(period, "bulan")
    ready = [name for name in HORIZONS if isinstance(records.get(name), dict) and (records[name].get("models") or records[name].get("luar_sampel"))]
    if not ready:
        return ""
    name = preferred if preferred in ready else min(ready, key=lambda item: abs(HORIZONS[item] - HORIZONS.get(preferred, 30)))
    record = records[name]
    key = record.get("model_produksi") or record.get("best_model")
    nested = ((record.get("luar_sampel") or {}).get("models") or {}).get(key) or {}
    direct = (record.get("models") or {}).get(key) or {}
    return str(nested.get("label") or direct.get("label") or "")


def shared_forecast_sentence(records: dict | None = None, period: str = "bulan") -> str:
    """Satu kalimat untuk manajer: prediksi harian yang sama mengalir ke keputusan lain."""
    label = production_model_label(records, period)
    who = f" ({label})" if label else ""
    return (
        f"Prediksi qty harian{who} adalah hasil uji walk-forward yang sama. "
        "Angka itu dipakai stok, iklan, flash sale, gudang, dan kalkulator. Rumus safety stock tidak berubah."
    )
