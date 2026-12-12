"""Rekomendasi › Rencana sales: satu tindakan per SKU menuju penjualan."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.core.sales_plan import build_plan
from src.ui.common import card, download_excel, forecast_link_text, fmt_num
from src.utils.format import show_table

FOCUS = (
    "Restock, tahan iklan",
    "Perbaiki nama dan deskripsi",
    "Jangan naikkan stok",
    "Siapkan stok sebelum kampanye",
)


def show_sales_plan(table: pd.DataFrame, orders: pd.DataFrame | None) -> None:
    plan = build_plan(table, orders)
    st.caption(
        forecast_link_text()
        + " Rencana ini memilih satu tindakan dari prediksi, stok, pola permintaan, dan iklan yang sudah tersimpan. "
        "Rumus prediksi dan safety stock tidak berubah."
    )
    if plan.empty:
        st.write("Belum ada SKU pada analisa ini.")
        return
    counts = plan["Tindakan"].value_counts()
    columns = st.columns(len(FOCUS))
    for column, label in zip(columns, FOCUS):
        card(column, label, fmt_num(int(counts.get(label, 0))))
    st.caption(
        "Borongan = satu pesanan minimal 3 unit dan minimal 30% qty SKU itu. "
        "Lonjakan kampanye = minimal 25% qty jatuh di tanggal kembar (1.1, 2.2, …, 12.12). "
        "Hari sepi di luar tanggal itu bukan berarti permintaan hilang."
    )
    options = ["Semua", *counts.index.tolist()]
    picked = st.selectbox(
        "Tindakan",
        options,
        format_func=lambda name: name if name == "Semua" else f"{name} · {int(counts[name])}",
        key="sales-plan-filter",
    )
    view = plan if picked == "Semua" else plan.loc[plan["Tindakan"].eq(picked)]
    shown = view[["Tindakan", "Pola", "Status stok", "Produk", "Prediksi bulan", "Alasan", "SKU", "Prediksi sales", "Tuas"]]
    show_table(
        shown,
        kinds={"Prediksi bulan": "count", "Prediksi sales": "money"},
        max_height=640,
        column_config={
            "Tindakan": st.column_config.TextColumn(width="medium"),
            "Pola": st.column_config.TextColumn(width="small"),
            "Produk": st.column_config.TextColumn(width="medium"),
            "Alasan": st.column_config.TextColumn(width="large"),
        },
    )
    download_excel(
        shown,
        "rencana_sales.xlsx",
        key="xl-sales-plan",
        label="Unduh rencana sales",
    )
