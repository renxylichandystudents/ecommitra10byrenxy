"""Papan ranking pasar Shopee (kolom Time, Tipe, Sub Kategori) → posisi Mitra10, jenis yang menang, dan saran judul.

Dipakai tab Tren pasar & SEO di Rekomendasi › Ranking kategori. Bukan alat terpisah: masukannya hasil
`ranking_kpi.parse_upload`, keluarannya disandingkan dengan katalog prediksi (pred_harian × 30).
"""

from __future__ import annotations

import re

import pandas as pd

from src.core import ranking_kpi as K
from src.core.category_rank import STOP
from src.core.category_rank import _tokens as word_tokens

# Satuan yang dicari pembeli ("15 liter", "200 watt") jangan dibuang bersama kata umum.
_KEEP = {"liter", "watt", "cm", "mm", "ml", "kg"}
_FUNCTION = STOP - _KEEP
_GENERIC = {"Home & Living", "Bathroom", "Home Appliances", "Tools & Home Improvement", "Home Care Supplies"}
# Jangan tempel kata jenis/bahan yang berlawanan dengan judul yang sudah ada.
_OPPOSITES = (
    ({"baja", "besi"}, {"upvc", "pvc", "aluminium", "alumunium", "kayu"}),
    ({"handuk", "towel"}, {"kloset", "closet", "shower", "keran", "wastafel", "toilet"}),
    ({"kasur", "springbed", "matras", "busa"}, {"kloset", "closet", "pintu", "jendela", "shower", "keran", "toilet"}),
    ({"pintu"}, {"jendela"}),
    ({"duduk", "piece"}, {"jongkok", "squat"}),
    ({"soft", "close"}, {"jongkok", "squat"}),
    ({"listrik", "elektrik"}, {"gas"}),
)


def search_tokens(text: object) -> list[str]:
    """Token judul untuk SEO. Angka disimpan bila diikuti satuan (15 liter, 200 watt)."""
    raw = re.findall(r"[a-z0-9]+", str(text or "").lower())
    out = []
    for i, word in enumerate(raw):
        nxt = raw[i + 1] if i + 1 < len(raw) else ""
        if word.isdigit():
            if nxt in _KEEP:
                out.append(word)
            continue
        if word in _FUNCTION or len(word) <= 2 or re.fullmatch(r"[a-z]?\d+[a-z]*", word):
            continue
        out.append(word)
    return out


def _conflicts(phrase: str, title: str) -> bool:
    phrase_words = set(search_tokens(phrase))
    mine = set(search_tokens(title))
    for left, right in _OPPOSITES:
        if (phrase_words & left and mine & right) or (phrase_words & right and mine & left):
            return True
    return False


def _brand_locked(phrase: str, titles: list[str], shop_words: set[str]) -> bool:
    """Frasa yang hampir selalu muncul bersama nama toko (merek/seri pesaing, misalnya Andris)."""
    need = set(phrase.split())
    hits = [title for title in titles if need <= set(search_tokens(title))]
    if len(hits) < 2:
        return False
    counts: dict[str, int] = {}
    for title in hits:
        for word in set(search_tokens(title)) & shop_words:
            counts[word] = counts.get(word, 0) + 1
    if not counts:
        return False
    return max(counts.values()) / len(hits) >= 0.75

SEJALAN = "Sejalan"
TERTINGGAL = "Tertinggal"
JENIS_NAIK = "Jenis lagi naik"
TAK_TERLIHAT = "Belum terlihat"
STATUS_ORDER = (SEJALAN, JENIS_NAIK, TERTINGGAL, TAK_TERLIHAT)

# Nama di file Shopee → bahasa yang dipakai manajer toko.
ID_LABELS = {
    "Toilet Bowls, Seats & Cover": "Kloset & dudukan",
    "Doors & Windows": "Pintu & jendela",
    "Showerheads & Bidet Sprays": "Shower & semprotan",
    "Bathroom Racks & Cabinet": "Rak & kabinet kamar mandi",
    "Soap Dispensers, Holders, Boxes": "Dispenser sabun",
    "Toothbrush Holders & Toothpaste Dispensers": "Tempat sikat gigi",
    "Trash & Recycling Bins": "Tempat sampah",
    "Water Heater": "Pemanas air",
    "Bathroom": "Kamar mandi (semua)",
    "Home & Living": "Home & Living (semua)",
    "Home Appliances": "Peralatan rumah",
    "Tools & Home Improvement": "Perkakas",
    "Home Care Supplies": "Perawatan rumah",
}

# Dipakai hanya untuk menandai daftar yang judulnya tidak sesuai nama kategorinya.
_LABEL_HINT = {
    "Toilet Bowls, Seats & Cover": r"toilet|kloset|closet|\bwc\b",
    "Doors & Windows": r"pintu|\bdoor\b|jendela|window",
    "Showerheads & Bidet Sprays": r"shower|bidet",
    "Bathroom Racks & Cabinet": r"\brak\b|cabinet|wastafel|kabinet",
    "Soap Dispensers, Holders, Boxes": r"sabun|dispenser|\bsoap\b",
    "Toothbrush Holders & Toothpaste Dispensers": r"sikat|toothbrush|odol",
    "Trash & Recycling Bins": r"sampah|trash|\btong\b",
    "Water Heater": r"water heater|pemanas",
}

_PACKING = re.compile(r"\s*\[INCLUDE PACKING KAYU\]\s*", re.I)


def display_category(name: object) -> str:
    raw = str(name or "").strip()
    gloss = ID_LABELS.get(raw)
    if not gloss or gloss.lower() == raw.lower():
        return raw or "–"
    return f"{gloss} ({raw})"


def _with_period(rows: pd.DataFrame) -> pd.DataFrame:
    out = rows.copy()
    out["periode_id"] = out["periode"].map(lambda v: K.parse_period(v) or str(v or ""))
    out["dasar"] = out["dasar"].fillna("").astype(str).replace({"": K.ANY_BASIS})
    out["kategori"] = out["kategori"].fillna("").astype(str)
    out["ours"] = out["ours"].astype(bool)
    return out


def latest_month(rows: pd.DataFrame | None) -> str:
    """Periode bulan terakhir (bukan kuartal). Kosong bila belum ada bulan."""
    if rows is None or rows.empty or "periode" not in rows.columns:
        return ""
    ids = []
    for value in rows["periode"].unique():
        pid = K.parse_period(value) or str(value or "")
        if pid and K.level_of(pid) == "Bulan":
            ids.append(pid)
    if not ids:
        return ""
    return sorted(set(ids), key=K.end_key)[-1]


def _slice(rows: pd.DataFrame, periode_id: str, dasar: str) -> pd.DataFrame:
    data = _with_period(rows)
    part = data.loc[(data["periode_id"] == periode_id) & (data["dasar"] == dasar)]
    if part.empty and dasar:
        part = data.loc[data["periode_id"] == periode_id]
    return part


def mitra_board(rows: pd.DataFrame | None, *, dasar: str = "Sales", months_only: bool = True) -> pd.DataFrame:
    """Satu baris per periode × kategori: peringkat terbaik Mitra10 dan pemenang daftar."""
    cols = ["Periode", "Dasar", "Grup", "Kategori", "Kategori tampilan", "Peringkat Mitra", "Produk Mitra",
            "Jumlah produk Mitra", "Toko peringkat 1", "Produk peringkat 1", "Di Top 10", "Di Top 20"]
    if rows is None or rows.empty:
        return pd.DataFrame(columns=cols)
    data = _with_period(rows)
    if dasar:
        data = data.loc[data["dasar"] == dasar]
    if months_only:
        data = data.loc[data["periode_id"].map(lambda p: K.level_of(str(p)) == "Bulan")]
    out = []
    if data.empty:
        return pd.DataFrame(columns=cols)
    for (pid, kat), part in data.groupby(["periode_id", "kategori"], sort=False):
        mine = part.loc[part["ours"]].sort_values("rank")
        top = part.sort_values("rank")
        winner = top.iloc[0]
        best = int(mine["rank"].iloc[0]) if not mine.empty else None
        out.append({
            "Periode": K.period_label(str(pid)) if re.fullmatch(r"20\d{2}-\d{2}", str(pid)) else str(pid),
            "_id": str(pid),
            "Dasar": dasar or str(part["dasar"].iloc[0]),
            "Grup": str(part["grup"].iloc[0] or ""),
            "Kategori": kat,
            "Kategori tampilan": display_category(kat),
            "Peringkat Mitra": best,
            "Produk Mitra": mine["product"].iloc[0] if not mine.empty else "",
            "Jumlah produk Mitra": int(mine["product"].nunique()) if not mine.empty else 0,
            "Toko peringkat 1": winner["shop"],
            "Produk peringkat 1": winner["product"],
            "Di Top 10": bool(best is not None and best <= 10),
            "Di Top 20": bool(best is not None and best <= 20),
        })
    frame = pd.DataFrame(out, columns=cols + ["_id"])
    frame = frame.assign(_r=frame["Peringkat Mitra"].fillna(10**9)).sort_values(["_id", "_r", "Kategori"])
    return frame.drop(columns="_r").reset_index(drop=True)


def winning_types(rows: pd.DataFrame | None, *, dasar: str = "Sales") -> pd.DataFrame:
    """Jenis yang mengisi puncak daftar pada bulan terakhir: produk #1, toko #1, dan kata yang dipakai banyak judul Top 10."""
    cols = ["Kategori", "Kategori tampilan", "Produk peringkat 1", "Toko peringkat 1", "Kata di Top 10", "Peringkat Mitra", "Produk Mitra"]
    pid = latest_month(rows)
    if not pid:
        return pd.DataFrame(columns=cols)
    part = _slice(rows if rows is not None else pd.DataFrame(), pid, dasar)
    if part.empty:
        return pd.DataFrame(columns=cols)
    out = []
    for kat, g in part.groupby("kategori", sort=False):
        top = g.loc[g["rank"] <= 10].sort_values("rank")
        if top.empty:
            top = g.sort_values("rank").head(10)
        gaps_source = top.loc[~top["ours"]] if (~top["ours"]).any() else top
        words = _shared_keywords(gaps_source["product"].tolist(), gaps_source["shop"].tolist(), limit=6)
        mine = g.loc[g["ours"]].sort_values("rank")
        winner = top.iloc[0]
        out.append({
            "Kategori": kat,
            "Kategori tampilan": display_category(kat),
            "Produk peringkat 1": winner["product"],
            "Toko peringkat 1": winner["shop"],
            "Kata di Top 10": ", ".join(words),
            "Peringkat Mitra": int(mine["rank"].iloc[0]) if not mine.empty else None,
            "Produk Mitra": mine["product"].iloc[0] if not mine.empty else "",
        })
    frame = pd.DataFrame(out, columns=cols)
    return frame.assign(_r=frame["Peringkat Mitra"].fillna(10**9)).sort_values("_r").drop(columns="_r").reset_index(drop=True)


def _shared_keywords(titles: list[str], shops: list[str], *, limit: int = 6) -> list[str]:
    """Frasa/kata yang muncul di ≥30% judul Top dan dipakai lebih dari satu toko (bukan nama merek satu toko)."""
    docs = [search_tokens(t) for t in titles]
    shop_of = [str(shop) for shop in shops]
    n = len(docs)
    if n < 2:
        return []
    shop_words = {w for shop in shop_of for w in search_tokens(shop)}
    uni_n: dict[str, set[int]] = {}
    uni_shop: dict[str, set[str]] = {}
    bi_n: dict[str, set[int]] = {}
    bi_shop: dict[str, set[str]] = {}
    for i, doc in enumerate(docs):
        shop = shop_of[i] if i < len(shop_of) else ""
        for word in dict.fromkeys(w for w in doc if w not in shop_words):
            uni_n.setdefault(word, set()).add(i)
            uni_shop.setdefault(word, set()).add(shop)
        for a, b in dict.fromkeys(zip(doc, doc[1:])):
            if a in shop_words or b in shop_words:
                continue
            phrase = f"{a} {b}"
            bi_n.setdefault(phrase, set()).add(i)
            bi_shop.setdefault(phrase, set()).add(shop)
    need = max(2, int(0.3 * n + 0.999))

    def keep(count: dict, owners: dict) -> list[str]:
        return [key for key, _n in sorted(count.items(), key=lambda kv: (-len(kv[1]), kv[0])) if len(count[key]) >= need and len(owners[key]) >= 2]

    phrases = [p for p in keep(bi_n, bi_shop) if not _brand_locked(p, titles, shop_words)]
    covered = {w for phrase in phrases for w in phrase.split()}
    words = [w for w in keep(uni_n, uni_shop) if w not in covered and not _brand_locked(w, titles, shop_words)]
    return (phrases + words)[:limit]


def keyword_gaps(title: str, titles: list[str], shops: list[str]) -> list[str]:
    """Kata/frasa yang dipakai judul yang menang tetapi belum ada di judul kita."""
    mine = set(search_tokens(title))
    mine_bi = {f"{a} {b}" for a, b in zip(search_tokens(title), search_tokens(title)[1:])}
    gaps = []
    for phrase in _shared_keywords(titles, shops, limit=8):
        if phrase in mine_bi or phrase in mine or set(phrase.split()) <= mine or _conflicts(phrase, title):
            continue
        gaps.append(phrase)
    return gaps[:5]


def suggest_title(title: str, gaps: list[str]) -> str:
    """Judul sekarang plus kata yang menang, tag packing tetap di akhir. Tidak memotong di tengah kata."""
    raw = " ".join(str(title or "").split())
    if not gaps:
        return raw
    tag = ""
    found = _PACKING.search(raw)
    body = raw
    if found:
        tag = found.group(0).strip()
        body = (raw[: found.start()] + raw[found.end() :]).strip(" -")
    extra = []
    low = body.lower()
    for gap in gaps:
        if gap.lower() in low:
            continue
        extra.append(" ".join(part[:1].upper() + part[1:] for part in gap.split()))
        if len(extra) >= 3:
            break
    if not extra:
        return raw
    suggested = f"{body} {' '.join(extra)}".strip()
    if tag:
        suggested = f"{suggested} {tag}"
    if len(suggested) > 255:
        suggested = suggested[:255].rsplit(" ", 1)[0].rstrip(" ,-/")
    return suggested


def seo_suggestions(rows: pd.DataFrame | None, *, dasar: str = "Sales", limit: int = 40) -> pd.DataFrame:
    """Saran judul untuk produk Mitra10, diambil dari judul Top 10 kategori yang sama pada bulan terakhir."""
    cols = ["Kategori", "Kategori tampilan", "Peringkat", "Produk", "Kata kunci yang belum ada", "Usulan judul", "Periode"]
    pid = latest_month(rows)
    if rows is None or rows.empty or not pid:
        return pd.DataFrame(columns=cols)
    part = _slice(rows, pid, dasar)
    if part.empty:
        return pd.DataFrame(columns=cols)
    pools = []
    for kat, g in part.groupby("kategori", sort=False):
        top = g.loc[g["rank"] <= 10].sort_values("rank")
        pool = top if not top.empty else g.sort_values("rank").head(10)
        mine = g.loc[g["ours"]].sort_values("rank")
        pools.append((str(kat), pool["product"].tolist(), pool["shop"].tolist(), mine))
    by_product: dict[str, list[tuple]] = {}
    for kat, titles, shops, mine in pools:
        for rec in mine.itertuples(index=False):
            by_product.setdefault(rec.product, []).append((kat, titles, shops, int(rec.rank)))
    out = []
    for product, options in by_product.items():
        def fit(option: tuple) -> tuple:
            kat, titles, _shops, rank = option
            overlap = len(set(search_tokens(product)) & {w for title in titles for w in search_tokens(title)})
            # Daftar umum (Home & Living, Bathroom) kalah dari subkategori yang judulnya sejenis.
            specific = 0 if kat in _GENERIC else 3
            return (overlap + specific, -rank)

        kat, titles, shops, rank = max(options, key=fit)
        gaps = keyword_gaps(product, titles, shops)
        out.append({
            "Kategori": kat,
            "Kategori tampilan": display_category(kat),
            "Peringkat": rank,
            "Produk": product,
            "Kata kunci yang belum ada": ", ".join(gaps),
            "Usulan judul": suggest_title(product, gaps) if gaps else product,
            "Periode": K.period_label(pid) if re.fullmatch(r"20\d{2}-\d{2}", pid) else pid,
        })
    frame = pd.DataFrame(out, columns=cols)
    if frame.empty:
        return frame
    return frame.sort_values(["Peringkat", "Kategori"]).head(limit).reset_index(drop=True)


def _winning_words(rows: pd.DataFrame, dasar: str) -> dict[str, set[str]]:
    pid = latest_month(rows)
    part = _slice(rows, pid, dasar) if pid else pd.DataFrame()
    found: dict[str, set[str]] = {}
    if part.empty:
        return found
    for kat, g in part.groupby("kategori"):
        top = g.loc[g["rank"] <= 10]
        pool = top if not top.empty else g
        phrases = _shared_keywords(pool["product"].tolist(), pool["shop"].tolist(), limit=8)
        found[str(kat)] = set(phrases) | {word for phrase in phrases for word in phrase.split()}
    return found


def join_forecast(rows: pd.DataFrame | None, catalog: pd.DataFrame | None, *, dasar: str = "Sales") -> pd.DataFrame:
    """Katalog prediksi (nama, sku, qty_bulan, omzet_bulan) × ranking bulan terakhir.

    Status:
    - Sejalan: judul cocok dengan baris ranking dan peringkatnya ≤ 20.
    - Tertinggal: judul cocok, peringkat > 20.
    - Jenis lagi naik: judul tidak ketemu, tetapi jenis produknya sama dengan kata yang menang di suatu kategori.
    - Belum terlihat: tidak ketemu dan jenisnya tidak sedang mengisi Top 10.
    """
    from src.core.category_rank import match_products

    cols = ["Produk", "SKU", "Prediksi unit/bulan", "Prediksi omzet/bulan", "Kategori pasar", "Peringkat pasar",
            "Toko pada peringkat itu", "Status", "Kata kunci yang belum ada", "Usulan judul"]
    if catalog is None or catalog.empty or "nama" not in catalog.columns:
        return pd.DataFrame(columns=cols)
    pid = latest_month(rows) if rows is not None else ""
    part = _slice(rows, pid, dasar) if pid and rows is not None and not rows.empty else pd.DataFrame()
    words = _winning_words(rows, dasar) if rows is not None and not rows.empty else {}
    seo_by_name = {}
    if rows is not None and not rows.empty:
        for rec in seo_suggestions(rows, dasar=dasar, limit=200).to_dict("records"):
            seo_by_name.setdefault(rec["Produk"], rec)
    matched_rank: dict[int, pd.Series] = {}
    cat = catalog.reset_index(drop=True)
    if not part.empty:
        indexes = match_products(part["product"], cat)
        work = part.copy()
        work["_i"] = indexes.to_numpy()
        hit = work.loc[work["_i"].notna()].sort_values("rank")
        for idx, group in hit.groupby(hit["_i"].astype(int), sort=False):
            matched_rank[int(idx)] = group.iloc[0]
    out = []
    for i, rec in cat.iterrows():
        hit = matched_rank.get(int(i))
        name = str(rec.get("nama", ""))
        gaps, title, category, rank, shop = "", "", "", None, ""
        if hit is not None:
            rank = int(hit["rank"])
            shop = str(hit["shop"])
            category = str(hit["kategori"])
            status = SEJALAN if rank <= 20 else TERTINGGAL
            if bool(hit["ours"]) and str(hit["product"]) in seo_by_name:
                tip = seo_by_name[str(hit["product"])]
                gaps = tip["Kata kunci yang belum ada"]
                title = tip["Usulan judul"]
            else:
                pool = part.loc[(part["kategori"] == category) & (part["rank"] <= 10)]
                gap_list = keyword_gaps(name, pool["product"].tolist(), pool["shop"].tolist())
                gaps = ", ".join(gap_list)
                title = suggest_title(name, gap_list) if gap_list else name
        else:
            tokens = set(word_tokens(name))
            best_cat, score = "", 0
            for kat, kws in words.items():
                overlap = len(tokens & kws)
                if overlap > score:
                    best_cat, score = kat, overlap
            if score >= 2:
                status = JENIS_NAIK
                category = best_cat
                pool = part.loc[(part["kategori"] == best_cat) & (part["rank"] <= 10)] if not part.empty else pd.DataFrame()
                gap_list = keyword_gaps(name, pool["product"].tolist(), pool["shop"].tolist()) if not pool.empty else []
                gaps = ", ".join(gap_list)
                title = suggest_title(name, gap_list) if gap_list else ""
            else:
                status = TAK_TERLIHAT
        out.append({
            "Produk": name,
            "SKU": str(rec.get("sku", "")),
            "Prediksi unit/bulan": rec.get("qty_bulan"),
            "Prediksi omzet/bulan": rec.get("omzet_bulan"),
            "Kategori pasar": display_category(category) if category else "",
            "Peringkat pasar": rank,
            "Toko pada peringkat itu": shop,
            "Status": status,
            "Kata kunci yang belum ada": gaps,
            "Usulan judul": title,
        })
    frame = pd.DataFrame(out, columns=cols)
    order = {name: i for i, name in enumerate(STATUS_ORDER)}
    frame = frame.assign(
        _s=frame["Status"].map(order).fillna(9),
        _q=pd.to_numeric(frame["Prediksi omzet/bulan"], errors="coerce").fillna(0),
    )
    return frame.sort_values(["_s", "_q"], ascending=[True, False]).drop(columns=["_s", "_q"]).reset_index(drop=True)


def suspect_lists(rows: pd.DataFrame | None) -> list[str]:
    """Daftar yang nama kategorinya tidak cocok dengan judul di dalamnya (label geser di file)."""
    if rows is None or rows.empty:
        return []
    data = _with_period(rows)
    notes = []
    for (pid, dasar, kat), g in data.groupby(["periode_id", "dasar", "kategori"], sort=False):
        hint = _LABEL_HINT.get(str(kat))
        if not hint or len(g) < 8:
            continue
        share = g["product"].astype(str).str.contains(hint, case=False, regex=True).mean()
        if share < 0.5:
            label = K.period_label(str(pid)) if re.fullmatch(r"20\d{2}(-\d{2}|-Q\d|-S\d)?", str(pid)) else str(pid)
            notes.append(f"{label} · {display_category(kat)} · {dasar}: hanya {share * 100:.0f}% judul yang cocok dengan nama kategorinya")
    return notes
