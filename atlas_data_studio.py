
"""
<br>
Atlas Operations Ledger - Adaptive Data Cleaning and Visual Intelligence Studio

Run from the VS Code terminal, inside the folder that holds this file:
    python -m pip install streamlit pandas numpy plotly openpyxl
    python -m streamlit run atlas_data_studio.py

Upload any CSV or Excel file. The tool detects column types (numbers, dates, categories,
identifiers, coordinates, countries), cleans them, and builds charts and maps that fit
whatever the data contains.
"""

from __future__ import annotations

import inspect
import io
import re
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Atlas Operations Ledger",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling (cards carry their own background and text colour, so they stay
# readable in both light and dark Streamlit themes)
# ---------------------------------------------------------------------------

st.markdown(
    """
    <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
        [data-testid="stMetric"] {
            background: #ffffff; border: 1px solid #cbd5e1;
            padding: 14px 16px; border-radius: 12px;
        }
        [data-testid="stMetric"] * {color: #0f172a !important;}
        [data-testid="stMetricLabel"] * {color: #475569 !important; font-weight: 600;}
        .atlas-title {font-size: 2rem; font-weight: 750; letter-spacing: -0.5px;}
        .atlas-sub {opacity: .75; margin-bottom: 1rem;}
        @media (max-width: 768px) {
            .atlas-title {font-size: 1.5rem;}
            .block-container {padding-left: .8rem; padding-right: .8rem;}
        }
    </style>
    """,
    unsafe_allow_html=True,
)

PALETTE = ["#2563eb", "#f97316", "#10b981", "#8b5cf6", "#ef4444",
           "#0891b2", "#d97706", "#db2777", "#355707", "#475569"]
INK = "#0f172a"
GRID = "#e2e8f0"
PLOT_CONFIG = {"responsive": True, "displaylogo": False}


def _supports(func, name: str) -> bool:
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def _stretch(func) -> dict:
    return {"width": "stretch"} if _supports(func, "width") else {"use_container_width": True}


PLOT_W = _stretch(st.plotly_chart)
DF_W = _stretch(st.dataframe)
BTN_W = _stretch(st.button)
DL_W = _stretch(st.download_button)

# ---------------------------------------------------------------------------
# Built-in operations ledger (used when no file is uploaded)
# ---------------------------------------------------------------------------

ORGANIZATIONS = ["Halcyon Retail Group", "Verdant Health Systems", "Ironwood Financial",
                 "Blue Harbor Logistics", "Crestline Manufacturing", "Lumen Energy Partners",
                 "Northgate Education Trust", "Silverleaf Hospitality"]
SITES = [
    ("Harbor Point", "United Arab Emirates", "Dubai", 25.2048, 55.2708, "Middle East"),
    ("Cedar Gate", "United Kingdom", "London", 51.5074, -0.1278, "Europe"),
    ("Meridian Quay", "Singapore", "Singapore", 1.3521, 103.8198, "Asia Pacific"),
    ("Westfield Crossing", "United States", "Chicago", 41.8781, -87.6298, "North America"),
    ("Kingsbridge", "Canada", "Toronto", 43.6532, -79.3832, "North America"),
    ("Amber Court", "Australia", "Sydney", -33.8688, 151.2093, "Asia Pacific"),
    ("Palm Crescent", "Saudi Arabia", "Riyadh", 24.7136, 46.6753, "Middle East"),
    ("Riverstone", "Germany", "Berlin", 52.5200, 13.4050, "Europe"),
]
DEPARTMENTS = ["Operations", "Finance", "Sales", "Technology", "People", "Client Services"]


@st.cache_data(show_spinner=False)
def load_registry() -> pd.DataFrame:
    rng = np.random.default_rng(4187)
    months = pd.date_range("2025-01-01", "2025-12-01", freq="MS")
    rows = []
    for oi, org in enumerate(ORGANIZATIONS):
        for si, (branch, country, city, lat, lon, region) in enumerate(SITES):
            base_rev = rng.uniform(180_000, 720_000)
            base_cost = base_rev * rng.uniform(0.52, 0.76)
            base_people = int(rng.integers(18, 145))
            season = 1 + 0.08 * np.sin(np.linspace(0, 2 * np.pi, len(months)))
            for mi, month in enumerate(months):
                rows.append({
                    "Record ID": f"AX-{oi + 1:02d}{si + 1:02d}-{mi + 1:03d}",
                    "Organization": org, "Branch": branch, "Region": region,
                    "Country": country, "City": city, "Latitude": lat, "Longitude": lon,
                    "Department": DEPARTMENTS[(oi + si + mi) % len(DEPARTMENTS)],
                    "Month": month,
                    "Revenue": round(base_rev * season[mi] * rng.normal(1, .085), 2),
                    "Operating Cost": round(base_cost * rng.normal(1, .095), 2),
                    "Headcount": max(8, int(base_people * rng.normal(1, .06))),
                    "Customer Score": round(float(np.clip(rng.normal(79, 8.5), 42, 99)), 1),
                })
    df = pd.DataFrame(rows)
    df.loc[rng.choice(df.index, 22, replace=False), "Revenue"] = np.nan
    df.loc[rng.choice(df.index, 16, replace=False), "Customer Score"] = np.nan
    df.loc[rng.choice(df.index, 9, replace=False), "Department"] = np.nan
    out = rng.choice(df.index, 7, replace=False)
    df.loc[out, "Operating Cost"] *= rng.uniform(3.6, 5.1, len(out))
    ws = rng.choice(df.index, 24, replace=False)
    df.loc[ws, "Organization"] = "  " + df.loc[ws, "Organization"] + " "
    dup = df.iloc[rng.choice(df.index, 11, replace=False)].copy()
    return pd.concat([df, dup], ignore_index=True).sample(frac=1, random_state=77).reset_index(drop=True)


# ---------------------------------------------------------------------------
# File loading
# ---------------------------------------------------------------------------

def detect_header_row(raw: pd.DataFrame, scan: int = 20) -> int:
    """Find the first row that looks like a header (mostly filled, mostly text)."""
    width = raw.shape[1]
    for i in range(min(scan, len(raw))):
        row = raw.iloc[i]
        filled = row.notna().sum()
        texty = sum(isinstance(v, str) for v in row if pd.notna(v))
        if width and filled >= max(2, 0.6 * width) and texty >= 0.6 * filled:
            return i
    return 0


def read_upload(name: str, data: bytes, sheet: Optional[str], header_row: Optional[int]) -> Tuple[pd.DataFrame, int]:
    lower = name.lower()
    if lower.endswith(".csv") or lower.endswith(".txt") or lower.endswith(".tsv"):
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                raw = pd.read_csv(io.BytesIO(data), header=None, sep=None, engine="python",
                                  encoding=enc, dtype=object)
                break
            except Exception:
                raw = None
        if raw is None:
            raise ValueError("The file could not be decoded as text.")
    else:
        raw = pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0, header=None, dtype=object)

    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        raise ValueError("The selected sheet has no data.")
    hdr = detect_header_row(raw) if header_row is None else min(header_row, len(raw) - 1)
    frame = raw.iloc[hdr + 1:].copy()
    frame.columns = [("Column " + str(i + 1)) if pd.isna(c) else str(c) for i, c in enumerate(raw.iloc[hdr])]
    return frame.reset_index(drop=True), hdr


# ---------------------------------------------------------------------------
# Cleaning engine
# ---------------------------------------------------------------------------

NULL_TOKENS = {"", "na", "n/a", "nan", "null", "none", "nil", "-", "--", "?", "#n/a", "#value!", "#div/0!", "missing"}


@dataclass
class CleaningOptions:
    normalize_names: bool = True
    trim_text: bool = True
    standardize_nulls: bool = True
    drop_empty: bool = True
    remove_duplicates: bool = True
    convert_numbers: bool = True
    convert_dates: bool = True
    fix_coordinates: bool = True
    fill_numeric: str = "Median"
    fill_text: str = "Mode"
    cap_outliers: bool = False


@dataclass
class CleaningReport:
    rows_before: int = 0
    rows_after: int = 0
    cols_before: int = 0
    cols_after: int = 0
    duplicates_removed: int = 0
    empty_rows_removed: int = 0
    empty_cols_removed: int = 0
    nulls_standardized: int = 0
    values_filled: int = 0
    outliers_capped: int = 0
    invalid_coordinates: int = 0
    conversions: List[str] = field(default_factory=list)
    renamed: List[str] = field(default_factory=list)

    def table(self) -> pd.DataFrame:
        return pd.DataFrame([
            ("Rows before", self.rows_before), ("Rows after", self.rows_after),
            ("Columns before", self.cols_before), ("Columns after", self.cols_after),
            ("Duplicate rows removed", self.duplicates_removed),
            ("Empty rows removed", self.empty_rows_removed),
            ("Empty columns removed", self.empty_cols_removed),
            ("Placeholder nulls standardized", self.nulls_standardized),
            ("Missing values filled", self.values_filled),
            ("Outliers capped", self.outliers_capped),
            ("Invalid coordinates blanked", self.invalid_coordinates),
            ("Columns converted", len(self.conversions)),
        ], columns=["Action", "Result"])


def tidy_name(name: str) -> str:
    text = re.sub(r"\s+", " ", re.sub(r"[_\n\r\t]+", " ", str(name))).strip()
    words = []
    for w in text.split(" "):
        words.append(w if (w.isupper() or any(c.isupper() for c in w[1:])) else w.capitalize())
    return " ".join(words) or "Column"


def unique_names(names: List[str]) -> List[str]:
    seen: Dict[str, int] = {}
    result = []
    for n in names:
        if n in seen:
            seen[n] += 1
            result.append(f"{n} {seen[n]}")
        else:
            seen[n] = 1
            result.append(n)
    return result


def to_number(series: pd.Series) -> Tuple[pd.Series, float]:
    """Parse numbers written as text: currency, thousands separators, percents, (negatives)."""
    s = series.astype("string").str.strip()
    negative = s.str.match(r"^\(.*\)$").fillna(False)
    s = s.str.replace(r"[\(\)]", "", regex=True)
    s = s.str.replace(r"(?i)\b(aed|usd|eur|gbp|sar|inr)\b", "", regex=True)
    s = s.str.replace(r"[$€£¥%\s]", "", regex=True)
    if s.str.contains(r"^\d{1,3}(\.\d{3})+,\d+$", regex=True).fillna(False).mean() > 0.5:
        s = s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        s = s.str.replace(",", "", regex=False)
    num = pd.to_numeric(s, errors="coerce")
    num = num.where(~negative, -num.abs())
    nonnull = series.notna().sum()
    ratio = float(num.notna().sum() / nonnull) if nonnull else 0.0
    return num.astype(float), ratio


def clean_frame(source: pd.DataFrame, opt: CleaningOptions) -> Tuple[pd.DataFrame, CleaningReport]:
    rep = CleaningReport(rows_before=len(source), cols_before=source.shape[1])
    df = source.copy()

    old = [str(c) for c in df.columns]
    new = [tidy_name(c) if opt.normalize_names else str(c).strip() for c in old]
    df.columns = unique_names(new)
    rep.renamed = [f"{o} → {n}" for o, n in zip(old, df.columns) if o != n]

    obj_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("string", "category")]

    if opt.trim_text:
        for c in obj_cols:
            df[c] = df[c].map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)

    if opt.standardize_nulls:
        for c in obj_cols:
            mask = df[c].map(lambda v: isinstance(v, str) and v.strip().lower() in NULL_TOKENS)
            rep.nulls_standardized += int(mask.sum())
            df.loc[mask, c] = np.nan

    if opt.drop_empty:
        before_c = df.shape[1]
        df = df.dropna(axis=1, how="all")
        rep.empty_cols_removed = before_c - df.shape[1]
        before_r = len(df)
        df = df.dropna(how="all")
        rep.empty_rows_removed = before_r - len(df)

    for c in list(df.columns):
        col = df[c]
        if pd.api.types.is_bool_dtype(col) or pd.api.types.is_numeric_dtype(col) or pd.api.types.is_datetime64_any_dtype(col):
            continue
        nonnull = col.dropna()
        if nonnull.empty:
            continue
        if opt.convert_numbers:
            num, ratio = to_number(col)
            if ratio >= 0.85:
                whole = num.dropna()
                if len(whole) == len(num) and len(whole) and (whole % 1 == 0).all() and whole.abs().max() < 9e15:
                    num = num.astype("int64")
                df[c] = num
                rep.conversions.append(f"{c}: text → number")
                continue
        if opt.convert_dates:
            sample = nonnull.astype(str)
            looks_date = sample.str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{2,4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4}|^\d{4}-\d{2}$", regex=True).mean()
            if looks_date >= 0.85 or any(k in c.lower() for k in ("date", "month", "period", "time", "day")) and looks_date >= 0.5:
                p1 = pd.to_datetime(col, errors="coerce", dayfirst=False)
                p2 = pd.to_datetime(col, errors="coerce", dayfirst=True)
                parsed = p2 if p2.notna().sum() > p1.notna().sum() else p1
                if parsed.notna().sum() / len(nonnull) >= 0.85:
                    df[c] = parsed
                    rep.conversions.append(f"{c}: text → date")

    if opt.fix_coordinates:
        lat_c, lon_c = find_coordinate_columns(df)
        if lat_c:
            bad = df[lat_c].notna() & ~df[lat_c].between(-90, 90)
            rep.invalid_coordinates += int(bad.sum())
            df.loc[bad, lat_c] = np.nan
        if lon_c:
            bad = df[lon_c].notna() & ~df[lon_c].between(-180, 180)
            rep.invalid_coordinates += int(bad.sum())
            df.loc[bad, lon_c] = np.nan

    if opt.remove_duplicates:
        before = len(df)
        df = df.drop_duplicates()
        rep.duplicates_removed = before - len(df)

    roles = detect_roles(df)
    protected = {c for c, r in roles.items() if r in ("lat", "lon", "id", "year")}

    if opt.cap_outliers:
        for c in df.columns:
            if roles.get(c) == "numeric" and c not in protected:
                q1, q3 = df[c].quantile([.25, .75])
                iqr = q3 - q1
                if iqr > 0:
                    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    n = int(((df[c] < lo) | (df[c] > hi)).sum())
                    if n:
                        df[c] = df[c].clip(lo, hi)
                        rep.outliers_capped += n

    if opt.fill_numeric != "Leave blank":
        for c in df.columns:
            if roles.get(c) == "numeric":
                n = int(df[c].isna().sum())
                if n:
                    if opt.fill_numeric == "Median":
                        val = df[c].median()
                    elif opt.fill_numeric == "Mean":
                        val = df[c].mean()
                    else:
                        val = 0
                    df[c] = df[c].fillna(val)
                    rep.values_filled += n

    if opt.fill_text != "Leave blank":
        for c in df.columns:
            if roles.get(c) in ("category", "text", "country"):
                n = int(df[c].isna().sum())
                if n:
                    if opt.fill_text == "Mode" and df[c].mode(dropna=True).size:
                        val = df[c].mode(dropna=True).iloc[0]
                    else:
                        val = "Unspecified"
                    df[c] = df[c].fillna(val)
                    rep.values_filled += n

    df = df.reset_index(drop=True)
    rep.rows_after, rep.cols_after = len(df), df.shape[1]
    return df, rep


# ---------------------------------------------------------------------------
# Column role detection (adapts the dashboard to any dataset)
# ---------------------------------------------------------------------------

def find_coordinate_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    lat = lon = None
    for c in df.columns:
        name = re.sub(r"[^a-z]", "", c.lower())
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if lat is None and name in ("lat", "latitude", "ylat", "latdeg", "geolat", "locationlat") or (lat is None and name.endswith("latitude")):
            lat = c
        if lon is None and name in ("lon", "lng", "long", "longitude", "xlon", "londeg", "geolon", "locationlon") or (lon is None and name.endswith("longitude")):
            lon = c
    return lat, lon


def detect_roles(df: pd.DataFrame) -> Dict[str, str]:
    roles: Dict[str, str] = {}
    lat, lon = find_coordinate_columns(df)
    n = max(len(df), 1)
    for c in df.columns:
        s = df[c]
        name = c.lower()
        nun = s.nunique(dropna=True)
        if c == lat:
            roles[c] = "lat"
        elif c == lon:
            roles[c] = "lon"
        elif pd.api.types.is_datetime64_any_dtype(s):
            roles[c] = "datetime"
        elif pd.api.types.is_bool_dtype(s):
            roles[c] = "category"
        elif pd.api.types.is_numeric_dtype(s):
            non = s.dropna()
            intlike = len(non) > 0 and (non % 1 == 0).all()
            id_name = bool(re.search(r"(^|\s)(id|uuid|guid|key|code|number|no|ref|index)$", name))
            if id_name and intlike and nun > 0.8 * n:
                roles[c] = "id"
            elif intlike and non.between(1900, 2100).all() and "year" in name:
                roles[c] = "year"
            elif intlike and nun <= 12 and nun / n < 0.05 and len(non) > 50:
                roles[c] = "category"
            else:
                roles[c] = "numeric"
        else:
            if re.search(r"country|nation", name):
                roles[c] = "country"
            elif nun > 0.9 * n and n > 20 and (re.search(r"(id|code|number|ref|name|email|phone)$", name) or nun == n):
                roles[c] = "id"
            elif nun <= max(60, 0.05 * n) or nun <= 12:
                roles[c] = "category"
            else:
                roles[c] = "text"
    return roles


def cols_of(roles: Dict[str, str], *kinds: str) -> List[str]:
    return [c for c, r in roles.items() if r in kinds]


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def style(fig: go.Figure, title: str, height: int = 400) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK)),
        height=height, template="plotly_white",
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        font=dict(family="Arial, sans-serif", size=13, color=INK),
        margin=dict(l=20, r=20, t=60, b=30),
        hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK, size=13), bordercolor="#94a3b8"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                    font=dict(color=INK)),
        colorway=PALETTE,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#94a3b8",
                     tickfont=dict(color=INK), title_font=dict(color=INK))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor="#94a3b8",
                     tickfont=dict(color=INK), title_font=dict(color=INK))
    return fig


def show(builder, key: str):
    """Render a chart; a failure in one chart never breaks the rest of the page."""
    try:
        fig = builder()
        if fig is None:
            return
        st.plotly_chart(fig, key=key, config=PLOT_CONFIG, theme=None, **PLOT_W)
    except Exception as exc:
        st.info(f"This chart could not be drawn for the current selection ({type(exc).__name__}: {exc}).")


AGGS = {"Sum": "sum", "Average": "mean", "Median": "median", "Maximum": "max", "Minimum": "min", "Count": "count"}


def aggregate(df: pd.DataFrame, by, measure: Optional[str], agg: str) -> pd.DataFrame:
    by = [by] if isinstance(by, str) else list(by)
    if agg == "Count" or measure is None:
        out = df.groupby(by, dropna=False).size().reset_index(name="Value")
    else:
        out = df.groupby(by, dropna=False)[measure].agg(AGGS[agg]).reset_index(name="Value")
    return out


def auto_freq(series: pd.Series) -> str:
    span = (series.max() - series.min()).days if series.notna().any() else 0
    if span <= 45:
        return "D"
    if span <= 180:
        return "W"
    if span <= 365 * 6:
        return "MS"
    return "YS"


FREQ_LABELS = {"Auto": None, "Day": "D", "Week": "W", "Month": "MS", "Quarter": "QS", "Year": "YS"}


def trend_chart(df, date_col, measure, agg, freq_choice, split):
    d = df.dropna(subset=[date_col])
    if d.empty:
        return None
    freq = FREQ_LABELS[freq_choice] or auto_freq(d[date_col])
    d = d.assign(_p=d[date_col].dt.to_period({"MS": "M", "QS": "Q", "YS": "Y", "D": "D", "W": "W"}[freq]).dt.start_time)
    by = ["_p"] + ([split] if split else [])
    if split:
        top = d[split].value_counts().head(6).index
        d = d[d[split].isin(top)]
    g = aggregate(d, by, measure, agg).sort_values("_p")
    label = f"{agg} of {measure}" if measure and agg != "Count" else "Record count"
    fig = px.line(g, x="_p", y="Value", color=split, markers=True, color_discrete_sequence=PALETTE,
                  labels={"_p": date_col, "Value": label})
    if not split:
        fig.update_traces(line=dict(width=3, color=PALETTE[0]), fill="tozeroy", fillcolor="rgba(37,99,235,0.12)")
    fig.update_layout(hovermode="x unified")
    return style(fig, f"{label} over time", 420)


def top_chart(df, cat, measure, agg, top_n):
    g = aggregate(df, cat, measure, agg).dropna(subset=[cat]).sort_values("Value", ascending=False).head(top_n)
    g[cat] = g[cat].astype(str)
    g = g.sort_values("Value")
    label = f"{agg} of {measure}" if measure and agg != "Count" else "Record count"
    fig = px.bar(g, x="Value", y=cat, orientation="h", labels={"Value": label}, color_discrete_sequence=[PALETTE[0]])
    fig.update_traces(texttemplate="%{x:,.3s}", textposition="outside", cliponaxis=False,
                      textfont=dict(color=INK))
    return style(fig, f"Top {len(g)} {cat} by {label.lower()}", max(360, 28 * len(g) + 140))


def share_chart(df, cat, measure, agg):
    g = aggregate(df, cat, measure, agg).dropna(subset=[cat])
    g = g[g["Value"] > 0].sort_values("Value", ascending=False)
    if g.empty:
        return None
    if len(g) > 8:
        rest = g.iloc[8:]["Value"].sum()
        g = pd.concat([g.iloc[:8], pd.DataFrame({cat: ["Other"], "Value": [rest]})])
    g[cat] = g[cat].astype(str)
    fig = px.pie(g, names=cat, values="Value", hole=.5, color_discrete_sequence=PALETTE)
    fig.update_traces(textinfo="percent", textfont=dict(color="#ffffff", size=13),
                      marker=dict(line=dict(color="#ffffff", width=2)),
                      hovertemplate="%{label}<br>%{value:,.2f} (%{percent})<extra></extra>")
    return style(fig, f"Share of {cat}", 400)


def distribution_chart(df, measure):
    fig = px.histogram(df, x=measure, nbins=30, marginal="box", color_discrete_sequence=[PALETTE[2]])
    fig.update_traces(marker_line_color="#ffffff", marker_line_width=1)
    return style(fig, f"Distribution of {measure}", 400)


def scatter_chart(df, x, y, color):
    d = df.dropna(subset=[x, y])
    if len(d) > 5000:
        d = d.sample(5000, random_state=1)
    fig = px.scatter(d, x=x, y=y, color=color, opacity=.75, color_discrete_sequence=PALETTE)
    fig.update_traces(marker=dict(size=8, line=dict(width=.5, color="#ffffff")))
    return style(fig, f"{y} vs {x}", 400)


def correlation_chart(df, numeric_cols):
    cols = numeric_cols[:14]
    corr = df[cols].corr()
    fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
    fig.update_xaxes(tickangle=-35)
    return style(fig, "Correlation between numeric columns", 430)


def matrix_chart(df, a, b, measure, agg):
    ta = df[a].astype(str).value_counts().head(10).index
    tb = df[b].astype(str).value_counts().head(10).index
    d = df.assign(**{a: df[a].astype(str), b: df[b].astype(str)})
    d = d[d[a].isin(ta) & d[b].isin(tb)]
    g = aggregate(d, [a, b], measure, agg)
    pivot = g.pivot(index=a, columns=b, values="Value")
    fig = px.imshow(pivot, text_auto=".3s", color_continuous_scale="Blues", aspect="auto")
    return style(fig, f"{a} × {b}", 430)


def box_chart(df, cat, measure):
    top = df[cat].astype(str).value_counts().head(10).index
    d = df.assign(**{cat: df[cat].astype(str)})
    d = d[d[cat].isin(top)]
    fig = px.box(d, x=cat, y=measure, color=cat, color_discrete_sequence=PALETTE)
    fig.update_layout(showlegend=False)
    return style(fig, f"{measure} spread by {cat}", 420)


# ---------------------------------------------------------------------------
# Map helpers
# ---------------------------------------------------------------------------

def zoom_for(lat: pd.Series, lon: pd.Series) -> Tuple[dict, float]:
    center = dict(lat=float(lat.mean()), lon=float(lon.mean()))
    span = max(float(lat.max() - lat.min()), float(lon.max() - lon.min()) * 0.6, 1e-6)
    zoom = float(np.clip(np.log2(360 / span) - 0.2, 0.8, 14))
    if span < 1e-3:
        zoom = 9
    return center, zoom


def point_map(df, lat_c, lon_c, label_c, size_c, color_c, agg):
    d = df.dropna(subset=[lat_c, lon_c]).copy()
    if d.empty:
        return None
    keys = [lat_c, lon_c] + ([label_c] if label_c else []) + ([color_c] if color_c and color_c != label_c else [])
    if size_c and agg != "Count":
        g = d.groupby(keys, dropna=False)[size_c].agg(AGGS[agg]).reset_index(name="Value")
    else:
        g = d.groupby(keys, dropna=False).size().reset_index(name="Value")
    if len(g) > 5000:
        g = g.nlargest(5000, "Value")
    g["Marker size"] = (g["Value"].abs().fillna(0) + 1e-9)
    if g["Marker size"].max() == g["Marker size"].min():
        g["Marker size"] = 1.0
    center, zoom = zoom_for(g[lat_c], g[lon_c])
    hover = {c: True for c in keys}
    hover.update({"Value": ":,.2f", "Marker size": False})
    kwargs = dict(lat=lat_c, lon=lon_c, size="Marker size", size_max=38, zoom=zoom, center=center,
                  hover_name=label_c, hover_data=hover, opacity=.8,
                  color=color_c if color_c else None, color_discrete_sequence=PALETTE)
    if hasattr(px, "scatter_map"):
        fig = px.scatter_map(g, map_style="open-street-map", **kwargs)
    else:
        fig = px.scatter_mapbox(g, mapbox_style="open-street-map", **kwargs)
    fig.update_layout(height=580, margin=dict(l=0, r=0, t=50, b=0), paper_bgcolor="#ffffff",
                      title=dict(text="Locations", font=dict(color=INK, size=16)),
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                                  bgcolor="rgba(255,255,255,0.9)", font=dict(color=INK)),
                      hoverlabel=dict(bgcolor="#ffffff", font=dict(color=INK)))
    return fig


def country_map(df, country_c, measure, agg):
    g = aggregate(df, country_c, measure, agg).dropna(subset=[country_c])
    vals = g[country_c].astype(str).str.strip()
    iso3 = vals.str.fullmatch(r"[A-Z]{3}").mean() > .8
    fig = px.choropleth(g, locations=country_c, locationmode="ISO-3" if iso3 else "country names",
                        color="Value", color_continuous_scale="Blues", hover_name=country_c,
                        projection="natural earth")
    fig.update_geos(showcountries=True, countrycolor="#94a3b8", showland=True, landcolor="#f1f5f9",
                    showocean=True, oceancolor="#e0f2fe", bgcolor="#ffffff")
    fig.update_layout(height=560, margin=dict(l=0, r=0, t=50, b=0), paper_bgcolor="#ffffff",
                      title=dict(text="Countries", font=dict(color=INK, size=16)),
                      font=dict(color=INK), coloraxis_colorbar=dict(tickfont=dict(color=INK)))
    return fig


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def money_fmt(v: float) -> str:
    if pd.isna(v):
        return "—"
    a = abs(v)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e4, "K")):
        if a >= limit:
            return f"{v / limit:,.2f}{suffix}"
    return f"{v:,.2f}" if a < 100 and v % 1 else f"{v:,.0f}"


def main():
    st.markdown('<div class="atlas-title">Atlas Operations Ledger</div>', unsafe_allow_html=True)
    st.markdown('<div class="atlas-sub">Upload any CSV or Excel file. The tool detects the column types, cleans the data, and builds charts and maps to match.</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.header("Data source")
        up = st.file_uploader("Upload CSV or Excel", type=["csv", "tsv", "txt", "xlsx", "xlsm", "xls"])
        sheet, header_row = None, None
        if up is not None and up.name.lower().endswith((".xlsx", ".xlsm", ".xls")):
            try:
                sheets = pd.ExcelFile(io.BytesIO(up.getvalue())).sheet_names
                sheet = st.selectbox("Worksheet", sheets)
            except Exception as exc:
                st.error(f"Could not read the workbook: {exc}")
                st.stop()
        if up is not None:
            manual = st.checkbox("Set header row manually", value=False)
            if manual:
                header_row = st.number_input("Header row number", min_value=1, value=1, step=1) - 1

        st.header("Cleaning controls")
        opt = CleaningOptions(
            normalize_names=st.checkbox("Standardize column names", True),
            trim_text=st.checkbox("Trim extra spaces", True),
            standardize_nulls=st.checkbox("Treat N/A, null, '-' as blank", True),
            drop_empty=st.checkbox("Drop fully empty rows and columns", True),
            remove_duplicates=st.checkbox("Remove duplicate rows", True),
            convert_numbers=st.checkbox("Convert text to numbers", True),
            convert_dates=st.checkbox("Convert text to dates", True),
            fix_coordinates=st.checkbox("Blank invalid coordinates", True),
            fill_numeric=st.selectbox("Missing numbers", ["Median", "Mean", "Zero", "Leave blank"]),
            fill_text=st.selectbox("Missing text", ["Mode", "Unspecified", "Leave blank"]),
            cap_outliers=st.checkbox("Cap outliers (IQR)", False),
        )

    if up is not None:
        try:
            raw, hdr = read_upload(up.name, up.getvalue(), sheet, header_row)
            source = f"{up.name}" + (f" · {sheet}" if sheet else "")
        except Exception as exc:
            st.error(f"The file could not be read: {exc}")
            st.stop()
    else:
        raw, source = load_registry(), "Built-in Atlas operations ledger"

    df, rep = clean_frame(raw, opt)
    if df.empty:
        st.warning("No rows remain after cleaning. Relax some cleaning options.")
        st.stop()
    roles = detect_roles(df)
    numeric = cols_of(roles, "numeric")
    cats = cols_of(roles, "category", "country")
    dates = cols_of(roles, "datetime")
    lat_c, lon_c = find_coordinate_columns(df)
    st.caption(f"Active source: {source} · {len(df):,} rows × {df.shape[1]} columns")

    t_quality, t_dash, t_map, t_export = st.tabs(["Data quality", "Dashboard", "Map", "Export"])

    # ---- Data quality -----------------------------------------------------
    with t_quality:
        total = df.shape[0] * df.shape[1]
        miss = int(df.isna().sum().sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", f"{df.shape[1]:,}")
        c3.metric("Completeness", f"{100 * (1 - miss / total):.1f}%" if total else "—")
        c4.metric("Duplicates removed", f"{rep.duplicates_removed:,}")

        left, right = st.columns([1.1, 1])
        with left:
            st.subheader("Missing values by column")
            m = df.isna().sum()
            m = m[m > 0].sort_values()
            if m.empty:
                st.success("No missing values remain.")
            else:
                mf = m.rename("Missing").rename_axis("Column").reset_index()
                show(lambda: style(px.bar(mf, x="Missing", y="Column", orientation="h",
                                          color_discrete_sequence=["#ef4444"]), "Missing values", 340), "q_missing")
        with right:
            st.subheader("Cleaning summary")
            st.dataframe(rep.table(), hide_index=True, **DF_W)
            if rep.conversions or rep.renamed:
                with st.expander("Conversions and renamed columns"):
                    for line in rep.conversions + rep.renamed:
                        st.write("• " + line)

        st.subheader("Detected column types")
        prof = pd.DataFrame({
            "Column": df.columns,
            "Detected as": [roles[c] for c in df.columns],
            "Stored as": [str(df[c].dtype) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
            "Example": [str(df[c].dropna().iloc[0])[:40] if df[c].notna().any() else "" for c in df.columns],
        })
        st.dataframe(prof, hide_index=True, **DF_W)
        st.subheader("Cleaned records")
        st.dataframe(df, height=380, hide_index=True, **DF_W)

    # ---- Dashboard --------------------------------------------------------
    with t_dash:
        filt = df
        with st.expander("Filters", expanded=False):
            fcols = st.columns(3)
            for i, c in enumerate(cats[:6]):
                opts = sorted(df[c].dropna().astype(str).unique())
                pick = fcols[i % 3].multiselect(c, opts, key=f"flt_{c}")
                if pick:
                    filt = filt[filt[c].astype(str).isin(pick)]
            if dates:
                dc = st.selectbox("Date filter column", dates, key="flt_datecol")
                lo, hi = df[dc].min(), df[dc].max()
                if pd.notna(lo) and pd.notna(hi) and lo < hi:
                    rng = st.slider("Date range", lo.to_pydatetime(), hi.to_pydatetime(),
                                    (lo.to_pydatetime(), hi.to_pydatetime()), key="flt_range")
                    filt = filt[filt[dc].between(pd.Timestamp(rng[0]), pd.Timestamp(rng[1]))]
        if filt.empty:
            st.warning("No rows match the filters.")
        else:
            s1, s2, s3, s4 = st.columns(4)
            measure = s1.selectbox("Measure", numeric, key="measure") if numeric else None
            agg = s2.selectbox("Aggregation", list(AGGS) if numeric else ["Count"], key="agg")
            category = s3.selectbox("Group by", cats, key="cat") if cats else None
            date_col = s4.selectbox("Date column", dates, key="datecol") if dates else None

            k = st.columns(4)
            k[0].metric("Rows in view", f"{len(filt):,}")
            if measure:
                k[1].metric(f"Total {measure}", money_fmt(filt[measure].sum()))
                k[2].metric(f"Average {measure}", money_fmt(filt[measure].mean()))
                k[3].metric(f"Peak {measure}", money_fmt(filt[measure].max()))
            else:
                k[1].metric("Numeric columns", "0")
                k[2].metric("Category columns", f"{len(cats)}")
                k[3].metric("Date columns", f"{len(dates)}")

            if date_col:
                o1, o2 = st.columns(2)
                freq_choice = o1.selectbox("Time grouping", list(FREQ_LABELS), key="freq")
                split = o2.selectbox("Split lines by", ["None"] + cats, key="split")
                show(lambda: trend_chart(filt, date_col, measure, agg, freq_choice, None if split == "None" else split), "d_trend")

            if category:
                top_n = st.slider("Items to show", 5, 30, 10, key="topn")
                a, b = st.columns(2)
                with a:
                    show(lambda: top_chart(filt, category, measure, agg, top_n), "d_top")
                with b:
                    show(lambda: share_chart(filt, category, measure, agg), "d_share")

            if measure:
                a, b = st.columns(2)
                with a:
                    show(lambda: distribution_chart(filt, measure), "d_dist")
                with b:
                    if category:
                        show(lambda: box_chart(filt, category, measure), "d_box")

            if len(numeric) >= 2:
                st.subheader("Relationships")
                x1, x2, x3 = st.columns(3)
                xs = x1.selectbox("X axis", numeric, index=0, key="sx")
                ys = x2.selectbox("Y axis", numeric, index=1, key="sy")
                cs = x3.selectbox("Colour by", ["None"] + cats, key="sc")
                a, b = st.columns(2)
                with a:
                    show(lambda: scatter_chart(filt, xs, ys, None if cs == "None" else cs), "d_scatter")
                with b:
                    show(lambda: correlation_chart(filt, numeric), "d_corr")

            if len(cats) >= 2:
                st.subheader("Category cross-view")
                y1, y2 = st.columns(2)
                ca = y1.selectbox("Rows", cats, index=0, key="ma")
                cb = y2.selectbox("Columns", cats, index=1, key="mb")
                if ca != cb:
                    show(lambda: matrix_chart(filt, ca, cb, measure, agg), "d_matrix")

            if not (numeric or cats or dates):
                st.info("This file has no numeric, category, or date columns to chart.")

    # ---- Map --------------------------------------------------------------
    with t_map:
        all_cols = list(df.columns)
        num_all = [c for c in all_cols if pd.api.types.is_numeric_dtype(df[c])]
        countries = cols_of(roles, "country")
        modes = []
        if lat_c and lon_c or len(num_all) >= 2:
            modes.append("Coordinates (latitude / longitude)")
        if countries or any(roles[c] in ("category", "text") for c in all_cols):
            modes.append("Countries")
        if not modes:
            st.info("The map needs latitude and longitude columns, or a column of country names.")
        else:
            mode = st.radio("Map type", modes, horizontal=True, key="mapmode")
            m_measure = st.selectbox("Size / colour by", ["(Record count)"] + numeric, key="mm") if numeric else "(Record count)"
            m_agg = "Count" if m_measure == "(Record count)" else st.selectbox("Aggregation ", list(AGGS)[:-1], key="ma_agg")
            m_col = None if m_measure == "(Record count)" else m_measure
            if mode.startswith("Coord"):
                g1, g2, g3, g4 = st.columns(4)
                la = g1.selectbox("Latitude column", num_all, index=num_all.index(lat_c) if lat_c in num_all else 0, key="mlat")
                lo_ = g2.selectbox("Longitude column", num_all, index=num_all.index(lon_c) if lon_c in num_all else min(1, len(num_all) - 1), key="mlon")
                label_opts = ["None"] + [c for c in all_cols if roles[c] in ("category", "text", "country", "id")]
                lab = g3.selectbox("Label", label_opts, key="mlab")
                col_opts = ["None"] + cats
                colr = g4.selectbox("Colour groups by", col_opts, key="mcol")
                show(lambda: point_map(df, la, lo_, None if lab == "None" else lab, m_col,
                                       None if colr == "None" else colr, m_agg), "map_points")
            else:
                options = countries or [c for c in all_cols if roles[c] in ("category", "text")]
                cc = st.selectbox("Country column", options, key="mcc")
                show(lambda: country_map(df, cc, m_col, m_agg), "map_country")

    # ---- Export -----------------------------------------------------------
    with t_export:
        st.subheader("Download the cleaned dataset")
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Cleaned Data")
            rep.table().to_excel(writer, index=False, sheet_name="Cleaning Report")
            prof.to_excel(writer, index=False, sheet_name="Column Types")
        e1, e2 = st.columns(2)
        e1.download_button("Download cleaned CSV", csv_bytes, "atlas_cleaned.csv", "text/csv", **DL_W)
        e2.download_button("Download Excel workbook", buf.getvalue(), "atlas_cleaned.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", **DL_W)
        st.subheader("Audit trail")
        st.dataframe(rep.table(), hide_index=True, **DF_W)


main()
