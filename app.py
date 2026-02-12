import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# =========================
# THEME ENTREPRISE
# =========================
plt.style.use("seaborn-v0_8-whitegrid")
CORP_BLUE = "#002B5B"
CORP_ORANGE = "#F28C28"
CORP_RED = "#C1121F"
CORP_GREY = "#2E2E2E"

st.set_page_config(page_title="Dashboard Prévision Sinistres", layout="wide")
st.markdown(
    "<h1 style='color:#002B5B;'>📊 Dashboard Prévision Sinistres</h1>",
    unsafe_allow_html=True
)
st.caption("Date utilisée : DATE_SINISTRE (date de déclaration). Hypothèse : 1 ligne = 1 sinistre.")


# =========================
# IMPORT
# =========================
uploaded = st.file_uploader("📂 Importer une base (CSV / Excel)", type=["csv", "xlsx"])

def read_file(f):
    if f.name.endswith(".csv"):
        return pd.read_csv(f)
    return pd.read_excel(f)


# =========================
# UTILS : DETECTION / NORMALISATION
# =========================
TYPE_HINTS = ["garantie", "type", "sinistre", "itt", "deces", "décès"]
PROD_HINTS = ["produit", "cd_produit", "product"]
NET_HINTS  = ["reseau", "réseau", "canal", "distribution", "cd_reseau", "network"]

def norm(s: str) -> str:
    s = str(s).lower().strip()
    s = s.replace("é","e").replace("è","e").replace("ê","e").replace("à","a").replace("ç","c").replace("ô","o")
    return re.sub(r"[^a-z0-9_]+", "_", s)

def score_col(colname, hints):
    n = norm(colname)
    return sum(1 for h in hints if h in n)

def auto_pick_column(columns, hints):
    scores = [(c, score_col(c, hints)) for c in columns]
    scores.sort(key=lambda x: x[1], reverse=True)
    best, sc = scores[0]
    return best if sc > 0 else None

def normalize_type_values(s):
    x = str(s).strip().lower()
    x = x.replace("é","e").replace("è","e").replace("ê","e").replace("à","a").replace("ç","c")
    if "itt" in x or "incap" in x or "arret" in x:
        return "ITT"
    if "deces" in x or "dece" in x or "mort" in x:
        return "DECES"
    return "AUTRE"


# =========================
# BUILD MONTHLY SERIES
# =========================
def build_monthly(df, date_col, type_col, prod_col, net_col):
    dff = df.copy()

    dff[date_col] = pd.to_datetime(dff[date_col], errors="coerce", dayfirst=True)
    dff = dff.dropna(subset=[date_col])

    # type
    if type_col is not None:
        dff["_TYPE_NORM"] = dff[type_col].apply(normalize_type_values)
    else:
        dff["_TYPE_NORM"] = "TOUT"

    # produit / réseau
    if prod_col is None:
        dff["_PROD"] = "TOUT"
        prod_col = "_PROD"
    if net_col is None:
        dff["_NET"] = "TOUT"
        net_col = "_NET"

    # mois (compatible toutes versions pandas)
    dff["MOIS"] = dff[date_col].values.astype("datetime64[M]").astype("datetime64[ns]")

    g = (
        dff.groupby(["MOIS", "_TYPE_NORM", prod_col, net_col])
           .size()
           .rename("NB_SINISTRES")
           .reset_index()
           .rename(columns={prod_col: "PRODUIT", net_col: "RESEAU"})
    )
    return g


# =========================
# DIAGNOSTICS (STATIONNARITE + STL + ACF/PACF)
# =========================
def diagnostics_time_series(y, period=12, lags=24):

    y = y.asfreq("MS").fillna(0)

    st.subheader("🧪 Diagnostics (stationnarité / saisonnalité)")

    # Série brute
    st.write("### Série brute")
    fig = plt.figure()
    plt.plot(y.index, y.values, color=CORP_BLUE, linewidth=2.2)
    plt.title("Série mensuelle (brute)", color=CORP_GREY)
    plt.xlabel("Mois")
    plt.ylabel("Sinistres")
    st.pyplot(fig)

    # STL
    st.write("### Décomposition STL")
    if len(y) >= 24:
        stl = STL(y, period=period, robust=True).fit()

        fig_trend = plt.figure()
        plt.plot(stl.trend.index, stl.trend.values, color=CORP_BLUE)
        plt.title("Tendance")
        st.pyplot(fig_trend)

        fig_seas = plt.figure()
        plt.plot(stl.seasonal.index, stl.seasonal.values, color=CORP_ORANGE)
        plt.title("Saisonnalité")
        st.pyplot(fig_seas)

        fig_res = plt.figure()
        plt.plot(stl.resid.index, stl.resid.values, color=CORP_GREY)
        plt.title("Résidus")
        st.pyplot(fig_res)
    else:
        st.warning("Pas assez de données pour STL (≥ 24 mois recommandé).")

    # ====== DIFFERENCIATION ======
    y_diff = y.diff().dropna()

    if len(y_diff) < 10:
        st.warning("Pas assez de points pour ACF/PACF.")
        return

    # ADF
    st.write("### Test ADF")
    adf = adfuller(y_diff)
    st.write(f"Stat ADF : {adf[0]:.4f}")
    st.write(f"p-value : {adf[1]:.4f}")

    if adf[1] < 0.05:
        st.success("✅ Série stationnaire après différenciation.")
    else:
        st.warning("⚠️ Série non stationnaire.")

    # ====== ACF ======
    st.write("### ACF (série différenciée)")
    fig_acf, ax_acf = plt.subplots()
    plot_acf(y_diff, lags=min(lags, len(y_diff)-1), ax=ax_acf)
    st.pyplot(fig_acf)

    # ====== PACF ======
    st.write("### PACF (série différenciée)")
    fig_pacf, ax_pacf = plt.subplots()
    plot_pacf(y_diff, lags=min(lags, len(y_diff)-1), method="ywm", ax=ax_pacf)
    st.pyplot(fig_pacf)


# =========================
# ANOMALIES (STL residu z-score)
# =========================
def detect_anomalies(series_ms, period=12, z=3.0):
    s = series_ms.asfreq("MS").fillna(0)
    if len(s) < 24:
        return pd.DataFrame({"date": s.index, "value": s.values, "is_anomaly": [False]*len(s)})

    stl = STL(s, period=period, robust=True).fit()
    resid = stl.resid
    zscore = (resid - resid.mean()) / (resid.std(ddof=0) + 1e-9)
    flags = zscore.abs() > z
    return pd.DataFrame({"date": s.index, "value": s.values, "is_anomaly": flags.values})


# =========================
# MODELES
# 1) Baseline saisonnière naive
# =========================
def forecast_seasonal_naive(y, horizon=24):
    y = y.asfreq("MS").fillna(0)
    start = y.index.max() + pd.offsets.MonthBegin(1)
    idx = pd.date_range(start, periods=horizon, freq="MS")

    last_year = y.shift(12)
    pred = []
    for d in idx:
        pred.append(float(last_year.get(d, np.nan)))
    pred = pd.Series(pred, index=idx).fillna(float(y.mean()))
    return pred.clip(lower=0)


# =========================
# 2) SARIMAX log(1+y) + IC
# =========================
def forecast_sarimax_log1p_with_ci(y, horizon=24):
    y = y.asfreq("MS").fillna(0)
    idx = pd.date_range(y.index.max() + pd.offsets.MonthBegin(1), periods=horizon, freq="MS")

    # fallback
    if len(y) < 24:
        pred = pd.Series([float(y.mean())]*horizon, index=idx).clip(lower=0)
        ci = pd.DataFrame({"lower": pred*0.8, "upper": pred*1.2}, index=idx)
        return pred, ci, None

    y_log = np.log1p(y)

    model = SARIMAX(
        y_log,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    res = model.fit(disp=False)

    fc = res.get_forecast(steps=horizon)
    pred_log = fc.predicted_mean
    ci_log = fc.conf_int()

    pred = np.expm1(pred_log)
    lower = np.expm1(ci_log.iloc[:, 0])
    upper = np.expm1(ci_log.iloc[:, 1])

    pred.index = idx
    ci = pd.DataFrame({"lower": lower.values, "upper": upper.values}, index=idx)

    pred = pred.clip(lower=0)
    ci["lower"] = ci["lower"].clip(lower=0)
    ci["upper"] = ci["upper"].clip(lower=0)

    return pred, ci, res


# =========================
# BACKTEST (RMSE sur derniers mois)
# =========================
def rmse(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))

def backtest_compare(y, test_size=12):
    y = y.asfreq("MS").fillna(0)
    if len(y) < (24 + test_size):
        return None

    train = y.iloc[:-test_size]
    test = y.iloc[-test_size:]

    p_naive = forecast_seasonal_naive(train, horizon=test_size).reindex(test.index)
    p_sari, _, _ = forecast_sarimax_log1p_with_ci(train, horizon=test_size)
    p_sari = p_sari.reindex(test.index)

    r_naive = rmse(test.values, p_naive.values)
    r_sari = rmse(test.values, p_sari.values)

    best = "NAIVE" if r_naive <= r_sari else "SARIMAX_LOG1P"
    return {
        "RMSE_NAIVE": r_naive,
        "RMSE_SARIMAX_LOG1P": r_sari,
        "MEILLEUR": best
    }, test, p_naive, p_sari


# =========================
# KPI CARDS
# =========================
def show_kpis(y, pred_2026, pred_2027=None):
    y = y.asfreq("MS").fillna(0)

    y_2025 = y[(y.index >= "2025-01-01") & (y.index <= "2025-12-01")]
    total_2025 = float(y_2025.sum()) if len(y_2025) else np.nan
    mean_2025 = float(y_2025.mean()) if len(y_2025) else np.nan

    total_2026 = float(pred_2026.sum())
    mean_2026 = float(pred_2026.mean())

    growth_2026 = np.nan
    if not np.isnan(total_2025) and total_2025 > 0:
        growth_2026 = (total_2026 / total_2025 - 1) * 100

    st.subheader("📌 KPI (segment sélectionné)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total 2025", f"{total_2025:,.0f}" if not np.isnan(total_2025) else "NA")
    c2.metric("Moyenne mensuelle 2025", f"{mean_2025:,.1f}" if not np.isnan(mean_2025) else "NA")
    c3.metric("Prévision total 2026", f"{total_2026:,.0f}")
    if np.isnan(growth_2026):
        c4.metric("Croissance 2026 vs 2025", "NA")
    else:
        c4.metric("Croissance 2026 vs 2025", f"{growth_2026:.1f}%")

    if pred_2027 is not None:
        total_2027 = float(pred_2027.sum())
        mean_2027 = float(pred_2027.mean())
        d1, d2 = st.columns(2)
        d1.metric("Prévision total 2027", f"{total_2027:,.0f}")
        d2.metric("Moyenne mensuelle 2027", f"{mean_2027:,.1f}")


# =========================
# MAIN
# =========================
if uploaded is None:
    st.info("Importe un fichier pour commencer.")
    st.stop()

df = read_file(uploaded)
st.subheader("Aperçu du fichier importé")
st.dataframe(df.head(20), use_container_width=True)

# Colonne date imposée
if "DATE_SINISTRE" not in df.columns:
    st.error("❌ Ta base doit contenir une colonne DATE_SINISTRE.")
    st.stop()

date_col = "DATE_SINISTRE"

type_col = "TYPE" if "TYPE" in df.columns else auto_pick_column(df.columns, TYPE_HINTS)
prod_col = "PRODUIT" if "PRODUIT" in df.columns else auto_pick_column(df.columns, PROD_HINTS)
net_col  = "RESEAU" if "RESEAU" in df.columns else auto_pick_column(df.columns, NET_HINTS)

st.subheader("Colonnes utilisées")
st.write({"date": date_col, "type": type_col, "produit": prod_col, "reseau": net_col})

g = build_monthly(df, date_col, type_col, prod_col, net_col)

# filtres
chosen_type = st.selectbox("Type à analyser", ["ITT", "DECES"])

gg = g[g["_TYPE_NORM"] == chosen_type].copy()
if gg.empty:
    st.warning(f"Aucune ligne reconnue comme {chosen_type}. Vérifie la colonne TYPE.")
    st.stop()

top = (
    gg.groupby(["PRODUIT", "RESEAU"])["NB_SINISTRES"]
      .sum().sort_values(ascending=False).reset_index()
)

c1, c2 = st.columns(2)
with c1:
    selected_prod = st.selectbox("Produit", top["PRODUIT"].astype(str).unique().tolist())
with c2:
    selected_net = st.selectbox(
        "Réseau",
        top[top["PRODUIT"].astype(str) == str(selected_prod)]["RESEAU"].astype(str).unique().tolist()
    )

seg = gg[(gg["PRODUIT"].astype(str) == str(selected_prod)) &
         (gg["RESEAU"].astype(str) == str(selected_net))].copy()

y = seg.set_index("MOIS")["NB_SINISTRES"].asfreq("MS").fillna(0)

# Horizon = 24 (2026 + 2027)
horizon = st.slider("Horizon de prévision (mois) — mets 24 pour 2026–2027", 3, 36, 24)
test_size = st.slider("Backtest (derniers mois) — ex 12", 3, 24, 12)
z_th = st.slider("Seuil anomalies (z-score)", 2.0, 5.0, 3.0, 0.1)

show_diag = st.checkbox("Afficher diagnostics (STL + ADF + ACF/PACF)", value=True)
if show_diag:
    diagnostics_time_series(y, period=12, lags=24)

# Anomalies
st.subheader("🚨 Anomalies détectées")
anom = detect_anomalies(y, period=12, z=z_th)
anom_pts = anom[anom["is_anomaly"]]
if len(anom_pts) == 0:
    st.success("Aucune anomalie détectée.")
else:
    st.dataframe(anom_pts, use_container_width=True)

    figA = plt.figure()
    plt.plot(anom["date"], anom["value"], color=CORP_BLUE, linewidth=2, label="Valeur")
    plt.scatter(anom_pts["date"], anom_pts["value"], color=CORP_RED, s=80, label="Anomalies")
    plt.title("Anomalies (pics/creux)", color=CORP_GREY)
    plt.legend()
    st.pyplot(figA)

# Backtest
st.subheader("🧪 Comparaison modèles (backtest)")
bt = backtest_compare(y, test_size=test_size)
if bt is None:
    st.warning("Historique insuffisant pour comparer (idéalement ≥ 24 + test_size mois).")
    best_model = "SARIMAX_LOG1P"
else:
    metrics, test, p_naive, p_sari = bt
    st.write(metrics)
    best_model = metrics["MEILLEUR"]

    figB = plt.figure()
    plt.plot(y.index, y.values, color=CORP_BLUE, linewidth=2, label="Historique")
    plt.plot(test.index, test.values, color=CORP_GREY, linewidth=2, label="Test (réel)")
    plt.plot(p_naive.index, p_naive.values, color=CORP_ORANGE, linewidth=2, label="Naïf (test)")
    plt.plot(p_sari.index, p_sari.values, color="#6A4C93", linewidth=2, label="SARIMAX log1p (test)")
    plt.title("Backtest : comparaison", color=CORP_GREY)
    plt.legend()
    st.pyplot(figB)

st.info(f"✅ Modèle recommandé (selon backtest) : **{best_model}**")

# Prévisions futures
st.subheader("🔮 Prévisions futures")

pred_naive = forecast_seasonal_naive(y, horizon=horizon)
pred_sari, ci_sari, _ = forecast_sarimax_log1p_with_ci(y, horizon=horizon)

# Choix résultat principal selon meilleur modèle
if best_model == "NAIVE":
    pred_main = pred_naive
    ci_main = None
else:
    pred_main = pred_sari
    ci_main = ci_sari

# KPI 2026/2027 si horizon >= 24
pred_2026 = pred_main[(pred_main.index >= "2026-01-01") & (pred_main.index <= "2026-12-01")]
pred_2027 = pred_main[(pred_main.index >= "2027-01-01") & (pred_main.index <= "2027-12-01")]
if len(pred_2026) == 12:
    show_kpis(y, pred_2026, pred_2027 if len(pred_2027) == 12 else None)
else:
    st.warning("Pour KPI 2026/2027, mets l’horizon à 24 mois.")

# Tableau prévisions
out = pd.DataFrame({
    "MOIS": pred_main.index,
    "PREVISION": pred_main.values,
    "MODELE": best_model
})

if ci_main is not None:
    out["IC_BAS"] = ci_main["lower"].values
    out["IC_HAUT"] = ci_main["upper"].values

st.dataframe(out, use_container_width=True)

# Graph prévisions
figF = plt.figure()
plt.plot(y.index, y.values, color=CORP_BLUE, linewidth=2.5, label="Historique")
plt.plot(pred_main.index, pred_main.values, color=CORP_ORANGE, linewidth=2.5, label="Prévision")

if ci_main is not None:
    plt.fill_between(ci_main.index, ci_main["lower"], ci_main["upper"], color=CORP_ORANGE, alpha=0.2, label="IC")

plt.title("Prévision sinistres (2026–2027 si horizon=24)", color=CORP_GREY)
plt.xlabel("Mois")
plt.ylabel("Nombre de sinistres")
plt.legend()
st.pyplot(figF)

st.download_button(
    "⬇️ Télécharger les prévisions (CSV)",
    out.to_csv(index=False).encode("utf-8"),
    "previsions.csv",
    "text/csv"
)

