import warnings
warnings.filterwarnings("ignore")

import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

try:
    from sklearn_extra.cluster import KMedoids
    HAS_MEDOIDS = True
except Exception:
    HAS_MEDOIDS = False

try:
    from kmodes.kprototypes import KPrototypes
    HAS_KPROTO = True
except Exception:
    HAS_KPROTO = False

st.set_page_config(page_title="Bloom • Customer Studio", page_icon="🌷", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Nunito:wght@600;700;800;900&display=swap');
:root { --pink:#e879a6; --pink2:#f8c8da; --ink:#493542; --muted:#907d89; --cream:#fff9fb; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
.stApp { background:linear-gradient(180deg,#fff8fb 0%,#fff 55%); }
.block-container { max-width:1200px; padding-top:2rem; padding-bottom:3rem; }
h1,h2,h3 { font-family:'Nunito',sans-serif !important; color:#563b4a !important; }
.hero { background:linear-gradient(120deg,#ffe4ef,#fff1f6 60%,#fff); border:1px solid #f8d5e3;
border-radius:26px; padding:30px 34px; margin-bottom:22px; }
.hero-tag { display:inline-block; background:#fff; color:#c65d8a; border:1px solid #f5c5d8;
border-radius:30px; padding:6px 12px; font-size:12px; font-weight:800; letter-spacing:.4px; }
.hero h1 { font-size:38px; margin:12px 0 4px; }
.hero p { color:#8d7180; margin:0; font-size:15px; }
div[data-testid="stMetric"] { background:#fff; border:1px solid #f4dce6; padding:17px 18px; border-radius:18px; box-shadow:0 5px 18px #e9b9cc20; }
div[data-testid="stMetricLabel"] { color:#987c8b; }
div[data-testid="stMetricValue"] { color:#bd5e88; font-family:'Nunito'; }
.stTabs [data-baseweb="tab-list"] { gap:8px; background:#fff0f6; padding:7px; border-radius:15px; }
.stTabs [data-baseweb="tab"] { border-radius:11px; color:#946b7e; font-weight:700; }
.stTabs [aria-selected="true"] { background:#e879a6 !important; color:white !important; }
.stButton>button, .stDownloadButton>button { border-radius:13px; border:0; background:#e879a6; color:white; font-weight:800; padding:.55rem 1rem; }
.stButton>button:hover, .stDownloadButton>button:hover { background:#d96596; color:white; }
div[data-testid="stFileUploader"] { background:#fff; border:1.5px dashed #edb5cb; border-radius:18px; padding:12px; }
div[data-testid="stSidebar"] { background:#fff3f8; }
.small-note { color:#9b8490; font-size:12px; }
.section-kicker { color:#d16f98; font-size:12px; font-weight:800; letter-spacing:1.3px; text-transform:uppercase; }
div[data-testid="stAlert"] { border-radius:14px; }
</style>
""", unsafe_allow_html=True)

NUMERIC = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
EXPECTED = ["CustomerID", "Gender"] + NUMERIC
PINK = ["#e879a6", "#f3a9c4", "#bd8bd3", "#f2bd8f", "#91b8b0", "#a6a4d8", "#e6a0a0"]

def sample_data():
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "Gender": rng.choice(["Female", "Male"], n),
        "Age": rng.integers(18, 71, n),
        "Annual Income (k$)": rng.integers(15, 138, n),
        "Spending Score (1-100)": rng.integers(1, 100, n)
    })

def prepare_data(raw):
    df = raw.copy()
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in EXPECTED if c not in df.columns]
    if missing:
        raise ValueError("Kolom wajib belum ditemukan: " + ", ".join(missing))
    df = df[EXPECTED].drop_duplicates().copy()
    if df.empty:
        raise ValueError("Dataset kosong setelah baris duplikat dihapus.")
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if df[col].notna().sum() == 0:
            raise ValueError(f"Kolom {col} tidak memiliki angka yang valid.")
        df[col] = df[col].fillna(df[col].median())
    df["Gender"] = df["Gender"].astype("string").str.strip()
    df["Gender"] = df["Gender"].replace("", pd.NA)
    mode = df["Gender"].mode()
    df["Gender"] = df["Gender"].fillna(mode.iloc[0] if not mode.empty else "Unknown").astype(str)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=NUMERIC).reset_index(drop=True)
    if len(df) < 3:
        raise ValueError("Minimal 3 baris pelanggan diperlukan untuk clustering.")
    return df

def safe_score(x, labels):
    try:
        unique = set(labels)
        if len(unique) < 2 or len(unique) >= len(labels):
            return np.nan
        return float(silhouette_score(x, labels))
    except Exception:
        return np.nan

def cluster_count(labels):
    return len(set(labels)) - (1 if -1 in set(labels) else 0)

st.markdown("""
<div class="hero">
  <span class="hero-tag">🌷 CUSTOMER INSIGHTS, BUT MAKE IT CUTE</span>
  <h1>Bloom Customer Studio</h1>
  <p>A little space to understand your customers — explore, group, and find the patterns that matter.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🌸 Your workspace")
    st.write("Upload data pelanggan atau coba contoh data untuk mulai eksplorasi.")
    uploaded = st.file_uploader("Upload file CSV", type=["csv"], help="Gunakan dataset Mall Customers.")
    st.markdown("---")
    st.markdown("**Kolom yang dibutuhkan**")
    for c in EXPECTED:
        st.caption("✿ " + c)
    st.markdown("---")
    st.caption("Bloom Studio · Customer Segmentation")

if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
        data = prepare_data(raw_df)
        st.sidebar.success("Dataset berhasil dibaca ✨")
    except Exception as e:
        st.error(f"File belum bisa diproses: {e}")
        st.stop()
else:
    data = prepare_data(sample_data())
    st.info("Kamu sedang melihat **contoh data sintetis** agar bisa mencoba dashboard. Upload CSV milikmu di sidebar untuk analisis sebenarnya.")

with st.sidebar:
    st.markdown("---")
    st.markdown("### ⚙️ Clustering settings")
    k = st.slider("Jumlah cluster untuk metode utama", 2, min(10, len(data)-1), min(5, len(data)-1))
    eps = st.slider("DBSCAN · eps", 0.1, 2.0, 0.6, 0.1)
    min_samples = st.slider("DBSCAN · min samples", 2, 12, 5)
    contamination = st.slider("Anomaly proportion", 0.01, 0.20, 0.05, 0.01)

scaler = StandardScaler()
X = scaler.fit_transform(data[NUMERIC])
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X)

# Algorithms mirror the notebook's selected methods; optional libraries are handled gracefully.
models, labels_map, metric_rows = {}, {}, []
km = KMeans(n_clusters=k, random_state=42, n_init=10)
labels_map["K-Means"] = km.fit_predict(X)
models["K-Means"] = km

if HAS_MEDOIDS:
    try:
        med = KMedoids(n_clusters=k, random_state=42, metric="euclidean", method="pam", init="k-medoids++")
        labels_map["K-Medoids"] = med.fit_predict(X)
        models["K-Medoids"] = med
    except Exception:
        pass

agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
labels_map["Agglomerative"] = agg.fit_predict(X)
models["Agglomerative"] = agg

db = DBSCAN(eps=eps, min_samples=min_samples)
labels_map["DBSCAN"] = db.fit_predict(X)
models["DBSCAN"] = db

if HAS_KPROTO:
    try:
        mixed = data[NUMERIC + ["Gender"]].copy()
        mixed["Gender"] = mixed["Gender"].astype(str)
        kp = KPrototypes(n_clusters=k, init="Cao", n_init=5, verbose=0, random_state=42)
        labels_map["K-Prototypes"] = kp.fit_predict(mixed.to_numpy(), categorical=[3])
        models["K-Prototypes"] = kp
    except Exception:
        pass

for name, labels in labels_map.items():
    mask = labels != -1 if name == "DBSCAN" else np.ones(len(labels), dtype=bool)
    metric_rows.append({
        "Metode": name,
        "Jumlah cluster": cluster_count(labels),
        "Silhouette": safe_score(X[mask], labels[mask]) if mask.sum() else np.nan,
        "Noise": float(np.mean(labels == -1)) if name == "DBSCAN" else 0.0
    })
comparison = pd.DataFrame(metric_rows).sort_values("Silhouette", ascending=False, na_position="last")

iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
iso_labels = iso.fit_predict(X)
data["Anomaly_IF"] = np.where(iso_labels == -1, "Anomaly", "Normal")
data["Anomaly_Score"] = -iso.decision_function(X)
data["PC1"], data["PC2"] = coords[:, 0], coords[:, 1]
data["Cluster_KMeans"] = labels_map["K-Means"]

# Overview
c1,c2,c3,c4 = st.columns(4)
c1.metric("Total pelanggan", f"{len(data):,}")
c2.metric("Rata-rata usia", f"{data['Age'].mean():.1f} th")
c3.metric("Rata-rata income", f"${data['Annual Income (k$)'].mean():.1f}k")
c4.metric("Anomali terdeteksi", f"{(iso_labels == -1).sum()}")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["♡ Overview", "✿ Explore data", "✧ Customer clusters", "☁ Anomaly check", "↓ Export"])

with tab1:
    st.markdown('<p class="section-kicker">A quick hello to your data</p>', unsafe_allow_html=True)
    st.subheader("The customer snapshot")
    left, right = st.columns([1.35, 1])
    with left:
        fig = px.scatter(data, x="Annual Income (k$)", y="Spending Score (1-100)", color="Gender",
                         color_discrete_sequence=PINK, hover_data=["CustomerID","Age"],
                         title="Income × spending score")
        fig.update_traces(marker=dict(size=10, opacity=.8, line=dict(width=1,color="white")))
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", legend_title_text="")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        gender = data["Gender"].value_counts().rename_axis("Gender").reset_index(name="Jumlah")
        fig2 = px.pie(gender, names="Gender", values="Jumlah", hole=.62,
                      color_discrete_sequence=PINK, title="Who’s shopping?")
        fig2.update_layout(paper_bgcolor="white", legend_title_text="")
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("A few things in the data")
    st.dataframe(data[NUMERIC].describe().T.round(2), use_container_width=True)

with tab2:
    st.markdown('<p class="section-kicker">Get to know the numbers</p>', unsafe_allow_html=True)
    chosen = st.selectbox("Pilih variabel untuk melihat distribusinya", NUMERIC)
    fig = px.histogram(data, x=chosen, nbins=22, marginal="box", color_discrete_sequence=[PINK[0]],
                       title=f"Distribution of {chosen}")
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig, use_container_width=True)
    a,b = st.columns(2)
    with a:
        fig = px.box(data, x="Gender", y=chosen, color="Gender", color_discrete_sequence=PINK,
                     title=f"{chosen} by gender")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with b:
        corr = data[NUMERIC].corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=["#fff3f8","#e879a6","#9e456b"],
                        title="Correlation between variables", aspect="auto")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Cleaned customer data")
    st.dataframe(data[EXPECTED], use_container_width=True, height=300)

with tab3:
    st.markdown('<p class="section-kicker">Find your customer groups</p>', unsafe_allow_html=True)
    method = st.selectbox("Pilih metode clustering", list(labels_map.keys()))
    labels = labels_map[method]
    plot_df = data[["CustomerID","Gender","Age","Annual Income (k$)","Spending Score (1-100)","PC1","PC2"]].copy()
    plot_df["Cluster"] = labels.astype(str)
    fig = px.scatter(plot_df, x="PC1", y="PC2", color="Cluster", hover_data=["CustomerID","Gender","Age"],
                     color_discrete_sequence=PINK, title=f"{method} · PCA view")
    fig.update_traces(marker=dict(size=10, opacity=.85, line=dict(width=1,color="white")))
    fig.update_layout(plot_bgcolor="white", paper_bgcolor="white", legend_title_text="Cluster")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Variansi yang dijelaskan PCA: {(pca.explained_variance_ratio_.sum()*100):.1f}%")
    st.subheader("Compare the methods")
    st.dataframe(comparison.round(4), use_container_width=True, hide_index=True)
    st.subheader("K-Means segment profile")
    profile = data.groupby("Cluster_KMeans").agg(
        Customers=("CustomerID","count"), Avg_Age=("Age","mean"),
        Avg_Income=("Annual Income (k$)","mean"),
        Avg_Spending=("Spending Score (1-100)","mean")
    ).round(2)
    st.dataframe(profile, use_container_width=True)
    st.subheader("Income & spending map")
    med_income = data["Annual Income (k$)"].median()
    med_spend = data["Spending Score (1-100)"].median()
    prof = data.copy()
    prof["Profile"] = np.where(prof["Annual Income (k$)"] >= med_income, "High income", "Low income") + " · " + np.where(prof["Spending Score (1-100)"] >= med_spend, "High spending", "Low spending")
    cross = pd.crosstab(prof["Cluster_KMeans"], prof["Profile"])
    st.dataframe(cross, use_container_width=True)

with tab4:
    st.markdown('<p class="section-kicker">Spot the unusual patterns</p>', unsafe_allow_html=True)
    anomaly_counts = data["Anomaly_IF"].value_counts().rename_axis("Status").reset_index(name="Customers")
    a,b = st.columns([1,1])
    with a:
        fig = px.scatter(data, x="Annual Income (k$)", y="Spending Score (1-100)",
                         color="Anomaly_IF", hover_data=["CustomerID","Age","Anomaly_Score"],
                         color_discrete_map={"Normal":"#efb6ce","Anomaly":"#9e456b"},
                         title="Isolation Forest results")
        fig.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        fig = px.pie(anomaly_counts, names="Status", values="Customers", hole=.6,
                     color="Status", color_discrete_map={"Normal":"#efb6ce","Anomaly":"#9e456b"},
                     title="Normal vs anomaly")
        fig.update_layout(paper_bgcolor="white")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Customers worth a closer look")
    anomalies = data.loc[data["Anomaly_IF"] == "Anomaly", EXPECTED + ["Anomaly_Score"]].sort_values("Anomaly_Score", ascending=False)
    st.dataframe(anomalies, use_container_width=True)
    st.download_button("Download anomaly list", anomalies.to_csv(index=False).encode("utf-8"), "customer_anomalies.csv", "text/csv")

with tab5:
    st.markdown('<p class="section-kicker">Take your work with you</p>', unsafe_allow_html=True)
    st.subheader("Your processed customer data")
    export_df = data.copy()
    for name, labels in labels_map.items():
        export_df["Cluster_" + name.replace("-", "").replace(" ", "_")] = labels
    csv = export_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("♡ Download full analysis (CSV)", csv, "bloom_customer_analysis.csv", "text/csv")
    st.subheader("Model comparison")
    st.download_button("↓ Download comparison table", comparison.to_csv(index=False).encode("utf-8-sig"),
                       "model_comparison.csv", "text/csv")
    st.caption("File berisi data yang sudah dibersihkan, label cluster, dan hasil deteksi anomali.")

st.markdown("<div style='text-align:center;color:#b79aa8;padding:26px 0 4px;font-size:12px'>Made with a little love & lots of data ♡ · Bloom Customer Studio</div>", unsafe_allow_html=True)
