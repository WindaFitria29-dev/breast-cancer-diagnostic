import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

st.set_page_config(page_title="Breast Cancer Diagnostic", page_icon="🩺", layout="wide")

st.markdown("""
<style>
.main {background-color:#f7f9fc;}
.block-container {padding-top:2rem; padding-bottom:2rem;}
.hero {padding:1.5rem 1.8rem; border-radius:18px; background:linear-gradient(115deg,#172554,#2563a6); color:white; margin-bottom:1rem;}
.hero h1 {color:white; margin:0; font-size:2.15rem;}
.hero p {color:#dbeafe; margin:.45rem 0 0 0;}
div[data-testid="stMetric"] {background:white; padding:15px; border:1px solid #e5eaf2; border-radius:12px;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>Breast Cancer Diagnostic</h1>
<p>Aplikasi klasifikasi diagnosis tumor payudara menggunakan tahapan CRISP-DM.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_data
def load_default_data():
    bunch = load_breast_cancer(as_frame=True)
    data = bunch.frame.copy()
    # sklearn: 0 = malignant, 1 = benign
    data["diagnosis"] = data["target"].map({0: "M", 1: "B"})
    data = data.drop(columns=["target"])
    return data

def prepare_data(df):
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    target_candidates = [c for c in df.columns if c.lower() in ["diagnosis", "target", "class", "label"]]
    if not target_candidates:
        st.error("Kolom target tidak ditemukan. Gunakan nama kolom diagnosis, target, class, atau label.")
        st.stop()
    target = target_candidates[0]
    y_raw = df[target]
    X = df.drop(columns=[target])
    # Hapus kolom identitas jika ada
    id_cols = [c for c in X.columns if c.lower() in ["id", "unnamed: 0"]]
    if id_cols:
        X = X.drop(columns=id_cols)
    # Gunakan fitur numerik
    X = X.select_dtypes(include=np.number)
    if X.empty:
        st.error("Dataset tidak memiliki fitur numerik yang dapat digunakan.")
        st.stop()
    y_text = y_raw.astype(str).str.strip()
    mapping = {
        "M": 1, "B": 0, "Malignant": 1, "Benign": 0,
        "malignant": 1, "benign": 0, "1": 1, "0": 0
    }
    if set(y_text.unique()).issubset(set(mapping)):
        y = y_text.map(mapping).astype(int)
        labels = ["Benign (Jinak)", "Malignant (Ganas)"]
    else:
        encoder = LabelEncoder()
        y = pd.Series(encoder.fit_transform(y_text), index=y_text.index)
        labels = [str(x) for x in encoder.classes_]
    return X, y, labels, target

with st.sidebar:
    st.header("Pengaturan Data")
    uploaded = st.file_uploader("Unggah dataset CSV (opsional)", type=["csv"])
    st.caption("Jika tidak mengunggah file, aplikasi memakai Breast Cancer Wisconsin Diagnostic dari scikit-learn.")
    st.divider()
    st.markdown("**Navigasi**")
    page = st.radio("Pilih halaman", ["Ringkasan", "Exploratory Data Analysis", "Pemodelan & Evaluasi", "Prediksi"])

try:
    raw = pd.read_csv(uploaded) if uploaded is not None else load_default_data()
except Exception as e:
    st.error(f"File CSV tidak dapat dibaca: {e}")
    st.stop()

X, y, class_labels, target_name = prepare_data(raw)
df_view = raw.copy()
df_view[target_name] = y.values

if page == "Ringkasan":
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah data", f"{len(raw):,}")
    c2.metric("Jumlah fitur numerik", f"{X.shape[1]}")
    c3.metric("Jumlah kelas", f"{y.nunique()}")
    c4.metric("Missing values", f"{int(raw.isna().sum().sum())}")
    st.markdown("#### Distribusi kelas diagnosis")
    counts = y.value_counts().sort_index()
    chart_df = pd.DataFrame({"Kelas": [class_labels[int(i)] if int(i) < len(class_labels) else str(i) for i in counts.index], "Jumlah": counts.values})
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.barplot(data=chart_df, x="Kelas", y="Jumlah", ax=ax)
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Jumlah data")
    st.pyplot(fig)
    st.markdown("#### Pratinjau data")
    st.dataframe(raw.head(10), use_container_width=True)
    st.markdown("#### Informasi dataset")
    info = pd.DataFrame({"Kolom": raw.columns, "Tipe Data": raw.dtypes.astype(str).values, "Missing": raw.isna().sum().values})
    st.dataframe(info, use_container_width=True)

elif page == "Exploratory Data Analysis":
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("Tahap ini digunakan untuk memahami struktur, kualitas, dan pola awal pada dataset.")
    a, b = st.columns(2)
    with a:
        st.markdown("**Statistik deskriptif**")
        st.dataframe(X.describe().T, use_container_width=True)
    with b:
        st.markdown("**Missing values per kolom**")
        missing = raw.isna().sum().sort_values(ascending=False)
        st.dataframe(missing[missing > 0].rename("Jumlah Missing").to_frame() if (missing > 0).any() else pd.DataFrame({"Keterangan":["Tidak ada missing values"]}), use_container_width=True)
    st.markdown("#### Distribusi fitur")
    selected = st.selectbox("Pilih fitur", X.columns.tolist())
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.histplot(X[selected].dropna(), kde=True, ax=ax)
    ax.set_title(f"Distribusi {selected}")
    st.pyplot(fig)
    st.markdown("#### Korelasi antarfitur")
    corr_cols = X.columns[:min(15, len(X.columns))]
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(X[corr_cols].corr(), cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)
    st.caption("Heatmap menampilkan maksimal 15 fitur pertama agar tetap mudah dibaca.")

elif page == "Pemodelan & Evaluasi":
    st.subheader("Pemodelan dan Evaluasi")
    st.write("Enam algoritma dibandingkan menggunakan Stratified 5-Fold Cross-Validation.")
    test_size = st.slider("Proporsi data uji untuk evaluasi akhir", 0.1, 0.4, 0.2, 0.05)
    if st.button("Jalankan evaluasi model", type="primary"):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        models = {
            "Logistic Regression (L2)": LogisticRegression(C=1.0, max_iter=2000, random_state=42),
            "KNN (Distance Weighted)": KNeighborsClassifier(n_neighbors=5, weights="distance"),
            "SVC Linear": SVC(kernel="linear", probability=True, random_state=42),
            "SVC RBF": SVC(kernel="rbf", probability=True, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, random_state=42)
        }
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        results, fitted = [], {}
        progress = st.progress(0)
        for i, (name, model) in enumerate(models.items()):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", model)
            ])
            scores = cross_validate(pipe, X_train, y_train, cv=cv,
                                    scoring=["accuracy", "precision", "recall", "f1"],
                                    error_score="raise")
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            results.append({
                "Model": name,
                "CV Accuracy": scores["test_accuracy"].mean(),
                "CV Precision": scores["test_precision"].mean(),
                "CV Recall": scores["test_recall"].mean(),
                "CV F1-Score": scores["test_f1"].mean(),
                "Test Accuracy": accuracy_score(y_test, pred),
                "Test Precision": precision_score(y_test, pred, zero_division=0),
                "Test Recall": recall_score(y_test, pred, zero_division=0),
                "Test F1-Score": f1_score(y_test, pred, zero_division=0)
            })
            fitted[name] = pipe
            progress.progress((i+1)/len(models))
        result_df = pd.DataFrame(results).sort_values("CV F1-Score", ascending=False)
        best_name = result_df.iloc[0]["Model"]
        best_model = fitted[best_name]
        best_pred = best_model.predict(X_test)
        st.session_state["best_model"] = best_model
        st.session_state["best_name"] = best_name
        st.session_state["feature_names"] = X.columns.tolist()
        st.session_state["class_labels"] = class_labels
        st.session_state["results"] = result_df
        st.session_state["X_test"] = X_test
        st.session_state["y_test"] = y_test
        st.success(f"Evaluasi selesai. Model terbaik berdasarkan CV F1-Score: {best_name}")
        st.dataframe(result_df.style.format({c:"{:.4f}" for c in result_df.columns if c != "Model"}), use_container_width=True)
        st.download_button("Unduh hasil evaluasi CSV", result_df.to_csv(index=False), "hasil_evaluasi.csv", "text/csv")
        cm = confusion_matrix(y_test, best_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        ax.set_title(f"Confusion Matrix - {best_name}")
        st.pyplot(fig)
        st.markdown("**Classification Report**")
        st.code(classification_report(y_test, best_pred, zero_division=0))
    elif "results" in st.session_state:
        st.info("Hasil evaluasi terakhir:")
        st.dataframe(st.session_state["results"], use_container_width=True)
        st.write("Model terbaik:", st.session_state["best_name"])
    else:
        st.info("Klik tombol di atas untuk menjalankan enam model dan melihat metrik evaluasi.")

elif page == "Prediksi":
    st.subheader("Prediksi Diagnosis")
    st.warning("Fitur ini hanya demonstrasi akademik. Hasil aplikasi bukan diagnosis medis dan tidak menggantikan pemeriksaan dokter.")
    if "best_model" not in st.session_state:
        st.info("Jalankan evaluasi pada halaman Pemodelan & Evaluasi terlebih dahulu.")
    else:
        st.write(f"Model aktif: **{st.session_state['best_name']}**")
        values = {}
        cols = st.columns(2)
        for i, col in enumerate(X.columns):
            with cols[i % 2]:
                values[col] = st.number_input(col, value=float(X[col].median()), format="%.5f")
        if st.button("Prediksi", type="primary"):
            sample = pd.DataFrame([values])
            pred = int(st.session_state["best_model"].predict(sample)[0])
            labels = st.session_state["class_labels"]
            label = labels[pred] if pred < len(labels) else str(pred)
            st.markdown(f"### Hasil prediksi: {label}")
            if hasattr(st.session_state["best_model"], "predict_proba"):
                prob = st.session_state["best_model"].predict_proba(sample)[0]
                st.write("Probabilitas kelas:")
                st.dataframe(pd.DataFrame({"Kelas": labels, "Probabilitas": prob}), use_container_width=True)

st.divider()
st.caption("Proyek UAS Machine Learning | CRISP-DM | Breast Cancer Diagnostic")
