# -*- coding: utf-8 -*-
"""
🏝️ Streamlit App: Klasifikasi Kategori Destinasi Wisata Indonesia
Perbandingan Random Forest vs Decision Tree
"""

import warnings
warnings.filterwarnings('ignore')

import streamlit as st
import numpy as np
import pandas as pd
import re
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from collections import Counter
import io

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Klasifikasi Wisata Indonesia",
    page_icon="🏝️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        color: #1a6b3c;
    }
    .subtitle {
        text-align: center;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f0faf4, #e6f7ed);
        border-left: 4px solid #2ecc71;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .metric-card-blue {
        background: linear-gradient(135deg, #f0f5ff, #e6eeff);
        border-left: 4px solid #4e8dcc;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .stProgress > div > div { background-color: #2ecc71; }
    div[data-testid="stSidebarContent"] { background-color: #f7fdf9; }
</style>
""", unsafe_allow_html=True)

# ── Lazy imports (hanya jika dibutuhkan) ─────────────────────────────────────
@st.cache_resource(show_spinner="Memuat library ML...")
def load_ml_libs():
    from sklearn.preprocessing import LabelEncoder, MinMaxScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
    from scipy.sparse import hstack, csr_matrix
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, classification_report, confusion_matrix,
                                 ConfusionMatrixDisplay)
    from imblearn.over_sampling import RandomOverSampler
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        factory = StemmerFactory()
        stemmer = factory.create_stemmer()
    except ImportError:
        stemmer = None
    return {
        'LabelEncoder': LabelEncoder, 'MinMaxScaler': MinMaxScaler,
        'TfidfVectorizer': TfidfVectorizer,
        'train_test_split': train_test_split,
        'StratifiedKFold': StratifiedKFold,
        'cross_val_score': cross_val_score,
        'hstack': hstack, 'csr_matrix': csr_matrix,
        'DecisionTreeClassifier': DecisionTreeClassifier,
        'RandomForestClassifier': RandomForestClassifier,
        'accuracy_score': accuracy_score,
        'precision_score': precision_score,
        'recall_score': recall_score,
        'f1_score': f1_score,
        'classification_report': classification_report,
        'confusion_matrix': confusion_matrix,
        'ConfusionMatrixDisplay': ConfusionMatrixDisplay,
        'RandomOverSampler': RandomOverSampler,
        'stemmer': stemmer,
    }

# ── Helpers ───────────────────────────────────────────────────────────────────
TYPO_MAP = {
    'wisate alam': 'wisata alam', 'wisawi alam': 'wisata alam',
    'wisatr alam': 'wisata alam', 'wisaub alam': 'wisata alam',
    'wisawa alam': 'wisata alam', 'wisath alam': 'wisata alam',
    'wisata  religi': 'wisata religi', 'cafe view': 'wisata alam',
    'wisata lampion': 'wisata tematik',
}

KATEGORI_MAP = {
    'pantai': 'wisata_alam', 'gunung': 'wisata_alam', 'air terjun': 'wisata_alam',
    'danau': 'wisata_alam', 'goa': 'wisata_alam', 'hutan': 'wisata_alam',
    'bukit': 'wisata_alam', 'lembah': 'wisata_alam', 'wisata alam': 'wisata_alam',
    'taman': 'wisata_alam', 'museum': 'wisata_budaya', 'candi': 'wisata_budaya',
    'rumah adat': 'wisata_budaya', 'monumen': 'wisata_budaya',
    'situs sejarah': 'wisata_budaya', 'masjid': 'wisata_religi',
    'gereja': 'wisata_religi', 'pura': 'wisata_religi', 'vihara': 'wisata_religi',
    'makam': 'wisata_religi', 'wisata religi': 'wisata_religi',
    'taman hiburan': 'wisata_rekreasi', 'waterpark': 'wisata_rekreasi',
    'theme park': 'wisata_rekreasi', 'kebun binatang': 'wisata_rekreasi',
    'kampung wisata': 'wisata_edukasi', 'agrowisata': 'wisata_edukasi',
}

WARNA_KATEGORI = {
    'wisata_alam': '#2ecc71', 'wisata_budaya': '#3498db',
    'wisata_religi': '#9b59b6', 'wisata_rekreasi': '#e67e22',
    'wisata_edukasi': '#e74c3c', 'wisata_lainnya': '#95a5a6',
}

def clean_kategori(k):
    k = str(k).strip().lower()
    k = re.sub(r'\s+', ' ', k)
    return TYPO_MAP.get(k, k)

def clean_text(text, stemmer=None):
    text = str(text).lower()
    text = re.sub(r'http\S+', ' ', text)
    text = re.sub(r'[^a-zA-Z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    if stemmer:
        text = stemmer.stem(text)
    return text.strip()

# ── Session state init ────────────────────────────────────────────────────────
for key in ['df', 'trained', 'results']:
    if key not in st.session_state:
        st.session_state[key] = None

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Konfigurasi")
    st.markdown("---")

    uploaded = st.file_uploader(
        "📂 Upload Dataset (CSV)",
        type=["csv"],
        help="Upload file wisata_indonesia_final.csv"
    )

    st.markdown("### 🔧 Parameter Model")
    use_stemming = st.checkbox("Gunakan Stemming (Sastrawi)", value=True,
                               help="Stemming memperlambat preprocessing tapi meningkatkan akurasi")
    max_tfidf   = st.slider("Max TF-IDF Features", 500, 5000, 5000, step=500)
    test_size   = st.slider("Test Size (%)", 10, 40, 20, step=5)
    n_folds     = st.slider("Jumlah Fold CV", 3, 10, 5)
    random_seed = st.number_input("Random Seed", value=42, min_value=0)
    n_estimators = st.slider("RF: n_estimators", 100, 1000, 300, step=100)
    dt_max_depth = st.slider("DT: max_depth", 5, 50, 30)

    st.markdown("---")
    run_btn = st.button("🚀 Latih Model", use_container_width=True, type="primary")

# ══════════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown('<p class="main-title">🏝️ Klasifikasi Destinasi Wisata Indonesia</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Perbandingan Random Forest vs Decision Tree · TF-IDF + Fitur Geografis</p>', unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab_eda, tab_model, tab_eval, tab_predict = st.tabs([
    "📊 Eksplorasi Data", "🤖 Pelatihan Model",
    "📈 Evaluasi & Visualisasi", "🔍 Prediksi Baru"
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — EDA
# ─────────────────────────────────────────────────────────────────────────────
with tab_eda:
    if uploaded is None:
        st.info("👈 Silakan upload file CSV di sidebar untuk memulai.")
        st.markdown("""
        **Format kolom yang dibutuhkan:**
        | Kolom | Keterangan |
        |---|---|
        | `nama_wisata` | Nama destinasi wisata |
        | `deskripsi` | Deskripsi teks destinasi |
        | `kategori` | Kategori wisata (label) |
        | `latitude` | Koordinat lintang |
        | `longitude` | Koordinat bujur |
        """)
    else:
        df = pd.read_csv(uploaded)
        st.session_state['df'] = df

        st.success(f"✅ Dataset berhasil dimuat: **{df.shape[0]} baris × {df.shape[1]} kolom**")

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Destinasi", f"{len(df):,}")
        c2.metric("Kolom", df.shape[1])
        c3.metric("Kategori Unik", df['kategori'].nunique() if 'kategori' in df.columns else "–")

        st.markdown("### 👁️ Preview Data")
        st.dataframe(df.head(10), use_container_width=True)

        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown("### ℹ️ Info Kolom")
            info_df = pd.DataFrame({
                'Kolom': df.columns,
                'Tipe': df.dtypes.values,
                'Non-Null': df.count().values,
                'Missing': df.isnull().sum().values,
            })
            st.dataframe(info_df, use_container_width=True, hide_index=True)

        with col_r:
            st.markdown("### 📂 Distribusi Kategori (Sebelum Cleaning)")
            if 'kategori' in df.columns:
                cat_raw = df['kategori'].value_counts()
                fig, ax = plt.subplots(figsize=(6, max(3, len(cat_raw)*0.35)))
                colors = sns.color_palette("Set2", len(cat_raw))
                ax.barh(cat_raw.index, cat_raw.values, color=colors)
                ax.set_xlabel("Jumlah")
                ax.set_title("Distribusi Kategori Asli", fontweight='bold')
                for i, v in enumerate(cat_raw.values):
                    ax.text(v + 0.3, i, str(v), va='center', fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()

        # After cleaning preview
        if 'kategori' in df.columns:
            df['kategori_clean'] = df['kategori'].apply(clean_kategori)
            df['kategori_group'] = df['kategori_clean'].map(KATEGORI_MAP).fillna('wisata_lainnya')
            cat_clean = df['kategori_group'].value_counts()

            st.markdown("### 🧹 Distribusi Kategori (Setelah Cleaning & Grouping)")
            fig2, axes = plt.subplots(1, 2, figsize=(13, 4))
            palette = [WARNA_KATEGORI.get(k, '#888') for k in cat_clean.index]
            sns.barplot(ax=axes[0], x=cat_clean.values, y=cat_clean.index, palette=palette)
            axes[0].set_title("Jumlah per Kategori", fontweight='bold')
            axes[0].set_xlabel("Jumlah")
            for bar in axes[0].patches:
                axes[0].text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                             f'{int(bar.get_width())}', va='center', fontsize=9)
            axes[1].pie(cat_clean.values, labels=cat_clean.index, autopct='%1.1f%%',
                        startangle=140, colors=palette)
            axes[1].set_title("Proporsi Kategori", fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig2)
            plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOGIC
# ─────────────────────────────────────────────────────────────────────────────
if run_btn:
    if st.session_state['df'] is None and uploaded is not None:
        st.session_state['df'] = pd.read_csv(uploaded)

    if st.session_state['df'] is None:
        st.error("❌ Upload dataset terlebih dahulu di sidebar!")
    else:
        libs = load_ml_libs()
        df   = st.session_state['df'].copy()

        with st.status("⚙️ Memproses data dan melatih model...", expanded=True) as status:
            # 1. Cleaning label
            st.write("🧹 Membersihkan label kategori...")
            df['kategori_clean'] = df['kategori'].apply(clean_kategori)
            df['kategori_group'] = df['kategori_clean'].map(KATEGORI_MAP).fillna('wisata_lainnya')

            # 2. Teks
            st.write("📝 Memproses fitur teks (TF-IDF)...")
            stemmer = libs['stemmer'] if use_stemming else None
            df['deskripsi_clean'] = df['deskripsi'].fillna('').replace('Deskripsi tidak ditemukan', '')
            df['teks_gabung'] = (df['nama_wisata'].fillna('') + ' ' + df['deskripsi_clean'])
            df['teks_gabung'] = df['teks_gabung'].apply(lambda t: clean_text(t, stemmer))

            tfidf = libs['TfidfVectorizer'](
                max_features=max_tfidf, ngram_range=(1, 3),
                min_df=2, max_df=0.95, sublinear_tf=True
            )
            X_tfidf = tfidf.fit_transform(df['teks_gabung'])

            # 3. Numerik
            st.write("📍 Memproses fitur numerik (lat/lon)...")
            scaler  = libs['MinMaxScaler']()
            X_num   = scaler.fit_transform(df[['latitude', 'longitude']])
            X_num_s = libs['csr_matrix'](X_num)
            X = libs['hstack']([X_tfidf, X_num_s])

            # 4. Label
            le = libs['LabelEncoder']()
            y  = le.fit_transform(df['kategori_group'])

            # 5. Oversampling
            st.write("⚖️ Oversampling kelas minoritas...")
            sampling_dict = {k: max(v, 700) for k, v in Counter(y).items()}
            ros = libs['RandomOverSampler'](sampling_strategy=sampling_dict, random_state=random_seed)
            X, y = ros.fit_resample(X, y)

            # 6. Split
            st.write("✂️ Membagi data train/test...")
            X_train, X_test, y_train, y_test = libs['train_test_split'](
                X, y, test_size=test_size/100, random_state=random_seed, stratify=y
            )

            # 7. Decision Tree
            st.write("🌿 Melatih Decision Tree...")
            dt = libs['DecisionTreeClassifier'](
                criterion='entropy', max_depth=dt_max_depth,
                min_samples_split=5, min_samples_leaf=2,
                class_weight='balanced', random_state=random_seed
            )
            dt.fit(X_train, y_train)
            y_pred_dt = dt.predict(X_test)

            # 8. Random Forest
            st.write(f"🌲 Melatih Random Forest ({n_estimators} trees)...")
            rf = libs['RandomForestClassifier'](
                n_estimators=n_estimators, max_depth=None,
                min_samples_split=2, min_samples_leaf=1,
                max_features='sqrt', class_weight='balanced',
                bootstrap=True, random_state=random_seed, n_jobs=-1
            )
            rf.fit(X_train, y_train)
            y_pred_rf = rf.predict(X_test)

            # 9. Metrics
            st.write("📊 Menghitung metrik evaluasi...")
            def get_metrics(y_true, y_pred):
                return {
                    'Accuracy' : libs['accuracy_score'](y_true, y_pred),
                    'Precision': libs['precision_score'](y_true, y_pred, average='weighted', zero_division=0),
                    'Recall'   : libs['recall_score'](y_true, y_pred, average='weighted', zero_division=0),
                    'F1-Score' : libs['f1_score'](y_true, y_pred, average='weighted', zero_division=0),
                }

            dt_metrics = get_metrics(y_test, y_pred_dt)
            rf_metrics = get_metrics(y_test, y_pred_rf)

            # 10. Cross-validation
            st.write(f"🔄 Cross-Validation {n_folds}-Fold...")
            cv = libs['StratifiedKFold'](n_splits=n_folds, shuffle=True, random_state=random_seed)
            cv_dt = libs['cross_val_score'](dt, X, y, cv=cv, scoring='accuracy')
            cv_rf = libs['cross_val_score'](rf, X, y, cv=cv, scoring='accuracy')

            # 11. Reports
            dt_report = libs['classification_report'](y_test, y_pred_dt,
                             target_names=le.classes_, zero_division=0)
            rf_report = libs['classification_report'](y_test, y_pred_rf,
                             target_names=le.classes_, zero_division=0)

            # Store results
            st.session_state['results'] = {
                'df': df, 'X': X, 'y': y, 'le': le, 'tfidf': tfidf, 'scaler': scaler,
                'rf': rf, 'dt': dt,
                'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test,
                'y_pred_dt': y_pred_dt, 'y_pred_rf': y_pred_rf,
                'dt_metrics': dt_metrics, 'rf_metrics': rf_metrics,
                'cv_dt': cv_dt, 'cv_rf': cv_rf,
                'dt_report': dt_report, 'rf_report': rf_report,
                'feature_names': tfidf.get_feature_names_out().tolist() + ['latitude', 'longitude'],
                'libs': libs,
            }
            st.session_state['trained'] = True
            status.update(label="✅ Model berhasil dilatih!", state="complete")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — MODEL INFO
# ─────────────────────────────────────────────────────────────────────────────
with tab_model:
    if not st.session_state['trained']:
        st.info("👈 Atur parameter di sidebar lalu klik **Latih Model**.")
    else:
        res = st.session_state['results']
        st.markdown("### 🏆 Ringkasan Hasil Pelatihan")

        best = 'Random Forest' if res['rf_metrics']['Accuracy'] >= res['dt_metrics']['Accuracy'] else 'Decision Tree'
        best_acc = max(res['rf_metrics']['Accuracy'], res['dt_metrics']['Accuracy'])
        st.success(f"🏆 **Model Terbaik: {best}** — Accuracy: **{best_acc*100:.2f}%**")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="metric-card-blue"><b>🌿 Decision Tree</b></div>', unsafe_allow_html=True)
            for k, v in res['dt_metrics'].items():
                st.metric(k, f"{v:.4f}")
        with c2:
            st.markdown('<div class="metric-card"><b>🌲 Random Forest</b></div>', unsafe_allow_html=True)
            for k, v in res['rf_metrics'].items():
                st.metric(k, f"{v:.4f}")

        st.markdown("### 📋 Tabel Perbandingan Metrik")
        comp_df = pd.DataFrame({
            'Metrik'       : list(res['dt_metrics'].keys()),
            'Decision Tree': list(res['dt_metrics'].values()),
            'Random Forest': list(res['rf_metrics'].values()),
        })
        comp_df['Selisih (RF-DT)'] = comp_df['Random Forest'] - comp_df['Decision Tree']
        comp_df = comp_df.set_index('Metrik')
        st.dataframe(comp_df.round(4).style.highlight_max(axis=1, color='#d4edda')
                     .highlight_min(axis=1, color='#fce8e8'), use_container_width=True)

        st.markdown("### 📊 Detail Distribusi Data")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Data (setelah OS)", res['X'].shape[0])
        c2.metric("Data Latih", res['X_train'].shape[0])
        c3.metric("Data Uji", res['X_test'].shape[0])

        st.markdown(f"**Total Fitur:** {res['X'].shape[1]:,} "
                    f"(TF-IDF: {len(res['feature_names'])-2:,} + 2 koordinat)")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — EVALUASI & VISUALISASI
# ─────────────────────────────────────────────────────────────────────────────
with tab_eval:
    if not st.session_state['trained']:
        st.info("👈 Latih model terlebih dahulu.")
    else:
        res  = st.session_state['results']
        libs = res['libs']
        plt.style.use('seaborn-v0_8-whitegrid')

        # ── Bar Chart Perbandingan ──────────────────────────────────────────
        st.markdown("### 📊 Perbandingan Metrik Evaluasi")
        metrics = list(res['dt_metrics'].keys())
        dt_vals = list(res['dt_metrics'].values())
        rf_vals = list(res['rf_metrics'].values())
        x       = np.arange(len(metrics))
        width   = 0.35

        fig, ax = plt.subplots(figsize=(9, 5))
        bars1 = ax.bar(x - width/2, dt_vals, width, label='Decision Tree', color='#4e8dcc')
        bars2 = ax.bar(x + width/2, rf_vals, width, label='Random Forest', color='#2ecc71')
        ax.set_ylim(0, 1.15)
        ax.set_xlabel('Metrik Evaluasi', fontsize=12)
        ax.set_ylabel('Nilai', fontsize=12)
        ax.set_title('Perbandingan Performa Decision Tree vs Random Forest',
                     fontsize=13, fontweight='bold')
        ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=12)
        ax.legend(fontsize=11)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        for bar in list(bars1) + list(bars2):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                    f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # ── Cross-Validation ───────────────────────────────────────────────
        st.markdown("### 🔄 Stratified K-Fold Cross-Validation")
        n_folds_used = len(res['cv_dt'])
        folds = [f'Fold {i+1}' for i in range(n_folds_used)]
        cv_dt = res['cv_dt']; cv_rf = res['cv_rf']

        col1, col2 = st.columns(2)
        col1.metric("DT CV Mean ± Std",
                    f"{cv_dt.mean():.4f} ± {cv_dt.std():.4f}")
        col2.metric("RF CV Mean ± Std",
                    f"{cv_rf.mean():.4f} ± {cv_rf.std():.4f}")

        fig2, ax2 = plt.subplots(figsize=(9, 4))
        ax2.plot(folds, cv_dt, 'o-', label='Decision Tree', color='#4e8dcc', lw=2, ms=8)
        ax2.plot(folds, cv_rf, 's-', label='Random Forest', color='#2ecc71', lw=2, ms=8)
        ax2.axhline(cv_dt.mean(), linestyle='--', color='#4e8dcc', alpha=0.5,
                    label=f'DT Mean = {cv_dt.mean():.3f}')
        ax2.axhline(cv_rf.mean(), linestyle='--', color='#2ecc71', alpha=0.5,
                    label=f'RF Mean = {cv_rf.mean():.3f}')
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.set_title('Cross-Validation Accuracy per Fold', fontsize=13, fontweight='bold')
        ax2.legend(fontsize=10); ax2.set_ylim(0, 1.05)
        ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0, decimals=0))
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        # ── Confusion Matrix ────────────────────────────────────────────────
        st.markdown("### 🧩 Confusion Matrix")
        fig3, axes = plt.subplots(1, 2, figsize=(16, 6))
        for ax, y_pred, title, cmap in zip(
                axes,
                [res['y_pred_dt'], res['y_pred_rf']],
                ['Decision Tree', 'Random Forest'],
                ['Blues', 'Greens']):
            cm   = libs['confusion_matrix'](res['y_test'], y_pred)
            disp = libs['ConfusionMatrixDisplay'](cm, display_labels=res['le'].classes_)
            disp.plot(ax=ax, colorbar=False, cmap=cmap, xticks_rotation=45)
            ax.set_title(f'Confusion Matrix – {title}', fontsize=12, fontweight='bold')
        plt.suptitle('Perbandingan Confusion Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()

        # ── Feature Importance ─────────────────────────────────────────────
        st.markdown("### 🔑 Top-20 Fitur Terpenting (Random Forest)")
        feature_names = res['feature_names']
        importances   = res['rf'].feature_importances_
        top_idx       = np.argsort(importances)[::-1][:20]
        fig4, ax4 = plt.subplots(figsize=(9, 6))
        sns.barplot(x=importances[top_idx],
                    y=[feature_names[i] for i in top_idx],
                    palette='viridis', ax=ax4)
        ax4.set_title('Top-20 Fitur Terpenting (Random Forest)', fontsize=13, fontweight='bold')
        ax4.set_xlabel('Feature Importance')
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

        # ── Classification Reports ─────────────────────────────────────────
        st.markdown("### 📄 Classification Report")
        tab_dt_rep, tab_rf_rep = st.tabs(["🌿 Decision Tree", "🌲 Random Forest"])
        with tab_dt_rep:
            st.code(res['dt_report'], language=None)
        with tab_rf_rep:
            st.code(res['rf_report'], language=None)

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — PREDIKSI BARU
# ─────────────────────────────────────────────────────────────────────────────
with tab_predict:
    if not st.session_state['trained']:
        st.info("👈 Latih model terlebih dahulu untuk bisa melakukan prediksi.")
    else:
        res  = st.session_state['results']
        libs = res['libs']

        st.markdown("### 🔍 Prediksi Kategori Destinasi Baru")
        st.markdown("Masukkan informasi destinasi wisata untuk diprediksi kategorinya.")

        with st.form("predict_form"):
            col1, col2 = st.columns(2)
            with col1:
                nama_input = st.text_input("🏝️ Nama Destinasi", placeholder="contoh: Pantai Kuta")
                lat_input  = st.number_input("📍 Latitude", value=-8.720, format="%.6f")
            with col2:
                deskripsi_input = st.text_area("📝 Deskripsi", height=120,
                    placeholder="contoh: Pantai dengan pasir putih dan ombak yang indah di Bali")
                lon_input = st.number_input("📍 Longitude", value=115.168, format="%.6f")

            model_choice = st.radio("🤖 Model", ["Random Forest", "Decision Tree", "Keduanya"],
                                    horizontal=True)
            submit = st.form_submit_button("🔮 Prediksi", use_container_width=True, type="primary")

        if submit:
            stemmer_used = res['libs']['stemmer'] if use_stemming else None
            teks = clean_text(nama_input + ' ' + deskripsi_input, stemmer_used)
            X_tfidf_new = res['tfidf'].transform([teks])
            X_num_new   = res['scaler'].transform([[lat_input, lon_input]])
            X_new = libs['hstack']([X_tfidf_new, libs['csr_matrix'](X_num_new)])

            le = res['le']

            def predict_and_show(model, model_name):
                pred_encoded = model.predict(X_new)[0]
                pred_label   = le.inverse_transform([pred_encoded])[0]
                proba        = model.predict_proba(X_new)[0]
                top_idx      = np.argsort(proba)[::-1][:3]

                warna = WARNA_KATEGORI.get(pred_label, '#555')
                emoji = {'wisata_alam': '🌿', 'wisata_budaya': '🏛️',
                         'wisata_religi': '🕌', 'wisata_rekreasi': '🎡',
                         'wisata_edukasi': '📚', 'wisata_lainnya': '📌'}.get(pred_label, '📌')

                st.markdown(f"""
                <div style="background: linear-gradient(135deg, #f8fff9, #e8f8ee);
                            border-left: 5px solid {warna}; border-radius: 10px;
                            padding: 1.2rem; margin: 0.5rem 0;">
                    <h4 style="margin:0; color:{warna}">{emoji} {model_name}</h4>
                    <h2 style="margin:0.3rem 0; color:#1a1a2e">{pred_label.replace('_', ' ').title()}</h2>
                    <p style="color:#555; margin:0">Prediksi untuk: <b>{nama_input}</b></p>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Top-3 Probabilitas:**")
                for i in top_idx:
                    label = le.inverse_transform([i])[0].replace('_', ' ').title()
                    prob  = proba[i]
                    st.progress(float(prob), text=f"{label}: {prob*100:.1f}%")

            if model_choice == "Keduanya":
                c1, c2 = st.columns(2)
                with c1: predict_and_show(res['rf'], "Random Forest")
                with c2: predict_and_show(res['dt'], "Decision Tree")
            elif model_choice == "Random Forest":
                predict_and_show(res['rf'], "Random Forest")
            else:
                predict_and_show(res['dt'], "Decision Tree")

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#888; font-size:0.85rem'>"
    "🏝️ Klasifikasi Wisata Indonesia · Random Forest vs Decision Tree · TF-IDF + Koordinat"
    "</p>", unsafe_allow_html=True
)
