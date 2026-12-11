from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import altair as alt

from train import FEATURES, LABELS, ROOT, load_data, preprocess


# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="CampusCare | Academic Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

OUT = ROOT / "outputs"

NAVY = "#183B66"
BLUE = "#2E6095"
TEAL = "#168C83"
BG = "#F4F7FC"
TEXT = "#24364B"
MUTED = "#74859B"
BORDER = "#E3EAF3"


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #183B66;
    --navy-dark: #102C4D;
    --blue: #2E6095;
    --teal: #168C83;
    --bg: #F4F7FC;
    --white: #FFFFFF;
    --text: #24364B;
    --muted: #74859B;
    --border: #E3EAF3;
}

.stApp {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent !important; }
/* Jangan sembunyikan toolbar Streamlit karena kontrol buka/tutup sidebar
   berada di area header/toolbar pada beberapa versi Streamlit. */
[data-testid="stToolbar"] {
    visibility: visible !important;
    display: flex !important;
    opacity: 1 !important;
}
[data-testid="stSidebarCollapsedControl"] {
    visibility: visible !important;
    display: flex !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}
[data-testid="stHeader"] button {
    visibility: visible !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}
#MainMenu, footer { visibility: hidden; }

.block-container {
    max-width: 1500px;
    padding: 2.2rem 3rem 3rem 3rem !important;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid #E3EAF3;
    min-width: 270px !important;
}
[data-testid="stSidebar"] > div:first-child {
    padding: 1.2rem 1rem 1.5rem 1rem !important;
}
.brand-box {
    padding: 12px 8px 22px 8px;
    border-bottom: 1px solid #E3EAF3;
    margin-bottom: 12px;
}
.brand-name {
    color: #183B66 !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 25px;
    font-weight: 800;
    letter-spacing: -1px;
    margin: 0;
}
.brand-subtitle {
    color: #8494A9 !important;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1.5px;
    margin-top: 5px;
}
.sidebar-label {
    color: #8495AA !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.5px;
    margin: 20px 0 10px 8px;
}
[data-testid="stSidebar"] [role="radiogroup"] {
    display: flex !important;
    flex-direction: column !important;
    gap: 7px !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label {
    background: #FFFFFF !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    padding: 10px 12px !important;
    min-height: 43px !important;
    cursor: pointer !important;
    opacity: 1 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label p,
[data-testid="stSidebar"] [role="radiogroup"] label span,
[data-testid="stSidebar"] [role="radiogroup"] label div {
    color: #334B68 !important;
    opacity: 1 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background: #EDF3FA !important;
    border-color: #DCE7F4 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background: #EAF1FA !important;
    border: 1px solid #D5E3F3 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) span,
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) div {
    color: #183B66 !important;
    font-weight: 800 !important;
}
[data-testid="stSidebar"] [role="radiogroup"] input[type="radio"] {
    accent-color: #244F80 !important;
    opacity: 1 !important;
    width: 16px !important;
    height: 16px !important;
}
.sidebar-footer {
    background: #F4F7FC;
    border: 1px solid #E3EAF3;
    border-radius: 14px;
    padding: 17px;
    margin-top: 35px;
}
.sidebar-footer-title {
    color: #183B66 !important;
    font-size: 13px;
    font-weight: 800;
    margin-bottom: 7px;
}
.sidebar-footer-text {
    color: #75869C !important;
    font-size: 11px;
    line-height: 1.7;
}

/* Page header */
.page-eyebrow {
    display: block;
    color: #168C83 !important;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 8px;
}
.page-title {
    color: #183B66 !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 32px;
    font-weight: 800;
    letter-spacing: -1.2px;
    line-height: 1.3;
    margin: 0 0 8px 0;
}
.page-description {
    color: #74859B !important;
    font-size: 14px;
    line-height: 1.7;
    margin-bottom: 25px;
}

/* Hero and notices */
.hero {
    background: linear-gradient(120deg, #183B66 0%, #32699C 100%);
    border-radius: 20px;
    padding: 38px 40px;
    margin: 25px 0 22px 0;
    box-shadow: 0 12px 28px rgba(24, 59, 102, 0.12);
}
.hero-label {
    color: #C4D9F0 !important;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-bottom: 16px;
}
.hero-title {
    color: #FFFFFF !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 30px;
    line-height: 1.4;
    font-weight: 800;
    max-width: 720px;
    margin: 0 0 14px 0;
}
.hero-description {
    color: #E1EAF5 !important;
    font-size: 14px;
    line-height: 1.9;
    max-width: 780px;
    margin: 0;
}
.notice {
    background: #FFF8E7;
    border: 1px solid #F1E2B9;
    border-left: 4px solid #D9A441;
    color: #795D1E !important;
    padding: 16px 19px;
    border-radius: 10px;
    font-size: 12px;
    line-height: 1.8;
    margin: 20px 0 27px 0;
}

/* Section and cards */
.section-heading {
    color: #183B66 !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 18px;
    font-weight: 800;
    margin: 27px 0 14px 0;
}
.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E3EAF3;
    border-radius: 15px;
    padding: 20px;
    min-height: 112px;
    box-shadow: 0 4px 14px rgba(24, 59, 102, 0.035);
}
.kpi-label {
    color: #8090A5 !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 10px;
}
.kpi-value {
    color: #183B66 !important;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 29px;
    font-weight: 800;
    line-height: 1.2;
}
.kpi-note {
    color: #91A0B3 !important;
    font-size: 10px;
    margin-top: 7px;
}
.content-card, .step-card, .visual-card {
    background: #FFFFFF;
    border: 1px solid #E3EAF3;
    border-radius: 15px;
    padding: 22px;
    margin-bottom: 18px;
    box-shadow: 0 4px 14px rgba(24, 59, 102, 0.025);
}
.content-card-title {
    color: #183B66 !important;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 8px;
}
.content-card-description {
    color: #74859B !important;
    font-size: 12px;
    line-height: 1.8;
}
.step-card { min-height: 145px; }
.step-number {
    color: #168C83 !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 12px;
}
.step-title {
    color: #183B66 !important;
    font-size: 14px;
    font-weight: 800;
    margin-bottom: 8px;
}
.step-description {
    color: #74859B !important;
    font-size: 11px;
    line-height: 1.7;
}

/* Streamlit controls and data tables */
.stButton > button, .stFormSubmitButton > button {
    background: #183B66 !important;
    color: #FFFFFF !important;
    border: 1px solid #183B66 !important;
    border-radius: 9px !important;
    padding: 10px 20px !important;
    font-weight: 700 !important;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
    background: #102C4D !important;
    color: #FFFFFF !important;
    border-color: #102C4D !important;
}
[data-testid="stDataFrame"] {
    border: 1px solid #E3EAF3;
    border-radius: 12px;
    overflow: hidden;
    background: #FFFFFF;
}
[data-testid="stDataFrame"] * {
    color: #24364B;
}
[data-testid="stAlert"] { border-radius: 10px; }
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
    border-radius: 8px;
}
[data-testid="stExpander"] {
    border: 1px solid #E3EAF3;
    border-radius: 12px;
    background: #FFFFFF;
}
hr { border-color: #E3EAF3; }
.app-footer {
    border-top: 1px solid #E3EAF3;
    margin-top: 45px;
    padding-top: 18px;
    color: #91A0B3 !important;
    font-size: 10px;
    text-align: center;
}

/* Mobile */
@media (max-width: 768px) {
    .block-container { padding: 1.2rem !important; }
    .page-title { font-size: 25px; }
    .hero { padding: 25px; }
    .hero-title { font-size: 23px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def page_header(eyebrow, title, description):
    st.markdown(f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <h1 class="page-title">{title}</h1>
        <p class="page-description">{description}</p>
    """, unsafe_allow_html=True)


def kpi_card(label, value, note=""):
    st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
    """, unsafe_allow_html=True)


def content_card(title, description):
    st.markdown(f"""
        <div class="content-card">
            <div class="content-card-title">{title}</div>
            <div class="content-card-description">{description}</div>
        </div>
    """, unsafe_allow_html=True)


def show_notice():
    st.markdown("""
        <div class="notice">
            <b>Catatan penggunaan:</b>
            CampusCare merupakan prototipe eksperimen edukasi menggunakan
            data perguruan tinggi Portugal. Model belum tervalidasi untuk UNESA
            dan tidak boleh digunakan sebagai dasar sanksi atau keputusan
            akademik individu.
        </div>
    """, unsafe_allow_html=True)


def show_footer():
    st.markdown("""
        <div class="app-footer">
            CAMPUSCARE ACADEMIC ANALYTICS · EDUCATIONAL DATA MINING PROJECT
        </div>
    """, unsafe_allow_html=True)


def show_chart(chart):
    """Render chart dengan latar terang agar konsisten dengan tema CampusCare."""
    st.altair_chart(chart, use_container_width=True, theme=None)


def status_distribution_chart(series):
    counts = series.value_counts().rename_axis("Status").reset_index(name="Jumlah")
    chart = (
        alt.Chart(counts)
        .mark_bar(color="#5B8FC4", cornerRadiusTopLeft=7, cornerRadiusTopRight=7)
        .encode(
            x=alt.X("Status:N", sort="-y", title=None,
                    axis=alt.Axis(labelAngle=0, labelColor="#52657D",
                                  titleColor="#52657D", labelFontSize=12)),
            y=alt.Y("Jumlah:Q", title="Jumlah mahasiswa",
                    axis=alt.Axis(gridColor="#E8EEF5", labelColor="#718198",
                                  titleColor="#52657D")),
            tooltip=[
                alt.Tooltip("Status:N", title="Status"),
                alt.Tooltip("Jumlah:Q", title="Jumlah", format=",")
            ]
        )
        .properties(height=310, background="#FFFFFF")
        .configure_view(stroke="#FFFFFF")
        .configure_axis(domain=False, tickSize=0, labelFont="DM Sans",
                        titleFont="DM Sans")
    )
    return chart, counts


def feature_name_map(columns):
    """Nama kolom dibuat lebih mudah dibaca tanpa mengubah nama fitur model."""
    translations = {
        "Previous qualification (grade)": "Nilai kualifikasi sebelumnya",
        "Admission grade": "Nilai masuk",
        "Curricular units 1st sem (credited)": "Unit diakui semester 1",
        "Curricular units 1st sem (enrolled)": "Unit terdaftar semester 1",
        "Curricular units 1st sem (evaluations)": "Jumlah evaluasi semester 1",
        "Curricular units 1st sem (approved)": "Unit lulus semester 1",
        "Curricular units 1st sem (grade)": "Rata-rata nilai semester 1",
        "Curricular units 1st sem (without evaluations)": "Unit tanpa evaluasi semester 1",
    }
    return {column: translations.get(column, column.replace("_", " ").title())
            for column in columns}


# =========================================================
# 4. DATA AND MODEL
# =========================================================

@st.cache_data
def read_data():
    return load_data()


@st.cache_resource
def read_model():
    return joblib.load(OUT / "model.joblib")


def model_is_ready():
    return (
        (OUT / "metrics.json").exists()
        and (OUT / "model.joblib").exists()
    )


# =========================================================
# 5. SIDEBAR
# =========================================================

with st.sidebar:
    st.markdown("""
        <div class="brand-box">
            <div class="brand-name">🎓 CampusCare</div>
            <div class="brand-subtitle">ACADEMIC ANALYTICS PLATFORM</div>
        </div>
        <div class="sidebar-label">MENU UTAMA</div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigasi",
        ["Beranda", "Eksplorasi data", "Evaluasi model",
         "Simulasi prediksi", "Tentang"],
        label_visibility="collapsed"
    )

    st.markdown("""
        <div class="sidebar-footer">
            <div class="sidebar-footer-title">CampusCare V1.0</div>
            <div class="sidebar-footer-text">
                Sistem Peringatan Dini Akademik Mahasiswa.
                <br><br>
                Educational Data Mining Prototype
            </div>
        </div>
    """, unsafe_allow_html=True)


# =========================================================
# 6. BERANDA
# =========================================================

if page == "Beranda":
    page_header(
        "CAMPUSCARE / OVERVIEW",
        "Dashboard Overview",
        "Pusat informasi dan pemantauan pola akademik mahasiswa."
    )

    st.markdown("""
        <div class="hero">
            <div class="hero-label">STUDENT ACADEMIC EARLY WARNING SYSTEM</div>
            <h1 class="hero-title">
                Pahami Pola Akademik.<br>
                Dukung Keputusan yang Lebih Baik.
            </h1>
            <p class="hero-description">
                CampusCare merupakan prototipe Educational Data Mining
                untuk mempelajari pola status akademik mahasiswa berdasarkan
                data historis hingga semester pertama.
            </p>
        </div>
    """, unsafe_allow_html=True)

    show_notice()

    st.markdown('<div class="section-heading">Ringkasan Proyek</div>',
                unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        kpi_card("MODEL KANDIDAT", "5", "Algoritma klasifikasi")
    with c2:
        kpi_card("KELAS TARGET", "3", "Kategori status akademik")
    with c3:
        kpi_card("FITUR AKADEMIK", "8", "Variabel yang digunakan")

    st.markdown('<div class="section-heading">Alur Penggunaan CampusCare</div>',
                unsafe_allow_html=True)
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown("""
            <div class="step-card">
                <div class="step-number">01 / EXPLORE</div>
                <div class="step-title">Eksplorasi Data</div>
                <div class="step-description">
                    Kenali dataset, distribusi status akademik,
                    dan karakteristik fitur yang digunakan.
                </div>
            </div>
        """, unsafe_allow_html=True)
    with s2:
        st.markdown("""
            <div class="step-card">
                <div class="step-number">02 / EVALUATE</div>
                <div class="step-title">Evaluasi Model</div>
                <div class="step-description">
                    Pelajari performa model klasifikasi melalui
                    metrik evaluasi dan perbandingan algoritma.
                </div>
            </div>
        """, unsafe_allow_html=True)
    with s3:
        st.markdown("""
            <div class="step-card">
                <div class="step-number">03 / SIMULATE</div>
                <div class="step-title">Simulasi Prediksi</div>
                <div class="step-description">
                    Coba masukkan profil akademik fiktif untuk
                    memahami cara kerja model prediksi.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Mulai Eksplorasi</div>',
                unsafe_allow_html=True)
    st.info("Gunakan menu navigasi di sebelah kiri untuk mulai menjelajahi data, evaluasi model, dan simulasi prediksi.")


# =========================================================
# 7. EKSPLORASI DATA
# =========================================================

elif page == "Eksplorasi data":
    page_header(
        "DATA / EXPLORATION",
        "Eksplorasi Data Akademik",
        "Kenali karakteristik dataset dan distribusi status akademik."
    )

    try:
        raw = read_data()
        X, y = preprocess(raw)
    except Exception as e:
        st.error(f"Gagal memuat dataset: {e}")
        st.stop()

    show_notice()

    st.markdown('<div class="section-heading">Ringkasan Dataset</div>',
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    with a:
        kpi_card("BARIS DATA MENTAH", f"{len(raw):,}", "Observasi awal")
    with b:
        kpi_card("BARIS DATA BERSIH", f"{len(X):,}", "Setelah preprocessing")
    with c:
        kpi_card("MISSING VALUE FITUR",
                 f"{int(X.isna().sum().sum()):,}",
                 "Nilai kosong pada fitur")

    st.markdown('<div class="section-heading">Distribusi Status Akademik</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large")

    chart, distribution = status_distribution_chart(y)

    with left:
        st.markdown('<div class="content-card-title">Jumlah Data per Kelas</div>',
                    unsafe_allow_html=True)
        show_chart(chart)

    with right:
        st.markdown('<div class="content-card-title">Proporsi Status Akademik</div>',
                    unsafe_allow_html=True)
        distribution["Persentase"] = (
            distribution["Jumlah"] / distribution["Jumlah"].sum() * 100
        ).round(2)
        distribution["Persentase"] = distribution["Persentase"].map(
            lambda value: f"{value:.2f}%"
        )
        st.dataframe(
            distribution,
            use_container_width=True,
            hide_index=True,
            height=310,
            column_config={
                "Status": st.column_config.TextColumn("Status Akademik"),
                "Jumlah": st.column_config.NumberColumn("Jumlah Mahasiswa", format="%d"),
                "Persentase": st.column_config.TextColumn("Persentase")
            }
        )

    st.markdown('<div class="section-heading">Rata-rata Fitur per Status</div>',
                unsafe_allow_html=True)
    st.caption("Perbandingan nilai rata-rata setiap fitur akademik berdasarkan status akhir mahasiswa.")

    averages = X.assign(Target=y).groupby("Target").mean().round(2)
    averages.index.name = "Status Akademik"
    averages = averages.rename(columns=feature_name_map(averages.columns))

    st.dataframe(
        averages,
        use_container_width=True,
        height=260
    )

    st.markdown('<div class="section-heading">Ringkasan Statistik</div>',
                unsafe_allow_html=True)
    st.caption("Statistik deskriptif untuk seluruh fitur yang digunakan dalam analisis.")

    statistics = X.describe().round(2)
    statistics.index = [
        "Jumlah data", "Rata-rata", "Simpangan baku",
        "Minimum", "Kuartil 1", "Median", "Kuartil 3", "Maksimum"
    ]
    statistics.index.name = "Statistik"
    statistics = statistics.rename(columns=feature_name_map(statistics.columns))

    st.dataframe(
        statistics,
        use_container_width=True,
        height=340
    )

    with st.expander("Lihat beberapa baris dataset"):
        preview = X.head(20).rename(columns=feature_name_map(X.columns))
        st.caption("Menampilkan 20 baris pertama dari data hasil preprocessing.")
        st.dataframe(preview, use_container_width=True, height=420)


# =========================================================
# 8. EVALUASI MODEL
# =========================================================

elif page == "Evaluasi model":
    page_header(
        "MODEL / PERFORMANCE",
        "Evaluasi Model",
        "Bandingkan performa algoritma klasifikasi untuk prediksi status akademik."
    )

    if not model_is_ready():
        st.warning("Model belum dilatih. Jalankan python train.py melalui terminal terlebih dahulu.")
        st.stop()

    try:
        meta = json.loads((OUT / "metrics.json").read_text())
        scores = pd.read_csv(OUT / "comparison.csv")
        confusion = pd.read_csv(OUT / "confusion_matrix.csv", index_col=0)
        report = pd.read_csv(OUT / "classification_report.csv", index_col=0)
        importance = pd.read_csv(OUT / "importance.csv")
    except Exception as e:
        st.error(f"Gagal membaca hasil evaluasi: {e}")
        st.stop()

    show_notice()

    st.markdown('<div class="section-heading">Model Terbaik</div>',
                unsafe_allow_html=True)
    content_card("Best Performing Model", meta["best_model"])

    a, b, c = st.columns(3)
    with a:
        kpi_card("TEST ACCURACY", f"{meta['test_accuracy']:.1%}", "Akurasi data pengujian")
    with b:
        kpi_card("TEST MACRO F1", f"{meta['test_f1_macro']:.3f}", "Rata-rata F1 antar kelas")
    with c:
        kpi_card("DROPOUT RECALL", f"{meta['dropout_recall']:.1%}", "Recall kelas dropout")

    st.markdown('<div class="section-heading">Perbandingan Model</div>',
                unsafe_allow_html=True)
    st.caption("Perbandingan berdasarkan 5-fold cross-validation pada training set.")
    st.bar_chart(scores.set_index("model")["cv_f1_macro"], color="#5B8FC4")
    st.dataframe(scores, use_container_width=True, hide_index=True)

    st.markdown('<div class="section-heading">Confusion Matrix</div>',
                unsafe_allow_html=True)
    st.caption("Baris = aktual, kolom = prediksi.")
    st.dataframe(confusion, use_container_width=True)

    st.markdown('<div class="section-heading">Classification Report</div>',
                unsafe_allow_html=True)
    st.dataframe(report, use_container_width=True)

    st.markdown('<div class="section-heading">Feature Importance</div>',
                unsafe_allow_html=True)
    st.caption("Permutation importance menunjukkan kontribusi prediktif fitur, bukan hubungan sebab-akibat.")
    st.bar_chart(importance.set_index("feature")["importance"], color="#168C83")


# =========================================================
# 9. SIMULASI PREDIKSI
# =========================================================

elif page == "Simulasi prediksi":
    page_header(
        "PREDICTION / SIMULATION",
        "Simulasi Prediksi Akademik",
        "Eksplorasi prediksi status akademik menggunakan model Machine Learning."
    )

    if not model_is_ready():
        st.info("Model dan metadata evaluasi belum tersedia.")
        st.stop()

    try:
        meta = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
        model = read_model()
        input_features = meta["input_features"]

        # Kontrak input harus sama persis dengan FEATURES pada train.py.
        if list(FEATURES) != input_features:
            st.error(
                "Urutan atau nama fitur pada train.py tidak sesuai dengan "
                "input_features pada metrics.json. Periksa kontrak input ML."
            )
            st.stop()

        if len(input_features) != 8:
            st.error("Kontrak input model harus terdiri dari 8 fitur.")
            st.stop()

        if not all(feature in meta["feature_ranges"] and feature in meta["feature_medians"]
                   for feature in input_features):
            st.error("Metadata rentang atau median fitur tidak lengkap.")
            st.stop()

    except Exception as e:
        st.error(f"Gagal memuat konfigurasi model: {e}")
        st.stop()

    show_notice()

    feature_labels = {
        input_features[0]: "Nilai pendidikan sebelumnya",
        input_features[1]: "Nilai masuk",
        input_features[2]: "Unit diakui",
        input_features[3]: "Unit terdaftar",
        input_features[4]: "Jumlah evaluasi",
        input_features[5]: "Unit lulus",
        input_features[6]: "Rata-rata nilai semester 1",
        input_features[7]: "Unit tanpa evaluasi"
    }

    integer_features = {
        input_features[2], input_features[3], input_features[4],
        input_features[5], input_features[7]
    }

    def predict_profile(profile):
        # Pipeline final menerima 8 fitur asli dan menghitung fitur turunan
        # serta imputasi secara internal. Jangan menambahkan 5 fitur manual.
        input_data = pd.DataFrame(
            [[profile[feature] for feature in input_features]],
            columns=input_features
        )
        prediction = model.predict(input_data)[0]
        raw_scores = model.predict_proba(input_data)[0]
        probabilities = {
            label: float(score)
            for label, score in zip(model.classes_, raw_scores)
        }
        return prediction, probabilities

    def validate_profile(profile):
        enrolled = profile[input_features[3]]
        approved = profile[input_features[5]]
        without_evaluation = profile[input_features[7]]

        if approved > enrolled:
            return "Jumlah unit lulus tidak boleh melebihi unit terdaftar."
        if without_evaluation > enrolled:
            return "Unit tanpa evaluasi tidak boleh melebihi unit terdaftar."
        return None

    def show_prediction_result(title, prediction, probabilities):
        st.markdown(
            f'<div class="section-heading">{title}</div>',
            unsafe_allow_html=True
        )
        content_card("Kelas Prediksi Model", str(prediction))

        score_table = pd.DataFrame({
            "Kelas": list(model.classes_),
            "Skor Probabilitas": [probabilities[label] for label in model.classes_]
        })
        st.dataframe(
            score_table.style.format({"Skor Probabilitas": "{:.2%}"}),
            use_container_width=True,
            hide_index=True
        )
        st.bar_chart(
            pd.Series(probabilities, name="Skor model"),
            color="#5B8FC4"
        )

    tab_simulasi, tab_whatif = st.tabs([
        "Simulasi Prediksi",
        "What-if Analysis"
    ])

    # -----------------------------------------------------
    # TAB 1: SIMULASI PREDIKSI
    # -----------------------------------------------------
    with tab_simulasi:
        st.markdown(
            '<div class="section-heading">Input Profil Akademik</div>',
            unsafe_allow_html=True
        )
        content_card(
            "Petunjuk Pengisian",
            "Masukkan profil akademik fiktif sesuai rentang data penelitian. "
            "Dataset menggunakan satuan unit kuliah, bukan SKS UNESA. "
            "Pipeline model akan menghitung fitur turunan secara otomatis."
        )

        baseline_values = {}
        with st.form("simulation_form"):
            st.markdown("#### Data Akademik")
            col1, col2 = st.columns(2)

            for i, feature in enumerate(input_features):
                label = feature_labels[feature]
                lo, hi = meta["feature_ranges"][feature]
                median = meta["feature_medians"][feature]
                with (col1 if i % 2 == 0 else col2):
                    if feature in integer_features:
                        baseline_values[feature] = st.number_input(
                            label,
                            min_value=int(lo),
                            max_value=int(hi),
                            value=int(median),
                            step=1,
                            key=f"baseline_{i}"
                        )
                    else:
                        baseline_values[feature] = st.number_input(
                            label,
                            min_value=float(lo),
                            max_value=float(hi),
                            value=float(median),
                            step=0.1,
                            format="%.2f",
                            key=f"baseline_{i}"
                        )

            submitted = st.form_submit_button(
                "Jalankan Simulasi Prediksi",
                use_container_width=True
            )

        if submitted:
            validation_error = validate_profile(baseline_values)
            if validation_error:
                st.error(validation_error)
            else:
                try:
                    prediction, probabilities = predict_profile(baseline_values)
                    st.session_state["campuscare_baseline"] = baseline_values.copy()
                    st.session_state.pop("campuscare_whatif_result", None)
                    st.session_state.pop("whatif_approved_value", None)
                    st.session_state.pop("whatif_grade_value", None)
                    st.session_state.pop("whatif_approved_widget", None)
                    st.session_state.pop("whatif_grade_widget", None)
                    show_prediction_result("Hasil Simulasi", prediction, probabilities)
                    st.caption(
                        "Skor probabilitas adalah keluaran model dan belum tentu "
                        "terkalibrasi. Hasil bukan kepastian status studi."
                    )
                    st.info(
                        "Hasil ini dapat digunakan sebagai bahan eksplorasi edukatif, "
                        "bukan dasar keputusan otomatis."
                    )
                except Exception as e:
                    st.error(f"Gagal menjalankan simulasi: {e}")

    # -----------------------------------------------------
    # TAB 2: WHAT-IF ANALYSIS
    # -----------------------------------------------------
    with tab_whatif:
        st.markdown(
            '<div class="section-heading">What-if Analysis</div>',
            unsafe_allow_html=True
        )
        st.write(
            "Bandingkan prediksi profil awal dengan skenario alternatif. "
            "Sesuai kontrak tim ML, hanya jumlah unit lulus dan nilai semester 1 "
            "yang dapat diubah; enam input lainnya tetap sama."
        )

        baseline = st.session_state.get("campuscare_baseline")
        if baseline is None:
            st.info(
                "Jalankan Simulasi Prediksi terlebih dahulu untuk membuat "
                "profil akademik awal."
            )
        else:
            approved_feature = input_features[5]
            grade_feature = input_features[6]
            enrolled_feature = input_features[3]

            st.markdown("#### Kondisi Profil Awal")
            c1, c2, c3 = st.columns(3)
            c1.metric("Unit terdaftar", int(baseline[enrolled_feature]))
            c2.metric("Unit lulus awal", int(baseline[approved_feature]))
            c3.metric("Nilai semester 1 awal", f"{baseline[grade_feature]:.2f}")

            approved_min, approved_max = meta["feature_ranges"][approved_feature]
            grade_min, grade_max = meta["feature_ranges"][grade_feature]
            approved_max = min(int(approved_max), int(baseline[enrolled_feature]))

            # Nilai awal widget disimpan berdasarkan profil awal. Bila profil
            # awal diganti, key di atas dihapus sehingga widget diinisialisasi ulang.
            if "whatif_approved_value" not in st.session_state:
                st.session_state["whatif_approved_value"] = int(baseline[approved_feature])
            if "whatif_grade_value" not in st.session_state:
                st.session_state["whatif_grade_value"] = float(baseline[grade_feature])

            st.markdown("#### Atur Skenario Alternatif")
            wc1, wc2 = st.columns(2)
            with wc1:
                alternative_approved = st.number_input(
                    "Jumlah unit lulus alternatif",
                    min_value=int(approved_min),
                    max_value=approved_max,
                    value=min(max(int(st.session_state["whatif_approved_value"]), int(approved_min)), approved_max),
                    step=1,
                    key="whatif_approved_widget"
                )
            with wc2:
                alternative_grade = st.number_input(
                    "Nilai semester 1 alternatif",
                    min_value=float(grade_min),
                    max_value=float(grade_max),
                    value=float(st.session_state["whatif_grade_value"]),
                    step=0.1,
                    format="%.2f",
                    key="whatif_grade_widget"
                )

            st.session_state["whatif_approved_value"] = alternative_approved
            st.session_state["whatif_grade_value"] = alternative_grade

            alternative = baseline.copy()
            alternative[approved_feature] = alternative_approved
            alternative[grade_feature] = alternative_grade

            st.caption(
                "Enam variabel lain tetap menggunakan nilai profil awal. "
                "Skenario ini tidak melatih ulang model."
            )

            if st.button("Bandingkan Skenario", use_container_width=True):
                validation_error = validate_profile(alternative)
                if validation_error:
                    st.error(validation_error)
                else:
                    try:
                        original_prediction, original_probabilities = predict_profile(baseline)
                        alternative_prediction, alternative_probabilities = predict_profile(alternative)
                        st.session_state["campuscare_whatif_result"] = {
                            "original_prediction": original_prediction,
                            "alternative_prediction": alternative_prediction,
                            "original_probabilities": original_probabilities,
                            "alternative_probabilities": alternative_probabilities
                        }
                    except Exception as e:
                        st.error(f"Gagal menjalankan What-if Analysis: {e}")

            result = st.session_state.get("campuscare_whatif_result")
            if result is not None:
                st.markdown(
                    '<div class="section-heading">Hasil Perbandingan</div>',
                    unsafe_allow_html=True
                )
                r1, r2 = st.columns(2)
                with r1:
                    st.markdown("**Prediksi Profil Awal**")
                    st.subheader(result["original_prediction"])
                with r2:
                    st.markdown("**Prediksi Skenario Alternatif**")
                    st.subheader(result["alternative_prediction"])

                comparison = pd.DataFrame({
                    "Kelas": list(model.classes_),
                    "Profil Awal": [result["original_probabilities"][label] for label in model.classes_],
                    "Skenario Alternatif": [result["alternative_probabilities"][label] for label in model.classes_]
                }).set_index("Kelas")

                st.markdown("#### Perbandingan Skor Tiga Kelas")
                st.dataframe(
                    comparison.style.format("{:.2%}"),
                    use_container_width=True
                )
                st.bar_chart(comparison, color=["#A0AEC0", "#5B8FC4"])

                dropout_delta = (
                    result["alternative_probabilities"]["Dropout"]
                    - result["original_probabilities"]["Dropout"]
                ) * 100

                st.markdown("#### Perubahan Skor Dropout")
                st.metric(
                    "Delta Skor Dropout",
                    f"{dropout_delta:+.2f} poin persentase",
                    help="Skor alternatif dikurangi skor profil awal."
                )
                st.info(
                    "What-if Analysis hanya menunjukkan respons model terhadap "
                    "perubahan input hipotetis. Perbandingan ini bukan bukti "
                    "hubungan sebab-akibat dan bukan jaminan hasil studi."
                )

    st.caption(
        "CampusCare merupakan prototipe edukasi menggunakan dataset perguruan "
        "tinggi Portugal. Model belum divalidasi untuk UNESA dan tidak boleh "
        "digunakan sebagai dasar tunggal keputusan akademik individu."
    )


# =========================================================
# 10. TENTANG
# =========================================================

else:
    page_header(
        "INFORMATION / ABOUT",
        "Tentang CampusCare",
        "Informasi mengenai tujuan, sumber data, dan batasan prototipe."
    )

    st.markdown("""
        <div class="hero">
            <div class="hero-label">ABOUT THE PROJECT</div>
            <h1 class="hero-title">CampusCare Academic Analytics</h1>
            <p class="hero-description">
                Prototipe Educational Data Mining yang dirancang untuk
                mempelajari pola status akademik mahasiswa melalui pendekatan
                machine learning.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-heading">Tujuan Proyek</div>',
                unsafe_allow_html=True)
    content_card(
        "Pemantauan Akademik Dini",
        "Mengeksplorasi pemanfaatan data akademik historis untuk mempelajari pola status studi mahasiswa."
    )
    content_card(
        "Eksperimen Machine Learning",
        "Membandingkan algoritma klasifikasi untuk mengetahui performa model dalam memprediksi kategori status akademik."
    )
    content_card(
        "Simulasi Edukasi",
        "Memberikan gambaran cara kerja model melalui simulasi menggunakan profil akademik fiktif."
    )

    st.markdown('<div class="section-heading">Sumber Dataset</div>',
                unsafe_allow_html=True)
    content_card(
        "Predict Students' Dropout and Academic Success",
        """
        Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021).
        UCI Machine Learning Repository.
        Lisensi Creative Commons Attribution 4.0 (CC BY 4.0).
        <br><br>
        <a href="https://doi.org/10.24432/C5MC89" target="_blank">
            Buka referensi dataset
        </a>
        """
    )

    st.markdown('<div class="section-heading">Batasan Penggunaan</div>',
                unsafe_allow_html=True)
    st.warning(
        "Dataset berasal dari perguruan tinggi di Portugal dan bukan representasi langsung mahasiswa UNESA. "
        "Data semester kedua dan atribut demografis tidak digunakan sebagai fitur. Validasi eksternal, "
        "evaluasi fairness, dan pengujian pengguna diperlukan sebelum pemanfaatan nyata. Prototipe ini "
        "tidak ditujukan untuk menentukan sanksi, penerimaan, atau keputusan akademik individu."
    )


# =========================================================
# 11. FOOTER
# =========================================================

show_footer()
