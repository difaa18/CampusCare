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
[data-testid="stToolbar"] { display: none !important; }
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
    width: 100%;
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


/* About page */
.about-card {
    background: #FFFFFF;
    border: 1px solid #E3EAF3;
    border-radius: 16px;
    padding: 23px;
    min-height: 190px;
    height: 100%;
    box-shadow: 0 5px 16px rgba(24, 59, 102, 0.035);
}
.about-icon {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 42px;
    height: 42px;
    border-radius: 12px;
    background: #EAF1FA;
    color: #183B66 !important;
    font-size: 20px;
    margin-bottom: 17px;
}
.about-card-title {
    color: #183B66 !important;
    font-size: 15px;
    font-weight: 800;
    margin-bottom: 9px;
}
.about-card-text {
    color: #74859B !important;
    font-size: 12px;
    line-height: 1.8;
}
.tech-list {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 8px;
}
.tech-chip {
    background: #FFFFFF;
    border: 1px solid #DCE6F1;
    border-radius: 10px;
    color: #294D75 !important;
    padding: 10px 14px;
    font-size: 12px;
    font-weight: 700;
}
.about-source {
    background: #FFFFFF;
    border: 1px solid #E3EAF3;
    border-radius: 16px;
    padding: 24px;
    box-shadow: 0 5px 16px rgba(24, 59, 102, 0.035);
}
.about-source-title {
    color: #183B66 !important;
    font-size: 16px;
    font-weight: 800;
    margin-bottom: 10px;
}
.about-source-text {
    color: #74859B !important;
    font-size: 12px;
    line-height: 1.8;
}
.about-source a {
    color: #2E6095 !important;
    font-weight: 700;
    text-decoration: underline;
}
.limitation-box {
    background: #FFF8E7;
    border: 1px solid #F1E2B9;
    border-left: 4px solid #D9A441;
    border-radius: 13px;
    padding: 21px 23px;
    color: #795D1E !important;
    font-size: 12px;
    line-height: 1.9;
}
.limitation-title {
    color: #795D1E !important;
    font-size: 14px;
    font-weight: 800;
    margin-bottom: 7px;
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


def show_table(data, hide_index=False, min_height=120, row_height=38, max_height=520):
    """Tinggi tabel mengikuti jumlah baris agar tidak menyisakan ruang kosong."""
    table_height = min(max_height, max(min_height, 62 + len(data) * row_height))
    st.dataframe(
        data,
        use_container_width=True,
        hide_index=hide_index,
        height=table_height
    )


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
    """Nama fitur ringkas untuk tampilan; nama asli tetap dipakai oleh model."""
    translations = {
        "Previous qualification (grade)": "Kualifikasi sebelumnya",
        "Admission grade": "Nilai masuk",
        "Curricular units 1st sem (credited)": "Unit diakui",
        "Curricular units 1st sem (enrolled)": "Unit terdaftar",
        "Curricular units 1st sem (evaluations)": "Jumlah evaluasi",
        "Curricular units 1st sem (approved)": "Unit lulus",
        "Curricular units 1st sem (grade)": "Rata-rata nilai",
        "Curricular units 1st sem (without evaluations)": "Tanpa evaluasi",
    }
    return {
        column: translations.get(column, column.replace("_", " ").title())
        for column in columns
    }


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
        distribution = distribution.rename(columns={"Status": "Status Akademik"})
        show_table(distribution, hide_index=True, min_height=170, row_height=38)

    st.markdown('<div class="section-heading">Rata-rata Fitur per Status</div>',
                unsafe_allow_html=True)
    st.caption(
        "Perbandingan rata-rata setiap fitur akademik. Baris menunjukkan fitur, "
        "sedangkan kolom menunjukkan status akhir mahasiswa."
    )

    averages = X.assign(Target=y).groupby("Target").mean().round(2).T
    averages.index = averages.index.map(feature_name_map(averages.index))
    averages.index.name = "Fitur Akademik"
    averages.columns.name = "Status Akademik"
    show_table(averages, min_height=220, row_height=38)

    st.markdown('<div class="section-heading">Ringkasan Statistik</div>',
                unsafe_allow_html=True)
    st.caption(
        "Statistik deskriptif untuk seluruh fitur yang digunakan dalam analisis. "
        "Nama statistik disingkat agar tabel lebih mudah dibaca."
    )

    statistics = X.describe().round(2).T
    feature_labels = feature_name_map(statistics.index)
    statistics.index = statistics.index.map(feature_labels)
    statistics = statistics.rename(columns={
        "count": "Jumlah",
        "mean": "Rata-rata",
        "std": "Std. deviasi",
        "min": "Minimum",
        "25%": "Q1",
        "50%": "Median",
        "75%": "Q3",
        "max": "Maksimum"
    })
    statistics.index.name = "Fitur Akademik"
    show_table(statistics, min_height=360, row_height=38)

    with st.expander("Lihat beberapa baris dataset"):
        preview = X.head(20).rename(columns=feature_name_map(X.columns))
        st.caption("Menampilkan 20 baris pertama dari data hasil preprocessing.")
        show_table(preview, min_height=420, row_height=32)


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
    show_table(scores, hide_index=True, min_height=180)

    st.markdown('<div class="section-heading">Confusion Matrix</div>',
                unsafe_allow_html=True)
    st.caption("Baris = aktual, kolom = prediksi.")
    show_table(confusion, min_height=180)

    st.markdown('<div class="section-heading">Classification Report</div>',
                unsafe_allow_html=True)
    show_table(report, min_height=220)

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
        "Uji model menggunakan contoh profil akademik fiktif."
    )

    if not model_is_ready():
        st.info("Fitur simulasi prediksi akan tersedia setelah proses pengembangan dan integrasi model Machine Learning selesai.")
        st.stop()

    try:
        meta = json.loads((OUT / "metrics.json").read_text())
    except Exception as e:
        st.error(f"Gagal membaca konfigurasi model: {e}")
        st.stop()

    show_notice()

    st.markdown('<div class="section-heading">Input Profil Akademik</div>',
                unsafe_allow_html=True)
    content_card(
        "Petunjuk Pengisian",
        "Nilai masuk menggunakan skala 0–200, nilai semester menggunakan skala 0–20. "
        "Unit kuliah bukan SKS UNESA. Gunakan data fiktif untuk simulasi."
    )

    names = [
        "Nilai pendidikan sebelumnya", "Nilai masuk", "Unit diakui",
        "Unit terdaftar", "Jumlah evaluasi", "Unit lulus",
        "Rata-rata nilai semester", "Unit tanpa evaluasi"
    ]
    values = {}

    with st.form("simulation_form"):
        st.markdown("#### Data Akademik")
        col1, col2 = st.columns(2)

        for i, (feature, label) in enumerate(zip(FEATURES, names)):
            lo, hi = meta["feature_ranges"][feature]
            median = meta["feature_medians"][feature]
            is_grade = i in [0, 1, 6]

            with (col1 if i % 2 == 0 else col2):
                if is_grade:
                    values[feature] = st.number_input(
                        label, min_value=float(lo), max_value=float(hi),
                        value=float(median), step=0.1, format="%.2f"
                    )
                else:
                    values[feature] = st.number_input(
                        label, min_value=int(lo), max_value=int(hi),
                        value=int(median), step=1
                    )

        submitted = st.form_submit_button(
            "Jalankan Simulasi Prediksi",
            use_container_width=True
        )

    if submitted:
        if (values[FEATURES[5]] > values[FEATURES[3]]
                or values[FEATURES[7]] > values[FEATURES[3]]):
            st.error("Unit lulus atau unit tanpa evaluasi tidak boleh melebihi unit terdaftar.")
        else:
            try:
                model = read_model()
                input_data = pd.DataFrame([values], columns=FEATURES)
                prediction = model.predict(input_data)[0]
                probabilities = model.predict_proba(input_data)[0]

                st.markdown('<div class="section-heading">Hasil Simulasi</div>',
                            unsafe_allow_html=True)
                content_card("Kelas Prediksi Model", str(prediction))

                probability_series = pd.Series(
                    probabilities, index=model.classes_, name="Skor model"
                )
                st.markdown("#### Skor Prediksi per Kelas")
                st.bar_chart(probability_series, color="#5B8FC4")

                st.caption("Skor probabilitas model belum tentu terkalibrasi. Hasil bukan kepastian status studi.")
                st.info(
                    "Contoh tindak lanjut yang tidak mengikat: diskusi dengan pembimbing, "
                    "peninjauan kesulitan belajar, dan informasi dukungan akademik. "
                    "Tidak ada keputusan otomatis."
                )
            except Exception as e:
                st.error(f"Gagal menjalankan simulasi: {e}")


# =========================================================
# 10. TENTANG
# =========================================================

else:
    page_header(
        "INFORMATION / ABOUT",
        "Tentang CampusCare",
        "Mengenal tujuan, pendekatan, sumber data, teknologi, dan batasan penggunaan CampusCare."
    )

    st.markdown("""
        <div class="hero">
            <div class="hero-label">ABOUT THE PROJECT</div>
            <h1 class="hero-title">CampusCare Academic Analytics</h1>
            <p class="hero-description">
                CampusCare merupakan prototipe Educational Data Mining untuk
                mengeksplorasi pola status akademik mahasiswa berdasarkan data
                historis. Proyek ini menggabungkan eksplorasi data dan eksperimen
                machine learning sebagai sarana pendukung pemahaman akademik.
            </p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Tujuan Proyek</div>',
        unsafe_allow_html=True
    )
    st.caption(
        "CampusCare dikembangkan sebagai prototipe edukasi dengan tiga fokus utama."
    )

    goal1, goal2, goal3 = st.columns(3, gap="medium")

    with goal1:
        st.markdown("""
            <div class="about-card">
                <div class="about-icon">⌕</div>
                <div class="about-card-title">Eksplorasi Data Akademik</div>
                <div class="about-card-text">
                    Mengidentifikasi karakteristik data, distribusi status
                    mahasiswa, dan pola pada fitur akademik yang tersedia.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with goal2:
        st.markdown("""
            <div class="about-card">
                <div class="about-icon">▦</div>
                <div class="about-card-title">Eksperimen Machine Learning</div>
                <div class="about-card-text">
                    Membandingkan pendekatan klasifikasi untuk mempelajari
                    kemampuan model dalam mengenali kategori status akademik.
                </div>
            </div>
        """, unsafe_allow_html=True)

    with goal3:
        st.markdown("""
            <div class="about-card">
                <div class="about-icon">↗</div>
                <div class="about-card-title">Simulasi dan Edukasi</div>
                <div class="about-card-text">
                    Menyediakan gambaran penggunaan model melalui simulasi
                    dengan profil akademik fiktif, bukan data individu nyata.
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Teknologi yang Digunakan</div>',
        unsafe_allow_html=True
    )
    st.caption(
        "Komponen utama yang terlihat pada implementasi aplikasi CampusCare."
    )
    st.markdown("""
        <div class="tech-list">
            <span class="tech-chip">Python</span>
            <span class="tech-chip">Streamlit</span>
            <span class="tech-chip">Pandas</span>
            <span class="tech-chip">Altair</span>
            <span class="tech-chip">Joblib</span>
        </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Sumber Dataset</div>',
        unsafe_allow_html=True
    )
    st.markdown("""
        <div class="about-source">
            <div class="about-source-title">
                Predict Students' Dropout and Academic Success
            </div>
            <div class="about-source-text">
                Dataset penelitian yang digunakan dalam proyek ini berasal dari
                UCI Machine Learning Repository.
                <br>
                Referensi: Realinho, V., Vieira Martins, M., Machado, J., &amp;
                Baptista, L. (2021).
                <br>
                Lisensi: Creative Commons Attribution 4.0 International (CC BY 4.0).
                <br><br>
                <a href="https://doi.org/10.24432/C5MC89" target="_blank"
                   rel="noopener noreferrer">Buka referensi dataset ↗</a>
            </div>
        </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">Batasan Penggunaan</div>',
        unsafe_allow_html=True
    )
    st.markdown("""
        <div class="limitation-box">
            <div class="limitation-title">Penting untuk diperhatikan</div>
            Dataset berasal dari perguruan tinggi di Portugal sehingga tidak
            merepresentasikan secara langsung kondisi mahasiswa UNESA.
            Atribut semester kedua dan atribut demografis tidak digunakan
            sebagai fitur dalam prototipe ini. Hasil eksperimen juga masih
            memerlukan validasi eksternal, evaluasi fairness, dan pengujian
            pengguna sebelum dapat dipertimbangkan untuk konteks nyata.
            <br><br>
            CampusCare hanya ditujukan untuk eksplorasi dan edukasi. Hasil
            model tidak boleh dijadikan dasar tunggal untuk memberikan sanksi,
            menentukan penerimaan, atau mengambil keputusan akademik terhadap
            mahasiswa secara individu.
        </div>
    """, unsafe_allow_html=True)


# =========================================================
# 11. FOOTER
# =========================================================

show_footer()
