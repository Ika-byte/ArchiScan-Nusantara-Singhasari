import time
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2

# --- KONFIGURASI HALAMAN ---
st.set_page_config(
    page_title="ArchiScan Nusantara | Candi Singhasari",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- CUSTOM CSS (TEMA BATU ANDESIT, TERAKOTA & EMAS KUNO) ---
st.markdown("""
<style>
    /* Import Font Elegan */
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    /* Background Utama Krem Perkamen Hangat */
    .stApp {
        background-color: #FAF6F0;
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #2B2118;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #F2EBE1;
        border-right: 1px solid #DFD3C3;
    }

    /* Kartu Header di Sidebar */
    .sidebar-card {
        background: linear-gradient(135deg, #4A2C2A 0%, #2C1E1C 100%);
        padding: 20px;
        border-radius: 16px;
        color: #FAF6F0;
        box-shadow: 0 8px 20px rgba(44, 30, 28, 0.2);
        margin-bottom: 20px;
        border: 1px solid rgba(212, 175, 55, 0.35);
    }
    .sidebar-card h2 {
        font-family: 'Playfair Display', serif;
        color: #F4E4BC;
        font-size: 1.4rem;
        margin: 0 0 4px 0;
    }
    .sidebar-card p {
        color: #DFD3C3;
        font-size: 0.85rem;
        margin: 0;
    }

    /* Kartu Statistik Kecil di Sidebar */
    .sidebar-stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin-top: 18px;
    }
    .sidebar-stat-box {
        background: #FFFFFF;
        border: 1px solid #E5D9C8;
        border-radius: 12px;
        padding: 12px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }
    .sidebar-stat-num {
        font-family: 'Playfair Display', serif;
        font-size: 1.3rem;
        font-weight: 700;
        color: #6B3E26;
        line-height: 1.1;
    }
    .sidebar-stat-label {
        font-size: 0.72rem;
        color: #7A6B5D;
        margin-top: 2px;
    }

    /* Hero Banner Utama */
    .hero-banner {
        background: linear-gradient(125deg, #3E2723 0%, #5D3A29 55%, #2C1E1C 100%);
        padding: 36px 40px;
        border-radius: 22px;
        color: #FAF6F0;
        box-shadow: 0 12px 30px rgba(44, 30, 28, 0.22);
        margin-bottom: 24px;
        position: relative;
        overflow: hidden;
        border: 1px solid rgba(212, 175, 55, 0.4);
    }
    .hero-banner h1 {
        font-family: 'Playfair Display', serif;
        font-size: 2.6rem;
        font-weight: 700;
        color: #FAF6F0;
        margin: 0 0 12px 0;
        line-height: 1.15;
    }
    .hero-banner p {
        font-size: 1.02rem;
        color: #E8DCCB;
        max-width: 720px;
        line-height: 1.6;
        margin: 0 0 20px 0;
    }
    .hero-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(212, 175, 55, 0.45);
        color: #F4E4BC;
        padding: 6px 14px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 500;
        backdrop-filter: blur(4px);
    }

    /* Kartu Metrik KPI */
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E5D9C8;
        border-radius: 16px;
        padding: 18px 20px;
        box-shadow: 0 4px 12px rgba(43, 33, 24, 0.04);
        height: 100%;
    }
    .metric-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #8C7A6B;
        margin-bottom: 6px;
    }
    .metric-value {
        font-family: 'Playfair Display', serif;
        font-size: 1.65rem;
        font-weight: 700;
        color: #5C3422;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #7A6B5D;
        margin-top: 6px;
    }

    /* Kartu Konten / Sejarah */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E5D9C8;
        border-radius: 16px;
        padding: 20px 24px;
        box-shadow: 0 4px 12px rgba(43, 33, 24, 0.04);
        margin-bottom: 16px;
    }
    .info-card h4 {
        font-family: 'Playfair Display', serif;
        color: #4A2C2A;
        margin-top: 0;
        margin-bottom: 8px;
    }

    /* Styling Tab Navigasi */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
        border-bottom: 2px solid #E5D9C8;
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        color: #7A6B5D;
        padding-bottom: 12px;
    }
    .stTabs [aria-selected="true"] {
        color: #5C3422 !important;
        border-bottom-color: #B8860B !important;
    }

    /* Tombol Utama */
    .stButton > button {
        background: linear-gradient(135deg, #6B3E26 0%, #4A2C2A 100%);
        color: #FAF6F0;
        border: 1px solid rgba(212, 175, 55, 0.4);
        border-radius: 12px;
        padding: 0.6rem 1.4rem;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #7D4A2E 0%, #5C3422 100%);
        color: #FFFFFF;
        border-color: #D4AF37;
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# --- DATA KELAS & SEJARAH CANDI ---
CLASS_NAMES = ["Candi Jago", "Candi Kidal", "Candi Singosari"]

TEMPLE_INFO = {
    "Candi Jago": {
        "lokasi": "Tumpang, Kabupaten Malang",
        "tahun": "Sekitar 1268–1280 M",
        "deskripsi": (
            "Dibangun sebagai tempat pendharmaan Raja Wisnuwardhana dari Kerajaan Singhasari. "
            "Ciri khas arsitekturnya adalah struktur berundak (teras punden) yang memadukan unsur "
            "Hindu-Buddha dengan gaya pewayangan Jawa Timur pada reliefnya."
        ),
        "ciri": "Atap bertingkat terbuka, relief gaya wayang pipih, fondasi berteras tiga."
    },
    "Candi Kidal": {
        "lokasi": "Tumpang, Kabupaten Malang",
        "tahun": "Sekitar 1248 M",
        "deskripsi": (
            "Candi pendharmaan bagi Raja Anusapati, raja kedua Kerajaan Singhasari. "
            "Bangunan ini merupakan salah satu candi tertua gaya Jawa Timur yang ramping, tegak, "
            "dan dihiasi relief Garudeya yang melambangkan pembebasan."
        ),
        "ciri": "Proporsi ramping vertikal, hiasan kepala Kala besar bertaring, relief Garudeya."
    },
    "Candi Singosari": {
        "lokasi": "Singosari, Kabupaten Malang",
        "tahun": "Sekitar 1300 M",
        "deskripsi": (
            "Candi pendharmaan untuk menghormati Raja Kertanegara, raja terakhir dan terbesar "
            "dari Kerajaan Singhasari. Uniknya, candi ini dibangun dengan teknik pahatan dari atas "
            "ke bawah sehingga bagian atapnya lebih dulu selesai daripada bagian kakinya."
        ),
        "ciri": "Struktur tinggi simetris dari batu andesit gelap, relung-relung tinggi yang dalam."
    }
}

# --- FUNGSI MODEL & GRAD-CAM ---
@st.cache_resource
def load_selected_model(model_path):
    return tf.keras.models.load_model(model_path)

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()

def overlay_gradcam(img_pil, heatmap, alpha=0.42):
    img = np.array(img_pil.resize((224, 224)))
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)

def preprocess_image(image_pil):
    img_resized = image_pil.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    return np.expand_dims(img_array, axis=0)

# --- SIDEBAR (PANEL KONTROL) ---
with st.sidebar:
    st.markdown("""
    <div class="sidebar-card">
        <h2>🏛️ Panel Analisis</h2>
        <p>ArchiScan Nusantara</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Arsitektur Model**")
    model_choice = st.radio(
        "Pilih model utama:",
        ["ResNet50", "InceptionV3"],
        label_visibility="collapsed"
    )
    model_path = "model_resnet50.keras" if model_choice == "ResNet50" else "model_inceptionv3.keras"

    st.markdown("---")
    gradcam_alpha = st.slider(
        "Transparansi Heatmap Grad-CAM",
        min_value=0.1,
        max_value=0.8,
        value=0.42,
        step=0.05
    )

    with st.expander("Pengaturan Lanjutan"):
        show_probs = st.checkbox("Tampilkan probabilitas semua kelas", value=True)
        show_history = st.checkbox("Tampilkan ringkasan sejarah", value=True)

    st.markdown("""
    <div class="sidebar-stat-grid">
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-num">3</div>
            <div class="sidebar-stat-label">Kelas Candi</div>
        </div>
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-num">2</div>
            <div class="sidebar-stat-label">Model CNN</div>
        </div>
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-num">224×224</div>
            <div class="sidebar-stat-label">Resolusi Input</div>
        </div>
        <div class="sidebar-stat-box">
            <div class="sidebar-stat-num">Grad-CAM</div>
            <div class="sidebar-stat-label">Visualisasi AI</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# --- HERO BANNER ---
st.markdown("""
<div class="hero-banner">
    <h1>ArchiScan Nusantara:<br>Klasifikasi Candi Singhasari</h1>
    <p>
        Identifikasi arsitektur peninggalan Kerajaan Singhasari dari foto secara instan.
        Gambar dianalisis menggunakan jaringan saraf tiruan mendalam (<b>ResNet50</b> &amp; <b>InceptionV3</b>)
        dan dilengkapi peta panas <b>Grad-CAM</b> untuk melihat bagian relief dan struktur yang dikenali AI.
    </p>
    <div class="hero-badges">
        <span class="hero-pill">🏛️ Candi Jago • Kidal • Singosari</span>
        <span class="hero-pill">🧠 ResNet50 &amp; InceptionV3</span>
        <span class="hero-pill">🔥 Explainable AI (Grad-CAM)</span>
        <span class="hero-pill">⚙️ TensorFlow / Keras</span>
    </div>
</div>
""", unsafe_allow_html=True)

# --- AREA UPLOAD GAMBAR ---
uploaded_file = st.file_uploader(
    "Unggah foto candi Anda (format JPG, JPEG, atau PNG)",
    type=["jpg", "jpeg", "png"]
)

# --- TAB NAVIGASI ---
tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Hasil Klasifikasi",
    "⚖️ Bandingkan 2 Model",
    "📖 Sejarah Candi",
    "⚙️ Cara Kerja"
])

# --- TAB 1: HASIL KLASIFIKASI ---
with tab1:
    if uploaded_file is None:
        st.info("Silakan unggah foto Candi Jago, Candi Kidal, atau Candi Singosari di atas untuk memulai analisis.")
    else:
        image = Image.open(uploaded_file).convert("RGB")
        if st.button("✨ Analisis Foto Sekarang", use_container_width=False):
            with st.spinner(f"Menganalisis arsitektur candi dengan {model_choice}..."):
                t0 = time.time()
                model = load_selected_model(model_path)
                img_array = preprocess_image(image)
                preds = model.predict(img_array)[0]
                elapsed_ms = (time.time() - t0) * 1000

                pred_idx = int(np.argmax(preds))
                pred_label = CLASS_NAMES[pred_idx]
                confidence = float(preds[pred_idx]) * 100

                # 4 Kartu Metrik KPI
                c1, c2, c3, c4 = st.columns(4)
                with c1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Model Aktif</div>
                        <div class="metric-value">{model_choice}</div>
                        <div class="metric-sub">Transfer Learning</div>
                    </div>""", unsafe_allow_html=True)
                with c2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Hasil Prediksi</div>
                        <div class="metric-value">{pred_label}</div>
                        <div class="metric-sub">Kerajaan Singhasari</div>
                    </div>""", unsafe_allow_html=True)
                with c3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Keyakinan (Confidence)</div>
                        <div class="metric-value">{confidence:.2f}%</div>
                        <div class="metric-sub">Probabilitas Tertinggi</div>
                    </div>""", unsafe_allow_html=True)
                with c4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">Waktu Inferensi</div>
                        <div class="metric-value">{elapsed_ms:.0f} ms</div>
                        <div class="metric-sub">termasuk preprocessing</div>
                    </div>""", unsafe_allow_html=True)

                st.write("")
                col_img, col_grad = st.columns(2)
                with col_img:
                    st.image(image.resize((224, 224)), caption="Foto Masukan (224×224)", use_container_width=True)
                with col_grad:
                    try:
                        last_conv = "conv5_block3_out" if model_choice == "ResNet50" else "mixed10"
                        heatmap = make_gradcam_heatmap(img_array, model, last_conv)
                        gradcam_img = overlay_gradcam(image, heatmap, alpha=gradcam_alpha)
                        st.image(gradcam_img, caption=f"Visualisasi Grad-CAM ({model_choice})", use_container_width=True)
                    except Exception as e:
                        st.warning(f"Grad-CAM belum dapat ditampilkan otomatis: {e}")

                if show_probs:
                    st.markdown("#### Distribusi Probabilitas per Kelas")
                    for i, name in enumerate(CLASS_NAMES):
                        st.progress(float(preds[i]), text=f"**{name}** — {preds[i]*100:.2f}%")

                if show_history:
                    info = TEMPLE_INFO[pred_label]
                    st.markdown(f"""
                    <div class="info-card">
                        <h4>Sekilas Tentang {pred_label}</h4>
                        <p><b>Lokasi:</b> {info['lokasi']} &nbsp;|&nbsp; <b>Perkiraan Tahun:</b> {info['tahun']}</p>
                        <p>{info['deskripsi']}</p>
                        <p><b>Ciri Khas Arsitektur:</b> {info['ciri']}</p>
                    </div>
                    """, unsafe_allow_html=True)

# --- TAB 2: BANDINGKAN 2 MODEL ---
with tab2:
    if uploaded_file is None:
        st.info("Unggah satu foto candi di atas untuk membandingkan hasil prediksi **ResNet50** dan **InceptionV3** secara berdampingan.")
    else:
        image = Image.open(uploaded_file).convert("RGB")
        if st.button("⚖️ Jalankan Perbandingan ResNet50 vs InceptionV3"):
            with st.spinner("Membandingkan kedua model..."):
                img_array = preprocess_image(image)
                m_res = load_selected_model("model_resnet50.keras")
                m_inc = load_selected_model("model_inceptionv3.keras")

                p_res = m_res.predict(img_array)[0]
                p_inc = m_inc.predict(img_array)[0]

                col_a, col_b = st.columns(2)
                with col_a:
                    idx_a = int(np.argmax(p_res))
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">ResNet50</div>
                        <div class="metric-value">{CLASS_NAMES[idx_a]}</div>
                        <div class="metric-sub">Confidence: {p_res[idx_a]*100:.2f}%</div>
                    </div>""", unsafe_allow_html=True)
                    st.write("")
                    for i, name in enumerate(CLASS_NAMES):
                        st.progress(float(p_res[i]), text=f"{name}: {p_res[i]*100:.2f}%")

                with col_b:
                    idx_b = int(np.argmax(p_inc))
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-label">InceptionV3</div>
                        <div class="metric-value">{CLASS_NAMES[idx_b]}</div>
                        <div class="metric-sub">Confidence: {p_inc[idx_b]*100:.2f}%</div>
                    </div>""", unsafe_allow_html=True)
                    st.write("")
                    for i, name in enumerate(CLASS_NAMES):
                        st.progress(float(p_inc[i]), text=f"{name}: {p_inc[i]*100:.2f}%")

# --- TAB 3: SEJARAH CANDI ---
with tab3:
    for nama_candi, detail in TEMPLE_INFO.items():
        st.markdown(f"""
        <div class="info-card">
            <h4>🏛️ {nama_candi}</h4>
            <p><b>Lokasi:</b> {detail['lokasi']} &nbsp;|&nbsp; <b>Tahun:</b> {detail['tahun']}</p>
            <p>{detail['deskripsi']}</p>
            <p><b>Ciri Khas Arsitektur:</b> {detail['ciri']}</p>
        </div>
        """, unsafe_allow_html=True)

# --- TAB 4: CARA KERJA ---
with tab4:
    st.markdown("""
    <div class="info-card">
        <h4>Alur Kerja Klasifikasi & Grad-CAM</h4>
        <ol>
            <li><b>Preprocessing Citra:</b> Gambar yang diunggah diubah ukurannya menjadi <code>224 × 224</code> piksel dan dinormalisasi ke rentang nilai 0–1.</li>
            <li><b>Ekstraksi Fitur CNN:</b> Model <b>ResNet50</b> atau <b>InceptionV3</b> mengekstraksi fitur visual arsitektur (bentuk atap, proporsi tubuh candi, tekstur batu, dan relief).</li>
            <li><b>Klasifikasi Softmax:</b> Layer output menghasilkan distribusi probabilitas untuk ketiga kelas candi.</li>
            <li><b>Visualisasi Grad-CAM:</b> Menghitung gradien dari layer konvolusi terakhir untuk menyoroti area mana pada foto yang paling memengaruhi keputusan model.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)