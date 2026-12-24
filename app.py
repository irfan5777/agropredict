"""AgroPredict — Sistem Rekomendasi Tanaman Terbaik Berbasis N-P-K & Cuaca (Streamlit)."""

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.features import (
    CROP_CATALOG,
    SOIL_PRESETS,
    compute_engineered_features,
    format_crop_label,
)
from src.model_loader import (
    extract_top_k,
    load_all_artifacts,
    predict_probabilities,
)

st.set_page_config(
    page_title="AgroPredict — Rekomendasi Tanaman Berbasis AI",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Kompatibilitas lebar penuh lintas versi Streamlit
_ST_VER = tuple(int(x) for x in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _ST_VER >= (1, 50) else {"use_container_width": True}

# Custom CSS bertema agronomi
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(120deg, #14532D 0%, #1B7F4C 65%, #34D399 100%);
        color: #FFFFFF;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.2rem;
    }
    .hero-box h1 {
        color: #FFFFFF;
        margin: 0 0 0.35rem 0;
        font-size: 1.9rem;
    }
    .hero-box p {
        color: #ECFDF5;
        margin: 0;
        font-size: 0.98rem;
    }
    .result-card {
        background: #FFFFFF;
        border: 1px solid #D1FAE5;
        border-left: 6px solid #1B7F4C;
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 2px 8px rgba(16, 85, 52, 0.06);
        margin-bottom: 0.9rem;
    }
    .badge-model {
        display: inline-block;
        background: #DCFCE7;
        color: #166534;
        font-weight: 600;
        font-size: 0.78rem;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        margin-bottom: 0.4rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model Feedforward Neural Network & Random Forest...")
def get_artifacts():
    return load_all_artifacts(base_dir=os.path.dirname(os.path.abspath(__file__)))


artifacts = get_artifacts()
metrics = artifacts["metrics"]
class_names = artifacts["class_names"]

fnn_m = metrics["models"]["Feedforward Neural Network (FNN)"]
rf_m = metrics["models"]["Random Forest"]

# --- SIDEBAR NAVIGASI ---
with st.sidebar:
    st.markdown("## 🌱 AgroPredict")
    st.caption("Sistem Rekomendasi Tanaman Terbaik Berdasarkan Unsur Hara Tanah (N-P-K) & Cuaca")
    st.divider()

    page = st.radio(
        "Navigasi Menu",
        [
            "🌱 Rekomendasi Tanaman",
            "📂 Prediksi Batch (CSV)",
            "📊 Evaluasi & Komparasi Model",
            "📘 Dokumentasi & Metodologi",
        ],
    )

    st.divider()
    st.markdown("**Ringkasan Sistem**")
    st.write(f"- Dataset: **{metrics['dataset']['total_rows']:,} baris × {metrics['dataset']['total_columns']} kolom**")
    st.write(f"- Jenis Tanaman: **{metrics['dataset']['num_classes']} kelas**")
    st.write(f"- FNN Accuracy: **{fnn_m['accuracy']*100:.2f}%**")
    st.write(f"- RF Accuracy: **{rf_m['accuracy']*100:.2f}%**")

    st.info(
        "💡 **Tips Agronomi:** Uji tanah berkala setiap awal musim tanam membantu "
        "mengefisienkan dosis pupuk N-P-K dan mencegah penurunan pH lahan."
    )


# ==============================================================================
# HALAMAN 1: REKOMENDASI TANAMAN INTERAKTIF
# ==============================================================================
if page == "🌱 Rekomendasi Tanaman":
    st.markdown(
        """
        <div class="hero-box">
            <h1>🌱 AgroPredict — Rekomendasi Tanaman Cerdas</h1>
            <p>Analisis unsur hara tanah (N, P, K, pH) dan parameter iklim mikro secara real-time menggunakan
            <b>Feedforward Neural Network (PyTorch)</b> dan <b>Random Forest</b>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    defaults = SOIL_PRESETS["🌾 Lahan Sawah Basah (Padi)"]
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.markdown("**⚡ Preset Profil Lahan Cepat:**")
    preset_cols = st.columns(len(SOIL_PRESETS))
    for col, (preset_name, preset_vals) in zip(preset_cols, SOIL_PRESETS.items()):
        if col.button(preset_name, **STRETCH):
            for k, v in preset_vals.items():
                st.session_state[k] = v

    left_col, right_col = st.columns([1.05, 1.15], gap="large")

    with left_col:
        st.subheader("🧪 Parameter Tanah & Cuaca")

        with st.expander("1. Kandungan Unsur Hara Tanah (N-P-K & pH)", expanded=True):
            c1, c2 = st.columns(2)
            n_val = c1.slider("Nitrogen (N) — mg/kg", 0.0, 150.0, float(st.session_state["N"]), 1.0, key="N")
            p_val = c2.slider("Fosfor (P) — mg/kg", 5.0, 155.0, float(st.session_state["P"]), 1.0, key="P")
            k_val = c1.slider("Kalium (K) — mg/kg", 5.0, 215.0, float(st.session_state["K"]), 1.0, key="K")
            ph_val = c2.slider("Keasaman Tanah (pH)", 3.5, 9.5, float(st.session_state["ph"]), 0.1, key="ph")

        with st.expander("2. Kondisi Cuaca & Iklim Mikro", expanded=True):
            c3, c4 = st.columns(2)
            temp_val = c3.slider("Suhu Udara (°C)", 8.0, 44.0, float(st.session_state["temperature"]), 0.5, key="temperature")
            hum_val = c4.slider("Kelembapan Udara (%)", 12.0, 99.5, float(st.session_state["humidity"]), 0.5, key="humidity")
            rain_val = c3.slider("Curah Hujan (mm)", 15.0, 320.0, float(st.session_state["rainfall"]), 1.0, key="rainfall")
            moist_val = c4.slider("Kelembapan Tanah (%)", 10.0, 95.0, float(st.session_state["soil_moisture"]), 1.0, key="soil_moisture")
            sun_val = c3.slider("Penyinaran Matahari (jam/hari)", 3.0, 12.5, float(st.session_state["sunlight_hours"]), 0.1, key="sunlight_hours")
            wind_val = c4.slider("Kecepatan Angin (km/jam)", 2.0, 30.0, float(st.session_state["wind_speed"]), 0.5, key="wind_speed")

        input_raw = pd.DataFrame([{
            "N": n_val, "P": p_val, "K": k_val,
            "temperature": temp_val, "humidity": hum_val,
            "ph": ph_val, "rainfall": rain_val,
            "soil_moisture": moist_val, "sunlight_hours": sun_val,
            "wind_speed": wind_val,
        }])
        feat_df = compute_engineered_features(input_raw)

        st.caption("📐 **Fitur Agronomi Turunan (Dihitung Otomatis):**")
        f1, f2, f3 = st.columns(3)
        f1.metric("Total N-P-K", f"{feat_df['total_npk'].iloc[0]:.1f}")
        f2.metric("Rasio N/P", f"{feat_df['np_ratio'].iloc[0]:.2f}")
        f3.metric("Indeks THI", f"{feat_df['thi_index'].iloc[0]:.1f} °C")

        mode_pred = st.radio(
            "Pilih Mode Inferensi:",
            ["Bandingkan Kedua Model (FNN & Random Forest)", "Feedforward Neural Network (FNN)", "Random Forest"],
            horizontal=False,
        )

    with right_col:
        st.subheader("🌾 Hasil Rekomendasi Tanaman")
        probs_fnn, probs_rf = predict_probabilities(artifacts, feat_df)
        top_fnn = extract_top_k(probs_fnn[0], class_names, k=3)
        top_rf = extract_top_k(probs_rf[0], class_names, k=3)

        if mode_pred == "Bandingkan Kedua Model (FNN & Random Forest)":
            mc1, mc2 = st.columns(2)
            with mc1:
                best_crop, best_conf = top_fnn[0]
                meta = CROP_CATALOG[best_crop]
                st.markdown(
                    f"""
                    <div class="result-card">
                        <span class="badge-model">🧠 Feedforward Neural Network (PyTorch)</span>
                        <h3 style="margin:0.2rem 0;">{format_crop_label(best_crop)}</h3>
                        <p style="margin:0.2rem 0;"><b>Keyakinan:</b> {best_conf*100:.2f}% | <i>{meta['kategori']}</i></p>
                        <p style="margin:0.35rem 0 0 0; font-size:0.88rem; color:#334155;">{meta['tips']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with mc2:
                best_crop_rf, best_conf_rf = top_rf[0]
                meta_rf = CROP_CATALOG[best_crop_rf]
                st.markdown(
                    f"""
                    <div class="result-card" style="border-left-color:#0284C7;">
                        <span class="badge-model" style="background:#E0F2FE; color:#0369A1;">🌲 Random Forest Classifier</span>
                        <h3 style="margin:0.2rem 0;">{format_crop_label(best_crop_rf)}</h3>
                        <p style="margin:0.2rem 0;"><b>Keyakinan:</b> {best_conf_rf*100:.2f}% | <i>{meta_rf['kategori']}</i></p>
                        <p style="margin:0.35rem 0 0 0; font-size:0.88rem; color:#334155;">{meta_rf['tips']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if top_fnn[0][0] == top_rf[0][0]:
                st.success(f"✅ **Konsensus Kedua Model:** FNN dan Random Forest sepakat merekomendasikan **{format_crop_label(top_fnn[0][0])}**.")
            else:
                st.warning(
                    f"⚖️ **Perbedaan Prediksi:** FNN memilih **{format_crop_label(top_fnn[0][0])}** ({top_fnn[0][1]*100:.1f}%), "
                    f"sedangkan Random Forest memilih **{format_crop_label(top_rf[0][0])}** ({top_rf[0][1]*100:.1f}%). "
                    "Keduanya layak dipertimbangkan sebagai opsi rotasi tanaman."
                )

            avg_probs = (probs_fnn[0] + probs_rf[0]) / 2.0
            top3_ensemble = extract_top_k(avg_probs, class_names, k=3)
            chart_rows = []
            for crop_k, _ in top3_ensemble:
                idx = class_names.index(crop_k)
                lbl = format_crop_label(crop_k)
                chart_rows.append({"Tanaman": lbl, "Model": "FNN (PyTorch)", "Probabilitas (%)": probs_fnn[0][idx] * 100})
                chart_rows.append({"Tanaman": lbl, "Model": "Random Forest", "Probabilitas (%)": probs_rf[0][idx] * 100})
            df_top = pd.DataFrame(chart_rows)
            fig_bar = px.bar(
                df_top, x="Tanaman", y="Probabilitas (%)", color="Model", barmode="group",
                color_discrete_map={"FNN (PyTorch)": "#1B7F4C", "Random Forest": "#0284C7"},
                title="Top-3 Kandidat Tanaman Terbaik (%)",
                text_auto=".1f",
            )
            fig_bar.update_layout(height=310, yaxis_range=[0, 108], margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_bar, **STRETCH)

        else:
            is_fnn = "FNN" in mode_pred
            chosen_top = top_fnn if is_fnn else top_rf
            best_crop, best_conf = chosen_top[0]
            meta = CROP_CATALOG[best_crop]
            badge_txt = "🧠 Feedforward Neural Network (PyTorch)" if is_fnn else "🌲 Random Forest Classifier"
            st.markdown(
                f"""
                <div class="result-card">
                    <span class="badge-model">{badge_txt}</span>
                    <h2 style="margin:0.2rem 0;">{format_crop_label(best_crop)}</h2>
                    <p style="margin:0.2rem 0;"><b>Tingkat Keyakinan:</b> {best_conf*100:.2f}% | <b>Kategori:</b> {meta['kategori']}</p>
                    <p style="margin:0.4rem 0 0 0; color:#334155;">{meta['tips']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            df_single = pd.DataFrame({
                "Tanaman": [format_crop_label(c) for c, _ in chosen_top],
                "Probabilitas (%)": [p * 100 for _, p in chosen_top],
            })
            fig_s = px.bar(
                df_single, x="Probabilitas (%)", y="Tanaman", orientation="h",
                color_discrete_sequence=["#1B7F4C" if is_fnn else "#0284C7"],
                title="Top-3 Rekomendasi Tanaman", text_auto=".1f",
            )
            fig_s.update_layout(height=270, xaxis_range=[0, 108], yaxis=dict(autorange="reversed"), margin=dict(t=40, b=10))
            st.plotly_chart(fig_s, **STRETCH)

        # Radar Chart Profil Lahan
        radar_labels = ["Nitrogen (N)", "Fosfor (P)", "Kalium (K)", "Suhu", "Kelembapan", "Curah Hujan"]
        radar_vals = [
            min(n_val / 150.0 * 100, 100),
            min(p_val / 155.0 * 100, 100),
            min(k_val / 215.0 * 100, 100),
            min(temp_val / 44.0 * 100, 100),
            min(hum_val, 100),
            min(rain_val / 320.0 * 100, 100),
        ]
        fig_radar = go.Figure(
            data=go.Scatterpolar(
                r=radar_vals + [radar_vals[0]],
                theta=radar_labels + [radar_labels[0]],
                fill="toself",
                fillcolor="rgba(27, 127, 76, 0.22)",
                line=dict(color="#1B7F4C", width=2),
                name="Profil Lahan",
            )
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=False,
            title="Profil Relatif Unsur Hara & Iklim Lahan (%)",
            height=300,
            margin=dict(t=42, b=15, l=25, r=25),
        )
        st.plotly_chart(fig_radar, **STRETCH)


# ==============================================================================
# HALAMAN 2: PREDIKSI BATCH (CSV)
# ==============================================================================
elif page == "📂 Prediksi Batch (CSV)":
    st.markdown(
        """
        <div class="hero-box">
            <h1>📂 Prediksi Batch Banyak Lahan (CSV)</h1>
            <p>Unggah file CSV berisi data uji beberapa petak lahan sekaligus untuk mendapatkan rekomendasi tanaman otomatis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample_batch_lahan.csv")
    if os.path.exists(sample_path):
        with open(sample_path, "rb") as f_s:
            st.download_button(
                "⬇️ Unduh Contoh Template CSV (10 Petak Lahan)",
                data=f_s.read(),
                file_name="sample_batch_lahan.csv",
                mime="text/csv",
            )

    uploaded = st.file_uploader("Unggah file CSV (kolom minimal: N, P, K, temperature, humidity, ph, rainfall)", type=["csv"])
    model_choice = st.selectbox(
        "Pilih Model untuk Batch Prediksi",
        ["Ensemble (Rata-Rata FNN + RF)", "Feedforward Neural Network (FNN)", "Random Forest"],
    )

    if uploaded is not None:
        df_in = pd.read_csv(uploaded)
        required = {"N", "P", "K", "temperature", "humidity", "ph", "rainfall"}
        missing = required - set(df_in.columns)
        if missing:
            st.error(f"Kolom wajib berikut tidak ditemukan di CSV: {', '.join(sorted(missing))}")
        else:
            feat_batch = compute_engineered_features(df_in)
            p_fnn, p_rf = predict_probabilities(artifacts, feat_batch)
            if "Ensemble" in model_choice:
                p_use = (p_fnn + p_rf) / 2.0
            elif "FNN" in model_choice:
                p_use = p_fnn
            else:
                p_use = p_rf

            pred_idx = np.argmax(p_use, axis=1)
            pred_conf = np.max(p_use, axis=1) * 100

            df_res = df_in.copy()
            df_res["Rekomendasi_Tanaman"] = [format_crop_label(class_names[i]) for i in pred_idx]
            df_res["Keyakinan (%)"] = np.round(pred_conf, 2)

            st.success(f"✅ Berhasil memprediksi **{len(df_res)} petak lahan** menggunakan **{model_choice}**.")
            st.dataframe(df_res, **STRETCH)

            dist = df_res["Rekomendasi_Tanaman"].value_counts().reset_index()
            dist.columns = ["Tanaman", "Jumlah Lahan"]
            fig_dist = px.bar(
                dist, x="Tanaman", y="Jumlah Lahan", color="Tanaman",
                title="Distribusi Rekomendasi Tanaman per Lahan",
            )
            fig_dist.update_layout(showlegend=False, height=340)
            st.plotly_chart(fig_dist, **STRETCH)

            st.download_button(
                "💾 Unduh Hasil Prediksi (.csv)",
                data=df_res.to_csv(index=False).encode("utf-8"),
                file_name="hasil_rekomendasi_agropredict.csv",
                mime="text/csv",
            )


# ==============================================================================
# HALAMAN 3: EVALUASI & KOMPARASI MODEL
# ==============================================================================
elif page == "📊 Evaluasi & Komparasi Model":
    st.markdown(
        """
        <div class="hero-box">
            <h1>📊 Evaluasi & Komparasi Model</h1>
            <p>Perbandingan performa <b>Feedforward Neural Network (PyTorch)</b> dan <b>Random Forest Classifier</b>
            pada 4.400 data uji terstratifikasi (22 kelas tanaman).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ds = metrics["dataset"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Dataset", f"{ds['total_rows']:,} baris")
    k2.metric("Jumlah Kolom", f"{ds['total_columns']} kolom")
    k3.metric("Data Latih (80%)", f"{ds['train_rows']:,} baris")
    k4.metric("Data Uji (20%)", f"{ds['test_rows']:,} baris")

    st.subheader("📋 Tabel Perbandingan Metrik Evaluasi")
    df_met = pd.DataFrame(metrics["models"]).T
    df_met.columns = ["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "Waktu Latih (dtk)"]
    st.dataframe(
        df_met.style.format({
            "Accuracy": "{:.4f}",
            "Precision (Macro)": "{:.4f}",
            "Recall (Macro)": "{:.4f}",
            "F1-Score (Macro)": "{:.4f}",
            "Waktu Latih (dtk)": "{:.2f}",
        }).highlight_max(subset=["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)"], color="#D1FAE5"),
        **STRETCH,
    )

    st.subheader("📈 Grafik Perbandingan Metrik (Skala 0,0 – 1,0)")
    plot_rows = []
    for model_name, vals in metrics["models"].items():
        for m_key, m_label in [
            ("accuracy", "Accuracy"),
            ("precision", "Precision"),
            ("recall", "Recall"),
            ("f1_score", "F1-Score"),
        ]:
            plot_rows.append({"Model": model_name, "Metrik": m_label, "Skor": vals[m_key]})
    df_plot = pd.DataFrame(plot_rows)
    fig_comp = px.bar(
        df_plot, x="Metrik", y="Skor", color="Model", barmode="group",
        color_discrete_map={
            "Feedforward Neural Network (FNN)": "#1B7F4C",
            "Random Forest": "#0284C7",
        },
        text_auto=".4f",
    )
    fig_comp.update_layout(yaxis_range=[0.0, 1.05], height=380)
    st.plotly_chart(fig_comp, **STRETCH)

    top4_feats = ", ".join(f"`{k}`" for k in list(metrics["feature_importance_rf"].keys())[:4])
    winner = "Feedforward Neural Network (FNN)" if fnn_m["f1_score"] >= rf_m["f1_score"] else "Random Forest"
    st.info(
        f"🔍 **Analisis Performa:** **Feedforward Neural Network (FNN)** meraih akurasi **{fnn_m['accuracy']*100:.2f}%** "
        f"(F1-Score **{fnn_m['f1_score']*100:.2f}%**, waktu latih **{fnn_m['train_time_sec']:.2f} dtk**), sedangkan "
        f"**Random Forest** meraih akurasi **{rf_m['accuracy']*100:.2f}%** (F1-Score **{rf_m['f1_score']*100:.2f}%**, "
        f"waktu latih **{rf_m['train_time_sec']:.2f} dtk**). Secara keseluruhan, **{winner}** unggul dari sisi F1-Score, "
        f"sementara analisis Gini Importance menunjukkan 4 fitur paling berpengaruh adalah {top4_feats}."
    )

    base_models = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

    st.subheader("🧩 Confusion Matrix Kedua Model (22 Kelas Tanaman)")
    cm1, cm2 = st.columns(2)
    cm1.image(os.path.join(base_models, "cm_fnn.png"), caption="Confusion Matrix — Feedforward Neural Network (FNN)", **STRETCH)
    cm2.image(os.path.join(base_models, "cm_rf.png"), caption="Confusion Matrix — Random Forest Classifier", **STRETCH)

    st.subheader("📉 Learning Curve (FNN) & Feature Importance (Random Forest)")
    g1, g2 = st.columns(2)
    g1.image(os.path.join(base_models, "learning_curve_fnn.png"), caption="Kurva Loss & Accuracy Pelatihan FNN (35 Epoch)", **STRETCH)
    g2.image(os.path.join(base_models, "feature_importance_rf.png"), caption="Kontribusi 13 Fitur Agronomi (Random Forest)", **STRETCH)


# ==============================================================================
# HALAMAN 4: DOKUMENTASI & METODOLOGI
# ==============================================================================
else:
    st.markdown(
        """
        <div class="hero-box">
            <h1>📘 Dokumentasi & Metodologi AgroPredict</h1>
            <p>Penjelasan permasalahan agronomi, sumber dataset, rekayasa fitur, serta arsitektur model.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Latar Belakang Permasalahan")
    st.write(
        "Pemilihan jenis komoditas tanaman yang tidak selaras dengan komposisi unsur hara tanah (Nitrogen, Fosfor, Kalium, pH) "
        "serta kondisi iklim setempat (suhu, kelembapan, curah hujan) sering menyebabkan rendahnya produktivitas panen dan pemborosan pupuk. "
        "**AgroPredict** hadir sebagai sistem pendukung keputusan berbasis *Deep Learning* dan *Machine Learning* untuk merekomendasikan "
        "tanaman paling optimal dari 22 komoditas pertanian."
    )

    st.subheader("2. Sumber Dataset & Strategi Augmentasi Data Tabular")
    st.markdown(
        """
        - **Referensi Dataset Utama:** [Crop Recommendation Dataset (Kaggle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) oleh `atharvaingle` (22 kelas tanaman, 7 fitur dasar N-P-K & cuaca).
        - **Augmentasi & Ekspansi Fitur:** Untuk memenuhi standar pelatihan *Deep Learning* data tabel berskala besar (≥ 20.000 baris & ≥ 12 kolom), dilakukan augmentasi statistik berbasis distribusi empiris dataset Kaggle hingga **22.000 baris seimbang** (1.000 sampel/tanaman) dan penambahan fitur iklim mikro + *feature engineering* menjadi **14 kolom** (13 fitur + 1 label).
        - **Pembagian Data:** 80% Data Latih (**17.600 baris**) dan 20% Data Uji (**4.400 baris**) menggunakan *stratified split*.
        """
    )

    st.subheader("3. Daftar 14 Kolom Dataset & Rumus Rekayasa Fitur")
    col_info = pd.DataFrame([
        ("N, P, K", "Kandungan unsur hara makro tanah (mg/kg)", "Fitur Inti Kaggle"),
        ("temperature, humidity, ph, rainfall", "Suhu (°C), kelembapan (%), pH tanah, curah hujan (mm)", "Fitur Inti Kaggle"),
        ("soil_moisture, sunlight_hours, wind_speed", "Kelembapan tanah (%), lama penyinaran (jam), kecepatan angin (km/jam)", "Ekspansi Iklim Mikro"),
        ("total_npk", "Total unsur hara makro: N + P + K", "Feature Engineering"),
        ("np_ratio", "Rasio keseimbangan Nitrogen terhadap Fosfor: N / (P + 1)", "Feature Engineering"),
        ("thi_index", "Temperature-Humidity Index: T - 0.55(1 - 0.01H)(T - 14.5)", "Feature Engineering"),
        ("label", "Target klasifikasi: 22 jenis tanaman pangan, hortikultura, dan perkebunan", "Variabel Target"),
    ], columns=["Nama Kolom", "Deskripsi", "Sumber"])
    st.table(col_info)

    st.subheader("4. Arsitektur Model yang Dibandingkan")
    st.markdown(
        """
        1. **Feedforward Neural Network (FNN — PyTorch):** Arsitektur *Multi-Layer Perceptron* 4 lapis (`13 → 128 → 64 → 32 → 22`) dengan `BatchNorm1d`, aktivasi `ReLU`, `Dropout` (`0.20` & `0.15`), *optimizer* `AdamW`, *scheduler* `ReduceLROnPlateau`, serta normalisasi `StandardScaler`.
        2. **Random Forest Classifier (Scikit-Learn):** Model *ensemble* berbasis 140 pohon keputusan (`max_depth=18`, `min_samples_leaf=2`) yang tahan terhadap *outlier* dan menyediakan analisis *Gini Feature Importance* secara langsung.
        """
    )