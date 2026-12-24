"""Modul rekayasa fitur agronomi dan katalog metadata tanaman untuk AgroPredict."""

from typing import Dict, Any
import numpy as np
import pandas as pd

CORE_INPUT_COLS = [
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall",
    "soil_moisture", "sunlight_hours", "wind_speed",
]

ALL_FEATURE_COLS = [
    "N", "P", "K", "temperature", "humidity", "ph", "rainfall",
    "soil_moisture", "sunlight_hours", "wind_speed",
    "total_npk", "np_ratio", "thi_index",
]

CROP_CATALOG: Dict[str, Dict[str, str]] = {
    "rice": {
        "nama_id": "Padi",
        "emoji": "🌾",
        "kategori": "Tanaman Pangan",
        "tips": "Membutuhkan genangan air stabil, curah hujan tinggi (>180 mm), kelembapan tinggi, serta asupan Nitrogen cukup.",
    },
    "maize": {
        "nama_id": "Jagung",
        "emoji": "🌽",
        "kategori": "Tanaman Pangan",
        "tips": "Cocok pada tanah gembur berdrainase baik dengan pH netral (6,0–6,8) dan penyinaran matahari penuh.",
    },
    "chickpea": {
        "nama_id": "Kacang Arab",
        "emoji": "🫘",
        "kategori": "Kacang-kacangan",
        "tips": "Toleran terhadap kelembapan udara rendah dan suhu sejuk; hindari lahan tergenang agar akar tidak busuk.",
    },
    "kidneybeans": {
        "nama_id": "Kacang Merah",
        "emoji": "🫘",
        "kategori": "Kacang-kacangan",
        "tips": "Optimal di iklim sejuk dengan kelembapan rendah-sedang dan tanah sedikit asam (pH 5,5–6,0).",
    },
    "pigeonpeas": {
        "nama_id": "Kacang Gude",
        "emoji": "🌿",
        "kategori": "Kacang-kacangan",
        "tips": "Tahan kekeringan dengan sistem perakaran dalam; cocok untuk lahan tadah hujan bercurah hujan sedang.",
    },
    "mothbeans": {
        "nama_id": "Kacang Moth",
        "emoji": "🌱",
        "kategori": "Kacang-kacangan",
        "tips": "Sangat adaptif di wilayah panas bercurah hujan rendah dan intensitas matahari tinggi.",
    },
    "mungbean": {
        "nama_id": "Kacang Hijau",
        "emoji": "🫛",
        "kategori": "Kacang-kacangan",
        "tips": "Tumbuh cepat pada suhu hangat (~28 °C), curah hujan ringan, serta kelembapan cukup.",
    },
    "blackgram": {
        "nama_id": "Kacang Hitam (Urad)",
        "emoji": "🫘",
        "kategori": "Kacang-kacangan",
        "tips": "Memerlukan suhu hangat dan tanah netral hingga sedikit basa (pH ~7,0) dengan Fosfor memadai.",
    },
    "lentil": {
        "nama_id": "Lentil",
        "emoji": "🌿",
        "kategori": "Kacang-kacangan",
        "tips": "Cocok pada curah hujan rendah-sedang, Nitrogen rendah, dan tanah berdrainase lancar.",
    },
    "pomegranate": {
        "nama_id": "Delima",
        "emoji": "🍎",
        "kategori": "Buah Hortikultura",
        "tips": "Tumbuh baik di iklim sejuk-hangat dengan curah hujan moderat dan pemupukan Kalium seimbang.",
    },
    "banana": {
        "nama_id": "Pisang",
        "emoji": "🍌",
        "kategori": "Buah Tropis",
        "tips": "Membutuhkan unsur hara makro tinggi (terutama N dan P), kelembapan tinggi, serta angin yang tidak terlalu kencang.",
    },
    "mango": {
        "nama_id": "Mangga",
        "emoji": "🥭",
        "kategori": "Buah Tropis",
        "tips": "Optimal pada suhu hangat-panas (~30 °C), penyinaran penuh, dan kelembapan sedang untuk pembungaan maksimal.",
    },
    "grapes": {
        "nama_id": "Anggur",
        "emoji": "🍇",
        "kategori": "Buah Hortikultura",
        "tips": "Sangat membutuhkan Fosfor dan Kalium tinggi (P > 115, K > 180) dengan penyinaran teratur.",
    },
    "watermelon": {
        "nama_id": "Semangka",
        "emoji": "🍉",
        "kategori": "Buah Semusim",
        "tips": "Butuh Nitrogen tinggi, curah hujan rendah (~50 mm), suhu hangat, dan matahari melimpah.",
    },
    "muskmelon": {
        "nama_id": "Melon",
        "emoji": "🍈",
        "kategori": "Buah Semusim",
        "tips": "Menyukai curah hujan sangat rendah (~25 mm), kelembapan tinggi, dan pemupukan Nitrogen tinggi.",
    },
    "apple": {
        "nama_id": "Apel",
        "emoji": "🍏",
        "kategori": "Buah Dataran Tinggi",
        "tips": "Memerlukan suhu sejuk, Kalium & Fosfor sangat tinggi, serta curah hujan sedang yang konsisten.",
    },
    "orange": {
        "nama_id": "Jeruk",
        "emoji": "🍊",
        "kategori": "Buah Hortikultura",
        "tips": "Tumbuh baik pada pH netral (~7,0), kelembapan tinggi, dan kebutuhan hara N-P-K relatif rendah.",
    },
    "papaya": {
        "nama_id": "Pepaya",
        "emoji": "🥭",
        "kategori": "Buah Tropis",
        "tips": "Cocok di daerah tropis bersuhu hangat-panas dengan kelembapan tinggi dan tanah subur berdrainase baik.",
    },
    "coconut": {
        "nama_id": "Kelapa",
        "emoji": "🥥",
        "kategori": "Perkebunan",
        "tips": "Optimal di wilayah pesisir/tropis dengan kelembapan sangat tinggi (>90%), angin sedang, dan hujan tinggi.",
    },
    "cotton": {
        "nama_id": "Kapas",
        "emoji": "☁️",
        "kategori": "Tanaman Industri",
        "tips": "Membutuhkan Nitrogen sangat tinggi (>105), penyinaran cerah, dan curah hujan moderat.",
    },
    "jute": {
        "nama_id": "Rami (Jute)",
        "emoji": "🌾",
        "kategori": "Tanaman Serat",
        "tips": "Memerlukan curah hujan cukup tinggi (~175 mm), kelembapan tinggi, serta Nitrogen dan Fosfor memadai.",
    },
    "coffee": {
        "nama_id": "Kopi",
        "emoji": "☕",
        "kategori": "Perkebunan",
        "tips": "Tumbuh optimal di dataran sedang-tinggi dengan Nitrogen tinggi, hujan ~150 mm, dan naungan moderat.",
    },
}

SOIL_PRESETS: Dict[str, Dict[str, Any]] = {
    "🌾 Lahan Sawah Basah (Padi)": {
        "N": 85.0, "P": 46.0, "K": 42.0, "temperature": 24.0,
        "humidity": 84.0, "ph": 6.4, "rainfall": 245.0,
        "soil_moisture": 68.0, "sunlight_hours": 6.5, "wind_speed": 10.5,
    },
    "☕ Lahan Perkebunan Kopi": {
        "N": 102.0, "P": 30.0, "K": 31.0, "temperature": 25.0,
        "humidity": 59.0, "ph": 6.8, "rainfall": 160.0,
        "soil_moisture": 48.0, "sunlight_hours": 6.6, "wind_speed": 9.5,
    },
    "🍏 Dataran Tinggi Subur (Apel/Anggur)": {
        "N": 22.0, "P": 135.0, "K": 200.0, "temperature": 22.0,
        "humidity": 92.0, "ph": 5.9, "rainfall": 115.0,
        "soil_moisture": 54.0, "sunlight_hours": 6.8, "wind_speed": 10.0,
    },
    "🌽 Lahan Kering Palawija (Jagung)": {
        "N": 80.0, "P": 48.0, "K": 20.0, "temperature": 22.5,
        "humidity": 64.0, "ph": 6.3, "rainfall": 82.0,
        "soil_moisture": 39.0, "sunlight_hours": 7.9, "wind_speed": 12.0,
    },
}


def compute_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Menghitung 3 fitur agronomi turunan (total_npk, np_ratio, thi_index) dan mengurutkan 13 kolom fitur."""
    out = df.copy()
    if "soil_moisture" not in out.columns:
        out["soil_moisture"] = np.clip(0.35 * out["humidity"] + 0.14 * out["rainfall"] + 5.0, 10.0, 95.0)
    if "sunlight_hours" not in out.columns:
        out["sunlight_hours"] = 7.5
    if "wind_speed" not in out.columns:
        out["wind_speed"] = 11.5

    out["total_npk"] = (out["N"] + out["P"] + out["K"]).round(2)
    out["np_ratio"] = (out["N"] / (out["P"] + 1.0)).round(3)
    out["thi_index"] = (
        out["temperature"] - 0.55 * (1.0 - 0.01 * out["humidity"]) * (out["temperature"] - 14.5)
    ).round(2)
    return out[ALL_FEATURE_COLS]


def format_crop_label(crop_key: str) -> str:
    meta = CROP_CATALOG.get(crop_key, {"nama_id": crop_key.title(), "emoji": "🌱"})
    return f"{meta['emoji']} {meta['nama_id']} ({crop_key.title()})"