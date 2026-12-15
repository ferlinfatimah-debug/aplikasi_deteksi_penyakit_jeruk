from __future__ import annotations

from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st
from PIL import Image
from streamlit.errors import StreamlitSecretNotFoundError

from citracare.core import (
    KNOWN_CLASSES,
    MAX_IMAGE_BYTES,
    authenticate,
    configure_database,
    delete_prediction,
    get_history,
    get_user_by_id,
    initialize_database,
    register,
    save_prediction,
    validate_image,
)
from citracare.classifier import MODEL_FILENAME, load_model_bundle, predict_image
from citracare.object_recognition import (
    load_object_recognizer,
)
from citracare.zero_shot_fruit import (
    ZeroShotFruitError,
    ZeroShotFruitModel,
    load_zero_shot_fruit_model,
    recognize_fruit_zero_shot,
)

st.set_page_config(
    page_title="CitraCare — teman sehat kebun jeruk",
    page_icon="🍊",
    layout="wide",
    initial_sidebar_state="expanded",
)
MIN_CONFIDENCE_FOR_REVIEW = 0.70


try:
    database_url = st.secrets["database"]["url"]
except (KeyError, StreamlitSecretNotFoundError):
    database_url = None
configure_database(database_url)
initialize_database()

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root {
      --forest: #145b3b; --deep: #103e2c; --leaf: #37824f; --orange: #e9892e;
      --cream: #f5f4ec; --paper: #fffefa; --ink: #19382b; --muted: #63786c;
      --line: #e3e7db; --mint: #edf4e9; --soft-orange: #fbf0e4;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; color: var(--ink); }
    .stApp { background: var(--cream); }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stAppViewContainer"] { background: var(--cream); }
    [data-testid="stMain"] .block-container {
      max-width: 1320px; padding: 1.35rem clamp(1.25rem, 3.5vw, 3.5rem) 3rem;
    }
    [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: .85rem; }
    [data-testid="stSidebar"] {
      background: linear-gradient(160deg, #103e2c 0%, #0b3325 100%);
      border-right: 1px solid rgba(255,255,255,.06);
    }
    [data-testid="stSidebar"] > div { padding: 1.5rem 1.1rem; }
    [data-testid="stSidebar"] * { color: #f5f8f2; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #cadbd0; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
      min-height: 2.7rem; padding: .52rem .8rem; border-radius: 10px; transition: background .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background: rgba(255,255,255,.09); }
    [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: .25rem; }
    [data-testid="stSidebar"] button { border-color: rgba(255,255,255,.22); }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.13); }
    h1, h2, h3 { font-family: 'Manrope', sans-serif !important; color: var(--deep); letter-spacing: -.035em; }
    h1 { font-size: clamp(2rem, 4vw, 3.4rem) !important; line-height: 1.08 !important; }
    h2 { font-size: clamp(1.45rem, 2vw, 2rem) !important; margin: .85rem 0 .45rem !important; }
    h3 { font-size: 1.16rem !important; }
    p, li { line-height: 1.52; }
    .brand { display:flex; align-items:center; gap:.7rem; font:800 1.18rem 'Manrope', sans-serif; letter-spacing:-.04em; }
    .brand-mark { width:2.3rem;height:2.3rem;border-radius:13px;background:var(--orange);display:grid;place-items:center;font-size:1.15rem;box-shadow:0 5px 16px rgba(233,137,46,.22); }
    .app-topbar { display:flex;align-items:center;justify-content:space-between;padding:.1rem 0 .9rem;margin-bottom:.85rem;border-bottom:1px solid var(--line); }
    .app-topbar .brand { font-size:1.05rem; }
    .app-topbar .brand-mark { width:2rem;height:2rem;border-radius:11px;font-size:1rem; }
    .topbar-user { color:var(--muted);font-size:.83rem;font-weight:600; }
    .eyebrow { color:var(--leaf);font-size:.7rem;font-weight:800;text-transform:uppercase;letter-spacing:.16em;margin-bottom:.55rem; }
    .hero {
      position:relative; overflow:hidden; min-height:220px; border-radius:22px;
      padding:clamp(1.35rem,3vw,2.5rem); background:linear-gradient(112deg,#103e2c 0%,#145b3b 70%,#357c4e 100%);
      color:#fff; box-shadow:0 16px 36px rgba(16,62,44,.13);
    }
    .hero:after {
      content:' '; position:absolute; width:310px;height:310px;border:1px solid rgba(255,255,255,.13);
      border-radius:47% 53% 45% 55%;right:-45px;top:-83px;transform:rotate(25deg);
      box-shadow:0 0 0 23px rgba(255,255,255,.035),0 0 0 55px rgba(255,255,255,.025);
    }
    .hero h1 { color:#fff;max-width:690px;margin:.2rem 0 .6rem; }
    .hero p { color:#e0eee3;max-width:630px;margin:0; }
    .hero .eyebrow { color:#ffd29d; }
    .panel { background:var(--paper); border:1px solid var(--line); border-radius:15px; padding:1rem 1.2rem; box-shadow:0 5px 18px rgba(35,57,40,.035); }
    .panel-soft { background:var(--mint); border:1px solid #dce9d8; border-radius:14px; padding:.85rem 1rem; }
    .metric { padding:.75rem .9rem; border-left:3px solid var(--orange); background:var(--paper); border-radius:3px 12px 12px 3px; min-height:76px; box-shadow:0 5px 18px rgba(35,57,40,.035); }
    .metric strong { display:block; font:800 1.45rem 'Manrope',sans-serif;color:var(--deep); }
    .metric span { color:var(--muted);font-size:.84rem; }
    .fruit-type-result { min-width:0;padding:.75rem 1rem 1rem;background:var(--paper);border-radius:12px;box-shadow:0 5px 18px rgba(35,57,40,.035); }
    .fruit-type-result-label { color:#313d34;font-size:.875rem;font-weight:500;line-height:1.4;margin-bottom:.25rem; }
    .fruit-type-result-value { color:var(--deep);font:600 1.75rem 'Manrope',sans-serif;line-height:1.25;overflow-wrap:anywhere; }
    [data-testid="stMetric"] [data-testid="stMetricValue"] { overflow:visible; }
    [data-testid="stMetric"] [data-testid="stMetricValue"] > div {
      min-width:0;white-space:normal;overflow-wrap:anywhere;text-overflow:clip;line-height:1.2;
    }
    .tag { display:inline-block;background:#edf6e9;border:1px solid #dcead9;color:var(--forest);border-radius:7px;padding:.26rem .55rem;font-size:.74rem;font-weight:700; }
    .callout { border-left:4px solid var(--orange); padding:.25rem 0 .25rem 1rem; color:#53685c; }
    .small-muted { color:var(--muted);font-size:.87rem; }
    .step-num { color:#b86116;font:800 1.3rem 'Manrope',sans-serif; }
    .stButton > button, [data-testid="stFormSubmitButton"] button {
      border-radius:9px; font-weight:700; min-height:2.8rem; transition:transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { transform:translateY(-1px); }
    .stButton > button[data-testid="stBaseButton-primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {
      background:var(--forest); border-color:var(--forest); color:#fff;
    }
    .stButton > button[data-testid="stBaseButton-primary"]:hover, [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {
      background:#0d4b31; border-color:#0d4b31; color:#fff; box-shadow:0 5px 14px rgba(20,91,59,.2);
    }
    .stButton > button:focus-visible, [data-testid="stFormSubmitButton"] button:focus-visible {
      outline:3px solid var(--orange); outline-offset:2px;
    }
    input, textarea { border-radius:8px !important; }
    [data-testid="stTextInput"] input:focus, [data-testid="stTextArea"] textarea:focus { border-color:var(--leaf);box-shadow:0 0 0 2px rgba(55,130,79,.15); }
    div[data-testid="stFileUploader"] section { border-radius:12px;background:var(--paper);border-color:#d8dfd2; }
    [data-testid="stExpander"] { background:var(--paper);border:1px solid var(--line);border-radius:12px; }
    [data-testid="stDataFrame"], [data-testid="stTable"] { border-radius:10px;overflow:hidden; }
    [data-testid="stAlert"] { border-radius:11px; }
    .footer-note { margin-top:1.25rem;padding-top:.75rem;border-top:1px solid var(--line);color:var(--muted);font-size:.79rem; }
    .st-key-auth-shell .brand { margin-bottom:.9rem; }
    .auth-story { margin-top:.75rem;border-radius:14px;background:var(--soft-orange);border:1px solid #f2dfcb;padding:.8rem 1rem; }
    .auth-story strong { color:var(--deep); }
    .auth-story span { color:#685f51;font-size:.86rem; }
    .st-key-mobile-nav-shell { display:none; }
    @media(max-width:700px) {
      [data-testid="stSidebar"] { display:none; }
      [data-testid="stMain"] .block-container { padding:.8rem 1rem 5.25rem; }
      .app-topbar { padding-bottom:.75rem;margin-bottom:.7rem; }
      .topbar-user { max-width:46%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap; }
      .hero { min-height:0;padding:1.2rem;border-radius:16px; }
      .hero:after { right:-160px; }
      .panel { padding:.9rem; }
      .st-key-mobile-nav-shell {
        display:block;position:fixed;z-index:1000;left:0;right:0;bottom:0;
        padding:.35rem .35rem max(.4rem, env(safe-area-inset-bottom));
        background:rgba(255,254,250,.97);border-top:1px solid var(--line);
        box-shadow:0 -8px 24px rgba(25,56,43,.09);backdrop-filter:blur(12px);
      }
      .st-key-mobile-nav-shell [data-testid="stRadio"] > label { display:none; }
      .st-key-mobile-nav-shell [role="radiogroup"] {
        display:flex;flex-flow:row nowrap;gap:.3rem;overflow-x:auto;scrollbar-width:none;
        padding:.1rem .1rem .2rem;
      }
      .st-key-mobile-nav-shell [role="radiogroup"]::-webkit-scrollbar { display:none; }
      .st-key-mobile-nav-shell [role="radiogroup"] label {
        flex:0 0 auto;min-height:2.7rem;padding:.45rem .65rem;border-radius:9px;
        background:transparent;color:var(--muted);font-size:.72rem;font-weight:700;
      }
      .st-key-mobile-nav-shell [role="radiogroup"] label:has(input:checked) {
        background:var(--mint);color:var(--forest);
      }
      .st-key-mobile-nav-shell [role="radiogroup"] label > div:first-child { display:none; }
      .st-key-mobile-nav-shell [role="radiogroup"] label p { white-space:nowrap;margin:0; }
      .st-key-mobile-nav-shell [role="radiogroup"] label:focus-within { outline:2px solid var(--orange); }
      [data-testid="stHorizontalBlock"] { gap: .75rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def brand() -> None:
    st.markdown(
        '<div class="brand"><span class="brand-mark">🍊</span><span>CitraCare</span></div>',
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_local_models() -> tuple[dict[str, Any], Any, ZeroShotFruitModel]:
    model_dir = Path(__file__).resolve().parent / "models"
    classifier_bundle = load_model_bundle(
        model_dir / MODEL_FILENAME
    )
    object_recognizer, _ = load_object_recognizer(
        model_dir / "mobilenetv2-12.onnx",
        model_dir / "imagenet_synset.txt",
    )
    fruit_model = load_zero_shot_fruit_model()
    return classifier_bundle, object_recognizer, fruit_model


def analyze_with_local_models(image: Image.Image) -> dict[str, Any]:
    classifier_bundle, object_recognizer, fruit_model = (
        load_local_models()
    )
    prediction = predict_image(image, classifier_bundle, object_recognizer)
    fruit = recognize_fruit_zero_shot(image, fruit_model)

    condition_keys = {
        "black_spot": "black spot",
        "canker": "citrus canker",
        "greening": "greening",
        "healthy": "healthy",
        "scab": "citrus scab",
    }
    label = prediction["label"]
    if label not in condition_keys:
        raise ValueError(f"Model mengembalikan kelas yang tidak dikenal: {label}")
    condition_probabilities = prediction["class_probabilities"]
    class_candidates = [
        {
            "label": candidate_label,
            "name": KNOWN_CLASSES[condition_keys[candidate_label]]["name"],
            "score": score,
            "summary": KNOWN_CLASSES[condition_keys[candidate_label]]["summary"],
        }
        for candidate_label, score in sorted(
            condition_probabilities.items(),
            key=lambda candidate: candidate[1],
            reverse=True,
        )
        if candidate_label in condition_keys
    ]
    detail = KNOWN_CLASSES[condition_keys[label]]
    confidence = condition_probabilities.get(label, prediction.get("confidence"))
    similarity_score = prediction.get("similarity_score", confidence)
    review_required = (
        label == "healthy"
        or similarity_score is None
        or similarity_score < MIN_CONFIDENCE_FOR_REVIEW
    )
    if label == "healthy":
        display_name = "Belum dapat dipastikan dari foto"
        summary = (
            "Kelas yang paling mendekati menurut model adalah tampak sehat, tetapi "
            "ini tidak membuktikan buah bebas penyakit dan penyakit tetap dapat "
            "terlewat. Model hanya dilatih pada lima kelas dan belum mencakup "
            "pembusukan atau kondisi lain. Periksa buah dan pohon secara langsung; "
            "konsultasikan jika ada gejala."
        )
        action = (
            "Periksa seluruh permukaan buah dan beberapa buah lain pada pohon. "
            "Karena foto ini tidak dapat menyingkirkan penyakit, minta konfirmasi "
            "penyuluh atau ahli pertanian jika terlihat bercak, perubahan bentuk, "
            "atau pembusukan."
        )
    else:
        display_name = detail["name"]
        summary = (
            f"Model memilih kelas {detail['name']}. Keterangan ini adalah ciri "
            f"umum kelas tersebut, bukan konfirmasi gejala pada foto. "
            f"{detail['summary']} Model belum dilatih untuk mengenali pembusukan "
            "atau kondisi di luar lima kelasnya. Hasil ini tidak memastikan buah "
            "sehat maupun sakit."
        )
        action = detail["action"]
    result = {
        "label": label,
        "display_name": display_name,
        "closest_class": detail["name"],
        "confidence": confidence,
        "similarity_score": similarity_score,
        "review_required": review_required,
        "class_probabilities": condition_probabilities,
        "class_candidates": class_candidates,
        "similar_examples": [
            {
                "name": KNOWN_CLASSES[condition_keys[example["label"]]]["name"],
                "similarity": example["similarity"],
                "image": example.get("image"),
            }
            for example in prediction.get("similar_examples", [])
            if example["label"] in condition_keys
        ],
        "summary": summary,
        "action": action,
        "analysis_method": "local_classifier",
        "score_format": "dataset_similarity_v1",
        "fruit_type": fruit.fruit_type,
        "fruit_type_confidence": fruit.confidence,
        "fruit_type_candidates": [
            {"name": candidate.name, "score": candidate.score}
            for candidate in fruit.candidates
        ],
    }
    return result


def get_authenticated_user(session_state: dict | None = None) -> dict | None:
    session = st.session_state if session_state is None else session_state
    user = session.get("user")
    if not isinstance(user, dict):
        session.pop("user", None)
        session.pop("pending_navigation", None)
        session.pop("navigation", None)
        return None
    user_id = user.get("id")
    username = user.get("username")
    if user_id is None or not isinstance(username, str):
        session.pop("user", None)
        return None
    validated = get_user_by_id(int(user_id))
    if validated is None or validated["username"] != username:
        session.clear()
        return None
    session["user"] = validated
    return validated


def show_auth() -> None:
    with st.container(key="auth-shell"):
        brand()
        left, right = st.columns([1.08, 0.92], gap="large")
        with left:
            st.markdown(
                """
                <div class="hero">
                  <div class="eyebrow">PENDAMPING KEBUN JERUK</div>
                  <h1>Kenali buah hari ini. Jaga panen esok.</h1>
                  <p>Unggah foto untuk mengenali jenis buah dan melihat tanda kondisi yang tampak. Gunakan hasil AI sebagai petunjuk awal, bukan pengganti pemeriksaan ahli.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="auth-story"><strong>Amati dengan tenang, catat dengan rapi.</strong><br><span>CitraCare membantu menyimpan pengamatan agar lebih mudah dibawa saat berkonsultasi.</span></div>',
                unsafe_allow_html=True,
            )
            st.write("")
            st.markdown(
                '<div class="panel-soft"><strong>🌿 Prediksi model adalah petunjuk awal.</strong><br><span class="small-muted">Kelas dan skor model bukan diagnosis pasti. Periksa buah langsung dan konsultasikan dengan penyuluh.</span></div>',
                unsafe_allow_html=True,
            )
        with right:
            st.markdown('<div class="eyebrow">MULAI DI SINI</div>', unsafe_allow_html=True)
            login_tab, register_tab = st.tabs(["Masuk", "Buat akun"])
            with login_tab:
                with st.form("login_form"):
                    username = st.text_input("Nama pengguna", autocomplete="username")
                    password = st.text_input("Kata sandi", type="password", autocomplete="current-password")
                    submitted = st.form_submit_button("Masuk ke CitraCare", type="primary", use_container_width=True)
                if submitted:
                    ok, response = authenticate(username, password)
                    if ok:
                        st.session_state.user = response
                        st.session_state.page = "Beranda"
                        st.rerun()
                    st.error(response)
                st.caption("Akun Anda tersimpan di basis data lokal aplikasi ini.")
            with register_tab:
                with st.form("register_form"):
                    new_username = st.text_input("Nama pengguna baru", autocomplete="username")
                    new_password = st.text_input("Kata sandi (minimal 10 karakter)", type="password", autocomplete="new-password")
                    repeat_password = st.text_input("Ulangi kata sandi", type="password", autocomplete="new-password")
                    submitted = st.form_submit_button("Daftar", type="primary", use_container_width=True)
                if submitted:
                    if new_password != repeat_password:
                        st.error("Kata sandi belum sama.")
                    else:
                        ok, message = register(new_username, new_password)
                        (st.success if ok else st.error)(message)
    st.markdown('<div class="footer-note">Daftar atau masuk dengan akun lokal untuk melanjutkan dan memakai fitur CitraCare.</div>', unsafe_allow_html=True)


def request_navigation(destination: str) -> None:
    st.session_state.pending_navigation = destination
    st.rerun()


def _sync_navigation_from_sidebar() -> None:
    st.session_state.mobile_navigation = st.session_state.navigation


def _sync_navigation_from_mobile() -> None:
    st.session_state.navigation = st.session_state.mobile_navigation


def render_sidebar() -> str:
    user = get_authenticated_user()
    if user is None:
        show_auth()
        return "Beranda"
    navigation_options = [
        "Beranda",
        "Periksa buah",
        "Riwayat",
        "Kenali gejala",
        "Tips kebun",
        "Profil",
        "Keluar",
    ]
    if "navigation" not in st.session_state:
        st.session_state.navigation = "Beranda"
    if "mobile_navigation" not in st.session_state:
        st.session_state.mobile_navigation = st.session_state.navigation
    with st.sidebar:
        brand()
        st.markdown("---")
        st.caption("RUANG KEBUN")
        page = st.radio(
            "Navigasi",
            navigation_options,
            label_visibility="collapsed",
            key="navigation",
            on_change=_sync_navigation_from_sidebar,
        )
        st.markdown("---")
        st.caption("PREDIKSI · model lokal")
        st.markdown(
            f'<div class="small-muted">Halo, <b>{escape(user["username"])}</b><br>Data tersimpan lokal</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        f'<div class="app-topbar"><div class="brand"><span class="brand-mark">🍊</span><span>CitraCare</span></div><span class="topbar-user">{escape(user["username"])}</span></div>',
        unsafe_allow_html=True,
    )
    with st.container(key="mobile-nav-shell"):
        st.radio(
            "Navigasi",
            navigation_options,
            horizontal=True,
            label_visibility="collapsed",
            key="mobile_navigation",
            on_change=_sync_navigation_from_mobile,
        )
    return page


def render_home() -> None:
    user = get_authenticated_user()
    if user is None:
        show_auth()
        return
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">CATAT · AMATI · KONSULTASIKAN</div>
          <h1>Buah memberi petunjuk.</h1>
          <p>Periksa foto buah untuk memperkirakan jenis jeruk dan tanda kondisi yang terlihat. Hasilnya adalah penilaian awal AI, bukan diagnosis pasti.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns(3)
    history = get_history(user["id"], 100)
    c1.markdown(f'<div class="metric"><strong>{len(history):02d}</strong><span>catatan tersimpan</span></div>', unsafe_allow_html=True)
    c2.markdown('<div class="metric"><strong>LOKAL</strong><span>analisis model di aplikasi</span></div>', unsafe_allow_html=True)
    c3.markdown('<div class="metric"><strong>8 MB</strong><span>batas ukuran foto</span></div>', unsafe_allow_html=True)
    main, side = st.columns([1.35, 0.85], gap="large")
    with main:
        st.markdown("## Ruang kerja")
        st.markdown(
            '<div class="panel"><div class="eyebrow">LANGKAH PERTAMA</div><h3>Analisis foto buah</h3><p class="small-muted">Model lokal memperkirakan jenis buah dan kelas kondisi yang paling mirip dari foto.</p></div>',
            unsafe_allow_html=True,
        )
        st.info("Gunakan foto buah utuh dengan pencahayaan merata. Noda, bayangan, dan tekstur alami dapat memengaruhi hasil.")
        if st.button("Mulai amati buah", type="primary"):
            request_navigation("Periksa buah")
    with side:
        st.markdown("## Periksa sebelum memotret")
        st.markdown(
            """
            <div class="panel-soft">
            <p><span class="step-num">01</span> Foto satu buah jeruk utuh dengan gejala yang terlihat.</p>
            <p><span class="step-num">02</span> Letakkan buah di tengah, cahaya merata, latar sederhana.</p>
            <p><span class="step-num">03</span> Pastikan seluruh buah dan permukaan kulit terlihat tajam.</p>
            <p class="small-muted">Jangan gunakan hasil satu buah untuk memutuskan perlakuan kebun.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.markdown('<div class="footer-note">CitraCare adalah alat bantu belajar dan pencatatan buah jeruk. Prediksi model tidak menggantikan pemeriksaan langsung, uji laboratorium, atau arahan petugas perlindungan tanaman.</div>', unsafe_allow_html=True)


def show_prediction(
    result: dict,
    image_bytes: bytes,
    saved: bool = False,
) -> None:
    analysis_method = result.get("analysis_method")
    is_model_prediction = analysis_method == "local_classifier"
    image_source = result.get("image_source")
    left, right = st.columns([0.9, 1.1], gap="large")
    with left:
        st.image(
            image_bytes,
            caption=(
                "Foto buah dari kamera"
                if image_source == "Kamera"
                else "Foto buah untuk pengamatan"
            ),
            use_container_width=True,
        )
    with right:
        if is_model_prediction:
            st.markdown(
                '<div class="eyebrow">'
                + (
                    "HASIL DETEKSI DARI KAMERA"
                    if image_source == "Kamera"
                    else "HASIL DETEKSI DARI FOTO"
                )
                + "</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                '<div class="fruit-type-result">'
                '<div class="fruit-type-result-label">Jenis buah (perkiraan)</div>'
                f'<div class="fruit-type-result-value">{escape(result.get("fruit_type") or "Jenis buah belum dikenali")}</div>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.metric(
                (
                    "Kondisi pada foto kamera"
                    if image_source == "Kamera"
                    else "Kondisi pada foto"
                ),
                result["display_name"],
            )
            prediction_score = result.get("confidence")
            if prediction_score is not None:
                st.metric("Skor prediksi kondisi", f"{prediction_score:.1%}")
                st.caption(
                    "Skor kelas dari model, bukan akurasi terukur pada foto ini "
                    "atau kepastian diagnosis."
                )
            st.caption(
                "Hasil ini adalah kelas yang dipilih model dari gambar kamera, "
                "bukan pemeriksaan langsung. Pembusukan belum termasuk kelas "
                "terlatih; verifikasi gejala secara langsung."
                if image_source == "Kamera"
                else "Hasil ini adalah kelas yang dipilih model dari foto, bukan "
                "pemeriksaan langsung. Pembusukan belum termasuk kelas terlatih."
            )
            fruit_type_confidence = result.get("fruit_type_confidence")
            if fruit_type_confidence is None:
                st.caption(
                    "Jenis buah utama belum dikenali. Model kondisi tetap memprediksi "
                    "kelas dari datasetnya."
                )
            fruit_candidates = result.get("fruit_type_candidates", [])
            alternative_fruits = [
                candidate
                for candidate in fruit_candidates
                if candidate["name"] != result.get("fruit_type")
            ]
            if alternative_fruits:
                st.caption(
                    "Alternatif jenis buah yang mungkin: "
                    + ", ".join(
                        candidate["name"]
                        for candidate in alternative_fruits
                    )
                )
            similar_examples = result.get("similar_examples", [])
            if similar_examples:
                nearest_classes = list(
                    dict.fromkeys(
                        f"{example['name']} ({Path(example['image']).name})"
                        if example.get("image")
                        else example["name"]
                        for example in similar_examples
                    )
                )
                st.caption(
                    "Contoh dataset terdekat: "
                    + ", ".join(nearest_classes)
                )
            if result.get("label") == "healthy":
                other_candidates = [
                    candidate["name"]
                    for candidate in result.get("class_candidates", [])
                    if candidate["label"] != "healthy"
                ][:2]
                st.warning(
                    "Model hanya menemukan kelas terdekat 'tampak sehat'; hasil ini "
                    "tidak menyingkirkan penyakit. Periksa foto dan buah secara langsung."
                )
                if other_candidates:
                    st.caption(
                        "Kelas penyakit lain yang dibandingkan model: "
                        + ", ".join(other_candidates)
                        + ". Urutan ini bukan diagnosis."
                    )
            if result.get("review_required", True) and result.get("label") != "healthy":
                st.warning(
                    "Model belum dapat memastikan kondisi buah. Coba foto ulang "
                    "dengan pencahayaan merata dan seluruh permukaan buah terlihat."
                )
            st.markdown("**Informasi kelas**")
            st.write(result["summary"])
            st.markdown("**Langkah berikutnya**")
            st.write(result["action"])
        else:
            st.markdown('<div class="eyebrow">RINGKASAN PENGAMATAN</div>', unsafe_allow_html=True)
            st.markdown(f"## {result['display_name']}")
            st.markdown(f'<span class="tag">{result["certainty"]}</span>', unsafe_allow_html=True)
            st.write("")
            st.metric("Area berciri kontras", f'{result["dark_spot_ratio"] * 100:.1f}%')
            st.caption(
                "Ukuran visual dari foto, bukan tingkat keyakinan penyakit. "
                f"Perubahan tekstur lokal: {result['texture_ratio'] * 100:.1f}%."
            )
            st.markdown(
                '<div class="panel"><strong>Yang dapat diamati</strong>'
                f'<p>{escape(result["summary"])}</p>'
                '<strong>Langkah berikutnya</strong>'
                f'<p>{escape(result["action"])}</p></div>',
                unsafe_allow_html=True,
            )
    if is_model_prediction:
        st.warning(
            "Model kondisi memiliki lima kelas terlatih dan aplikasi menampilkan "
            "kelas dengan skor tertinggi dari kelima kelas tersebut. "
            "Jenis buah diperkirakan dengan model vision-language "
            "zero-shot dari pilihan kelas yang tersedia dan hasil dapat berubah "
            "bergantung pada pilihan kelas. "
            "Model kondisi juga tidak memiliki kelas pembusukan. "
            "Foto di luar kelas kondisi terlatih tetap dapat diprediksi keliru. "
            "Hasil bukan diagnosis pasti. "
            "Konsultasikan dengan penyuluh atau ahli pertanian."
        )
    else:
        st.warning("Catatan lama ini berasal dari analisis aturan visual, bukan prediksi model dan bukan diagnosis penyakit.")
    if saved:
        st.success("Pengamatan tersimpan di riwayat akun lokal.")


def draft_matches_photo(
    draft_image: bytes | None,
    current_image: bytes | None,
    draft_source: str | None,
    current_source: str,
) -> bool:
    return (
        current_image is not None
        and draft_image == current_image
        and draft_source == current_source
    )


def render_detect() -> None:
    st.markdown('<div class="eyebrow">PENGAMATAN BARU</div>', unsafe_allow_html=True)
    st.title("Periksa buah jeruk")
    st.write(
        "Unggah foto atau ambil gambar menggunakan kamera perangkat. "
        "Model kondisi MobileNet dan SVM memilih kelas yang paling sesuai dari "
        "lima kelas dataset; model terpisah memperkirakan jenis buah."
    )
    st.markdown(
        '<div class="panel-soft"><strong>Analisis menggunakan model lokal</strong>'
        '<p class="small-muted">Arahkan kamera ke satu buah, dekatkan hingga buah mengisi sebagian besar bingkai, fokuskan kulit buah, dan gunakan cahaya merata. Hindari bayangan tajam dan latar yang ramai. '
        'Foto diproses oleh classifier kondisi yang dilatih dari dataset jeruk dan model terpisah untuk perkiraan jenis buah; foto tidak dikirim ke layanan AI. '
        'Hasil adalah prediksi kelas model, bukan diagnosis pasti.</p></div>',
        unsafe_allow_html=True,
    )
    source_mode = st.radio("Sumber foto", ["Pilih foto", "Kamera"], horizontal=True)
    if source_mode == "Pilih foto":
        uploaded = st.file_uploader(
            "Foto satu buah jeruk utuh",
            type=["jpg", "jpeg", "png", "webp"],
            max_upload_size=8,
            help="Tampilkan seluruh buah di tengah foto, dengan kulit terlihat jelas. JPG, PNG, atau WebP · maksimal 8 MB.",
            key="fruit_upload",
        )
        image_data = uploaded.getvalue() if uploaded else None
        source = image_data
    else:
        camera_upload = st.file_uploader(
            "Ambil foto atau pilih dari galeri",
            type=["jpg", "jpeg", "png", "webp"],
            max_upload_size=8,
            key="fruit_camera_upload",
            help=(
                "Di ponsel, pilih Kamera untuk mengambil foto baru atau Galeri "
                "untuk memilih foto yang sudah ada."
            ),
        )
        source = camera_upload.getvalue() if camera_upload else None
    st.caption(
        "Foto diproses di aplikasi saat tombol analisis ditekan dan tidak dikirim ke layanan AI eksternal."
    )
    if source:
        checked = validate_image(source)
        if checked.error:
            st.error(checked.error)
        else:
            st.image(checked.image, caption=f"Pratinjau buah · {checked.image.width} × {checked.image.height}", width=460)
            st.caption(f"Ukuran file {len(source) / 1024:.0f} KB. Batas {MAX_IMAGE_BYTES // (1024 * 1024)} MB.")
            if st.button(
                "Analisis foto",
                type="primary",
            ):
                with st.spinner("Memuat model bila perlu, lalu memproses foto secara lokal…"):
                    try:
                        result = analyze_with_local_models(checked.image)
                    except (FileNotFoundError, OSError, ValueError, ZeroShotFruitError) as exc:
                        st.error(f"Analisis foto dengan model lokal gagal: {exc}")
                    else:
                        result["image_source"] = source_mode
                        st.session_state.draft_result = result
                        st.session_state.draft_image = source
                        st.session_state.draft_saved = False
                        st.rerun()
    draft = st.session_state.get("draft_result")
    if draft and not draft_matches_photo(
        st.session_state.get("draft_image"),
        source,
        draft.get("image_source"),
        source_mode,
    ):
        for key in ("draft_result", "draft_image", "draft_saved", "draft_demo_score"):
            st.session_state.pop(key, None)
        st.info(
            "Foto berubah sejak analisis terakhir. Jalankan Analisis foto untuk "
            "mendapatkan hasil dari foto terbaru."
            if source
            else "Foto sebelumnya tidak lagi dipilih. Ambil atau unggah foto untuk "
            "menjalankan analisis."
        )
        draft = None
    if draft and draft.get("score_format") != "dataset_similarity_v1":
        for key in ("draft_result", "draft_image", "draft_saved", "draft_demo_score"):
            st.session_state.pop(key, None)
        st.info("Perhitungan skor diperbarui. Analisis ulang foto untuk melihat hasil terbaru.")
        draft = None
    if draft:
        st.divider()
        st.markdown("### Hasil pengamatan")
        show_prediction(
            draft,
            st.session_state.draft_image,
            st.session_state.get("draft_saved", False),
        )
        col_save, col_retry = st.columns([1, 1])
        with col_save:
            if not st.session_state.get("draft_saved", False) and st.button("Simpan ke riwayat", type="primary"):
                save_prediction(st.session_state.user["id"], draft)
                st.session_state.draft_saved = True
                st.rerun()
        with col_retry:
            if st.button("Coba foto lain"):
                for key in (
                    "draft_result",
                    "draft_image",
                    "draft_saved",
                ):
                    st.session_state.pop(key, None)
                st.rerun()


def render_history() -> None:
    st.markdown('<div class="eyebrow">CATATAN LAPANGAN</div>', unsafe_allow_html=True)
    st.title("Riwayat pengamatan")
    records = get_history(st.session_state.user["id"])
    if not records:
        st.markdown(
            '<div class="panel"><h3>Belum ada catatan</h3><p class="small-muted">Simpan hasil pengamatan untuk membangun jurnal kebun Anda. Foto sumber tidak disimpan dalam riwayat.</p></div>',
            unsafe_allow_html=True,
        )
        if st.button("Buat pengamatan pertama", type="primary"):
            request_navigation("Periksa buah")
        return
    for entry in records:
        result = entry.get("result", {})
        label = result.get("display_name", entry.get("label", "Pengamatan"))
        raw_date = entry.get("created_at", "")
        try:
            date_label = datetime.fromisoformat(raw_date).astimezone().strftime("%d %b %Y · %H:%M")
        except (ValueError, TypeError):
            date_label = raw_date
        with st.expander(f"{label} · {date_label}"):
            fruit_type = result.get("fruit_type")
            if fruit_type:
                st.write(f"**Jenis buah (perkiraan):** {fruit_type}")
            elif result.get("fruit_type_candidate"):
                st.write(
                    "**Jenis buah:** Belum dikenali "
                    f"(prediksi objek umum: {result['fruit_type_candidate']})"
                )
            fruit_candidates = result.get("fruit_type_candidates", [])
            if fruit_candidates:
                st.caption(
                    "Kandidat jenis buah: "
                    + ", ".join(candidate["name"] for candidate in fruit_candidates)
                )
            st.write(result.get("summary", "Catatan tanpa ringkasan."))
            st.caption("Foto asli tidak disimpan.")
            if st.button("Hapus catatan", key=f"delete_{entry['id']}"):
                delete_prediction(st.session_state.user["id"], int(entry["id"]))
                st.rerun()


def render_diseases() -> None:
    st.markdown('<div class="eyebrow">PANDUAN PENGAMATAN</div>', unsafe_allow_html=True)
    st.title("Kenali gejala")
    st.markdown(
        '<div class="callout">Contoh gejala di bawah hanya referensi edukasi. Model dapat memprediksi kelas yang dipelajari, tetapi hasil foto tidak memastikan penyakit; mintalah pemeriksaan ahli.</div>',
        unsafe_allow_html=True,
    )
    for key, detail in KNOWN_CLASSES.items():
        with st.expander(f'{detail["name"]} · referensi umum'):
            st.write(detail["summary"])
            st.markdown(f"**Langkah bijak:** {detail['action']}")


def render_tips() -> None:
    st.markdown('<div class="eyebrow">KEBIASAAN BAIK DI KEBUN</div>', unsafe_allow_html=True)
    st.title("Tips kebun jeruk")
    st.markdown(
        """
        <div class="panel-soft"><h3>Amati pola di kulit dan bentuk buah.</h3>
        <p>Catat varietas, umur buah, tanggal panen, dan apakah bercak, warna tidak merata, atau perubahan bentuk muncul pada beberapa buah dan pohon.</p></div>
        """,
        unsafe_allow_html=True,
    )
    st.write("")
    tips = [
        ("01", "Foto buah utuh dengan konsisten", "Ambil foto satu buah utuh di tengah bingkai dengan cahaya dan latar serupa. Ambil foto dekat kulit sebagai catatan tambahan, bukan pengganti foto buah utuh."),
        ("02", "Periksa lebih dari satu buah", "Bandingkan buah dari beberapa bagian pohon dan catat apakah perubahan kulit atau bentuk muncul berulang."),
        ("03", "Catat kondisi panen", "Catat varietas, umur atau waktu panen, kondisi cuaca, serta lokasi buah saat gejala diamati."),
        ("04", "Bawa sampel untuk konsultasi", "Jika bercak atau perubahan bentuk menyebar, simpan catatan dan minta penyuluh memeriksa buah serta pohonnya."),
    ]
    for number, heading, body in tips:
        st.markdown(f'<div class="panel" style="margin:.65rem 0"><span class="step-num">{number}</span><h3 style="display:inline;margin-left:.7rem">{heading}</h3><p class="small-muted">{body}</p></div>', unsafe_allow_html=True)
    st.warning("Gunakan pestisida hanya sesuai label, aturan setempat, dan saran tenaga kompeten. Jangan menentukan perlakuan dari skor AI saja.")


def render_profile() -> None:
    user = get_authenticated_user()
    if user is None:
        show_auth()
        return
    st.markdown('<div class="eyebrow">AKUN & PRIVASI</div>', unsafe_allow_html=True)
    st.title("Profil")
    st.markdown(f'<div class="panel"><span class="small-muted">NAMA PENGGUNA</span><h3>{escape(user["username"])}</h3><p class="small-muted">Riwayat tersimpan pada database aplikasi. Foto sumber tidak disimpan.</p></div>', unsafe_allow_html=True)
    st.markdown("## Cara kerja analisis")
    st.write("Analisis foto dijalankan di server aplikasi menggunakan fitur MobileNet dan classifier yang dilatih dari foto jeruk. Hasil prediksi bukan diagnosis; penyakit tanaman memerlukan pemeriksaan langsung oleh ahli.")
    with st.expander("Tentang privasi dan keamanan"):
        st.write("Kata sandi disimpan sebagai hash PBKDF2-HMAC-SHA256 bersalt; kata sandi asli tidak disimpan. Foto diproses oleh model lokal di server aplikasi dan tidak dikirim ke layanan AI eksternal atau dimasukkan ke riwayat; hanya ringkasan hasil yang disimpan jika Anda memilih menyimpannya. Akun dan riwayat disimpan di database aplikasi.")


def main() -> None:
    user = get_authenticated_user()
    if user is None:
        show_auth()
        return
    pending_navigation = st.session_state.pop("pending_navigation", None)
    if pending_navigation is not None:
        st.session_state.navigation = pending_navigation
        st.session_state.mobile_navigation = pending_navigation
    page = render_sidebar()
    if page == "Beranda":
        render_home()
    elif page == "Periksa buah":
        render_detect()
    elif page == "Riwayat":
        render_history()
    elif page == "Kenali gejala":
        render_diseases()
    elif page == "Tips kebun":
        render_tips()
    elif page == "Profil":
        render_profile()
    else:
        st.markdown('<div class="eyebrow">SAMPAI JUMPA</div>', unsafe_allow_html=True)
        st.title("Keluar dari CitraCare?")
        st.write("Sesi Anda akan diakhiri. Catatan tersimpan di akun lokal tetap tersedia saat Anda masuk kembali.")
        yes, no = st.columns(2)
        with yes:
            if st.button("Ya, keluar", type="primary", use_container_width=True):
                st.session_state.clear()
                st.rerun()
        with no:
            if st.button("Tetap di aplikasi", use_container_width=True):
                request_navigation("Beranda")


if __name__ == "__main__":
    main()
