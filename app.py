"""App Streamlit para detección de PPE con YOLOv8.

Detecta 7 clases: boots, earmuffs, glasses, gloves, helmet, person, vest.

Modos disponibles:
- Imagen: subir un archivo JPG/PNG.
- Foto: tomar una foto con la cámara.
- Webcam en vivo: stream continuo con detección bajo demanda.
"""

from pathlib import Path

import av
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "best.pt"
EQUIPO_PATH = BASE_DIR / "equipo.webp"

# --- Parámetros para no saturar CPU ni memoria (Streamlit Cloud gratuito) ---
MAX_IMG_SIDE = 1280      # lado máximo de imágenes subidas o tomadas con cámara
IMGSZ_IMAGE = 640        # resolución de inferencia para imágenes
IMGSZ_LIVE = 320         # resolución de inferencia para webcam en vivo
LIVE_SKIP = 5            # en webcam, ejecutar YOLO solo cada N frames

torch.set_num_threads(2)

CLASS_COLORS = {
    "boots": (255, 128, 0),
    "earmuffs": (255, 0, 255),
    "glasses": (0, 255, 255),
    "gloves": (255, 255, 0),
    "helmet": (0, 200, 0),
    "person": (200, 200, 200),
    "vest": (0, 100, 255),
}

CSS = """
<style>
    .block-container { padding-top: 1.5rem; max-width: 1200px; }
    .hero {
        background: linear-gradient(135deg, #0b3d62 0%, #1b998b 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 18px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.15);
    }
    .hero h1 { margin: 0; font-size: 2.1rem; color: #ffffff; }
    .hero p { margin: 0.5rem 0 0 0; opacity: 0.92; font-size: 1.02rem; }
    .badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.18);
        padding: 0.2rem 0.7rem;
        border-radius: 999px;
        font-size: 0.8rem;
        margin: 0.6rem 0.3rem 0 0;
    }
    .section-title {
        font-weight: 700;
        font-size: 1.15rem;
        border-left: 4px solid #1b998b;
        padding-left: 0.6rem;
        margin: 1rem 0 0.6rem 0;
    }
    .footer {
        text-align: center;
        color: #888;
        padding: 12px 0 4px 0;
        font-size: 0.92em;
        line-height: 1.6;
    }
    .footer b { color: #1b998b; }
    div[data-testid="stMetric"] {
        background: #f5f8fa;
        border: 1px solid #e3eaf0;
        border-radius: 12px;
        padding: 0.8rem 1rem;
    }
</style>
"""


@st.cache_resource(show_spinner="Cargando modelo YOLOv8...")
def load_model(path: str) -> YOLO:
    return YOLO(path)


def get_ice_servers():
    """Configura servidores ICE para WebRTC.

    Si hay secrets de TURN configuradas en Streamlit Cloud, las usa (necesario
    para atravesar NAT en despliegues públicos). Si no, cae a STUN público
    (suficiente para desarrollo local).
    """
    stun_only = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
    ]
    try:
        username = st.secrets["TURN_USERNAME"]
        credential = st.secrets["TURN_CREDENTIAL"]
        turn_urls = st.secrets.get(
            "TURN_URLS",
            [
                "turn:openrelay.metered.ca:80",
                "turn:openrelay.metered.ca:443",
                "turn:openrelay.metered.ca:443?transport=tcp",
            ],
        )
        if isinstance(turn_urls, str):
            turn_urls = [turn_urls]
        return stun_only + [
            {"urls": turn_urls, "username": username, "credential": credential}
        ]
    except (KeyError, FileNotFoundError, AttributeError):
        return stun_only


def limit_size(pil_img: Image.Image, max_side: int = MAX_IMG_SIDE) -> Image.Image:
    """Reduce la imagen si su lado mayor supera max_side (ahorra memoria)."""
    w, h = pil_img.size
    scale = max_side / max(w, h)
    if scale < 1:
        pil_img = pil_img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    return pil_img


def detections_to_dataframe(result, class_names) -> pd.DataFrame:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return pd.DataFrame(columns=["clase", "confianza", "x1", "y1", "x2", "y2"])
    rows = []
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        rows.append({
            "clase": class_names[cls_id],
            "confianza": round(conf, 3),
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
        })
    return pd.DataFrame(rows).sort_values("confianza", ascending=False).reset_index(drop=True)


def run_detection(model: YOLO, image_bgr: np.ndarray, conf: float, iou: float,
                  imgsz: int = IMGSZ_IMAGE):
    results = model.predict(image_bgr, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
    result = results[0]
    annotated_bgr = result.plot()
    df = detections_to_dataframe(result, model.names)
    return annotated_bgr, df


def show_results(pil_img: Image.Image, annotated_rgb: np.ndarray, df: pd.DataFrame,
                 side_by_side: bool = True):
    """Muestra imagen original, anotada, métricas y tablas con un diseño uniforme."""
    total = len(df)
    clases_distintas = df["clase"].nunique() if not df.empty else 0
    confianza_media = df["confianza"].mean() if not df.empty else 0.0

    m1, m2, m3 = st.columns(3)
    m1.metric("Detecciones", total)
    m2.metric("Clases distintas", clases_distintas)
    m3.metric("Confianza media", f"{confianza_media:.2f}")

    if side_by_side:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-title">Original</div>', unsafe_allow_html=True)
            st.image(pil_img, use_container_width=True)
        with col2:
            st.markdown('<div class="section-title">Detecciones</div>', unsafe_allow_html=True)
            st.image(annotated_rgb, use_container_width=True)
    else:
        st.markdown('<div class="section-title">Detecciones</div>', unsafe_allow_html=True)
        st.image(annotated_rgb, use_container_width=True)

    if df.empty:
        st.info("No se detectaron objetos. Prueba bajando la confianza en la barra lateral.")
        return

    st.markdown('<div class="section-title">Resumen por clase</div>', unsafe_allow_html=True)
    counts = df["clase"].value_counts().rename_axis("clase").reset_index(name="total")
    st.dataframe(counts, use_container_width=True, hide_index=True)

    with st.expander("Ver detalle de cada detección"):
        st.dataframe(df, use_container_width=True, hide_index=True)


st.set_page_config(page_title="Detector PPE", page_icon="🦺", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
        <h1>🦺 Detector de PPE con YOLOv8</h1>
        <p>Detecta equipo de protección personal en tiempo real o sobre imágenes:
        botas, orejeras, gafas, guantes, casco, persona y chaleco.</p>
        <span class="badge">7 clases</span>
        <span class="badge">YOLOv8</span>
        <span class="badge">Imagen · Foto · Webcam</span>
    </div>
    """,
    unsafe_allow_html=True,
)

if EQUIPO_PATH.exists():
    st.image(str(EQUIPO_PATH), use_container_width=True)

with st.sidebar:
    st.header("⚙️ Configuración")
    conf_thr = st.slider("Confianza mínima", 0.05, 0.95, 0.25, 0.05)
    iou_thr = st.slider("IoU (NMS)", 0.1, 0.9, 0.45, 0.05)
    st.divider()
    st.markdown(
        "**Modelo:** `best.pt` debe estar en la misma carpeta que `app.py`.\n\n"
        "Descárgalo desde el cuaderno de Colab al terminar el entrenamiento."
    )

if not MODEL_PATH.exists():
    st.error(
        f"No se encontró **{MODEL_PATH.name}** en `{MODEL_PATH.parent}`.\n\n"
        "1. Corre el cuaderno `cuaderno_entrenamiento_ppe.ipynb` en Colab.\n"
        "2. Descarga el archivo `best.pt` al finalizar.\n"
        "3. Cópialo en esta carpeta y recarga la página."
    )
    st.stop()

model = load_model(str(MODEL_PATH))

with st.expander("📋 Clases que reconoce el modelo"):
    st.write(", ".join(sorted(model.names.values())))

tab_img, tab_snap, tab_live = st.tabs(["📷 Imagen", "📸 Foto de cámara", "🎥 Webcam en vivo"])

with tab_img:
    uploaded = st.file_uploader("Sube una imagen", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if uploaded is not None:
        pil_img = limit_size(Image.open(uploaded).convert("RGB"))
        img_bgr = np.ascontiguousarray(np.array(pil_img)[:, :, ::-1])
        annotated_bgr, df = run_detection(model, img_bgr, conf_thr, iou_thr)
        show_results(pil_img, annotated_bgr[:, :, ::-1], df, side_by_side=True)

with tab_snap:
    snap = st.camera_input("Toma una foto con tu cámara")
    if snap is not None:
        pil_img = limit_size(Image.open(snap).convert("RGB"))
        img_bgr = np.ascontiguousarray(np.array(pil_img)[:, :, ::-1])
        annotated_bgr, df = run_detection(model, img_bgr, conf_thr, iou_thr)
        show_results(pil_img, annotated_bgr[:, :, ::-1], df, side_by_side=False)


class YOLOVideoProcessor(VideoProcessorBase):
    def __init__(self) -> None:
        self.model: YOLO | None = None
        self.conf = 0.25
        self.iou = 0.45
        self.enabled = False      # por defecto no infiere (ahorra CPU)
        self._frame_idx = 0
        self._last_annotated: np.ndarray | None = None

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        if self.enabled and self.model is not None:
            self._frame_idx += 1
            # Solo inferir cada LIVE_SKIP frames
            if self._last_annotated is None or self._frame_idx % LIVE_SKIP == 0:
                try:
                    results = self.model.predict(
                        img,
                        conf=self.conf,
                        iou=self.iou,
                        imgsz=IMGSZ_LIVE,
                        verbose=False,
                    )
                    self._last_annotated = results[0].plot()
                except Exception:
                    self._last_annotated = None

            # Reutilizar la última anotación si tiene el mismo tamaño que el frame
            if self._last_annotated is not None and self._last_annotated.shape == img.shape:
                img = self._last_annotated

        return av.VideoFrame.from_ndarray(img, format="bgr24")


with tab_live:
    st.markdown(
        "Activa la cámara y luego el interruptor de detección. "
        "Ajusta la confianza y el IoU desde la barra lateral mientras el stream esté activo."
    )
    st.caption(
        "ℹ️ Si el stream no conecta en el despliegue público, probablemente falta un "
        "servidor TURN. Funciona siempre al correr local. Ver README para configurar TURN."
    )

    detectar = st.toggle("Activar detección", value=False)

    ctx = webrtc_streamer(
        key="ppe-live",
        video_processor_factory=YOLOVideoProcessor,
        rtc_configuration=RTCConfiguration({"iceServers": get_ice_servers()}),
        media_stream_constraints={
            "video": {"width": 640, "height": 480},
            "audio": False,
        },
        async_processing=False,  # evita acumular frames en memoria
    )

    if ctx.video_processor is not None:
        ctx.video_processor.model = model
        ctx.video_processor.conf = conf_thr
        ctx.video_processor.iou = iou_thr
        ctx.video_processor.enabled = detectar


st.divider()
st.markdown(
    "<div class='footer'>"
    "Autora: <b>Leydy Macareo</b><br>"
    "<b>Smart Regions Center</b>"
    "</div>",
    unsafe_allow_html=True,
)
