import streamlit as st
from streamlit_drawable_canvas import st_canvas
import cv2
import numpy as np
from PIL import Image
import tempfile
import time
import config
from tracker_engine import create_tracker

st.set_page_config(page_title="Aircraft Tracking Arena", layout="wide")
st.title("✈️ Single Object Tracking (SOT) Arena")

# --- SOL MENÜ ---
st.sidebar.header("⚙️ Kontrol Paneli")
algo_type = st.sidebar.selectbox("Algoritma Seçin", ["CSRT", "KCF", "MOSSE"])
video_source = st.sidebar.radio("Video Kaynağı", ["Hazır Solotürk Videosu", "Kendi Videonu Yükle"])

video_path = config.VIDEO_PATH
if video_source == "Kendi Videonu Yükle":
    uploaded_file = st.sidebar.file_uploader("MP4 / AVI Video Yükle", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_file.read())
        video_path = tfile.name

# İlk kareyi oku
cap = cv2.VideoCapture(video_path)
ret, first_frame = cap.read()
cap.release()

if not ret:
    st.error("Video okunamadı!")
    st.stop()

fh, fw = first_frame.shape[:2]

# Yüksekliği 500 piksele sabitle ki dikey videolar ekrandan taşmasın!
target_h = 500
scale = fh / target_h
target_w = int(fw / scale)

# Ekranı 3 kolona böl: 1. Hedef Seçimi | 2. Canlı Takip | 3. Response Map
col1, col2, col3 = st.columns([1, 1, 1])

with col1:
    st.subheader("1. Hedefi Seç")
    bg_image = Image.fromarray(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)).resize((target_w, target_h))

    canvas_result = st_canvas(
        fill_color="rgba(0, 255, 0, 0.2)",
        stroke_width=2,
        stroke_color="#00FF00",
        background_image=bg_image,
        drawing_mode="rect",
        height=target_h,
        width=target_w,
        key="roi_canvas",
    )
    start_btn = st.button("🚀 Takibi Başlat", type="primary")

with col2:
    st.subheader("2. Canlı Takip")
    video_placeholder = st.empty()

with col3:
    st.subheader("3. Response Map")
    heatmap_placeholder = st.empty()
    metrics_placeholder = st.empty()

# --- TAKİP DÖNGÜSÜ ---
if start_btn:
    if canvas_result.json_data is None or len(canvas_result.json_data["objects"]) == 0:
        st.warning("Lütfen önce 1. ekranda resmin üzerine mouse ile kutu çizin!")
        st.stop()

    obj = canvas_result.json_data["objects"][-1]
    x = int(obj["left"] * scale)
    y = int(obj["top"] * scale)
    w = int(obj["width"] * scale)
    h = int(obj["height"] * scale)

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()

    bbox = (x, y, w, h)
    template = frame[y:y + h, x:x + w].copy()

    tracker = create_tracker(algo_type)
    tracker.init(frame, bbox)

    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        success, box = tracker.update(frame)

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        prev_time = curr_time

        if success:
            bx, by, bw, bh = [int(v) for v in box]
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            status = f"LOCKED ({algo_type})"
        else:
            status = f"LOST ({algo_type})"

        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Ekrana basarken de 500px yüksekliğe küçült ki sayfaya tam sığsın
        disp_frame = cv2.resize(frame, (target_w, target_h))
        video_placeholder.image(cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB))

        # Response Map (Isı Haritası)
        if template.size > 0 and frame.shape[0] >= h and frame.shape[1] >= w:
            res = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
            res_norm = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            heatmap = cv2.applyColorMap(res_norm, cv2.COLORMAP_JET)
            disp_heat = cv2.resize(heatmap, (target_w, target_h))
            heatmap_placeholder.image(cv2.cvtColor(disp_heat, cv2.COLOR_BGR2RGB))

        metrics_placeholder.metric(label="Anlık Hız", value=f"{int(fps)} FPS", delta=status)

    cap.release()
