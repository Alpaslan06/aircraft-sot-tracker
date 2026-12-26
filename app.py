import streamlit as st
from streamlit_drawable_canvas import st_canvas
import cv2
import numpy as np
from PIL import Image
import imageio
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

# İlk kareyi oku ve ekran boyutuna ayarla
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
ret, first_frame = cap.read()
cap.release()

if not ret:
    st.error("Video okunamadı!")
    st.stop()

fh, fw = first_frame.shape[:2]
target_h = 480
target_w = int(fw * (target_h / fh))
# H.264 kodek çift sayı boyut ister
target_w = target_w if target_w % 2 == 0 else target_w + 1
first_frame = cv2.resize(first_frame, (target_w, target_h))

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("1. Hedefi Seç (ROI)")
    bg_image = Image.fromarray(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))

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
    start_btn = st.button("🚀 Analizi Başlat", type="primary")

with col2:
    st.subheader("2. Takip & Response Map Sonucu")
    result_placeholder = st.empty()
    metrics_placeholder = st.empty()

# --- VİDEO İŞLEME VE MP4 ÜRETİMİ ---
if start_btn:
    if canvas_result.json_data is None or len(canvas_result.json_data["objects"]) == 0:
        st.warning("Lütfen önce 1. ekranda resmin üzerine mouse ile kutu çizin!")
        st.stop()

    obj = canvas_result.json_data["objects"][-1]
    x, y, w, h = int(obj["left"]), int(obj["top"]), int(obj["width"]), int(obj["height"])

    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    frame = cv2.resize(frame, (target_w, target_h))

    bbox = (x, y, w, h)
    template = frame[y:y + h, x:x + w].copy()

    tracker = create_tracker(algo_type)
    tracker.init(frame, bbox)

    out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
    writer = imageio.get_writer(out_file, fps=orig_fps, codec="libx264", quality=7)

    progress_bar = st.progress(0, text="Hedef takip ediliyor ve Response Map oluşturuluyor...")
    fps_list = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        frame = cv2.resize(frame, (target_w, target_h))
        success, box = tracker.update(frame)
        dt = time.time() - t0
        if dt > 0:
            fps_list.append(1.0 / dt)

        if success:
            bx, by, bw, bh = [int(v) for v in box]
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
            status = f"LOCKED ({algo_type})"
        else:
            status = f"LOST ({algo_type})"

        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # Response Map (Isı Haritası) oluştur ve ana kare ile aynı boyuta getir
        if template.size > 0 and frame.shape[0] >= h and frame.shape[1] >= w:
            res = cv2.matchTemplate(frame, template, cv2.TM_CCOEFF_NORMED)
            res_norm = cv2.normalize(res, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            heatmap = cv2.applyColorMap(res_norm, cv2.COLORMAP_JET)
            heatmap = cv2.resize(heatmap, (target_w, target_h))
        else:
            heatmap = np.zeros_like(frame)

        # Sol: Takip Videosu | Sağ: Response Map yan yana birleştir
        combined = np.hstack((frame, heatmap))
        writer.append_data(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))

        frame_idx += 1
        if total_frames > 0:
            progress_bar.progress(min(frame_idx / total_frames, 1.0))

    cap.release()
    writer.close()
    progress_bar.empty()

    avg_fps = int(np.mean(fps_list)) if fps_list else 0
    metrics_placeholder.metric(label=f"Ortalama İşlem Hızı ({algo_type})", value=f"{avg_fps} FPS")
    result_placeholder.video(out_file)
