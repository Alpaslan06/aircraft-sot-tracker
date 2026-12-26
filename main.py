import cv2
import time
import config
from tracker_engine import create_tracker

def main():
    # 1. Videoyu aç ve ilk kareyi (Frame 0) oku
    cap = cv2.VideoCapture(config.VIDEO_PATH)
    ret, frame = cap.read()
    if not ret:
        print("Video okunamadı!")
        return

    # 2. ROI Seçimi: İlk karede Solotürk'ü kutu içine al
    bbox = cv2.selectROI("Hedef Secimi", frame, fromCenter=False)
    cv2.destroyWindow("Hedef Secimi")

    # 3. Config'den seçilen tracker'ı üret ve ilk kareyle başlat
    tracker = create_tracker(config.TRACKER_TYPE)
    tracker.init(frame, bbox)

    prev_time = time.time()

    # 4. Ana Takip Döngüsü
    while True:
        ret, frame = cap.read()
        if not ret:
            break  # Video bitince döngüden çık

        # Bir sonraki karede nesne nerede?
        success, box = tracker.update(frame)

        # FPS hesapla
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time

        # Kutu ve bilgi yazılarını çiz
        if success:
            x, y, w, h = [int(v) for v in box]
            cv2.rectangle(frame, (x, y), (x + w, y + h), config.BOX_COLOR, 2)
            status = f"LOCKED ({config.TRACKER_TYPE})"
        else:
            status = f"LOST ({config.TRACKER_TYPE})"

        cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, config.BOX_COLOR, 2)
        cv2.putText(frame, f"FPS: {int(fps)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.imshow("Aircraft Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
