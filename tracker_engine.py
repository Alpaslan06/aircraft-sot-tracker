import cv2

def create_tracker(tracker_type):
    if tracker_type == "MOSSE":
        return cv2.legacy.TrackerMOSSE.create()
    elif tracker_type == "KCF":
        return cv2.TrackerKCF.create()
    elif tracker_type == "CSRT":
        return cv2.TrackerCSRT.create()
    else:
        raise ValueError(f"Bilinmeyen tracker tipi: {tracker_type}")
