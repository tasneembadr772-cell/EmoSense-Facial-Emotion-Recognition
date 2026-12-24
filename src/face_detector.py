
from pathlib import Path

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2026may.onnx"


class FaceDetector:

    def __init__(
        self,
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
    ):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"YuNet model not found: {MODEL_PATH}"
            )

        self.detector = cv2.FaceDetectorYN.create(
            str(MODEL_PATH),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def detect_faces(self, image):
        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        height, width = image.shape[:2]

        # Update detector input size for the current image.
        self.detector.setInputSize((width, height))

        _, faces = self.detector.detect(image)

        detected_faces = []

        if faces is None:
            return detected_faces

        for face_data in faces:
            x, y, w, h = (int(value) for value in face_data[:4])

            # Keep bounding box inside image boundaries.
            x = max(0, x)
            y = max(0, y)
            w = min(w, width - x)
            h = min(h, height - y)

            if w <= 0 or h <= 0:
                continue

            face_crop = image[y:y + h, x:x + w]

            detected_faces.append({
                "box": (x, y, w, h),
                "face": face_crop,
                "detection_confidence": float(face_data[14]),
            })

        return detected_faces
