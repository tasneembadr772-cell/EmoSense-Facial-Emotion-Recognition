
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.data_pipeline import CLASS_NAMES
from src.face_detector import FaceDetector


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

# Available trained models
MODEL_PATHS = {
    "custom_cnn": MODEL_DIR / "best_custom_cnn.keras",
    "mobilenetv2": MODEL_DIR / "best_mobilenetv2.keras",
    "resnet50v2": MODEL_DIR / "best_resnet50v2_weighted.keras",
}

IMAGE_SIZE = (224, 224)


class EmotionInference:

    def __init__(self, model_name="custom_cnn"):
        if model_name not in MODEL_PATHS:
            raise ValueError(
                f"Unknown model: {model_name}. "
                f"Choose from: {list(MODEL_PATHS.keys())}"
            )

        self.model_name = model_name
        self.model_path = MODEL_PATHS[model_name]

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        print(f"Loading model: {model_name}")

        self.model = tf.keras.models.load_model(
            self.model_path,
            compile=False,
        )

        self.face_detector = FaceDetector()

        print("Model loaded successfully!")

    def preprocess_face(self, face):
        """
        Convert a detected face into the model input format.
        OpenCV images are BGR, while our models expect RGB.
        """

        if face is None or face.size == 0:
            raise ValueError("Cannot preprocess an empty face.")

        # Resize face to the model input dimensions
        face = cv2.resize(face, IMAGE_SIZE)

        # Convert BGR to RGB
        face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)

        # Normalize pixel values to [0, 1]
        face = face.astype(np.float32) / 255.0

        return face

    def predict_image(self, image):
        """
        Detect all faces in an image and predict
        the emotion of each detected face.

        Returns:
            annotated_image: Image with face boxes and labels.
            results: List containing predictions for each face.
        """

        if image is None or image.size == 0:
            raise ValueError("Input image is empty.")

        # Keep the original image for drawing
        annotated_image = image.copy()

        # Step 1: Detect faces
        detected_faces = self.face_detector.detect_faces(image)

        results = []

        if len(detected_faces) == 0:
            print("No faces detected.")
            return annotated_image, results

        # Step 2: Preprocess every detected face
        face_batch = []

        for detected_face in detected_faces:
            face = detected_face["face"]
            processed_face = self.preprocess_face(face)
            face_batch.append(processed_face)

        # Convert all faces into one batch
        face_batch = np.array(face_batch, dtype=np.float32)

        # Step 3: Predict emotions
        predictions = self.model.predict(face_batch, verbose=0)

        # Step 4: Process each prediction
        for detected_face, probabilities in zip(
            detected_faces, predictions
        ):
            predicted_index = int(np.argmax(probabilities))

            emotion = CLASS_NAMES[predicted_index]
            confidence = float(probabilities[predicted_index])

            probability_dict = {
                class_name: float(probability)
                for class_name, probability in zip(
                    CLASS_NAMES, probabilities
                )
            }

            x, y, w, h = detected_face["box"]

            result = {
                "box": (x, y, w, h),
                "emotion": emotion,
                "confidence": confidence,
                "detection_confidence": detected_face["detection_confidence"],
                "probabilities": probability_dict,
            }

            results.append(result)

            # Step 5: Draw face rectangle
            cv2.rectangle(
                annotated_image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2,
            )

            # Draw predicted emotion and confidence
            label = f"{emotion}: {confidence:.1%}"

            text_y = max(y - 10, 20)

            cv2.putText(
                annotated_image,
                label,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return annotated_image, results
