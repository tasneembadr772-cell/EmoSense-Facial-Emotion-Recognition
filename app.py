
import streamlit as st
import cv2
import numpy as np
from PIL import Image

from src.inference import EmotionInference
from src.data_pipeline import CLASS_NAMES


# =====================================
# Page Configuration
# =====================================

st.set_page_config(
    page_title="EmoSense - Emotion Detection",
    page_icon="😊",
    layout="wide"
)


# =====================================
# Custom Styling
# =====================================

st.markdown("""
<style>
.main {
    background-color: #f7f8fc;
}

.title {
    text-align: center;
    color: #493b75;
    font-size: 42px;
    font-weight: bold;
}

.subtitle {
    text-align: center;
    color: #777;
    font-size: 18px;
}

.result-box {
    padding: 20px;
    border-radius: 12px;
    background-color: #eeeafa;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)


# =====================================
# Load Emotion Detection Model
# =====================================

@st.cache_resource
def load_detector():
    return EmotionInference(model_name="mobilenetv2")


# =====================================
# Header
# =====================================

st.markdown(
    '<div class="title">😊 EmoSense</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Facial Emotion Recognition System powered by MobileNetV2'
    '</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()


# =====================================
# Introduction
# =====================================

st.markdown("### Welcome to EmoSense!")

st.write(
    "Upload an image containing one or more faces. "
    "Our AI model will detect the faces and predict "
    "the emotion expressed by each person."
)

st.info(
    "The system recognizes seven emotions: "
    "Anger, Disgust, Fear, Happiness, Sadness, "
    "Surprise, and Neutrality."
)


# =====================================
# Image Upload
# =====================================

st.markdown("### Upload Your Image")

uploaded_file = st.file_uploader(
    "Choose an image from your device",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# Prediction
# =====================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    image_array = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Original Image")
        st.image(
            image_array,
            use_container_width=True
        )

    if st.button(
        "🔍 Detect Emotions",
        type="primary",
        use_container_width=True
    ):

        try:
            with st.spinner(
                "Loading model and analyzing faces..."
            ):

                detector = load_detector()

                # Convert RGB image to OpenCV BGR
                image_bgr = cv2.cvtColor(
                    image_array,
                    cv2.COLOR_RGB2BGR
                )

                # Run face detection and emotion prediction
                annotated_image, results = (
                    detector.predict_image(image_bgr)
                )

                # Convert output back to RGB
                annotated_image = cv2.cvtColor(
                    annotated_image,
                    cv2.COLOR_BGR2RGB
                )

            if len(results) == 0:

                st.warning(
                    "No faces detected. "
                    "Please upload another image."
                )

            else:

                st.success(
                    f"Successfully detected {len(results)} face(s)!"
                )

                with col2:
                    st.markdown("#### Detection Result")

                    st.image(
                        annotated_image,
                        use_container_width=True
                    )

                st.divider()

                st.markdown("## Emotion Analysis Results")

                for index, result in enumerate(results):

                    st.markdown(
                        f"### Face {index + 1}"
                    )

                    emotion = result["emotion"]
                    confidence = result["confidence"]

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Predicted Emotion",
                            emotion.capitalize()
                        )

                    with col2:
                        st.metric(
                            "Confidence",
                            f"{confidence:.2%}"
                        )

                    st.markdown("**Emotion Probabilities**")

                    for class_name in CLASS_NAMES:

                        probability = (
                            result["probabilities"][class_name]
                        )

                        st.write(
                            f"{class_name.capitalize()}: "
                            f"{probability:.2%}"
                        )

                        st.progress(
                            max(0.0, min(1.0, probability))
                        )

                    st.divider()

        except Exception as error:

            st.error(
                f"An error occurred: {str(error)}"
            )


# =====================================
# Footer
# =====================================

st.divider()

st.markdown(
    "<center>EmoSense | Facial Emotion Recognition "
    "Using Deep Learning</center>",
    unsafe_allow_html=True
)
