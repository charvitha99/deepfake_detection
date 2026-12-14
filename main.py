
import gradio as gr
import torch
import cv2
import numpy as np

from PIL import Image
from transformers import pipeline

# --------------------------------
# VERIGUARD AI - MODEL CONFIGURATION
# --------------------------------

IMAGE_MODEL_1 = "prithivMLmods/Deep-Fake-Detector-v2-Model"
IMAGE_MODEL_2 = "dima806/deepfake_vs_real_image_detection"
TEXT_MODEL = "dhruvpal/fake-news-bert"

device = 0 if torch.cuda.is_available() else -1

image_detector_1 = None
image_detector_2 = None
text_detector = None


# --------------------------------
# LOAD PRETRAINED MODELS
# --------------------------------

def load_models():
    global image_detector_1, image_detector_2, text_detector

    if image_detector_1 is None:
        image_detector_1 = pipeline(
            "image-classification",
            model=IMAGE_MODEL_1,
            device=device
        )

    if image_detector_2 is None:
        image_detector_2 = pipeline(
            "image-classification",
            model=IMAGE_MODEL_2,
            device=device
        )

    if text_detector is None:
        text_detector = pipeline(
            "text-classification",
            model=TEXT_MODEL,
            device=device
        )


# --------------------------------
# EXTRACT FAKE PROBABILITY
# --------------------------------

def get_fake_score(predictions):

    if isinstance(predictions, dict):
        predictions = [predictions]

    for prediction in predictions:
        label = prediction["label"].lower()

        if any(word in label for word in
               ["fake", "deepfake", "manipulated", "artificial"]):
            return float(prediction["score"])

    for prediction in predictions:
        label = prediction["label"].lower()

        if any(word in label for word in
               ["real", "authentic", "original", "genuine"]):
            return 1.0 - float(prediction["score"])

    raise ValueError(
        "Cannot identify the REAL/FAKE class from model labels: "
        + str(predictions)
    )


# --------------------------------
# IMAGE PREPROCESSING
# --------------------------------

def prepare_image(image):

    image = image.convert("RGB")

    width, height = image.size

    left = int(width * 0.10)
    top = int(height * 0.10)
    right = int(width * 0.90)
    bottom = int(height * 0.90)

    return image.crop((left, top, right, bottom))


# --------------------------------
# IMAGE DEEPFAKE DETECTION
# --------------------------------

def detect_image(image):

    if image is None:
        return "Please upload an image."

    try:
        load_models()

        image = prepare_image(image)

        result1 = image_detector_1(image)
        result2 = image_detector_2(image)

        fake1 = get_fake_score(result1)
        fake2 = get_fake_score(result2)

        fake_score = (fake1 + fake2) / 2
        real_score = 1 - fake_score

        if fake_score >= 0.65:
            verdict = "HIGH RISK - LIKELY FAKE / MANIPULATED"
        elif fake_score >= 0.45:
            verdict = "INCONCLUSIVE - MIXED SIGNALS"
        else:
            verdict = "LIKELY AUTHENTIC"

        return f"""
# Image Analysis Result

### Verdict: {verdict}

| Analysis | Confidence |
|---|---:|
| Fake / Manipulated | {fake_score * 100:.2f}% |
| Real / Authentic | {real_score * 100:.2f}% |

### Individual Model Scores

- Model 1 Fake Score: {fake1 * 100:.2f}%
- Model 2 Fake Score: {fake2 * 100:.2f}%

**Method:** Equal-weight ensemble of two pretrained models.
"""

    except Exception as e:
        return f"Image analysis error: {str(e)}"


# --------------------------------
# VIDEO DEEPFAKE DETECTION
# --------------------------------

def detect_video(video_path):

    if video_path is None:
        return "Please upload a video."

    try:
        load_models()

        cap = cv2.VideoCapture(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if total_frames <= 0:
            cap.release()
            return "Unable to read video."

        frame_indices = np.linspace(
            0,
            total_frames - 1,
            min(15, total_frames),
            dtype=int
        )

        fake_scores = []

        for index in frame_indices:

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            success, frame = cap.read()

            if not success:
                continue

            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            image = Image.fromarray(frame)

            image = prepare_image(image)

            result1 = image_detector_1(image)
            result2 = image_detector_2(image)

            fake1 = get_fake_score(result1)
            fake2 = get_fake_score(result2)

            average = (fake1 + fake2) / 2

            fake_scores.append(average)

        cap.release()

        if not fake_scores:
            return "No valid frames extracted."

        video_fake_score = float(np.median(fake_scores))
        real_score = 1 - video_fake_score

        if video_fake_score >= 0.65:
            verdict = "DEEPFAKE DETECTED"
        elif video_fake_score >= 0.45:
            verdict = "UNCERTAIN / LOW QUALITY"
        else:
            verdict = "LIKELY AUTHENTIC"

        return f"""
# Video Analysis Result

### Verdict: {verdict}

| Analysis | Confidence |
|---|---:|
| Fake / Manipulated | {video_fake_score * 100:.2f}% |
| Real / Authentic | {real_score * 100:.2f}% |

### Frame Analysis

- Total video frames: {total_frames}
- Frames analysed: {len(fake_scores)}
- Aggregation method: Median
- Detection method: Two-model image ensemble

"""

    except Exception as e:
        return f"Video analysis error: {str(e)}"


# --------------------------------
# TEXT MISINFORMATION DETECTION
# --------------------------------

def detect_text(text):

    if not text or len(text.strip()) < 15:
        return "Please enter at least 15 characters."

    try:
        load_models()

        result = text_detector(text.strip())

        if isinstance(result[0], list):
            result = result[0]

        prediction = result[0]

        label = prediction["label"]
        score = float(prediction["score"])
        label_lower = label.lower()

        is_fake = any(word in label_lower for word in
                      ["fake", "false", "misinformation", "unreliable"])

        is_real = any(word in label_lower for word in
                      ["real", "true", "genuine", "reliable", "credible"])

        if not (is_fake or is_real):
            return f"""
# Text Analysis Result

Model prediction: **{label}**

Model confidence: **{score * 100:.2f}%**

The model returned a label that could not be reliably mapped
to a credible/misinformation verdict. Please check its label mapping.
"""

        fake_score = score if is_fake else 1 - score
        real_score = 1 - fake_score

        if fake_score > 0.60:
            verdict = "POTENTIAL MISINFORMATION"
        elif fake_score > 0.40:
            verdict = "UNCERTAIN / MIXED SIGNALS"
        else:
            verdict = "LIKELY CREDIBLE"

        return f"""
# Misinformation Analysis Result

### Verdict: {verdict}

| Analysis | Confidence |
|---|---:|
| Misinformation | {fake_score * 100:.2f}% |
| Credible / Real | {real_score * 100:.2f}% |

### Model Information

- Model: BERT-based classifier
- Prediction label: {label}
- Model confidence: {score * 100:.2f}%
"""

    except Exception as e:
        return f"Text analysis error: {str(e)}"


# --------------------------------
# GRADIO WEB APPLICATION
# --------------------------------

with gr.Blocks(theme=gr.themes.Soft()) as app:

    gr.Markdown("""
    # 🛡️ VeriGuard AI
    ### Deepfake & Misinformation Detection System

    AI-powered platform for analysing images, videos and text.
    """)

    with gr.Tab("🖼️ Image Deepfake Detector"):

        image_input = gr.Image(
            type="pil",
            label="Upload Image"
        )

        image_button = gr.Button(
            "Analyze Image",
            variant="primary"
        )

        image_output = gr.Markdown()

        image_button.click(
            detect_image,
            inputs=image_input,
            outputs=image_output
        )

    with gr.Tab("🎥 Video Deepfake Detector"):

        video_input = gr.Video(
            sources=["upload"],
            label="Upload Video"
        )

        video_button = gr.Button(
            "Analyze Video",
            variant="primary"
        )

        video_output = gr.Markdown()

        video_button.click(
            detect_video,
            inputs=video_input,
            outputs=video_output
        )

    with gr.Tab("📰 Misinformation Detector"):

        text_input = gr.Textbox(
            lines=6,
            label="Enter News / Claim",
            placeholder="Paste news or a statement to analyse..."
        )

        text_button = gr.Button(
            "Analyze Text",
            variant="primary"
        )

        text_output = gr.Markdown()

        text_button.click(
            detect_text,
            inputs=text_input,
            outputs=text_output
        )

    gr.Markdown("""
    ---
    **VeriGuard AI | AI-Based Media Forensics**

    Note: Model confidence scores are screening indicators,
    not proof of authenticity or misinformation. Human verification
    is recommended.
    """)


# --------------------------------
# LAUNCH APPLICATION
# --------------------------------

if __name__ == "__main__":
    app.launch()
