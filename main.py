import os
import cv2
import numpy as np
import tensorflow as tf

from huggingface_hub import hf_hub_download
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- SETTINGS ----------------

HF_REPO_ID = "muhammad335/pneumonia-fyp-models"
HF_TOKEN = os.getenv("HF_TOKEN")

PREPROCESSING = {
    "densenet121": "none",
    "custom_cnn": "none",
}

PNEUMONIA_INDEX = 1

# ------------------------------------------


# Download models from Hugging Face
def download_model(filename):

    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=filename,
        token=HF_TOKEN
    )

    return model_path


# Download and load models during startup
print("Downloading models from Hugging Face...")

densenet_path = download_model("densenet121.keras")
custom_cnn_path = download_model("custom_cnn.keras")

print("Loading models...")

models = {
    "densenet121": tf.keras.models.load_model(densenet_path),
    "custom_cnn": tf.keras.models.load_model(custom_cnn_path),
}

print("Both models loaded successfully!")


def get_image_size(model):
    try:
        height, width = model.input_shape[1], model.input_shape[2]
        return (width, height)
    except Exception:
        return (224, 224)


def scale_image(image, mode):
    image = image.astype("float32")

    if mode == "divide255":
        return image / 255.0

    if mode == "densenet":
        return tf.keras.applications.densenet.preprocess_input(image)

    return image


def prepare_image(file_bytes, model, mode):

    data = np.frombuffer(file_bytes, np.uint8)

    image = cv2.imdecode(data, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("Could not read the image. Upload a JPG or PNG file.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, get_image_size(model))
    image = scale_image(image, mode)

    return np.expand_dims(image, 0)


def get_label(prediction):

    if prediction.shape[-1] == 1:
        is_pneumonia = float(prediction[0][0]) > 0.5

    else:
        is_pneumonia = int(np.argmax(prediction[0])) == PNEUMONIA_INDEX

    return "pneumonia" if is_pneumonia else "normal"


@app.get("/")
def home():
    return {"message": "Pneumonia API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = "densenet121"):

    try:
        if model_name not in models:
            return {
                "status": "failed",
                "error": "model_name must be densenet121 or custom_cnn"
            }

        model = models[model_name]

        file_bytes = await file.read()

        image = prepare_image(
            file_bytes,
            model,
            PREPROCESSING[model_name]
        )

        prediction = model.predict(image, verbose=0)

        print(model_name, "RAW PREDICTION:", prediction)

        return {
            "status": "successful",
            "prediction": get_label(prediction)
        }

    except Exception as error:

        return {
            "status": "failed",
            "error": str(error)
        }


@app.post("/debug")
async def debug(file: UploadFile = File(...), model_name: str = "densenet121"):

    if model_name not in models:
        return {"status": "failed", "error": "Invalid model_name"}

    model = models[model_name]

    file_bytes = await file.read()

    results = {}

    for mode in ["divide255", "densenet", "none"]:

        image = prepare_image(file_bytes, model, mode)

        results[mode] = model.predict(image, verbose=0).tolist()

    return results