from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------- SETTINGS (change these if results are wrong) ----------------
# How each model was trained. Options:
#   "divide255" -> pixels divided by 255 (rescale=1./255)
#   "densenet"  -> DenseNet preprocess_input
#   "none"      -> no scaling (model already scales inside)
PREPROCESSING = {
    "densenet121": "none",
    "custom_cnn": "none",
}

# Which output number means pneumonia (usually 1 if folders were NORMAL, PNEUMONIA)
PNEUMONIA_INDEX = 1
# ------------------------------------------------------------------------------

# Load both models ONE time when the server starts
MODEL_FOLDER = Path(__file__).parent / "models"
models = {
    "densenet121": tf.keras.models.load_model(MODEL_FOLDER / "densenet121.keras"),
    "custom_cnn": tf.keras.models.load_model(MODEL_FOLDER / "custom_cnn.keras"),
}


def get_image_size(model):
    # model.input_shape looks like (None, height, width, channels)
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
    return image  # "none"


def prepare_image(file_bytes, model, mode):
    data = np.frombuffer(file_bytes, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the image. Upload a JPG or PNG file.")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)   # OpenCV uses BGR, model needs RGB
    image = cv2.resize(image, get_image_size(model))
    image = scale_image(image, mode)
    return np.expand_dims(image, 0)                  # batch of 1


def get_label(prediction):
    if prediction.shape[-1] == 1:
        # 1 output (sigmoid): above 0.5 means pneumonia
        is_pneumonia = float(prediction[0][0]) > 0.5
    else:
        # 2 outputs (softmax): pick the biggest one
        is_pneumonia = int(np.argmax(prediction[0])) == PNEUMONIA_INDEX
    return "pneumonia" if is_pneumonia else "normal"


@app.get("/")
def home():
    return {"message": "Pneumonia API is running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), model_name: str = "densenet121"):
    try:
        if model_name not in models:
            return {"status": "failed", "error": "model_name must be densenet121 or custom_cnn"}

        model = models[model_name]
        file_bytes = await file.read()
        image = prepare_image(file_bytes, model, PREPROCESSING[model_name])

        prediction = model.predict(image, verbose=0)
        print(model_name, "RAW PREDICTION:", prediction)

        return {"status": "successful", "prediction": get_label(prediction)}
    except Exception as error:
        return {"status": "failed", "error": str(error)}


# Helper for finding the right preprocessing (not for the frontend)
@app.post("/debug")
async def debug(file: UploadFile = File(...), model_name: str = "densenet121"):
    model = models[model_name]
    file_bytes = await file.read()
    results = {}
    for mode in ["divide255", "densenet", "none"]:
        image = prepare_image(file_bytes, model, mode)
        results[mode] = model.predict(image, verbose=0).tolist()
    return results