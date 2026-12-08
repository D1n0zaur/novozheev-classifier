import json
from io import BytesIO
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

ROOT = Path(__file__).absolute().parent

# Загрузка ONNX-сессии и классов один раз при старте
session = ort.InferenceSession(
    str(ROOT / "model.onnx"),
    providers=["CPUExecutionProvider"],
)
input_meta = session.get_inputs()[0]
_, height, width, _ = input_meta.shape
class_names = json.loads((ROOT / "classes.json").read_text(encoding="utf-8"))

LABELS = {"keyboard": "Клавиатура", "monitor": "Монитор"}

app = FastAPI(title="Классификация: клавиатура или монитор")

# Функция предсказания
def predict_class(photo: bytes):
    with Image.open(BytesIO(photo)) as img:
        rgb = img.convert("RGB")
        resized = rgb.resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32)
    batch = np.expand_dims(pixels, axis=0)
    predictions = session.run(None, {input_meta.name: batch})[0]
    scores = predictions[0]
    predicted_class = int(scores.argmax())
    return class_names[predicted_class]

# Главная страница
@app.get("/")
def home():
    return FileResponse(ROOT / "template" / "index.html", media_type="text/html")

# Эндпоинт предсказания
@app.post("/predict")
async def predict(request: Request):
    photo = await request.body()
    try:
        class_name = predict_class(photo)
    except Exception:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.")
    return {"class": class_name, "label": LABELS.get(class_name, class_name)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=10000)