import json
from pathlib import Path
import tensorflow as tf
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from tensorflow import keras

# Пути к модели и списку классов
ROOT = Path(__file__).absolute().parent
MODEL_PATH = ROOT / "model.keras"
CLASSES_PATH = ROOT / "classes.json"
LABELS = {"keyboard": "Клавиатура", "monitor": "Монитор"}

# Проверка наличия обученной модели
if not MODEL_PATH.is_file() or not CLASSES_PATH.is_file():
    raise SystemExit("Сначала обучите модель через train.py.")

# Загрузка модели и классов
model = keras.models.load_model(MODEL_PATH, compile=False)
class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
_, height, width, _ = model.input_shape

# Создание FastAPI-приложения
app = FastAPI(title="Классификация: клавиатура или монитор")

# Главная страница с интерфейсом
@app.get("/")
def home():
    return FileResponse(ROOT / "template" / "index.html", media_type="text/html")

# Эндпоинт классификации загруженного фото
@app.post("/predict")
async def predict(request: Request):
    photo = await request.body()
    try:
        image = tf.io.decode_image(photo, channels=3, expand_animations=False)
    except tf.errors.InvalidArgumentError as error:
        raise HTTPException(400, "Выберите читаемый JPG или PNG.") from error

    image = tf.image.resize(image, (height, width), method="bilinear")
    batch = tf.expand_dims(image, axis=0)
    predictions = model.predict(batch, verbose=0)

    scores = predictions[0]
    predicted_class = int(scores.argmax())
    class_name = class_names[predicted_class]
    return {"class": class_name, "label": LABELS.get(class_name, class_name)}

# Запуск сервера
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)