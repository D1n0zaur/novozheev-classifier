import json
from pathlib import Path
from tensorflow import keras
from tensorflow.keras import layers

# Настройки проекта и гиперпараметры обучения
project_dir = Path(__file__).absolute().parent
data_dir = project_dir / "dataset"
image_size = (96, 96)
batch_size = 16
epochs = 30  # увеличили с 10 до 30
keras.utils.set_random_seed(42)

# Загрузка обучающей выборки из папок dataset/train
train_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "train"),
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
)
class_names = train_ds.class_names
print(f"Классы: {class_names}")
if len(class_names) < 2:
    raise SystemExit("В dataset/train нужны как минимум две папки классов.")

# Загрузка валидационной выборки с тем же порядком классов
val_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "val"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    seed=42,
    shuffle=False,
)

# Аугментация данных для увеличения разнообразия
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
])

train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

# Архитектура CNN (возвращаем более сложную модель)
model = keras.Sequential([
    keras.Input(shape=(*image_size, 3)),
    layers.Rescaling(1 / 255),
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(len(class_names), activation="softmax"),
])

# Компиляция и обучение модели
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
history = model.fit(train_ds, validation_data=val_ds, epochs=epochs)

# Вывод метрик для отчёта
print(f"\nФинальный loss: {history.history['loss'][-1]:.4f}")
print(f"Финальный val_loss: {history.history['val_loss'][-1]:.4f}")

# Сохранение обученной модели и списка классов
model.save(project_dir / "model.keras")
(project_dir / "classes.json").write_text(
    json.dumps(class_names, ensure_ascii=False), encoding="utf-8"
)
print("Модель сохранена в model.keras, классы — в classes.json.")

# Экспорт в ONNX для лёгкого деплоя
model.export(project_dir / "model.onnx", format="onnx")
print("Модель экспортирована в model.onnx.")

# Оценка точности на тестовой выборке
test_ds = keras.utils.image_dataset_from_directory(
    str(data_dir / "test"),
    class_names=class_names,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False,
)
metrics = model.evaluate(test_ds, return_dict=True, verbose=0)
print(f"\nТестовая accuracy: {metrics['accuracy']:.1%}")