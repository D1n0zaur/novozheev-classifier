FROM python:3.11-slim

WORKDIR /app

COPY requirements_onnx.txt .
RUN pip install --no-cache-dir -r requirements_onnx.txt

COPY model.onnx classes.json ./
COPY template ./template
COPY app_onnx.py .

EXPOSE 10000

CMD ["sh", "-c", "uvicorn app_onnx:app --host 0.0.0.0 --port ${PORT:-10000}"]