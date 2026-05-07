FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/inference_api.py ./src/
COPY models/ ./models/

EXPOSE 8000

CMD ["python", "src/inference_api.py"]
