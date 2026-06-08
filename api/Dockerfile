FROM python:3.10-slim

# Install system dependencies for OpenCV and health checks
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU versions of torch and torchvision to save space/time
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install FastAPI, OpenCV, Triton Client, and DeepSORT
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    websockets \
    python-multipart \
    opencv-python-headless \
    numpy \
    tritonclient[http] \
    deep-sort-realtime

# Copy application code
COPY . /app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
