FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# System libraries for OpenCV and optional C++17 extension compilation
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY pixeltwin ./pixeltwin
COPY cpp ./cpp

# Install core runtime dependencies and package without pulling heavy optional DL weights
RUN pip install --no-cache-dir \
    numpy==2.3.0 \
    opencv-python==4.11.0.86 \
    Pillow==11.2.1 \
    scipy==1.15.3 \
    matplotlib==3.10.3 \
    tqdm==4.67.1 \
    pybind11==2.13.6 \
    && python cpp/build_ext.py \
    && pip install --no-cache-dir --no-deps -e .

ENTRYPOINT ["pixeltwin"]
CMD ["info"]
