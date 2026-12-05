FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 TASK_ID=2

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
        'numpy>=1.24,<2.0' \
        'pandas>=2.0' \
        'opencv-python-headless>=4.8' \
        'pydicom>=2.4' \
        'scikit-learn>=1.3' \
        'scipy>=1.11'

WORKDIR /app
COPY shared/              /app/shared/
COPY task2/checkpoints/   /app/checkpoints/
COPY task2/infer.py       /app/infer.py
COPY task2/entrypoint.sh  /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
