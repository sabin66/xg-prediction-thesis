FROM python:3.11-slim

WORKDIR /usr/local/app

RUN apt-get update &&  apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt ./

RUN pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu torchvision==0.18.1

RUN pip install --no-cache-dir -r requirements.txt

COPY api ./api

COPY third_party/PnLCalib ./third_party/PnLCalib

EXPOSE 8000

# Weights are not baked into the image; fetch_models pulls them from S3
# when MODEL_S3_BUCKET is set (see api/fetch_models.py).
CMD ["sh","-c","python -m api.fetch_models && exec uvicorn api.app.main:app --host 0.0.0.0 --port 8000"]