FROM python:3.11-slim

WORKDIR /usr/local/app

RUN apt-get update &&  apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt ./

RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir -r requirements.txt

COPY api ./api

COPY third_party/PnLCalib ./third_party/PnLCalib

EXPOSE 8000

CMD ["uvicorn","api.app.main:app","--host","0.0.0.0","--port","8000"]