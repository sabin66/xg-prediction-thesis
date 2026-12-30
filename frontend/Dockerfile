FROM python:3.11-slim

WORKDIR /usr/local/app

COPY requirements.txt ./

RUN pip install --no-cache-dir -r requirements.txt

COPY app.py about.py icon.png ./

COPY ball_selector ./ball_selector

COPY .streamlit ./.streamlit

EXPOSE 8501

CMD ["streamlit","run","app.py","--server.port","8501","--server.headless","true","--server.address","0.0.0.0"]
