# Self-contained sandbox image (spec 10.5 docker option).
#   docker build -t redrob-sandbox .
#   docker run -p 7860:7860 redrob-sandbox     # then open http://localhost:7860
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV GRADIO_SERVER_NAME=0.0.0.0
ENV GRADIO_SERVER_PORT=7860
EXPOSE 7860
CMD ["python", "app.py"]
