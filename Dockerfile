FROM python:3.12-slim-bookworm
WORKDIR /service
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 EVIDENTLY_DISABLE_TELEMETRY=1
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY app app
COPY data/reference.csv data/reference.csv
COPY model/taxi_model.pkl model/taxi_model.pkl
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
