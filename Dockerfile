FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi==0.129.0 \
    "uvicorn[standard]==0.35.0" \
    "pydantic>=2.7.0,<3.0.0" \
    pandas==2.3.2 \
    numpy==2.2.6 \
    scikit-learn==1.7.2 \
    joblib==1.5.2 \
    xgboost==3.2.0

COPY src/ ./src/
COPY app/ ./app/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
