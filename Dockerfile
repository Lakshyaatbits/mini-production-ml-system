FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY artifacts ./artifacts
EXPOSE 8000
HEALTHCHECK CMD python -c "import requests;requests.get('http://localhost:8000/health',timeout=2).raise_for_status()"
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
