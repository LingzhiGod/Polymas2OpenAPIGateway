FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY polymas_openai_gateway /app/polymas_openai_gateway

EXPOSE 8080

CMD ["uvicorn", "polymas_openai_gateway.main:app", "--host", "0.0.0.0", "--port", "8080"]
