FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY flowlens/ flowlens/

RUN pip install --no-cache-dir -e .

EXPOSE 7860 8000

ENTRYPOINT ["flowlens"]
CMD ["dashboard"]
