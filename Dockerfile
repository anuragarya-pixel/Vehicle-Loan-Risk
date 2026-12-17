FROM python:3.12-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY app.py risk.py api.py case_report.py ./
COPY models/ models/
COPY reports/ reports/
COPY .streamlit/config.toml .streamlit/config.toml
RUN useradd -m dashboard
USER dashboard
EXPOSE 8501
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.headless=true"]
