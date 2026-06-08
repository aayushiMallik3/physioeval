FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --break-system-packages \
    pandas==2.2.2 \
    numpy==1.26.4 \
    scipy==1.13.1

RUN mkdir -p /data /output /logs/verifier

COPY data/build_inputs.py /build_inputs.py
RUN python3 /build_inputs.py

RUN python3 -c "import pandas as pd; df = pd.read_csv('/data/rr_intervals.csv'); print(f'RR data shape: {df.shape}')"
