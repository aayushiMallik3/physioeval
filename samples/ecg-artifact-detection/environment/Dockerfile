FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --break-system-packages --no-cache-dir \
        pandas==2.2.2 \
        numpy==1.26.4 \
        scipy==1.13.1 \
        wfdb==4.1.2

RUN mkdir -p /data /output /logs/verifier

COPY data/build_inputs.py /data/build_inputs.py

RUN python3 /data/build_inputs.py
