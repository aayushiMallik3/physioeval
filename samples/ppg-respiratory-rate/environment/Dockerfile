FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir pandas numpy scipy

WORKDIR /workspace

COPY data/build_inputs.py /workspace/build_inputs.py

RUN python3 /workspace/build_inputs.py

RUN mkdir -p /output /logs/verifier
