# ORASP: exact assembly planners of the notebooks, checked against an independent planner. CPU only, no training.
#   docker build -t orasp:demo .
#   docker run --rm --init --network none orasp:demo            (demo, about 3 minutes)
#   docker run --rm --init --network none -v <out>:/out -e OUT_DIR=/out orasp:demo \
#       python docker/demo.py full                          (adds Hubble, 600 s limit)
#   docker run --rm --init --network none orasp:demo python docker/check_remarks.py      (checks behind our remarks)
FROM python:3.10.18-slim-bookworm
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==1.13.1+cpu numpy==1.23.4 networkx==2.8.8 matplotlib==3.6.2 pyvis==0.3.0 \
    && useradd -m -u 1001 demo
WORKDIR /opt/orasp
COPY helpers.py AssemblyPlanning-GEAP.ipynb AssemblyPlanning-DQN.ipynb LICENSE ./
COPY RESULTS/DQN/ RESULTS/DQN/
COPY docker/ docker/
ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
USER demo
CMD ["python", "docker/demo.py"]
