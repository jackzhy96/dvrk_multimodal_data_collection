# SurgSync (ICRA 2026) - tests, dataset check and pack/unpack round trip, CPU only.
#
# Build:  docker build -t surgsync:demo .
# Tests:  docker run --rm --init surgsync:demo
# Data:   D="docker run --rm --init -u $(id -u) -v $PWD/data:/data -v $PWD/out:/out"   (mkdir -p data out first)
#         $D surgsync:demo python docker/fetch_release.py /data online_data/episodes/tissue_manipulation/73/
#         (all small files, 155 MB, plus the videos of the episodes named; CC-BY-NC-4.0)
# Sync:   $D surgsync:demo python docker/check_sync.py /data
# Round:  $D surgsync:demo python docker/check_roundtrip.py /data online_data tissue_manipulation 73 /out/on
#         (for offline clips see --side1-link in the script)
#
# The depth and optical-flow networks (FoundationStereo, RAFT, flash-attn, CUDA)
# of env_setup/create_env.sh are left out: the parts used here do not need them.
FROM python:3.9-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# numpy and OpenCV as pinned upstream; the rest are the newest versions for Python 3.9.
RUN pip install --no-cache-dir \
    numpy==1.23.5 opencv-contrib-python-headless==4.5.3.56 \
    hydra-core==1.3.2 pandas==2.2.3 pyarrow==17.0.0 pydantic==2.10.6 \
    scipy==1.13.1 PyYAML==6.0.2 tqdm==4.67.1 pytest==8.3.4 requests==2.32.3

WORKDIR /opt/surgsync
COPY . .
RUN pip install --no-cache-dir -e . \
 && useradd --create-home --uid 1000 osrr
ENV PYTHONDONTWRITEBYTECODE=1 HOME=/tmp
USER osrr
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "-ra", "tests/surgsync"]
