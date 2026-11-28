FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app
RUN groupadd --gid 10001 restoration \
    && useradd --uid 10001 --gid restoration --create-home restoration \
    && mkdir data checkpoints results outputs \
    && chown -R restoration:restoration /app

COPY pyproject.toml ./
COPY src ./src
ARG INSTALL_EXTRAS=cifar,tracking
RUN pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 \
      --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[${INSTALL_EXTRAS}]"

COPY tests ./tests
USER restoration
CMD ["restore-train", "--help"]
