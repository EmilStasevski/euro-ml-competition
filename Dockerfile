# One image with R 4.6.2 and Python 3.13 that reruns the whole analysis.
#   docker build -t euro-ml .
#   docker run --rm -v "$PWD":/app euro-ml          # results land in figures/, tables/ and the notebooks
FROM rocker/r-ver:4.6.2

# R packages for data-engineering/export_team_ages.R (versions as in the report)
RUN R -q -e 'install.packages("remotes")' && \
    R -q -e 'remotes::install_version("dplyr", "1.2.1"); remotes::install_version("stringr", "1.6.0"); remotes::install_version("readr", "2.2.0"); remotes::install_version("tidyr", "1.3.2")'

# uv + Python 3.13 with the exact package versions from uv.lock
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    OMP_NUM_THREADS=4 \
    MPLBACKEND=Agg
WORKDIR /app
COPY pyproject.toml uv.lock ./
# nvidia-nccl (xgboost GPU, ~300 MB) is not needed for CPU training
RUN UV_HTTP_TIMEOUT=300 uv sync --frozen --python 3.13 --no-install-package nvidia-nccl-cu13 && \
    /opt/venv/bin/python -m ipykernel install --name python3 --sys-prefix

COPY . .
CMD ["bash", "run_all.sh"]
