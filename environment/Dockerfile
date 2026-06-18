# hash:sha256:dc2fba33efa5b14d16f534d79f69a51000cc734d08ea13798da0bce4fd79ed1b
# Code Ocean environment for the UCT artifact -- verified working base image.
# The pipeline is pure-Python and CPU-only (numpy / scipy / scikit-learn / networkx;
# pytest for the unit tests). No GPU, no external solver, no network access at run time.
# Versions below are the exact ones the paper's numbers were produced with
# (see code/requirements.lock).
FROM registry.codeocean.com/codeocean/py-r:python3.12.8-R4.4.2-JupyterLab4.3.5-RStudiorstudio-server-2024.12.1-563-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

RUN pip install -U --no-cache-dir \
    networkx==3.6.1 \
    numpy==2.4.6 \
    pytest==9.1.0 \
    scikit-learn==1.9.0 \
    scipy==1.17.1
