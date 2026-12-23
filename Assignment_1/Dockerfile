FROM quay.io/jupyter/scipy-notebook:latest

USER root
RUN mkdir -p /home/jovyan/bd-a1/data \
             /home/jovyan/bd-a1/notebook \
             /home/jovyan/bd-a1/output/figures \
    && chown -R jovyan:users /home/jovyan/bd-a1

USER jovyan
WORKDIR /home/jovyan/bd-a1

COPY --chown=jovyan:users requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=jovyan:users data/ ./data/
COPY --chown=jovyan:users notebook/ ./notebook/