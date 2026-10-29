# Supply an explicitly resolved base image, e.g. python@sha256:<verified digest>.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
RUN python -m pip install --no-cache-dir numpy==2.5.3 scipy==1.18.1
USER 65534:65534
WORKDIR /tmp
