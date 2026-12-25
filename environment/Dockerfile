FROM nvidia/cuda:13.4.2-devel-ubuntu24.04

COPY versions.sh /environment/
COPY install/common.sh install/packages.sh /environment/install/
RUN /environment/install/packages.sh && rm -rf /var/lib/apt/lists/*

# Each external solver builds in its own layer so updating one commit leaves earlier cached layers intact.
ENV SOURCES=/tmp/dependencies
COPY install/onemkl.sh /environment/install/
RUN /environment/install/onemkl.sh && rm -rf /var/lib/apt/lists/*
COPY install/blasfeo.sh /environment/install/
RUN /environment/install/blasfeo.sh && rm -rf $SOURCES
COPY install/acados.sh /environment/install/
RUN /environment/install/acados.sh && rm -rf $SOURCES
COPY install/crocoddyl.sh /environment/install/
RUN /environment/install/crocoddyl.sh && rm -rf $SOURCES

ENV ACADOS_SOURCE_DIR=/opt/acados
WORKDIR /SpectralRiccati
