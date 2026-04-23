FROM mirrors.tencent.com/yardenli/sglang:v0.5.10.post1-499-gbea4c895c-runtime-cu129-base

WORKDIR /sgl-workspace

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    LESSCHARSET=utf-8

# Install tools
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    wget curl git cmake lrzsz vim \
    openssh-server \
    tmux \
    htop \
    bwm-ng \
    sysstat \
    sshpass \
    ranger \
    cron \
    tree \
    zsh \
    sudo \
    iproute2 \
    iputils-ping \
    unzip \
    wget curl git cmake \
    pciutils \
    iotop \
    nvtop \
    psmisc && \
    mkdir -p /run/sshd

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    rdma-core infiniband-diags ibverbs-utils perftest

RUN pip install py-spy
RUN apt-get update && \
    apt-get install -y --no-install-recommends strace net-tools


COPY . /sgl-workspace/sglang

