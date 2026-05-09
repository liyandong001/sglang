FROM mirrors.tencent.com/yardenli/sglang:v0.5.11-175-ga286bef4f-runtime-cu129-base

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
    build-essential \
    bc \
    iftop \
    pciutils \
    iotop \
    nvtop \
    ffmpeg \
    psmisc && \
    mkdir -p /run/sshd

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    rdma-core infiniband-diags ibverbs-utils perftest \
    libibmad-dev libibumad-dev

RUN wget -O /usr/local/bin/ibtop https://github.com/JannikSt/ibtop/releases/latest/download/ibtop-linux-amd64 && \
    chmod +x /usr/local/bin/ibtop

RUN pip install py-spy
RUN apt-get update && \
    apt-get install -y --no-install-recommends strace net-tools
RUN pip install ray distro

COPY . /sgl-workspace/sglang

