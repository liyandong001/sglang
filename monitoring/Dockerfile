FROM docker.io/grafana/grafana:13.0.1-ubuntu

USER root

ENV LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    LESSCHARSET=utf-8 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ca-certificates \
    prometheus \
    python3 \
    python3-flask \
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
    strace \
    net-tools \
    psmisc && \
    mkdir -p /run/sshd && \
    rm -rf /var/lib/apt/lists/*

RUN mkdir -p /prometheus \
    /grafana/provisioning/datasources \
    /grafana/provisioning/dashboards \
    /grafana/dashboards \
    /grafana/data \
    /grafana/log \
    /grafana/plugins

COPY prometheus.yml /prometheus/prometheus.yml
COPY grafana.ini /grafana/grafana.ini
COPY grafana/provisioning /grafana/provisioning
COPY grafana/dashboards /grafana/dashboards
COPY start.sh /usr/local/bin/start.sh
COPY mock_http_sd.py /prometheus/mock_http_sd.py

RUN chmod +x /usr/local/bin/start.sh /prometheus/mock_http_sd.py

ENTRYPOINT ["/usr/local/bin/start.sh"]


# docker build -f Dockerfile -t mirrors.tencent.com/yardenli/monitoring:test3 .
# docker run -it --security-opt seccomp=unconfined --network=host --entrypoint /bin/bash mirrors.tencent.com/yardenli/monitoring:test1
