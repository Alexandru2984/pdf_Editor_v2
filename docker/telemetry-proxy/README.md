# Docker telemetry interface

Build the standard-library Go proxy with `go build -trimpath -o docker-telemetry main.go`, then install it root-owned mode 0755 in `/usr/local/libexec/docker-telemetry`. Install the accompanying systemd unit and enable it before deploying Promtail. The socket directory is mounted read-only and the raw Docker socket is never mounted into Promtail. Only fixed read-only telemetry routes are exposed; mutating requests, archive/export endpoints and process arguments are prohibited.

The independently installed Dozzle service mounts `/run/docker-telemetry` read-only and sets `DOCKER_HOST=unix:///run/docker-telemetry/docker.sock`. Its existing loopback port 8899, restart policy and pinned image are retained. Portainer remains a separate intentional administrative tool.
