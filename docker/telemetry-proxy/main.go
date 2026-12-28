// Expose only Docker telemetry over a private Unix socket.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"os"
	"regexp"
	"strings"
	"time"
)

var (
	versionPrefix = regexp.MustCompile(`^/v[0-9]+\.[0-9]+`)
	containerRead = regexp.MustCompile(`^/containers/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/(logs|stats|json)$`)
	networkRead   = regexp.MustCompile(`^/networks/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$`)
)

func apiPath(path string) string { return versionPrefix.ReplaceAllString(path, "") }

func allowed(r *http.Request) bool {
	if (r.Method != http.MethodGet && r.Method != http.MethodHead) ||
		r.URL.RawPath != "" || strings.Contains(r.URL.Path, "..") || r.Header.Get("Upgrade") != "" {
		return false
	}
	switch apiPath(r.URL.Path) {
	case "/_ping", "/version", "/info", "/events", "/containers/json", "/networks":
		return true
	}
	return containerRead.MatchString(apiPath(r.URL.Path)) || networkRead.MatchString(apiPath(r.URL.Path))
}

func safeLabels(value any) map[string]any {
	result := map[string]any{}
	if labels, ok := value.(map[string]any); ok {
		for key, val := range labels {
			if strings.HasPrefix(key, "com.docker.compose.") || strings.HasPrefix(key, "org.opencontainers.image.") || strings.HasPrefix(key, "dozzle.") {
				result[key] = val
			}
		}
	}
	return result
}

func redactContainer(value map[string]any) {
	for _, key := range []string{"Command", "Args", "Path", "Mounts", "LogPath"} {
		delete(value, key)
	}
	if labels, ok := value["Labels"]; ok {
		value["Labels"] = safeLabels(labels)
	}
	if config, ok := value["Config"].(map[string]any); ok {
		filtered := map[string]any{}
		for _, k := range []string{"Image", "Hostname", "Tty", "OpenStdin", "ExposedPorts"} {
			if v, ok := config[k]; ok {
				filtered[k] = v
			}
		}
		filtered["Labels"] = safeLabels(config["Labels"])
		value["Config"] = filtered
	}
	if host, ok := value["HostConfig"].(map[string]any); ok {
		filtered := map[string]any{}
		for _, k := range []string{"Memory", "NanoCpus", "CpuQuota", "CpuPeriod", "RestartPolicy", "NetworkMode", "ReadonlyRootfs", "PortBindings"} {
			if v, ok := host[k]; ok {
				filtered[k] = v
			}
		}
		value["HostConfig"] = filtered
	}
	if state, ok := value["State"].(map[string]any); ok {
		if health, ok := state["Health"].(map[string]any); ok {
			delete(health, "Log")
		}
	}
}

func redactResponse(res *http.Response) error {
	path := apiPath(res.Request.URL.Path)
	if res.StatusCode != 200 || res.Request.Method != http.MethodGet ||
		(path != "/containers/json" && !(containerRead.MatchString(path) && strings.HasSuffix(path, "/json"))) {
		return nil
	}
	const limit = 16 << 20
	data, err := io.ReadAll(io.LimitReader(res.Body, limit+1))
	_ = res.Body.Close()
	if err != nil || len(data) > limit {
		return errors.New("telemetry response too large")
	}
	var value any
	if err := json.Unmarshal(data, &value); err != nil {
		return err
	}
	switch v := value.(type) {
	case map[string]any:
		redactContainer(v)
	case []any:
		for _, item := range v {
			if m, ok := item.(map[string]any); ok {
				redactContainer(m)
			}
		}
	default:
		return errors.New("unexpected container data")
	}
	data, err = json.Marshal(value)
	if err != nil {
		return err
	}
	res.Body = io.NopCloser(bytes.NewReader(data))
	res.ContentLength = int64(len(data))
	res.Header.Del("Content-Length")
	res.Header.Del("Content-Encoding")
	return nil
}

func main() {
	const path = "/run/docker-telemetry/docker.sock"
	if info, err := os.Lstat(path); err == nil {
		if info.Mode()&os.ModeSocket == 0 {
			log.Fatal("unexpected socket path")
		}
		if err := os.Remove(path); err != nil {
			log.Fatal(err)
		}
	} else if !os.IsNotExist(err) {
		log.Fatal(err)
	}
	listener, err := net.Listen("unix", path)
	if err != nil {
		log.Fatal(err)
	}
	defer listener.Close()
	if err := os.Chmod(path, 0600); err != nil {
		log.Fatal(err)
	}
	proxy := &httputil.ReverseProxy{
		Rewrite: func(req *httputil.ProxyRequest) {
			req.Out.URL.Scheme = "http"
			req.Out.URL.Host = "docker"
			req.Out.Host = "docker"
			req.Out.Header.Del("Authorization")
			req.Out.Header.Del("Cookie")
			req.Out.Header.Set("Accept-Encoding", "identity")
			if apiPath(req.Out.URL.Path) == "/events" {
				// Exec events can carry raw command arguments.
				q := req.Out.URL.Query()
				q.Set("filters", `{"type":["container"],"event":["create","start","stop","die","destroy","rename","pause","unpause","health_status"]}`)
				req.Out.URL.RawQuery = q.Encode()
			}
		},
		Transport: &http.Transport{DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return (&net.Dialer{Timeout: 5 * time.Second}).DialContext(ctx, "unix", "/run/docker.sock")
		}, ResponseHeaderTimeout: 30 * time.Second, MaxIdleConnsPerHost: 16, IdleConnTimeout: 60 * time.Second, DisableCompression: true},
		ModifyResponse: redactResponse,
		FlushInterval:  -1,
	}
	server := &http.Server{ReadHeaderTimeout: 5 * time.Second, MaxHeaderBytes: 8192, IdleTimeout: 60 * time.Second,
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !allowed(r) {
				http.Error(w, "telemetry endpoint prohibited", http.StatusForbidden)
				return
			}
			proxy.ServeHTTP(w, r)
		})}
	log.Fatal(server.Serve(listener))
}
