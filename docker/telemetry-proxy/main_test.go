package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestAllowedEndpoints(t *testing.T) {
	for _, path := range []string{"/_ping", "/v1.47/containers/json", "/containers/123abc/logs", "/containers/name/stats", "/events"} {
		if !allowed(httptest.NewRequest(http.MethodGet, path, nil)) {
			t.Errorf("rejected %s", path)
		}
	}
	for _, path := range []string{"/containers/create", "/containers/123abc/archive", "/containers/123abc/export", "/containers/123abc/top", "/images/json", "/containers/%2e%2e/json"} {
		if allowed(httptest.NewRequest(http.MethodGet, path, nil)) {
			t.Errorf("allowed %s", path)
		}
	}
	if allowed(httptest.NewRequest(http.MethodPost, "/containers/abc/stop", nil)) {
		t.Fatal("allowed mutation")
	}
}

func TestRedact(t *testing.T) {
	v := map[string]any{"Command": "hidden", "Config": map[string]any{"Env": []string{"secret"}, "Image": "image"}}
	redactContainer(v)
	if _, ok := v["Command"]; ok {
		t.Fatal("command retained")
	}
	if _, ok := v["Config"].(map[string]any)["Env"]; ok {
		t.Fatal("environment retained")
	}
}
