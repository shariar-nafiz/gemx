package config

import (
	"bytes"
	"strings"
	"testing"
)

func TestParseProvider(t *testing.T) {
	cases := []struct {
		in      string
		want    Provider
		wantErr bool
	}{
		{"1", ProviderGemini, false},
		{"gemini", ProviderGemini, false},
		{"googleai", ProviderGemini, false},
		{"2", ProviderAnthropic, false},
		{"anthropic", ProviderAnthropic, false},
		{"claude", ProviderAnthropic, false},
		{"unknown", "", true},
	}

	for _, tc := range cases {
		got, err := ParseProvider(tc.in)
		if (err != nil) != tc.wantErr {
			t.Fatalf("ParseProvider(%q) err=%v, wantErr=%v", tc.in, err, tc.wantErr)
		}
		if got != tc.want {
			t.Fatalf("ParseProvider(%q)=%q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestPromptProviderAndKey_Interactive(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	t.Setenv("GOOGLE_API_KEY", "")
	t.Setenv("ANTHROPIC_API_KEY", "")

	in := strings.NewReader("2\nsk-ant-test-12345\n")
	var out bytes.Buffer

	prov, key, err := PromptProviderAndKey(in, &out, nil, "")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if prov != ProviderAnthropic {
		t.Fatalf("provider=%q, want anthropic", prov)
	}
	if key != "sk-ant-test-12345" {
		t.Fatalf("key=%q, want sk-ant-test-12345", key)
	}
}

func TestPromptProviderAndKey_EnvFallback(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "gem-env-secret-9999")
	t.Setenv("ANTHROPIC_API_KEY", "")

	in := strings.NewReader("\n")
	var out bytes.Buffer

	prov, key, err := PromptProviderAndKey(in, &out, func() (string, error) {
		return "", nil
	}, ProviderGemini)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if prov != ProviderGemini {
		t.Fatalf("provider=%q, want gemini", prov)
	}
	if key != "gem-env-secret-9999" {
		t.Fatalf("key=%q, want gem-env-secret-9999", key)
	}
}

func TestPromptProviderAndKey_EmptyKeyErrors(t *testing.T) {
	t.Setenv("GEMINI_API_KEY", "")
	t.Setenv("GOOGLE_API_KEY", "")

	in := strings.NewReader("1\n\n")
	var out bytes.Buffer

	_, _, err := PromptProviderAndKey(in, &out, nil, "")
	if err == nil {
		t.Fatal("expected error for empty API key, got nil")
	}
}
