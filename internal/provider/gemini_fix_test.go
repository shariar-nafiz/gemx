package provider

import (
	"context"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/tmc/langchaingo/llms"
)

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestGeminiRESTModel_SSEStreamAndToolCall(t *testing.T) {
	m := newGeminiRESTModel("test-key", "gemini-2.5-flash")
	m.baseURL = "https://mock.local"
	m.httpClient = &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if !strings.Contains(r.URL.Path, ":streamGenerateContent") || r.URL.Query().Get("alt") != "sse" {
				t.Fatalf("unexpected URL: %s", r.URL.String())
			}
			body := strings.Join([]string{
				`data: {"candidates":[{"content":{"parts":[{"text":"Checking "}]}}]}`,
				``,
				`data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"search_knowledge_base","args":{"query":"SRE"}}}]},"finishReason":"STOP"}]}`,
				``,
			}, "\n")
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"text/event-stream"}},
				Body:       io.NopCloser(strings.NewReader(body)),
			}, nil
		}),
	}

	var streamed strings.Builder
	resp, err := m.GenerateContent(
		context.Background(),
		[]llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "You are an SRE assistant."),
			llms.TextParts(llms.ChatMessageTypeHuman, "What is SRE?"),
		},
		llms.WithStreamingFunc(func(_ context.Context, chunk []byte) error {
			streamed.Write(chunk)
			return nil
		}),
	)
	if err != nil {
		t.Fatalf("GenerateContent failed: %v", err)
	}
	if streamed.String() != "Checking " {
		t.Fatalf("streamed=%q, want %q", streamed.String(), "Checking ")
	}
	if len(resp.Choices) != 1 || len(resp.Choices[0].ToolCalls) != 1 {
		t.Fatalf("expected 1 tool call, got %+v", resp.Choices)
	}
	if resp.Choices[0].ToolCalls[0].FunctionCall.Name != "search_knowledge_base" {
		t.Fatalf("tool=%q, want search_knowledge_base", resp.Choices[0].ToolCalls[0].FunctionCall.Name)
	}
}

func TestGeminiRESTModel_UnaryJSONMode(t *testing.T) {
	m := newGeminiRESTModel("test-key", "gemini-2.5-flash")
	m.baseURL = "https://mock.local"
	m.httpClient = &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if !strings.Contains(r.URL.Path, ":generateContent") {
				t.Fatalf("unexpected URL: %s", r.URL.String())
			}
			return &http.Response{
				StatusCode: http.StatusOK,
				Header:     http.Header{"Content-Type": []string{"application/json"}},
				Body:       io.NopCloser(strings.NewReader(`{"candidates":[{"content":{"parts":[{"text":"{\"ok\":true}"}]},"finishReason":"STOP"}]}`)),
			}, nil
		}),
	}

	resp, err := m.GenerateContent(
		context.Background(),
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "Return JSON")},
		llms.WithJSONMode(),
	)
	if err != nil {
		t.Fatalf("GenerateContent failed: %v", err)
	}
	if resp.Choices[0].Content != `{"ok":true}` {
		t.Fatalf("content=%q", resp.Choices[0].Content)
	}
}

func TestFormatGeminiHTTPError(t *testing.T) {
	err429 := formatGeminiHTTPError(429, []byte(`{"error":{"code":429,"message":"You exceeded your current quota"}}`))
	if !strings.Contains(err429.Error(), "rate limit / quota exceeded (429)") {
		t.Fatalf("unexpected 429 error: %v", err429)
	}

	err401 := formatGeminiHTTPError(401, []byte(`{"error":{"code":401,"message":"API key invalid"}}`))
	if !strings.Contains(err401.Error(), "authentication failed (401)") {
		t.Fatalf("unexpected 401 error: %v", err401)
	}
}
