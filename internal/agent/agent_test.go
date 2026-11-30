package agent

import (
	"bytes"
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/langchaingo/llms"

	"langchaingo-gemini-app/internal/rag"
	"langchaingo-gemini-app/internal/tools"
)

type scriptedModel struct {
	responses []*llms.ContentResponse
	idx       int
}

func (m *scriptedModel) GenerateContent(_ context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	resp := m.responses[m.idx]
	m.idx++
	return resp, nil
}

func (m *scriptedModel) Call(_ context.Context, _ string, _ ...llms.CallOption) (string, error) {
	return "", nil
}

func TestSession_MultiCallChainingAndHITLDenyRecovery(t *testing.T) {
	ctx := context.Background()
	store := rag.NewVectorStore(rag.NewLocalEmbedder(64))
	_ = store.Index(ctx, []rag.Document{
		{ID: "slo-checkout", Title: "Checkout SLO", Content: "Checkout p99 target is 250ms"},
	})
	reg := tools.NewRegistry(store)

	// Scripted model:
	// Step 1: Parallel multi-call (search_knowledge_base + get_service_metrics)
	// Step 2: Sequential chain into evaluate_expression
	// Step 3: Sensitive call save_action_plan (will be DENIED by human with feedback)
	// Step 4: Re-tries save_action_plan with adjusted priority (APPROVED by human)
	// Step 5: Final text answer
	mock := &scriptedModel{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{
					{ID: "c1", Type: "function", FunctionCall: &llms.FunctionCall{
						Name: "search_knowledge_base", Arguments: `{"query":"checkout SLO","top_k":1}`,
					}},
					{ID: "c2", Type: "function", FunctionCall: &llms.FunctionCall{
						Name: "get_service_metrics", Arguments: `{"service":"checkout"}`,
					}},
				},
			}}},
			{Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{
					{ID: "c3", Type: "function", FunctionCall: &llms.FunctionCall{
						Name: "evaluate_expression", Arguments: `{"expression":"(410 - 250) / 250 * 100"}`,
					}},
				},
			}}},
			{Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{
					{ID: "c4", Type: "function", FunctionCall: &llms.FunctionCall{
						Name: "save_action_plan", Arguments: `{"service":"checkout","title":"Scale DB","priority":"P0","details":"Double pool"}`,
					}},
				},
			}}},
			{Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{
					{ID: "c5", Type: "function", FunctionCall: &llms.FunctionCall{
						Name: "save_action_plan", Arguments: `{"service":"checkout","title":"Scale DB","priority":"P1","details":"Increase pool to 50"}`,
					}},
				},
			}}},
			{Choices: []*llms.ContentChoice{{
				Content: "Checkout latency is 64% over SLO. Saved P1 action plan after operator review.",
			}}},
		},
	}

	// Simulate human operator: first deny with feedback, then approve.
	hitlInput := strings.NewReader("d\nUse P1 instead of P0\na\n")
	var hitlOut bytes.Buffer
	intervenor := NewTerminalIntervenor(hitlInput, &hitlOut)

	sess := NewSession(mock, reg, intervenor)

	var streamBuf, statusBuf bytes.Buffer
	res, err := sess.RunTurn(ctx, "Check checkout SLO and save a plan", 8, &streamBuf, &statusBuf)
	if err != nil {
		t.Fatalf("RunTurn failed: %v", err)
	}
	if res.Steps != 5 {
		t.Fatalf("Steps=%d, want 5", res.Steps)
	}
	if len(reg.SavedPlans()) != 1 || reg.SavedPlans()[0].Priority != "P1" {
		t.Fatalf("expected 1 P1 saved plan, got %+v", reg.SavedPlans())
	}
	if sess.Turns() != 1 {
		t.Fatalf("Turns=%d, want 1", sess.Turns())
	}

	memDump, err := sess.MemoryDump(ctx)
	if err != nil {
		t.Fatalf("MemoryDump failed: %v", err)
	}
	if !strings.Contains(memDump, "Check checkout SLO") || !strings.Contains(memDump, "64% over SLO") {
		t.Fatalf("unexpected MemoryDump: %s", memDump)
	}
}

func TestSession_GenerateStructuredReport(t *testing.T) {
	mock := &scriptedModel{
		responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{
				Content: "```json\n{\"summary\":\"All good\",\"key_findings\":[\"Latency high\"],\"tools_invoked\":[\"get_service_metrics\"],\"action_items\":[\"Scale\"]}\n```",
			}}},
		},
	}
	sess := NewSession(mock, tools.NewRegistry(nil), AutoApproveIntervenor{})
	report, err := sess.GenerateStructuredReport(context.Background())
	if err != nil {
		t.Fatalf("GenerateStructuredReport failed: %v", err)
	}
	if report.Summary != "All good" || len(report.KeyFindings) != 1 || len(report.ActionItems) != 1 {
		t.Fatalf("unexpected report: %+v", report)
	}
}

type streamErrorModel struct {
	chunks []string
	err    error
}

func (m *streamErrorModel) GenerateContent(ctx context.Context, _ []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	var callOpts llms.CallOptions
	for _, o := range opts {
		o(&callOpts)
	}
	if callOpts.StreamingFunc != nil {
		for _, c := range m.chunks {
			_ = callOpts.StreamingFunc(ctx, []byte(c))
		}
	}
	return nil, m.err
}

func (m *streamErrorModel) Call(_ context.Context, _ string, _ ...llms.CallOption) (string, error) {
	return "", nil
}

func TestSession_StreamPrompt_RecoversFromStreamEOFError(t *testing.T) {
	mock := &streamErrorModel{
		chunks: []string{"Hello ", "from Gemini!"},
		err:    fmt.Errorf("error in stream mode: invalid character ']' looking for beginning of value"),
	}
	sess := NewSession(mock, tools.NewRegistry(nil), AutoApproveIntervenor{})

	var out bytes.Buffer
	ans, err := sess.StreamPrompt(context.Background(), "Hi", &out)
	if err != nil {
		t.Fatalf("expected graceful recovery, got err=%v", err)
	}
	if ans != "Hello from Gemini!" || out.String() != "Hello from Gemini!" {
		t.Fatalf("unexpected streamed output: ans=%q out=%q", ans, out.String())
	}
	if sess.Turns() != 1 {
		t.Fatalf("Turns=%d, want 1", sess.Turns())
	}
}
