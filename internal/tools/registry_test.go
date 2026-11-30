package tools

import (
	"context"
	"encoding/json"
	"math"
	"testing"

	"github.com/tmc/langchaingo/llms"

	"langchaingo-gemini-app/internal/rag"
)

func TestRegistry_DefinitionsAndSensitivity(t *testing.T) {
	reg := NewRegistry(rag.NewVectorStore(rag.NewLocalEmbedder(32)))
	defs := reg.Definitions()
	if len(defs) != 4 {
		t.Fatalf("len(defs)=%d, want 4", len(defs))
	}
	if reg.IsSensitive("get_service_metrics") {
		t.Fatal("get_service_metrics should not be sensitive")
	}
	if !reg.IsSensitive("save_action_plan") {
		t.Fatal("save_action_plan must be sensitive")
	}
}

func TestRegistry_ExecuteTools(t *testing.T) {
	ctx := context.Background()
	store := rag.NewVectorStore(rag.NewLocalEmbedder(64))
	_ = store.Index(ctx, []rag.Document{
		{ID: "doc-1", Title: "Checkout SLO", Content: "Checkout p99 target is 250ms"},
	})

	reg := NewRegistry(store)

	// 1. Evaluate arithmetic expression
	evalResp, err := reg.Execute(ctx, llms.ToolCall{
		ID: "tc-1",
		FunctionCall: &llms.FunctionCall{
			Name:      "evaluate_expression",
			Arguments: `{"expression":"(410 - 250) / 250 * 100"}`,
		},
	})
	if err != nil {
		t.Fatalf("evaluate_expression failed: %v", err)
	}
	var evalOut struct {
		Result float64 `json:"result"`
	}
	if err := json.Unmarshal([]byte(evalResp.Content), &evalOut); err != nil {
		t.Fatalf("unmarshal eval output: %v", err)
	}
	if math.Abs(evalOut.Result-64.0) > 1e-6 {
		t.Fatalf("got %v, want 64", evalOut.Result)
	}

	// 2. Save action plan
	saveResp, err := reg.Execute(ctx, llms.ToolCall{
		ID: "tc-2",
		FunctionCall: &llms.FunctionCall{
			Name:      "save_action_plan",
			Arguments: `{"service":"checkout","title":"Scale workers","priority":"P1","details":"Increase replicas"}`,
		},
	})
	if err != nil {
		t.Fatalf("save_action_plan failed: %v", err)
	}
	if len(reg.SavedPlans()) != 1 {
		t.Fatalf("SavedPlans=%d, want 1", len(reg.SavedPlans()))
	}
	if saveResp.Name != "save_action_plan" {
		t.Fatalf("resp.Name=%q, want save_action_plan", saveResp.Name)
	}
}

func TestRegistry_InvalidArgs(t *testing.T) {
	reg := NewRegistry(nil)
	resp, err := reg.Execute(context.Background(), llms.ToolCall{
		ID: "tc-bad",
		FunctionCall: &llms.FunctionCall{
			Name:      "evaluate_expression",
			Arguments: `{not-json}`,
		},
	})
	if err != nil {
		t.Fatalf("expected JSON error payload without fatal error, got err=%v", err)
	}
	if resp.Content == "" {
		t.Fatal("expected non-empty error JSON content")
	}
}
