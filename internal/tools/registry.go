package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/tmc/langchaingo/llms"

	"langchaingo-gemini-app/internal/rag"
)

// ActionPlan records an approved remediation or follow-up item.
type ActionPlan struct {
	ID        string    `json:"id"`
	Service   string    `json:"service"`
	Title     string    `json:"title"`
	Priority  string    `json:"priority"`
	Details   string    `json:"details"`
	CreatedAt time.Time `json:"created_at"`
}

// ToolMeta describes a registered tool and whether it requires human approval.
type ToolMeta struct {
	Definition llms.Tool
	Sensitive  bool
	Handler    func(ctx context.Context, rawArgs string) (string, error)
}

// Registry holds all tools exposed to the LLM and tracks saved action plans.
type Registry struct {
	mu          sync.RWMutex
	tools       map[string]ToolMeta
	order       []string
	store       *rag.VectorStore
	actionPlans []ActionPlan
}

// NewRegistry creates a Registry wired to the given VectorStore.
func NewRegistry(store *rag.VectorStore) *Registry {
	r := &Registry{
		tools: make(map[string]ToolMeta),
		store: store,
	}
	r.registerDefaults()
	return r
}

// Definitions returns the ordered slice of llms.Tool schemas for GenerateContent.
func (r *Registry) Definitions() []llms.Tool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	defs := make([]llms.Tool, 0, len(r.order))
	for _, name := range r.order {
		defs = append(defs, r.tools[name].Definition)
	}
	return defs
}

// IsSensitive reports whether the named tool requires human-in-the-loop approval.
func (r *Registry) IsSensitive(name string) bool {
	r.mu.RLock()
	defer r.mu.RUnlock()
	meta, ok := r.tools[name]
	return ok && meta.Sensitive
}

// SavedPlans returns a snapshot of all action plans saved during the session.
func (r *Registry) SavedPlans() []ActionPlan {
	r.mu.RLock()
	defer r.mu.RUnlock()
	out := make([]ActionPlan, len(r.actionPlans))
	copy(out, r.actionPlans)
	return out
}

// Execute runs the requested ToolCall and returns a ToolCallResponse.
func (r *Registry) Execute(ctx context.Context, call llms.ToolCall) (llms.ToolCallResponse, error) {
	if call.FunctionCall == nil {
		return llms.ToolCallResponse{}, fmt.Errorf("tool call missing function payload")
	}

	r.mu.RLock()
	meta, ok := r.tools[call.FunctionCall.Name]
	r.mu.RUnlock()
	if !ok {
		return llms.ToolCallResponse{
			ToolCallID: call.ID,
			Name:       call.FunctionCall.Name,
			Content:    fmt.Sprintf(`{"error": "unknown tool %q"}`, call.FunctionCall.Name),
		}, fmt.Errorf("unknown tool: %s", call.FunctionCall.Name)
	}

	result, err := meta.Handler(ctx, call.FunctionCall.Arguments)
	if err != nil {
		errPayload, _ := json.Marshal(map[string]string{"error": err.Error()})
		return llms.ToolCallResponse{
			ToolCallID: call.ID,
			Name:       call.FunctionCall.Name,
			Content:    string(errPayload),
		}, nil
	}

	return llms.ToolCallResponse{
		ToolCallID: call.ID,
		Name:       call.FunctionCall.Name,
		Content:    result,
	}, nil
}

func (r *Registry) register(name string, sensitive bool, def llms.Tool, handler func(context.Context, string) (string, error)) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.tools[name] = ToolMeta{
		Definition: def,
		Sensitive:  sensitive,
		Handler:    handler,
	}
	r.order = append(r.order, name)
}

func (r *Registry) registerDefaults() {
	r.register("search_knowledge_base", false, llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "search_knowledge_base",
			Description: "Search internal architecture, SLO, and LangChainGo documentation using semantic vector similarity.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{
						"type":        "string",
						"description": "Natural language search query",
					},
					"top_k": map[string]any{
						"type":        "integer",
						"description": "Maximum number of results to return (default 2)",
					},
				},
				"required": []string{"query"},
			},
		},
	}, r.handleSearchKB)

	r.register("get_service_metrics", false, llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "get_service_metrics",
			Description: "Fetch current runtime telemetry (p99_latency_ms, error_rate_pct, rps) for a backend service such as checkout, auth, or search.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"service": map[string]any{
						"type":        "string",
						"description": "Service name (e.g. checkout, auth, search)",
					},
				},
				"required": []string{"service"},
			},
		},
	}, r.handleGetMetrics)

	r.register("evaluate_expression", false, llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "evaluate_expression",
			Description: "Evaluate a mathematical arithmetic expression (+, -, *, /, parentheses) deterministically.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"expression": map[string]any{
						"type":        "string",
						"description": "Arithmetic expression, e.g. '(410 - 250) / 250 * 100'",
					},
				},
				"required": []string{"expression"},
			},
		},
	}, r.handleEvaluate)

	r.register("save_action_plan", true, llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "save_action_plan",
			Description: "Save a remediation or engineering action plan. Sensitive operation requiring human approval.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"service": map[string]any{
						"type":        "string",
						"description": "Target service name",
					},
					"title": map[string]any{
						"type":        "string",
						"description": "Short action plan title",
					},
					"priority": map[string]any{
						"type":        "string",
						"description": "Priority level: P0, P1, or P2",
					},
					"details": map[string]any{
						"type":        "string",
						"description": "Detailed remediation steps",
					},
				},
				"required": []string{"service", "title", "priority", "details"},
			},
		},
	}, r.handleSavePlan)
}

func (r *Registry) handleSearchKB(ctx context.Context, rawArgs string) (string, error) {
	var args struct {
		Query string `json:"query"`
		TopK  int    `json:"top_k"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if strings.TrimSpace(args.Query) == "" {
		return "", fmt.Errorf("query is required")
	}
	if r.store == nil {
		return "", fmt.Errorf("knowledge base is not initialized")
	}
	if args.TopK <= 0 {
		args.TopK = 2
	}
	results, err := r.store.Search(ctx, args.Query, args.TopK)
	if err != nil {
		return "", err
	}
	b, err := json.Marshal(results)
	if err != nil {
		return "", err
	}
	return string(b), nil
}

func (r *Registry) handleGetMetrics(_ context.Context, rawArgs string) (string, error) {
	var args struct {
		Service string `json:"service"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	svc := strings.ToLower(strings.TrimSpace(args.Service))
	if svc == "" {
		return "", fmt.Errorf("service is required")
	}

	metrics := map[string]map[string]any{
		"checkout": {
			"service":        "checkout",
			"p99_latency_ms": 410.0,
			"error_rate_pct": 1.25,
			"rps":            1850,
			"status":         "degraded",
		},
		"auth": {
			"service":        "auth",
			"p99_latency_ms": 48.0,
			"error_rate_pct": 0.05,
			"rps":            4200,
			"status":         "healthy",
		},
		"search": {
			"service":        "search",
			"p99_latency_ms": 195.0,
			"error_rate_pct": 0.30,
			"rps":            3100,
			"status":         "healthy",
		},
	}

	data, ok := metrics[svc]
	if !ok {
		return "", fmt.Errorf("no metrics found for service %q", args.Service)
	}
	b, _ := json.Marshal(data)
	return string(b), nil
}

func (r *Registry) handleEvaluate(_ context.Context, rawArgs string) (string, error) {
	var args struct {
		Expression string `json:"expression"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	val, err := evalExpr(args.Expression)
	if err != nil {
		return "", err
	}
	b, _ := json.Marshal(map[string]any{
		"expression": args.Expression,
		"result":     val,
	})
	return string(b), nil
}

func (r *Registry) handleSavePlan(_ context.Context, rawArgs string) (string, error) {
	var args struct {
		Service  string `json:"service"`
		Title    string `json:"title"`
		Priority string `json:"priority"`
		Details  string `json:"details"`
	}
	if err := json.Unmarshal([]byte(rawArgs), &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if strings.TrimSpace(args.Title) == "" {
		return "", fmt.Errorf("title is required")
	}

	r.mu.Lock()
	plan := ActionPlan{
		ID:        fmt.Sprintf("AP-%03d", len(r.actionPlans)+1),
		Service:   args.Service,
		Title:     args.Title,
		Priority:  args.Priority,
		Details:   args.Details,
		CreatedAt: time.Now().UTC(),
	}
	r.actionPlans = append(r.actionPlans, plan)
	r.mu.Unlock()

	b, _ := json.Marshal(map[string]any{
		"saved": true,
		"plan":  plan,
	})
	return string(b), nil
}

// evalExpr parses and evaluates basic arithmetic expressions (+, -, *, /, parentheses).
func evalExpr(expr string) (float64, error) {
	p := &exprParser{input: expr}
	val, err := p.parseExpr()
	if err != nil {
		return 0, err
	}
	p.skipSpaces()
	if p.pos < len(p.input) {
		return 0, fmt.Errorf("unexpected character %q at position %d", p.input[p.pos], p.pos)
	}
	return val, nil
}

type exprParser struct {
	input string
	pos   int
}

func (p *exprParser) skipSpaces() {
	for p.pos < len(p.input) && unicode.IsSpace(rune(p.input[p.pos])) {
		p.pos++
	}
}

func (p *exprParser) parseExpr() (float64, error) {
	left, err := p.parseTerm()
	if err != nil {
		return 0, err
	}
	for {
		p.skipSpaces()
		if p.pos >= len(p.input) {
			return left, nil
		}
		op := p.input[p.pos]
		if op != '+' && op != '-' {
			return left, nil
		}
		p.pos++
		right, err := p.parseTerm()
		if err != nil {
			return 0, err
		}
		if op == '+' {
			left += right
		} else {
			left -= right
		}
	}
}

func (p *exprParser) parseTerm() (float64, error) {
	left, err := p.parseFactor()
	if err != nil {
		return 0, err
	}
	for {
		p.skipSpaces()
		if p.pos >= len(p.input) {
			return left, nil
		}
		op := p.input[p.pos]
		if op != '*' && op != '/' {
			return left, nil
		}
		p.pos++
		right, err := p.parseFactor()
		if err != nil {
			return 0, err
		}
		if op == '*' {
			left *= right
		} else {
			if right == 0 {
				return 0, fmt.Errorf("division by zero")
			}
			left /= right
		}
	}
}

func (p *exprParser) parseFactor() (float64, error) {
	p.skipSpaces()
	if p.pos >= len(p.input) {
		return 0, fmt.Errorf("unexpected end of expression")
	}
	if p.input[p.pos] == '+' {
		p.pos++
		return p.parseFactor()
	}
	if p.input[p.pos] == '-' {
		p.pos++
		v, err := p.parseFactor()
		return -v, err
	}
	if p.input[p.pos] == '(' {
		p.pos++
		v, err := p.parseExpr()
		if err != nil {
			return 0, err
		}
		p.skipSpaces()
		if p.pos >= len(p.input) || p.input[p.pos] != ')' {
			return 0, fmt.Errorf("missing closing parenthesis")
		}
		p.pos++
		return v, nil
	}

	start := p.pos
	for p.pos < len(p.input) && (unicode.IsDigit(rune(p.input[p.pos])) || p.input[p.pos] == '.') {
		p.pos++
	}
	if start == p.pos {
		return 0, fmt.Errorf("expected number at position %d", p.pos)
	}
	return strconv.ParseFloat(p.input[start:p.pos], 64)
}
