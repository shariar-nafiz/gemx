package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/memory"
	"github.com/tmc/langchaingo/prompts"

	"langchaingo-gemini-app/internal/tools"
)

const defaultSystemPrompt = `You are an expert SRE and Go systems assistant powered by LangChainGo.
You have access to tools for semantic knowledge-base search, live service metrics, deterministic arithmetic, and saving remediation action plans.
When asked to investigate or compute, call the relevant read-only tools first (you may call multiple tools in parallel and chain results into evaluate_expression).
Only call save_action_plan after you have gathered metrics and verified SLO gaps.
If a human operator denies a tool call and gives feedback, adapt your plan to respect their feedback.`

// SessionReport is the structured JSON summary extracted via llms.WithJSONMode.
type SessionReport struct {
	Summary      string   `json:"summary"`
	KeyFindings  []string `json:"key_findings"`
	ToolsInvoked []string `json:"tools_invoked"`
	ActionItems  []string `json:"action_items"`
}

// TurnResult summarizes a completed agent turn.
type TurnResult struct {
	Answer       string
	Steps        int
	ToolsInvoked []string
	StoppedEarly bool
}

// Session manages multi-turn conversation history, LangChainGo ConversationBuffer memory,
// tool-calling loops, human intervention, multimodal queries, and structured JSON reports.
type Session struct {
	llm          llms.Model
	registry     *tools.Registry
	mem          *memory.ConversationBuffer
	history      []llms.MessageContent
	intervenor   InterventionHandler
	toolsInvoked []string
	turns        int
}

// NewSession initializes a new multi-turn Session with system prompt and ConversationBuffer.
func NewSession(llm llms.Model, registry *tools.Registry, intervenor InterventionHandler) *Session {
	if intervenor == nil {
		intervenor = AutoApproveIntervenor{}
	}
	return &Session{
		llm:        llm,
		registry:   registry,
		mem:        memory.NewConversationBuffer(),
		intervenor: intervenor,
		history: []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, defaultSystemPrompt),
		},
	}
}

// SetModel swaps the underlying llms.Model (used when switching providers mid-session).
func (s *Session) SetModel(llm llms.Model) {
	s.llm = llm
}

// Turns returns the number of completed user turns.
func (s *Session) Turns() int {
	return s.turns
}

// Clear resets conversation history and ConversationBuffer memory while preserving the system prompt.
func (s *Session) Clear() {
	s.mem = memory.NewConversationBuffer()
	s.history = []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, defaultSystemPrompt),
	}
	s.toolsInvoked = nil
	s.turns = 0
}

// MemoryDump returns the formatted history stored in memory.ConversationBuffer.
func (s *Session) MemoryDump(ctx context.Context) (string, error) {
	vars, err := s.mem.LoadMemoryVariables(ctx, nil)
	if err != nil {
		return "", err
	}
	raw, ok := vars["history"]
	if !ok {
		return "", nil
	}
	return fmt.Sprint(raw), nil
}

// FormatPrompt renders a LangChainGo PromptTemplate with the provided variables.
func FormatPrompt(template string, vars map[string]any) (string, error) {
	keys := make([]string, 0, len(vars))
	for k := range vars {
		keys = append(keys, k)
	}
	pt := prompts.NewPromptTemplate(template, keys)
	return pt.Format(vars)
}

// RunTurn executes a multi-step tool-calling agent loop for userPrompt,
// applying looping human intervention on sensitive tools, streaming when possible,
// and saving the completed turn to memory.ConversationBuffer.
func (s *Session) RunTurn(
	ctx context.Context,
	userPrompt string,
	maxSteps int,
	streamOut io.Writer,
	statusOut io.Writer,
) (TurnResult, error) {
	if maxSteps <= 0 {
		maxSteps = 8
	}

	s.history = append(s.history, llms.TextParts(llms.ChatMessageTypeHuman, userPrompt))

	var result TurnResult
	toolDefs := s.registry.Definitions()

	for step := 1; step <= maxSteps; step++ {
		result.Steps = step

		var streamed strings.Builder
		opts := []llms.CallOption{
			llms.WithTools(toolDefs),
		}
		if streamOut != nil {
			opts = append(opts, llms.WithStreamingFunc(func(_ context.Context, chunk []byte) error {
				if len(chunk) == 0 {
					return nil
				}
				streamed.Write(chunk)
				_, wErr := streamOut.Write(chunk)
				return wErr
			}))
		}

		resp, err := s.llm.GenerateContent(ctx, s.history, opts...)
		if err != nil {
			if streamed.Len() > 0 && strings.Contains(err.Error(), "error in stream mode") {
				answer := streamed.String()
				s.history = append(s.history, llms.TextParts(llms.ChatMessageTypeAI, answer))
				result.Answer = answer
				if saveErr := s.saveMemoryTurn(ctx, userPrompt, answer); saveErr != nil {
					return result, saveErr
				}
				return result, nil
			}
			return result, fmt.Errorf("generate content (step %d): %w", step, err)
		}
		if len(resp.Choices) == 0 {
			return result, fmt.Errorf("empty model response at step %d", step)
		}

		choice := resp.Choices[0]

		// Record assistant message (text + any requested tool calls).
		assistantMsg := llms.MessageContent{Role: llms.ChatMessageTypeAI}
		if choice.Content != "" {
			assistantMsg.Parts = append(assistantMsg.Parts, llms.TextPart(choice.Content))
		}
		for _, tc := range choice.ToolCalls {
			assistantMsg.Parts = append(assistantMsg.Parts, tc)
		}
		s.history = append(s.history, assistantMsg)

		// No tool calls -> final answer for this turn.
		if len(choice.ToolCalls) == 0 {
			answer := choice.Content
			if answer == "" {
				answer = streamed.String()
			}
			if streamOut != nil && streamed.Len() == 0 && answer != "" {
				_, _ = io.WriteString(streamOut, answer)
			}
			result.Answer = answer
			if err := s.saveMemoryTurn(ctx, userPrompt, answer); err != nil {
				return result, err
			}
			return result, nil
		}

		if statusOut != nil {
			fmt.Fprintf(statusOut, "\n[Agent step %d] Executing %d tool call(s)...\n", step, len(choice.ToolCalls))
		}

		// Execute all tool calls requested in this step (supports parallel multi-call).
		for _, tc := range choice.ToolCalls {
			if tc.FunctionCall == nil {
				continue
			}
			toolName := tc.FunctionCall.Name
			result.ToolsInvoked = append(result.ToolsInvoked, toolName)
			s.toolsInvoked = append(s.toolsInvoked, toolName)

			if statusOut != nil {
				fmt.Fprintf(statusOut, "  -> %s(%s)\n", toolName, tc.FunctionCall.Arguments)
			}

			if s.registry.IsSensitive(toolName) {
				decision, err := s.intervenor.ApproveToolCall(ctx, tc)
				if err != nil {
					return result, fmt.Errorf("human intervention: %w", err)
				}
				switch decision.Action {
				case DecisionStop:
					result.StoppedEarly = true
					result.Answer = "Loop stopped by human operator."
					if err := s.saveMemoryTurn(ctx, userPrompt, result.Answer); err != nil {
						return result, err
					}
					return result, nil
				case DecisionDeny:
					denialPayload, _ := json.Marshal(map[string]any{
						"approved": false,
						"reason":   decision.Reason,
					})
					s.history = append(s.history, llms.MessageContent{
						Role: llms.ChatMessageTypeTool,
						Parts: []llms.ContentPart{
							llms.ToolCallResponse{
								ToolCallID: tc.ID,
								Name:       toolName,
								Content:    string(denialPayload),
							},
						},
					})
					continue
				case DecisionEdit:
					tc.FunctionCall.Arguments = decision.EditedArgs
				case DecisionApprove:
					// Proceed as requested.
				}
			}

			toolResp, execErr := s.registry.Execute(ctx, tc)
			if execErr != nil && statusOut != nil {
				fmt.Fprintf(statusOut, "  [warn] tool error: %v\n", execErr)
			}
			s.history = append(s.history, llms.MessageContent{
				Role:  llms.ChatMessageTypeTool,
				Parts: []llms.ContentPart{toolResp},
			})
		}
	}

	result.StoppedEarly = true
	result.Answer = fmt.Sprintf("Reached maximum tool-calling steps (%d) without a final text response.", maxSteps)
	return result, nil
}

func (s *Session) saveMemoryTurn(ctx context.Context, input, output string) error {
	s.turns++
	return s.mem.SaveContext(
		ctx,
		map[string]any{"input": input},
		map[string]any{"output": output},
	)
}

// StreamPrompt demonstrates real-time token streaming via llms.WithStreamingFunc
// and saves the turn to memory.ConversationBuffer. It recovers gracefully if the
// underlying googleai stream iterator hits a trailing JSON ']' EOF error after
// chunks have already been streamed.
func (s *Session) StreamPrompt(ctx context.Context, userPrompt string, streamOut io.Writer) (string, error) {
	s.history = append(s.history, llms.TextParts(llms.ChatMessageTypeHuman, userPrompt))

	var streamed strings.Builder
	resp, err := s.llm.GenerateContent(
		ctx,
		s.history,
		llms.WithStreamingFunc(func(_ context.Context, chunk []byte) error {
			if len(chunk) == 0 {
				return nil
			}
			streamed.Write(chunk)
			if streamOut != nil {
				_, wErr := streamOut.Write(chunk)
				return wErr
			}
			return nil
		}),
	)

	var answer string
	if err != nil {
		if streamed.Len() > 0 && strings.Contains(err.Error(), "error in stream mode") {
			answer = streamed.String()
		} else {
			return "", fmt.Errorf("stream prompt: %w", err)
		}
	} else if len(resp.Choices) > 0 {
		answer = resp.Choices[0].Content
		if answer == "" {
			answer = streamed.String()
		}
		if streamOut != nil && streamed.Len() == 0 && answer != "" {
			_, _ = io.WriteString(streamOut, answer)
		}
	}

	s.history = append(s.history, llms.TextParts(llms.ChatMessageTypeAI, answer))
	if saveErr := s.saveMemoryTurn(ctx, userPrompt, answer); saveErr != nil {
		return answer, saveErr
	}
	return answer, nil
}

// AnalyzeImage sends a multimodal prompt (BinaryPart + TextPart) to the active model.
func (s *Session) AnalyzeImage(ctx context.Context, prompt, mimeType string, data []byte) (string, error) {
	msg := llms.MessageContent{
		Role: llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{
			llms.BinaryPart(mimeType, data),
			llms.TextPart(prompt),
		},
	}
	resp, err := s.llm.GenerateContent(ctx, []llms.MessageContent{msg})
	if err != nil {
		return "", fmt.Errorf("multimodal generate content: %w", err)
	}
	if len(resp.Choices) == 0 {
		return "", fmt.Errorf("empty multimodal response")
	}
	return resp.Choices[0].Content, nil
}

// GenerateStructuredReport summarizes the conversation memory into a typed SessionReport
// using llms.WithJSONMode() and JSON fence stripping for cross-provider reliability.
func (s *Session) GenerateStructuredReport(ctx context.Context) (SessionReport, error) {
	memDump, err := s.MemoryDump(ctx)
	if err != nil {
		return SessionReport{}, fmt.Errorf("load memory: %w", err)
	}
	if strings.TrimSpace(memDump) == "" {
		memDump = "(no conversation turns recorded yet)"
	}

	promptText, err := FormatPrompt(
		`Summarize the following conversation and tool usage into a valid JSON object with exact keys:
"summary" (string), "key_findings" (array of strings), "tools_invoked" (array of strings), "action_items" (array of strings).
Return ONLY raw JSON without markdown fences.

Tools invoked so far: {{.tools}}
Conversation history:
{{.history}}`,
		map[string]any{
			"tools":   strings.Join(s.toolsInvoked, ", "),
			"history": memDump,
		},
	)
	if err != nil {
		return SessionReport{}, err
	}

	resp, err := s.llm.GenerateContent(
		ctx,
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, promptText)},
		llms.WithJSONMode(),
	)
	if err != nil {
		return SessionReport{}, fmt.Errorf("generate structured report: %w", err)
	}
	if len(resp.Choices) == 0 {
		return SessionReport{}, fmt.Errorf("empty report response")
	}

	cleaned := extractJSON(resp.Choices[0].Content)
	var report SessionReport
	if err := json.Unmarshal([]byte(cleaned), &report); err != nil {
		return SessionReport{}, fmt.Errorf("unmarshal SessionReport: %w (raw: %s)", err, resp.Choices[0].Content)
	}
	return report, nil
}

func extractJSON(raw string) string {
	s := strings.TrimSpace(raw)
	s = strings.TrimPrefix(s, "```json")
	s = strings.TrimPrefix(s, "```")
	s = strings.TrimSuffix(s, "```")
	return strings.TrimSpace(s)
}
