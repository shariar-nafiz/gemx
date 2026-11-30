package provider

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/tmc/langchaingo/llms"
)

const geminiBaseURL = "https://generativelanguage.googleapis.com/v1beta/models"

// geminiRESTModel implements llms.Model using Gemini's v1beta REST API:
// - :streamGenerateContent?alt=sse for streaming (avoids gax ProtoJSONStream ']' bug)
// - :generateContent for unary calls
type geminiRESTModel struct {
	apiKey     string
	model      string
	baseURL    string
	httpClient *http.Client
}

func newGeminiRESTModel(apiKey, model string) *geminiRESTModel {
	return &geminiRESTModel{
		apiKey:     apiKey,
		model:      model,
		baseURL:    geminiBaseURL,
		httpClient: &http.Client{},
	}
}

func (g *geminiRESTModel) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return llms.GenerateFromSinglePrompt(ctx, g, prompt, options...)
}

func (g *geminiRESTModel) GenerateContent(
	ctx context.Context,
	messages []llms.MessageContent,
	options ...llms.CallOption,
) (*llms.ContentResponse, error) {
	opts := llms.CallOptions{
		Model: g.model,
	}
	for _, opt := range options {
		opt(&opts)
	}
	modelName := opts.Model
	if modelName == "" {
		modelName = g.model
	}

	reqBody, err := buildGeminiRequest(messages, &opts)
	if err != nil {
		return nil, err
	}
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return nil, fmt.Errorf("marshal gemini request: %w", err)
	}

	if opts.StreamingFunc != nil {
		return g.doStream(ctx, modelName, payload, opts.StreamingFunc)
	}
	return g.doUnary(ctx, modelName, payload)
}

func (g *geminiRESTModel) doUnary(ctx context.Context, modelName string, payload []byte) (*llms.ContentResponse, error) {
	endpoint := fmt.Sprintf("%s/%s:generateContent?key=%s", g.baseURL, modelName, g.apiKey)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := g.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, formatGeminiHTTPError(resp.StatusCode, body)
	}

	var apiResp geminiAPIResponse
	if err := json.Unmarshal(body, &apiResp); err != nil {
		return nil, fmt.Errorf("decode gemini response: %w", err)
	}
	return toContentResponse(&apiResp)
}

func (g *geminiRESTModel) doStream(
	ctx context.Context,
	modelName string,
	payload []byte,
	streamFn func(context.Context, []byte) error,
) (*llms.ContentResponse, error) {
	endpoint := fmt.Sprintf("%s/%s:streamGenerateContent?alt=sse&key=%s", g.baseURL, modelName, g.apiKey)
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(payload))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := g.httpClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(resp.Body)
		return nil, formatGeminiHTTPError(resp.StatusCode, body)
	}

	var fullText strings.Builder
	var toolCalls []llms.ToolCall
	var stopReason string

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)

	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			continue
		}

		var chunk geminiAPIResponse
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return nil, fmt.Errorf("decode gemini SSE chunk: %w", err)
		}
		if len(chunk.Candidates) == 0 {
			continue
		}
		cand := chunk.Candidates[0]
		if cand.FinishReason != "" {
			stopReason = cand.FinishReason
		}
		for _, part := range cand.Content.Parts {
			if part.Text != "" {
				fullText.WriteString(part.Text)
				if err := streamFn(ctx, []byte(part.Text)); err != nil {
					return nil, err
				}
			}
			if part.FunctionCall != nil {
				argsBytes, _ := json.Marshal(part.FunctionCall.Args)
				toolCalls = append(toolCalls, llms.ToolCall{
					ID:   part.FunctionCall.Name,
					Type: "function",
					FunctionCall: &llms.FunctionCall{
						Name:      part.FunctionCall.Name,
						Arguments: string(argsBytes),
					},
				})
			}
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, fmt.Errorf("read gemini SSE stream: %w", err)
	}

	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{
			{
				Content:    fullText.String(),
				StopReason: stopReason,
				ToolCalls:  toolCalls,
			},
		},
	}, nil
}

func formatGeminiHTTPError(statusCode int, body []byte) error {
	var parsed struct {
		Error struct {
			Code    int    `json:"code"`
			Message string `json:"message"`
			Status  string `json:"status"`
		} `json:"error"`
	}
	msg := strings.TrimSpace(string(body))
	if json.Unmarshal(body, &parsed) == nil && parsed.Error.Message != "" {
		msg = parsed.Error.Message
	}

	switch statusCode {
	case http.StatusTooManyRequests:
		return fmt.Errorf("rate limit / quota exceeded (429): please wait before retrying, or run /provider to switch to Anthropic")
	case http.StatusUnauthorized, http.StatusForbidden:
		return fmt.Errorf("authentication failed (%d): check your Gemini API key or run /provider to re-enter it", statusCode)
	case http.StatusNotFound:
		return fmt.Errorf("model not found (404): %s", firstLine(msg))
	default:
		return fmt.Errorf("Gemini API error (%d): %s", statusCode, firstLine(msg))
	}
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if idx := strings.IndexByte(s, '\n'); idx >= 0 {
		return strings.TrimSpace(s[:idx])
	}
	return s
}

// --- Gemini REST Wire Types ---

type geminiRequest struct {
	Contents          []geminiContent   `json:"contents"`
	SystemInstruction *geminiContent    `json:"systemInstruction,omitempty"`
	Tools             []geminiToolGroup `json:"tools,omitempty"`
	GenerationConfig  *geminiGenConfig  `json:"generationConfig,omitempty"`
}

type geminiGenConfig struct {
	Temperature      float64  `json:"temperature,omitempty"`
	TopP             float64  `json:"topP,omitempty"`
	TopK             int      `json:"topK,omitempty"`
	MaxOutputTokens  int      `json:"maxOutputTokens,omitempty"`
	StopSequences    []string `json:"stopSequences,omitempty"`
	ResponseMIMEType string   `json:"responseMimeType,omitempty"`
}

type geminiToolGroup struct {
	FunctionDeclarations []geminiFuncDecl `json:"functionDeclarations,omitempty"`
}

type geminiFuncDecl struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	Parameters  any    `json:"parameters,omitempty"`
}

type geminiContent struct {
	Role  string       `json:"role,omitempty"`
	Parts []geminiPart `json:"parts"`
}

type geminiPart struct {
	Text             string              `json:"text,omitempty"`
	InlineData       *geminiInlineData   `json:"inlineData,omitempty"`
	FunctionCall     *geminiFunctionCall `json:"functionCall,omitempty"`
	FunctionResponse *geminiFuncResponse `json:"functionResponse,omitempty"`
}

type geminiInlineData struct {
	MimeType string `json:"mimeType"`
	Data     string `json:"data"`
}

type geminiFunctionCall struct {
	Name string         `json:"name"`
	Args map[string]any `json:"args,omitempty"`
}

type geminiFuncResponse struct {
	Name     string         `json:"name"`
	Response map[string]any `json:"response"`
}

type geminiAPIResponse struct {
	Candidates []struct {
		Content      geminiContent `json:"content"`
		FinishReason string        `json:"finishReason"`
	} `json:"candidates"`
}

func buildGeminiRequest(messages []llms.MessageContent, opts *llms.CallOptions) (*geminiRequest, error) {
	req := &geminiRequest{}

	for _, mc := range messages {
		if mc.Role == llms.ChatMessageTypeSystem {
			var parts []geminiPart
			for _, p := range mc.Parts {
				if tp, ok := p.(llms.TextContent); ok {
					parts = append(parts, geminiPart{Text: tp.Text})
				}
			}
			if len(parts) > 0 {
				req.SystemInstruction = &geminiContent{Parts: parts}
			}
			continue
		}

		role := "user"
		switch mc.Role {
		case llms.ChatMessageTypeAI:
			role = "model"
		case llms.ChatMessageTypeHuman, llms.ChatMessageTypeTool:
			role = "user"
		}

		var parts []geminiPart
		for _, p := range mc.Parts {
			switch v := p.(type) {
			case llms.TextContent:
				if v.Text != "" {
					parts = append(parts, geminiPart{Text: v.Text})
				}
			case llms.BinaryContent:
				parts = append(parts, geminiPart{
					InlineData: &geminiInlineData{
						MimeType: v.MIMEType,
						Data:     base64.StdEncoding.EncodeToString(v.Data),
					},
				})
			case llms.ToolCall:
				if v.FunctionCall != nil {
					args := map[string]any{}
					if v.FunctionCall.Arguments != "" {
						_ = json.Unmarshal([]byte(v.FunctionCall.Arguments), &args)
					}
					parts = append(parts, geminiPart{
						FunctionCall: &geminiFunctionCall{
							Name: v.FunctionCall.Name,
							Args: args,
						},
					})
				}
			case llms.ToolCallResponse:
				respMap := map[string]any{"result": v.Content}
				var parsed map[string]any
				if err := json.Unmarshal([]byte(v.Content), &parsed); err == nil {
					respMap = parsed
				}
				parts = append(parts, geminiPart{
					FunctionResponse: &geminiFuncResponse{
						Name:     v.Name,
						Response: respMap,
					},
				})
			}
		}

		if len(parts) > 0 {
			req.Contents = append(req.Contents, geminiContent{
				Role:  role,
				Parts: parts,
			})
		}
	}

	if len(opts.Tools) > 0 {
		var decls []geminiFuncDecl
		for _, t := range opts.Tools {
			if t.Function == nil {
				continue
			}
			decls = append(decls, geminiFuncDecl{
				Name:        t.Function.Name,
				Description: t.Function.Description,
				Parameters:  t.Function.Parameters,
			})
		}
		if len(decls) > 0 {
			req.Tools = []geminiToolGroup{{FunctionDeclarations: decls}}
		}
	}

	if opts.JSONMode || opts.Temperature > 0 || opts.MaxTokens > 0 || opts.TopP > 0 || opts.TopK > 0 || len(opts.StopWords) > 0 {
		gc := &geminiGenConfig{
			Temperature:     opts.Temperature,
			TopP:            opts.TopP,
			TopK:            opts.TopK,
			MaxOutputTokens: opts.MaxTokens,
			StopSequences:   opts.StopWords,
		}
		if opts.JSONMode {
			gc.ResponseMIMEType = "application/json"
		}
		req.GenerationConfig = gc
	}

	return req, nil
}

func toContentResponse(apiResp *geminiAPIResponse) (*llms.ContentResponse, error) {
	if len(apiResp.Candidates) == 0 {
		return nil, fmt.Errorf("gemini returned no candidates")
	}
	choices := make([]*llms.ContentChoice, 0, len(apiResp.Candidates))
	for _, cand := range apiResp.Candidates {
		var text strings.Builder
		var toolCalls []llms.ToolCall
		for _, part := range cand.Content.Parts {
			if part.Text != "" {
				text.WriteString(part.Text)
			}
			if part.FunctionCall != nil {
				argsBytes, _ := json.Marshal(part.FunctionCall.Args)
				toolCalls = append(toolCalls, llms.ToolCall{
					ID:   part.FunctionCall.Name,
					Type: "function",
					FunctionCall: &llms.FunctionCall{
						Name:      part.FunctionCall.Name,
						Arguments: string(argsBytes),
					},
				})
			}
		}
		choices = append(choices, &llms.ContentChoice{
			Content:    text.String(),
			StopReason: cand.FinishReason,
			ToolCalls:  toolCalls,
		})
	}
	return &llms.ContentResponse{Choices: choices}, nil
}
