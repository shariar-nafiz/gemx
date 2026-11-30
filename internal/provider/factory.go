package provider

import (
	"context"
	"fmt"

	"github.com/tmc/langchaingo/embeddings"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/llms/anthropic"
	"github.com/tmc/langchaingo/llms/googleai"

	"langchaingo-gemini-app/internal/config"
	"langchaingo-gemini-app/internal/rag"
)

// ClientBundle groups an initialized LLM and its corresponding Embedder.
type ClientBundle struct {
	LLM          llms.Model
	Embedder     embeddings.Embedder
	Provider     config.Provider
	ModelName    string
	EmbedderName string
}

// NewClientBundle constructs the LLM and Embedder for the configured provider.
func NewClientBundle(ctx context.Context, cfg config.Config) (*ClientBundle, error) {
	modelName := cfg.Model
	if modelName == "" {
		modelName = config.DefaultModel(cfg.Provider)
	}

	switch cfg.Provider {
	case config.ProviderGemini:
		opts := []googleai.Option{
			googleai.WithAPIKey(cfg.APIKey),
			googleai.WithDefaultModel(modelName),
		}
		if cfg.EmbeddingModel != "" {
			opts = append(opts, googleai.WithDefaultEmbeddingModel(cfg.EmbeddingModel))
		}
		client, err := googleai.New(ctx, opts...)
		if err != nil {
			return nil, fmt.Errorf("init googleai client: %w", err)
		}
		embedder, err := embeddings.NewEmbedder(client)
		if err != nil {
			return nil, fmt.Errorf("init googleai embedder: %w", err)
		}
		embName := "googleai (default)"
		if cfg.EmbeddingModel != "" {
			embName = cfg.EmbeddingModel
		}
		return &ClientBundle{
			LLM:          newGeminiRESTModel(cfg.APIKey, modelName),
			Embedder:     embedder,
			Provider:     config.ProviderGemini,
			ModelName:    modelName,
			EmbedderName: embName,
		}, nil

	case config.ProviderAnthropic:
		client, err := anthropic.New(
			anthropic.WithToken(cfg.APIKey),
			anthropic.WithModel(modelName),
		)
		if err != nil {
			return nil, fmt.Errorf("init anthropic client: %w", err)
		}
		return &ClientBundle{
			LLM:          client,
			Embedder:     rag.NewLocalEmbedder(128),
			Provider:     config.ProviderAnthropic,
			ModelName:    modelName,
			EmbedderName: "local-hash-128d (fallback)",
		}, nil

	default:
		return nil, fmt.Errorf("unsupported provider: %q", cfg.Provider)
	}
}
