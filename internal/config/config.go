package config

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
)

// Provider identifies the supported LLM backend.
type Provider string

const (
	ProviderGemini    Provider = "gemini"
	ProviderAnthropic Provider = "anthropic"

	DefaultGeminiModel    = "gemini-2.5-flash"
	DefaultAnthropicModel = "claude-sonnet-4-20250514"
	DefaultMaxSteps       = 8
)

// Config holds runtime configuration for the terminal application.
type Config struct {
	Provider       Provider
	APIKey         string
	Model          string
	EmbeddingModel string
	MaxSteps       int
	AutoApprove    bool
}

// ParseProvider normalizes user input into a supported Provider.
func ParseProvider(raw string) (Provider, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "1", "gemini", "google", "googleai":
		return ProviderGemini, nil
	case "2", "anthropic", "claude":
		return ProviderAnthropic, nil
	default:
		return "", fmt.Errorf("unsupported provider %q (choose gemini or anthropic)", raw)
	}
}

// EnvAPIKey returns the environment API key for the given provider, if set.
func EnvAPIKey(p Provider) string {
	switch p {
	case ProviderGemini:
		if v := strings.TrimSpace(os.Getenv("GEMINI_API_KEY")); v != "" {
			return v
		}
		return strings.TrimSpace(os.Getenv("GOOGLE_API_KEY"))
	case ProviderAnthropic:
		return strings.TrimSpace(os.Getenv("ANTHROPIC_API_KEY"))
	default:
		return ""
	}
}

// DefaultModel returns the default model name for the given provider.
func DefaultModel(p Provider) string {
	switch p {
	case ProviderGemini:
		if v := strings.TrimSpace(os.Getenv("GEMINI_MODEL")); v != "" {
			return v
		}
		return DefaultGeminiModel
	case ProviderAnthropic:
		if v := strings.TrimSpace(os.Getenv("ANTHROPIC_MODEL")); v != "" {
			return v
		}
		return DefaultAnthropicModel
	default:
		return ""
	}
}

// MaskKey returns a redacted preview of an API key for display.
func MaskKey(key string) string {
	if len(key) <= 8 {
		return "****"
	}
	return key[:4] + "..." + key[len(key)-4:]
}

// PromptProviderAndKey guides the user through selecting a provider (unless preselected)
// and entering an API key (or pressing Enter to use an existing environment variable).
// If readSecret is non-nil, it is used for masked key entry.
func PromptProviderAndKey(
	in io.Reader,
	out io.Writer,
	readSecret func() (string, error),
	preselected Provider,
) (Provider, string, error) {
	reader := bufio.NewReader(in)
	provider := preselected

	if provider == "" {
		geminiHint := ""
		if k := EnvAPIKey(ProviderGemini); k != "" {
			geminiHint = fmt.Sprintf(" [env detected: %s]", MaskKey(k))
		}
		anthropicHint := ""
		if k := EnvAPIKey(ProviderAnthropic); k != "" {
			anthropicHint = fmt.Sprintf(" [env detected: %s]", MaskKey(k))
		}

		fmt.Fprintln(out, "Select LLM Provider:")
		fmt.Fprintf(out, "  [1] Google Gemini (googleai)%s\n", geminiHint)
		fmt.Fprintf(out, "  [2] Anthropic Claude (anthropic)%s\n", anthropicHint)

		for {
			fmt.Fprint(out, "Enter choice [1/2] (default 1): ")
			line, err := reader.ReadString('\n')
			if err != nil && !errors.Is(err, io.EOF) {
				return "", "", fmt.Errorf("read provider choice: %w", err)
			}
			choice := strings.TrimSpace(line)
			if choice == "" {
				provider = ProviderGemini
				break
			}
			parsed, parseErr := ParseProvider(choice)
			if parseErr == nil {
				provider = parsed
				break
			}
			fmt.Fprintf(out, "Invalid selection %q. Please enter 1 or 2.\n", choice)
			if errors.Is(err, io.EOF) {
				return "", "", io.EOF
			}
		}
	}

	envKey := EnvAPIKey(provider)
	if envKey != "" {
		fmt.Fprintf(out, "Enter %s API key (press Enter to use env %s): ", provider, MaskKey(envKey))
	} else {
		fmt.Fprintf(out, "Enter %s API key: ", provider)
	}

	var rawKey string
	if readSecret != nil {
		secret, err := readSecret()
		if err != nil {
			return "", "", fmt.Errorf("read API key: %w", err)
		}
		fmt.Fprintln(out)
		rawKey = strings.TrimSpace(secret)
	} else {
		line, err := reader.ReadString('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return "", "", fmt.Errorf("read API key: %w", err)
		}
		rawKey = strings.TrimSpace(line)
	}

	if rawKey == "" {
		if envKey != "" {
			return provider, envKey, nil
		}
		return "", "", fmt.Errorf("%s API key cannot be empty", provider)
	}

	return provider, rawKey, nil
}
