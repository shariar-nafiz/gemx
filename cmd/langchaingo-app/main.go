package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	"langchaingo-gemini-app/internal/app"
	"langchaingo-gemini-app/internal/config"
)

func main() {
	providerFlag := flag.String("provider", "", "Preselect LLM provider: gemini or anthropic")
	modelFlag := flag.String("model", "", "Override default model name")
	embModelFlag := flag.String("embedding-model", "", "Override Gemini embedding model")
	maxStepsFlag := flag.Int("max-steps", config.DefaultMaxSteps, "Max tool-calling loop iterations per turn")
	autoApproveFlag := flag.Bool("auto-approve", false, "Auto-approve sensitive tool calls without prompting")
	flag.Parse()

	var preselected config.Provider
	if *providerFlag != "" {
		parsed, err := config.ParseProvider(*providerFlag)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		preselected = parsed
	}

	cfg := config.Config{
		Provider:       preselected,
		Model:          *modelFlag,
		EmbeddingModel: *embModelFlag,
		MaxSteps:       *maxStepsFlag,
		AutoApprove:    *autoApproveFlag,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	application := app.New(cfg)
	if err := application.Run(ctx); err != nil {
		fmt.Fprintf(os.Stderr, "fatal: %v\n", err)
		os.Exit(1)
	}
}
