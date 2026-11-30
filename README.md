# LangChainGo Multi-Provider Terminal Showcase (Gemini & Anthropic)

An interactive terminal application built with **`github.com/tmc/langchaingo`** supporting both **Google Gemini (`llms/googleai`)** and **Anthropic Claude (`llms/anthropic`)**.

## Features Demonstrated

- **Startup Onboarding**: Prompts for provider (`[1] Gemini` or `[2] Anthropic`) and masked API key input (or press `Enter` to use `GEMINI_API_KEY` / `GOOGLE_API_KEY` / `ANTHROPIC_API_KEY`).
- **Multi-Turn Chat & Memory**: Persistent conversation context via `memory.ConversationBuffer` (`LoadMemoryVariables`, `SaveContext`).
- **Multi-Call & Chained Tool Calling**: Parallel tool execution (`search_knowledge_base` + `get_service_metrics`) chained into deterministic calculation (`evaluate_expression`) and remediation (`save_action_plan`).
- **Looping Human-in-the-Loop (HITL) Intervention**: Pauses on sensitive tool calls (`save_action_plan`) for `[a]pprove`, `[e]dit` JSON arguments, `[d]eny` with feedback injected back into the agent loop, or `[s]top`.
- **Semantic RAG**: Uses `embeddings.NewEmbedder` with Gemini, or a deterministic `LocalEmbedder` fallback when running with Anthropic.
- **Streaming & Structured JSON**: Real-time streaming via `llms.WithStreamingFunc` and typed `SessionReport` extraction via `llms.WithJSONMode()`.
- **Multimodal Input**: Inline PNG analysis via `llms.BinaryPart`.

## Quick Start

```bash
go run ./cmd/langchaingo-app
```

Optional flags:
- `-provider gemini|anthropic` — Skip provider selection prompt
- `-model <name>` — Override default model (`gemini-2.5-flash` or `claude-sonnet-4-20250514`)
- `-max-steps 8` — Max tool-calling iterations per turn
- `-auto-approve` — Skip HITL prompts for non-interactive runs

## Commands & Shortcuts Inside the TUI

- `Ctrl+T` — Toggle between **Live Stream** (`llms.WithStreamingFunc`) and **Agent+Tools** (`llms.WithTools` + HITL)
- `PgUp` / `PgDn` / `↑` / `↓` — Scroll chat history
- `/demo` — Run the all-in-one showcase (Vision + PromptTemplate + RAG + Chained Tools + HITL)
- `/stream <prompt>` — Force a live-streamed response
- `/agent <prompt>` — Force a multi-call & chained tool-calling agent turn
- `/vision [path]` — Analyze an image file (or generated in-memory PNG chart)
- `/rag <query>` — Query the semantic vector store
- `/memory` — Inspect `ConversationBuffer` history
- `/report` — Generate structured JSON `SessionReport`
- `/provider` — Switch between Gemini and Anthropic mid-session
- `/clear`, `/help`, `/exit`

## Running Offline Tests

```bash
go test -v ./...
```
