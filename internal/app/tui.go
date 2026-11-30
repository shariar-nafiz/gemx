package app

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"os"
	"strings"
	"sync/atomic"
	"time"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/glamour"
	"github.com/charmbracelet/lipgloss"
	"github.com/charmbracelet/x/ansi"
	"github.com/tmc/langchaingo/llms"

	"langchaingo-gemini-app/internal/agent"
	"langchaingo-gemini-app/internal/config"
	"langchaingo-gemini-app/internal/provider"
	"langchaingo-gemini-app/internal/rag"
	"langchaingo-gemini-app/internal/tools"
)

type uiState int

const (
	stateChooseProvider uiState = iota
	stateEnterKey
	stateInitializing
	stateChat
	stateHITL
)

type hitlSubState int

const (
	hitlPromptChoice hitlSubState = iota
	hitlEditArgs
	hitlDenyReason
)

type msgKind int

const (
	kindUser msgKind = iota
	kindAssistant
	kindTool
	kindSystem
	kindError
)

type chatMessage struct {
	kind    msgKind
	content string
	ts      string
}

// Messages passed between background goroutines and the Bubble Tea loop.
type initDoneMsg struct {
	bundle   *provider.ClientBundle
	store    *rag.VectorStore
	registry *tools.Registry
	session  *agent.Session
	err      error
}

type streamChunkMsg struct {
	text string
}

type statusLineMsg struct {
	text string
}

type turnDoneMsg struct {
	err error
}

type hitlRequestMsg struct {
	req agent.HITLRequest
}

// Styles
var (
	titleStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#FFFFFF")).
			Background(lipgloss.Color("#6366F1")).
			Padding(0, 2)

	statusBarStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#E2E8F0")).
			Background(lipgloss.Color("#0F172A")).
			Padding(0, 1)

	pillGeminiStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#FFFFFF")).
			Background(lipgloss.Color("#2563EB")).
			Padding(0, 1)

	pillAnthropicStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(lipgloss.Color("#FFFFFF")).
				Background(lipgloss.Color("#D97706")).
				Padding(0, 1)

	pillModeAgentStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(lipgloss.Color("#064E3B")).
				Background(lipgloss.Color("#34D399")).
				Padding(0, 1)

	pillModeStreamStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(lipgloss.Color("#083344")).
				Background(lipgloss.Color("#22D3EE")).
				Padding(0, 1)

	pillAutoStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#1E1B4B")).
			Background(lipgloss.Color("#A5B4FC")).
			Padding(0, 1)

	pillPromptStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#451A03")).
			Background(lipgloss.Color("#FCD34D")).
			Padding(0, 1)

	pillReadyStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#052E16")).
			Background(lipgloss.Color("#4ADE80")).
			Padding(0, 1)

	pillBusyStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#451A03")).
			Background(lipgloss.Color("#FBBF24")).
			Padding(0, 1)

	userBadgeStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#082F49")).
			Background(lipgloss.Color("#38BDF8")).
			Padding(0, 1)

	userCardStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(lipgloss.Color("#0284C7")).
			Padding(0, 1)

	assistantBadgeStyle = lipgloss.NewStyle().
				Bold(true).
				Foreground(lipgloss.Color("#022C22")).
				Background(lipgloss.Color("#34D399")).
				Padding(0, 1)

	assistantCardStyle = lipgloss.NewStyle().
				Border(lipgloss.RoundedBorder()).
				BorderForeground(lipgloss.Color("#10B981")).
				Padding(0, 1)

	toolCardStyle = lipgloss.NewStyle().
			Border(lipgloss.NormalBorder(), false, false, false, true).
			BorderForeground(lipgloss.Color("#F59E0B")).
			Foreground(lipgloss.Color("#FDE68A")).
			PaddingLeft(1)

	errorCardStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(lipgloss.Color("#EF4444")).
			Foreground(lipgloss.Color("#FCA5A5")).
			Padding(0, 1)

	errorLabelStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#FFFFFF")).
			Background(lipgloss.Color("#EF4444")).
			Padding(0, 1)

	inputBoxStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(lipgloss.Color("#6366F1")).
			Padding(0, 1)

	hitlBoxStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(lipgloss.Color("#F59E0B")).
			Padding(0, 1)

	cardStyle = lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(lipgloss.Color("#818CF8")).
			Padding(1, 2)

	keyStyle = lipgloss.NewStyle().
			Bold(true).
			Foreground(lipgloss.Color("#A5B4FC"))

	mutedStyle = lipgloss.NewStyle().
			Foreground(lipgloss.Color("#94A3B8"))
)

var streamCursors = []string{"▌", "▍", "▎", "▏", "▎", "▍"}

// App wraps the Bubble Tea program.
type App struct {
	cfg config.Config
}

// New creates a new TUI App with the given configuration.
func New(cfg config.Config) *App {
	if cfg.MaxSteps <= 0 {
		cfg.MaxSteps = config.DefaultMaxSteps
	}
	return &App{cfg: cfg}
}

// Run starts the Bubble Tea TUI program.
func (a *App) Run(ctx context.Context) error {
	m := newModel(ctx, a.cfg)
	p := tea.NewProgram(m, tea.WithAltScreen())
	m.program = p

	// Forward HITL requests from the agent goroutine into Bubble Tea.
	go func() {
		for {
			select {
			case req := <-m.hitlCh:
				p.Send(hitlRequestMsg{req: req})
			case <-ctx.Done():
				return
			}
		}
	}()

	_, err := p.Run()
	return err
}

type model struct {
	ctx     context.Context
	cfg     config.Config
	program *tea.Program

	state          uiState
	providerCursor int
	keyInput       textinput.Model
	chatInput      textinput.Model
	hitlInput      textinput.Model
	viewport       viewport.Model
	spinner        spinner.Model

	width  int
	height int

	busy        bool
	streamMode  bool
	autoApprove *atomic.Bool
	cursorTick  int

	bundle   *provider.ClientBundle
	store    *rag.VectorStore
	registry *tools.Registry
	session  *agent.Session
	hitlCh   chan agent.HITLRequest

	activeHITL *agent.HITLRequest
	hitlSub    hitlSubState
	hitlErr    string

	messages  []chatMessage
	streamBuf strings.Builder
	mdRender  *glamour.TermRenderer
}

func newModel(ctx context.Context, cfg config.Config) *model {
	ki := textinput.New()
	ki.Placeholder = "Paste API key (or press Enter to use env var)..."
	ki.EchoMode = textinput.EchoPassword
	ki.EchoCharacter = '•'
	ki.CharLimit = 256
	ki.Width = 54

	ci := textinput.New()
	ci.Placeholder = "Ask anything, or try /demo, /vision, /rag, /report, /help..."
	ci.CharLimit = 2048
	ci.Width = 80

	hi := textinput.New()
	hi.CharLimit = 1024
	hi.Width = 72

	sp := spinner.New()
	sp.Spinner = spinner.MiniDot
	sp.Style = lipgloss.NewStyle().Foreground(lipgloss.Color("#34D399"))

	vp := viewport.New(80, 20)

	initialState := stateChooseProvider
	cursor := 0
	if cfg.Provider == config.ProviderAnthropic {
		cursor = 1
	}
	if cfg.Provider != "" {
		initialState = stateEnterKey
		ki.Focus()
	}

	autoFlag := &atomic.Bool{}
	autoFlag.Store(cfg.AutoApprove)

	return &model{
		ctx:            ctx,
		cfg:            cfg,
		state:          initialState,
		providerCursor: cursor,
		keyInput:       ki,
		chatInput:      ci,
		hitlInput:      hi,
		viewport:       vp,
		spinner:        sp,
		streamMode:     false, // Agent+Tools enabled by default
		autoApprove:    autoFlag,
		hitlCh:         make(chan agent.HITLRequest, 4),
	}
}

func (m *model) Init() tea.Cmd {
	return tea.Batch(textinput.Blink, m.spinner.Tick)
}

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	var cmds []tea.Cmd

	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		m.rebuildRenderer()
		m.resizeViewport()
		return m, nil

	case tea.KeyMsg:
		if msg.String() == "ctrl+c" {
			return m, tea.Quit
		}

	case spinner.TickMsg:
		var cmd tea.Cmd
		m.spinner, cmd = m.spinner.Update(msg)
		cmds = append(cmds, cmd)
		if m.busy {
			m.cursorTick++
			m.refreshViewport()
		}

	case initDoneMsg:
		m.busy = false
		if msg.err != nil {
			m.state = stateEnterKey
			m.keyInput.Focus()
			m.hitlErr = friendlyError(msg.err)
			return m, nil
		}
		m.bundle = msg.bundle
		m.store = msg.store
		m.registry = msg.registry
		m.session = msg.session
		m.state = stateChat
		m.chatInput.Focus()
		m.appendSystem(fmt.Sprintf(
			"Connected to **%s** (`%s`) • Embedder: `%s` • Indexed **%d** docs.\nAsk any question, press `Ctrl+T` to toggle Agent+Tools / Live Stream, `Ctrl+A` to toggle HITL Auto-Approve, or run `/demo`.",
			m.bundle.Provider, m.bundle.ModelName, m.bundle.EmbedderName, m.store.Count(),
		))
		return m, nil

	case streamChunkMsg:
		m.streamBuf.WriteString(msg.text)
		m.refreshViewport()
		return m, nil

	case statusLineMsg:
		trimmed := strings.TrimSpace(msg.text)
		if trimmed != "" {
			m.messages = append(m.messages, chatMessage{
				kind:    kindTool,
				content: trimmed,
				ts:      nowTS(),
			})
			m.refreshViewport()
		}
		return m, nil

	case turnDoneMsg:
		m.busy = false
		if m.streamBuf.Len() > 0 {
			m.messages = append(m.messages, chatMessage{
				kind:    kindAssistant,
				content: strings.TrimSpace(m.streamBuf.String()),
				ts:      nowTS(),
			})
			m.streamBuf.Reset()
		}
		if msg.err != nil {
			m.appendError(friendlyError(msg.err))
		} else {
			m.refreshViewport()
		}
		return m, nil

	case hitlRequestMsg:
		m.activeHITL = &msg.req
		m.hitlSub = hitlPromptChoice
		m.hitlErr = ""
		m.state = stateHITL
		return m, nil
	}

	switch m.state {
	case stateChooseProvider:
		return m.updateChooseProvider(msg)
	case stateEnterKey:
		return m.updateEnterKey(msg)
	case stateChat:
		cmd := m.updateChat(msg)
		cmds = append(cmds, cmd)
	case stateHITL:
		cmd := m.updateHITL(msg)
		cmds = append(cmds, cmd)
	}

	return m, tea.Batch(cmds...)
}

func (m *model) updateChooseProvider(msg tea.Msg) (tea.Model, tea.Cmd) {
	if km, ok := msg.(tea.KeyMsg); ok {
		switch km.String() {
		case "up", "k":
			m.providerCursor = 0
		case "down", "j":
			m.providerCursor = 1
		case "1":
			m.providerCursor = 0
			m.selectProviderAndAdvance()
		case "2":
			m.providerCursor = 1
			m.selectProviderAndAdvance()
		case "enter":
			m.selectProviderAndAdvance()
		}
	}
	return m, nil
}

func (m *model) selectProviderAndAdvance() {
	if m.providerCursor == 0 {
		m.cfg.Provider = config.ProviderGemini
	} else {
		m.cfg.Provider = config.ProviderAnthropic
	}
	m.hitlErr = ""
	m.keyInput.SetValue("")
	m.keyInput.Focus()
	m.state = stateEnterKey
}

func (m *model) updateEnterKey(msg tea.Msg) (tea.Model, tea.Cmd) {
	if km, ok := msg.(tea.KeyMsg); ok {
		switch km.String() {
		case "esc":
			m.state = stateChooseProvider
			m.hitlErr = ""
			return m, nil
		case "enter":
			key := strings.TrimSpace(m.keyInput.Value())
			if key == "" {
				key = config.EnvAPIKey(m.cfg.Provider)
			}
			if key == "" {
				m.hitlErr = fmt.Sprintf("%s API key is required (no env key detected)", m.cfg.Provider)
				return m, nil
			}
			m.cfg.APIKey = key
			m.hitlErr = ""
			m.state = stateInitializing
			m.busy = true
			return m, m.initClientCmd()
		}
	}
	var cmd tea.Cmd
	m.keyInput, cmd = m.keyInput.Update(msg)
	return m, cmd
}

func (m *model) updateChat(msg tea.Msg) tea.Cmd {
	var cmds []tea.Cmd

	if km, ok := msg.(tea.KeyMsg); ok {
		switch km.String() {
		case "ctrl+t":
			if !m.busy {
				m.streamMode = !m.streamMode
				mode := "Agent+Tools"
				if m.streamMode {
					mode = "Live Stream"
				}
				m.appendSystem("Switched mode to **" + mode + "**.")
			}
			return nil
		case "ctrl+a":
			next := !m.autoApprove.Load()
			m.autoApprove.Store(next)
			if next {
				m.appendSystem("HITL switched to **Auto-Approve** (sensitive tools execute automatically).")
			} else {
				m.appendSystem("HITL switched to **Prompt** (sensitive tools pause for human approval).")
			}
			return nil
		case "pgup", "pgdown", "up", "down":
			var cmd tea.Cmd
			m.viewport, cmd = m.viewport.Update(msg)
			return cmd
		case "enter":
			if m.busy {
				return nil
			}
			input := strings.TrimSpace(m.chatInput.Value())
			if input == "" {
				return nil
			}
			m.chatInput.SetValue("")
			return m.handleChatSubmit(input)
		}
	}

	var cmd tea.Cmd
	m.chatInput, cmd = m.chatInput.Update(msg)
	cmds = append(cmds, cmd)
	return tea.Batch(cmds...)
}

func (m *model) updateHITL(msg tea.Msg) tea.Cmd {
	if m.activeHITL == nil {
		m.state = stateChat
		return nil
	}

	switch m.hitlSub {
	case hitlPromptChoice:
		if km, ok := msg.(tea.KeyMsg); ok {
			switch strings.ToLower(km.String()) {
			case "a":
				m.activeHITL.ReplyCh <- agent.Decision{Action: agent.DecisionApprove}
				m.appendTool("[HITL] Approved tool call.")
				m.finishHITL()
			case "e":
				m.hitlSub = hitlEditArgs
				m.hitlInput.Placeholder = "Enter valid JSON arguments..."
				if m.activeHITL.Call.FunctionCall != nil {
					m.hitlInput.SetValue(m.activeHITL.Call.FunctionCall.Arguments)
				}
				m.hitlInput.Focus()
			case "d":
				m.hitlSub = hitlDenyReason
				m.hitlInput.Placeholder = "Reason / guidance for the agent..."
				m.hitlInput.SetValue("")
				m.hitlInput.Focus()
			case "s":
				m.activeHITL.ReplyCh <- agent.Decision{Action: agent.DecisionStop, Reason: "Stopped by operator"}
				m.appendTool("[HITL] Loop stopped by operator.")
				m.finishHITL()
			}
		}
		return nil

	case hitlEditArgs:
		if km, ok := msg.(tea.KeyMsg); ok {
			switch km.String() {
			case "esc":
				m.hitlSub = hitlPromptChoice
				m.hitlErr = ""
				return nil
			case "enter":
				edited := strings.TrimSpace(m.hitlInput.Value())
				if !json.Valid([]byte(edited)) {
					m.hitlErr = "Invalid JSON; please fix and press Enter."
					return nil
				}
				m.activeHITL.ReplyCh <- agent.Decision{Action: agent.DecisionEdit, EditedArgs: edited}
				m.appendTool("[HITL] Approved with edited args: " + edited)
				m.finishHITL()
				return nil
			}
		}
		var cmd tea.Cmd
		m.hitlInput, cmd = m.hitlInput.Update(msg)
		return cmd

	case hitlDenyReason:
		if km, ok := msg.(tea.KeyMsg); ok {
			switch km.String() {
			case "esc":
				m.hitlSub = hitlPromptChoice
				m.hitlErr = ""
				return nil
			case "enter":
				reason := strings.TrimSpace(m.hitlInput.Value())
				if reason == "" {
					reason = "Denied by human operator."
				}
				m.activeHITL.ReplyCh <- agent.Decision{Action: agent.DecisionDeny, Reason: reason}
				m.appendTool("[HITL] Denied: " + reason)
				m.finishHITL()
				return nil
			}
		}
		var cmd tea.Cmd
		m.hitlInput, cmd = m.hitlInput.Update(msg)
		return cmd
	}
	return nil
}

func (m *model) finishHITL() {
	m.activeHITL = nil
	m.hitlErr = ""
	m.state = stateChat
	m.chatInput.Focus()
}

func (m *model) handleChatSubmit(input string) tea.Cmd {
	if strings.HasPrefix(input, "/") {
		parts := strings.Fields(input)
		cmd := strings.ToLower(parts[0])
		arg := strings.TrimSpace(strings.TrimPrefix(input, parts[0]))

		switch cmd {
		case "/exit", "/quit":
			return tea.Quit
		case "/help":
			m.appendSystem(helpText())
			return nil
		case "/clear":
			m.session.Clear()
			m.messages = nil
			m.streamBuf.Reset()
			m.appendSystem("Conversation memory and chat history cleared.")
			return nil
		case "/provider":
			m.cfg.Model = ""
			m.state = stateChooseProvider
			m.hitlErr = ""
			return nil
		case "/auto":
			next := !m.autoApprove.Load()
			m.autoApprove.Store(next)
			if next {
				m.appendSystem("HITL switched to **Auto-Approve**.")
			} else {
				m.appendSystem("HITL switched to **Prompt**.")
			}
			return nil
		case "/memory":
			dump, err := m.session.MemoryDump(m.ctx)
			if err != nil {
				m.appendError(friendlyError(err))
			} else if strings.TrimSpace(dump) == "" {
				m.appendSystem("_(ConversationBuffer is empty)_")
			} else {
				m.appendSystem("### ConversationBuffer Memory\n```text\n" + dump + "\n```")
			}
			return nil
		case "/rag":
			if arg == "" {
				m.appendError("Usage: /rag <query>")
				return nil
			}
			results, err := m.store.Search(m.ctx, arg, 3)
			if err != nil {
				m.appendError(friendlyError(err))
				return nil
			}
			var sb strings.Builder
			sb.WriteString("### Semantic RAG Results\n")
			for i, r := range results {
				sb.WriteString(fmt.Sprintf("%d. **%s** (`%s`, score `%.4f`)\n   %s\n", i+1, r.Document.Title, r.Document.ID, r.Score, r.Document.Content))
			}
			m.appendSystem(sb.String())
			return nil
		case "/stream":
			if arg == "" {
				m.appendError("Usage: /stream <prompt>")
				return nil
			}
			m.appendUser(arg)
			return m.runStreamCmd(arg)
		case "/agent":
			if arg == "" {
				m.appendError("Usage: /agent <prompt>")
				return nil
			}
			m.appendUser(arg)
			return m.runAgentCmd(arg)
		case "/vision":
			m.appendUser("/vision " + arg)
			return m.runVisionCmd(arg)
		case "/report":
			m.appendUser("/report")
			return m.runReportCmd()
		case "/demo":
			m.appendUser("/demo (PromptTemplate + Multimodal + RAG + Chained Tools + HITL)")
			return m.runDemoCmd()
		default:
			m.appendError(fmt.Sprintf("Unknown command %q. Type /help for commands.", cmd))
			return nil
		}
	}

	m.appendUser(input)
	if m.streamMode {
		return m.runStreamCmd(input)
	}
	return m.runAgentCmd(input)
}

type hitlRouter struct {
	auto *atomic.Bool
	ch   *agent.ChannelIntervenor
}

func (r *hitlRouter) ApproveToolCall(ctx context.Context, call llms.ToolCall) (agent.Decision, error) {
	if r.auto.Load() {
		return agent.Decision{Action: agent.DecisionApprove}, nil
	}
	return r.ch.ApproveToolCall(ctx, call)
}

func (m *model) initClientCmd() tea.Cmd {
	cfg := m.cfg
	return func() tea.Msg {
		bundle, err := provider.NewClientBundle(m.ctx, cfg)
		if err != nil {
			return initDoneMsg{err: err}
		}
		store := rag.NewVectorStore(bundle.Embedder)
		if err := store.Index(m.ctx, sampleKnowledgeBase()); err != nil {
			return initDoneMsg{err: err}
		}
		registry := tools.NewRegistry(store)
		intervenor := &hitlRouter{
			auto: m.autoApprove,
			ch:   &agent.ChannelIntervenor{Requests: m.hitlCh},
		}
		sess := agent.NewSession(bundle.LLM, registry, intervenor)
		return initDoneMsg{
			bundle:   bundle,
			store:    store,
			registry: registry,
			session:  sess,
		}
	}
}

func (m *model) runStreamCmd(prompt string) tea.Cmd {
	m.busy = true
	m.streamBuf.Reset()
	return func() tea.Msg {
		sw := &tuiWriter{send: func(s string) { m.program.Send(streamChunkMsg{text: s}) }}
		_, err := m.session.StreamPrompt(m.ctx, prompt, sw)
		return turnDoneMsg{err: err}
	}
}

func (m *model) runAgentCmd(prompt string) tea.Cmd {
	m.busy = true
	m.streamBuf.Reset()
	return func() tea.Msg {
		sw := &tuiWriter{send: func(s string) { m.program.Send(streamChunkMsg{text: s}) }}
		st := &tuiWriter{send: func(s string) { m.program.Send(statusLineMsg{text: s}) }}
		_, err := m.session.RunTurn(m.ctx, prompt, m.cfg.MaxSteps, sw, st)
		return turnDoneMsg{err: err}
	}
}

func (m *model) runVisionCmd(path string) tea.Cmd {
	m.busy = true
	m.streamBuf.Reset()
	return func() tea.Msg {
		data, mimeType, label, err := loadOrGenerateImage(path)
		if err != nil {
			return turnDoneMsg{err: err}
		}
		m.program.Send(statusLineMsg{text: "[Vision] " + label})
		ans, err := m.session.AnalyzeImage(m.ctx, "Describe the visual pattern or chart shown in this image concisely in Markdown.", mimeType, data)
		if err != nil {
			return turnDoneMsg{err: err}
		}
		m.program.Send(streamChunkMsg{text: ans})
		return turnDoneMsg{}
	}
}

func (m *model) runReportCmd() tea.Cmd {
	m.busy = true
	m.streamBuf.Reset()
	return func() tea.Msg {
		m.program.Send(statusLineMsg{text: "[Report] Extracting structured JSON SessionReport..."})
		report, err := m.session.GenerateStructuredReport(m.ctx)
		if err != nil {
			return turnDoneMsg{err: err}
		}
		pretty, _ := json.MarshalIndent(report, "", "  ")
		m.program.Send(streamChunkMsg{text: "```json\n" + string(pretty) + "\n```"})
		return turnDoneMsg{}
	}
}

func (m *model) runDemoCmd() tea.Cmd {
	m.busy = true
	m.streamBuf.Reset()
	return func() tea.Msg {
		data, mimeType, label, err := loadOrGenerateImage("")
		if err == nil {
			m.program.Send(statusLineMsg{text: "[Demo 1/2: Vision] " + label})
			if visAns, visErr := m.session.AnalyzeImage(m.ctx, "Briefly describe this latency chart.", mimeType, data); visErr == nil {
				m.program.Send(statusLineMsg{text: "[Vision] " + visAns})
			}
		}

		prompt, err := agent.FormatPrompt(
			`Investigate the "{{.service}}" service:
1. In parallel, call search_knowledge_base for "{{.service}} SLO" and get_service_metrics for "{{.service}}".
2. Chain the retrieved target and current p99 latency into evaluate_expression to compute the percentage over SLO.
3. Propose saving a remediation plan using save_action_plan.`,
			map[string]any{"service": "checkout"},
		)
		if err != nil {
			return turnDoneMsg{err: err}
		}

		m.program.Send(statusLineMsg{text: "[Demo 2/2: PromptTemplate + RAG + Chained Tools + HITL]"})
		sw := &tuiWriter{send: func(s string) { m.program.Send(streamChunkMsg{text: s}) }}
		st := &tuiWriter{send: func(s string) { m.program.Send(statusLineMsg{text: s}) }}
		_, err = m.session.RunTurn(m.ctx, prompt, m.cfg.MaxSteps, sw, st)
		return turnDoneMsg{err: err}
	}
}

func (m *model) View() string {
	switch m.state {
	case stateChooseProvider:
		return m.viewChooseProvider()
	case stateEnterKey:
		return m.viewEnterKey()
	case stateInitializing:
		return m.viewInitializing()
	case stateChat, stateHITL:
		return m.viewChat()
	default:
		return ""
	}
}

func (m *model) viewChooseProvider() string {
	geminiHint := ""
	if k := config.EnvAPIKey(config.ProviderGemini); k != "" {
		geminiHint = mutedStyle.Render(" (env: " + config.MaskKey(k) + ")")
	}
	anthHint := ""
	if k := config.EnvAPIKey(config.ProviderAnthropic); k != "" {
		anthHint = mutedStyle.Render(" (env: " + config.MaskKey(k) + ")")
	}

	opt1 := "  [1] Google Gemini (googleai)" + geminiHint
	opt2 := "  [2] Anthropic Claude (anthropic)" + anthHint
	if m.providerCursor == 0 {
		opt1 = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#38BDF8")).Render("> [1] Google Gemini (googleai)") + geminiHint
	} else {
		opt2 = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#38BDF8")).Render("> [2] Anthropic Claude (anthropic)") + anthHint
	}

	body := strings.Join([]string{
		titleStyle.Render("LangChainGo Multi-Provider Studio"),
		"",
		"Choose your LLM provider:",
		opt1,
		opt2,
		"",
		mutedStyle.Render("Use ↑/↓ or 1/2 and press Enter • Ctrl+C to quit"),
	}, "\n")

	return "\n" + cardStyle.Render(body) + "\n"
}

func (m *model) viewEnterKey() string {
	envKey := config.EnvAPIKey(m.cfg.Provider)
	hint := "No environment key detected."
	if envKey != "" {
		hint = fmt.Sprintf("Env key detected (%s) — press Enter to use it.", config.MaskKey(envKey))
	}

	lines := []string{
		titleStyle.Render(fmt.Sprintf("Provider: %s", strings.ToUpper(string(m.cfg.Provider)))),
		"",
		fmt.Sprintf("Enter your %s API key:", m.cfg.Provider),
		m.keyInput.View(),
		mutedStyle.Render(hint),
	}
	if m.hitlErr != "" {
		lines = append(lines, "", errorLabelStyle.Render("Error")+" "+m.hitlErr)
	}
	lines = append(lines, "", mutedStyle.Render("Enter: submit • Esc: back • Ctrl+C: quit"))

	return "\n" + cardStyle.Render(strings.Join(lines, "\n")) + "\n"
}

func (m *model) viewInitializing() string {
	return "\n" + cardStyle.Render(fmt.Sprintf("%s Initializing %s client and indexing RAG knowledge base...", m.spinner.View(), m.cfg.Provider)) + "\n"
}

func (m *model) viewChat() string {
	provPill := pillGeminiStyle.Render("GEMINI")
	if m.bundle.Provider == config.ProviderAnthropic {
		provPill = pillAnthropicStyle.Render("ANTHROPIC")
	}

	modePill := pillModeAgentStyle.Render("Agent+Tools")
	if m.streamMode {
		modePill = pillModeStreamStyle.Render("Live Stream")
	}

	hitlPill := pillPromptStyle.Render("HITL:Prompt")
	if m.autoApprove.Load() {
		hitlPill = pillAutoStyle.Render("HITL:Auto")
	}

	statePill := pillReadyStyle.Render("READY")
	if m.state == stateHITL {
		statePill = pillBusyStyle.Render("HITL APPROVAL")
	} else if m.busy {
		statePill = pillBusyStyle.Render(m.spinner.View() + " THINKING")
	}

	meta := fmt.Sprintf(" %s  Docs:%d  Turns:%d  Plans:%d ",
		m.bundle.ModelName,
		m.store.Count(),
		m.session.Turns(),
		len(m.registry.SavedPlans()),
	)
	status := statusBarStyle.Width(maxInt(40, m.width)).Render(
		provPill + " " + modePill + " " + hitlPill + meta + statePill,
	)

	var bottom string
	if m.state == stateHITL && m.activeHITL != nil {
		bottom = m.viewHITLBox()
	} else {
		hints := strings.Join([]string{
			keyStyle.Render("Enter") + mutedStyle.Render(" send"),
			keyStyle.Render("Ctrl+T") + mutedStyle.Render(" mode"),
			keyStyle.Render("Ctrl+A") + mutedStyle.Render(" auto-HITL"),
			keyStyle.Render("↑/↓") + mutedStyle.Render(" scroll"),
			keyStyle.Render("/demo") + mutedStyle.Render(" showcase"),
			keyStyle.Render("/help") + mutedStyle.Render(" help"),
			keyStyle.Render("Ctrl+C") + mutedStyle.Render(" quit"),
		}, mutedStyle.Render(" • "))
		boxWidth := maxInt(36, m.width-2)
		bottom = inputBoxStyle.Width(boxWidth).Render(m.chatInput.View()) + "\n" + hints
	}

	return status + "\n" + m.viewport.View() + "\n" + bottom
}

func (m *model) viewHITLBox() string {
	name := "<unknown>"
	args := "{}"
	if m.activeHITL.Call.FunctionCall != nil {
		name = m.activeHITL.Call.FunctionCall.Name
		args = m.activeHITL.Call.FunctionCall.Arguments
	}

	var lines []string
	lines = append(lines, lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#FBBF24")).Render("HITL Approval Required: "+name))
	lines = append(lines, "Arguments: "+args)

	switch m.hitlSub {
	case hitlPromptChoice:
		lines = append(lines, "[a] Approve   [e] Edit JSON Args   [d] Deny with Feedback   [s] Stop Loop")
	case hitlEditArgs:
		lines = append(lines, "Edit JSON (Enter to apply, Esc to cancel):", m.hitlInput.View())
	case hitlDenyReason:
		lines = append(lines, "Denial feedback for agent (Enter to send, Esc to cancel):", m.hitlInput.View())
	}
	if m.hitlErr != "" {
		lines = append(lines, errorLabelStyle.Render("Error")+" "+m.hitlErr)
	}
	return hitlBoxStyle.Width(maxInt(40, m.width-2)).Render(strings.Join(lines, "\n"))
}

func (m *model) rebuildRenderer() {
	wrapW := maxInt(30, m.viewport.Width-8)
	r, err := glamour.NewTermRenderer(
		glamour.WithStylePath("dark"),
		glamour.WithWordWrap(wrapW),
	)
	if err == nil {
		m.mdRender = r
	}
}

func (m *model) renderMarkdown(md string) string {
	if m.mdRender != nil {
		if out, err := m.mdRender.Render(md); err == nil {
			return strings.TrimSpace(out)
		}
	}
	return ansi.Wordwrap(md, maxInt(24, m.viewport.Width-8), "")
}

func (m *model) resizeViewport() {
	if m.width <= 0 || m.height <= 0 {
		return
	}
	vpHeight := m.height - 7
	if vpHeight < 5 {
		vpHeight = 5
	}
	m.viewport.Width = m.width
	m.viewport.Height = vpHeight
	m.chatInput.Width = maxInt(20, m.width-8)
	m.rebuildRenderer()
	m.refreshViewport()
}

func (m *model) refreshViewport() {
	cardW := maxInt(30, m.viewport.Width-4)
	innerW := maxInt(24, cardW-4)

	var blocks []string
	for _, msg := range m.messages {
		switch msg.kind {
		case kindUser:
			hdr := userBadgeStyle.Render("You") + " " + mutedStyle.Render(msg.ts)
			body := ansi.Wordwrap(msg.content, innerW, "")
			blocks = append(blocks, userCardStyle.Width(cardW).Render(hdr+"\n"+body))
		case kindAssistant:
			hdr := assistantBadgeStyle.Render("Assistant") + " " + mutedStyle.Render(msg.ts)
			body := m.renderMarkdown(msg.content)
			blocks = append(blocks, assistantCardStyle.Width(cardW).Render(hdr+"\n"+body))
		case kindTool:
			blocks = append(blocks, toolCardStyle.Width(cardW).Render(ansi.Wordwrap(msg.content, innerW, "")))
		case kindSystem:
			blocks = append(blocks, mutedStyle.Render(m.renderMarkdown(msg.content)))
		case kindError:
			blocks = append(blocks, errorCardStyle.Width(cardW).Render(errorLabelStyle.Render("Error")+" "+ansi.Wordwrap(msg.content, innerW-8, "")))
		}
	}

	if m.busy {
		cursor := streamCursors[m.cursorTick%len(streamCursors)]
		if m.streamBuf.Len() > 0 {
			hdr := assistantBadgeStyle.Render("Assistant") + " " + mutedStyle.Render("streaming...")
			body := ansi.Wordwrap(m.streamBuf.String()+cursor, innerW, "")
			blocks = append(blocks, assistantCardStyle.Width(cardW).Render(hdr+"\n"+body))
		} else {
			hdr := assistantBadgeStyle.Render("Assistant") + " " + m.spinner.View() + " " + mutedStyle.Render("Thinking & running tools...")
			blocks = append(blocks, assistantCardStyle.Width(cardW).Render(hdr))
		}
	}

	m.viewport.SetContent(strings.Join(blocks, "\n\n"))
	m.viewport.GotoBottom()
}

func (m *model) appendUser(text string) {
	m.messages = append(m.messages, chatMessage{kind: kindUser, content: text, ts: nowTS()})
	m.refreshViewport()
}

func (m *model) appendTool(text string) {
	m.messages = append(m.messages, chatMessage{kind: kindTool, content: text, ts: nowTS()})
	m.refreshViewport()
}

func (m *model) appendSystem(text string) {
	m.messages = append(m.messages, chatMessage{kind: kindSystem, content: text, ts: nowTS()})
	m.refreshViewport()
}

func (m *model) appendError(text string) {
	m.messages = append(m.messages, chatMessage{kind: kindError, content: text, ts: nowTS()})
	m.refreshViewport()
}

func nowTS() string {
	return time.Now().Format("15:04")
}

type tuiWriter struct {
	send func(string)
}

func (w *tuiWriter) Write(p []byte) (int, error) {
	if len(p) > 0 {
		w.send(string(p))
	}
	return len(p), nil
}

func helpText() string {
	return `### Commands
- **/demo** — Run all-in-one showcase (Vision + PromptTemplate + RAG + Chained Tools + HITL)
- **/stream \<prompt\>** — Force a live-streamed response
- **/agent \<prompt\>** — Force a multi-call & chained tool-calling agent turn
- **/vision [path]** — Analyze an image (or generated PNG chart) with ` + "`BinaryPart`" + `
- **/rag \<query\>** — Search the semantic vector store
- **/memory** — Inspect ` + "`ConversationBuffer`" + ` chat memory
- **/report** — Generate structured JSON ` + "`SessionReport`" + ` (` + "`WithJSONMode`" + `)
- **/auto** or **Ctrl+A** — Toggle HITL Auto-Approve vs Interactive Prompt
- **/provider** — Switch between Gemini and Anthropic
- **/clear** — Clear conversation memory & screen
- **/exit** — Quit application`
}

func loadOrGenerateImage(path string) ([]byte, string, string, error) {
	if path == "" {
		data, err := generateSampleChartPNG()
		if err != nil {
			return nil, "", "", err
		}
		return data, "image/png", "Generated sample latency chart PNG (in-memory)", nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, "", "", fmt.Errorf("read image %q: %w", path, err)
	}
	return data, http.DetectContentType(data), fmt.Sprintf("Loaded %s", path), nil
}

func sampleKnowledgeBase() []rag.Document {
	return []rag.Document{
		{
			ID:      "slo-checkout",
			Title:   "Checkout Service SLO & Runbook",
			Content: "Checkout service p99 latency SLO target is 250ms and error rate budget is 0.5%. High latency is usually caused by DB pool saturation or payment gateway retries.",
			Tags:    []string{"slo", "checkout"},
		},
		{
			ID:      "slo-auth",
			Title:   "Auth Service SLO & Token Policy",
			Content: "Auth service p99 latency SLO target is 80ms and error rate budget is 0.1%. Signing keys rotate every 24 hours.",
			Tags:    []string{"slo", "auth"},
		},
		{
			ID:      "langchaingo-arch",
			Title:   "LangChainGo Architecture Notes",
			Content: "LangChainGo unifies Google Gemini (llms/googleai) and Anthropic Claude (llms/anthropic) behind llms.Model, supporting WithTools, WithStreamingFunc, WithJSONMode, and BinaryPart.",
			Tags:    []string{"langchaingo", "architecture"},
		},
	}
}

func generateSampleChartPNG() ([]byte, error) {
	const w, h = 160, 80
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	bg := color.RGBA{245, 247, 250, 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, bg)
		}
	}
	bars := []struct {
		x0, x1, top int
		c           color.RGBA
	}{
		{20, 45, 50, color.RGBA{59, 130, 246, 255}},
		{65, 90, 35, color.RGBA{245, 158, 11, 255}},
		{110, 135, 12, color.RGBA{239, 68, 68, 255}},
	}
	for _, b := range bars {
		for y := b.top; y < h-10; y++ {
			for x := b.x0; x < b.x1; x++ {
				img.Set(x, y, b.c)
			}
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

func friendlyError(err error) string {
	if err == nil {
		return ""
	}
	msg := err.Error()
	lower := strings.ToLower(msg)
	switch {
	case strings.Contains(lower, "rate limit / quota exceeded") || strings.Contains(lower, "429") || strings.Contains(lower, "quota") || strings.Contains(lower, "rate_limit"):
		return "Rate limit or quota exceeded. Please wait and retry, or run /provider to switch providers."
	case strings.Contains(lower, "authentication failed") || strings.Contains(lower, "401") || strings.Contains(lower, "403") || strings.Contains(lower, "api_key_invalid") || strings.Contains(lower, "invalid x-api-key"):
		return "Authentication failed: check your API key (run /provider to re-enter it)."
	case strings.Contains(lower, "context deadline exceeded") || strings.Contains(lower, "timeout"):
		return "Request timed out. Please try again."
	case strings.Contains(lower, "no such host") || strings.Contains(lower, "connection refused"):
		return "Network error: unable to reach the API. Check your internet connection."
	default:
		if idx := strings.IndexByte(msg, '\n'); idx > 0 {
			return strings.TrimSpace(msg[:idx])
		}
		return msg
	}
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
