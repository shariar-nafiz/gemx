package agent

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"strings"

	"github.com/tmc/langchaingo/llms"
)

// DecisionAction represents the human's choice during tool-call intervention.
type DecisionAction int

const (
	DecisionApprove DecisionAction = iota
	DecisionEdit
	DecisionDeny
	DecisionStop
)

// Decision is returned by an InterventionHandler for a sensitive tool call.
type Decision struct {
	Action     DecisionAction
	EditedArgs string
	Reason     string
}

// InterventionHandler decides whether a sensitive tool call may proceed.
type InterventionHandler interface {
	ApproveToolCall(ctx context.Context, call llms.ToolCall) (Decision, error)
}

// AutoApproveIntervenor approves every tool call without prompting.
type AutoApproveIntervenor struct{}

// ApproveToolCall always returns DecisionApprove.
func (AutoApproveIntervenor) ApproveToolCall(_ context.Context, _ llms.ToolCall) (Decision, error) {
	return Decision{Action: DecisionApprove}, nil
}

// HITLRequest is sent to a UI channel when a sensitive tool needs human approval.
type HITLRequest struct {
	Call    llms.ToolCall
	ReplyCh chan<- Decision
}

// ChannelIntervenor delegates approval to an external UI (e.g., Bubble Tea) over a channel.
type ChannelIntervenor struct {
	Requests chan<- HITLRequest
}

// ApproveToolCall sends a HITLRequest and waits for the UI's Decision or context cancellation.
func (c *ChannelIntervenor) ApproveToolCall(ctx context.Context, call llms.ToolCall) (Decision, error) {
	replyCh := make(chan Decision, 1)
	req := HITLRequest{
		Call:    call,
		ReplyCh: replyCh,
	}
	select {
	case c.Requests <- req:
	case <-ctx.Done():
		return Decision{Action: DecisionStop}, ctx.Err()
	}

	select {
	case dec := <-replyCh:
		return dec, nil
	case <-ctx.Done():
		return Decision{Action: DecisionStop}, ctx.Err()
	}
}

// TerminalIntervenor prompts the human via io.Reader/io.Writer to approve, edit, deny, or stop.
type TerminalIntervenor struct {
	in  *bufio.Reader
	out io.Writer
}

// NewTerminalIntervenor creates a TerminalIntervenor reading from in and writing to out.
func NewTerminalIntervenor(in io.Reader, out io.Writer) *TerminalIntervenor {
	return &TerminalIntervenor{
		in:  bufio.NewReader(in),
		out: out,
	}
}

// ApproveToolCall pauses the agent loop and asks the human how to handle a sensitive tool call.
func (t *TerminalIntervenor) ApproveToolCall(_ context.Context, call llms.ToolCall) (Decision, error) {
	name := "<unknown>"
	args := "{}"
	if call.FunctionCall != nil {
		name = call.FunctionCall.Name
		args = call.FunctionCall.Arguments
	}

	fmt.Fprintf(t.out, "\n[HITL] Sensitive tool requested: %s\n", name)
	fmt.Fprintf(t.out, "[HITL] Arguments: %s\n", args)

	for {
		fmt.Fprint(t.out, "[HITL] Choose [a]pprove / [e]dit JSON args / [d]eny with feedback / [s]top loop: ")
		line, err := t.in.ReadString('\n')
		if err != nil && len(line) == 0 {
			return Decision{Action: DecisionStop}, err
		}
		choice := strings.ToLower(strings.TrimSpace(line))
		switch choice {
		case "a", "approve", "":
			return Decision{Action: DecisionApprove}, nil
		case "e", "edit":
			fmt.Fprint(t.out, "[HITL] Enter replacement JSON arguments: ")
			edited, err := t.in.ReadString('\n')
			if err != nil && len(edited) == 0 {
				return Decision{Action: DecisionStop}, err
			}
			edited = strings.TrimSpace(edited)
			if !json.Valid([]byte(edited)) {
				fmt.Fprintln(t.out, "[HITL] Invalid JSON, please try again.")
				continue
			}
			return Decision{Action: DecisionEdit, EditedArgs: edited}, nil
		case "d", "deny":
			fmt.Fprint(t.out, "[HITL] Reason / guidance for the agent: ")
			reason, err := t.in.ReadString('\n')
			if err != nil && len(reason) == 0 {
				return Decision{Action: DecisionStop}, err
			}
			reason = strings.TrimSpace(reason)
			if reason == "" {
				reason = "Denied by human operator."
			}
			return Decision{Action: DecisionDeny, Reason: reason}, nil
		case "s", "stop":
			return Decision{Action: DecisionStop, Reason: "Stopped by human operator."}, nil
		default:
			fmt.Fprintf(t.out, "[HITL] Unrecognized choice %q.\n", choice)
		}
	}
}
