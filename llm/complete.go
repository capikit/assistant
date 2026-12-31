package llm

import (
	"context"
	"errors"
	"strings"
)

// Complete sends a request and gives the whole answer at once, trying again
// while the provider is busy or briefly unreachable. When the server rejects
// options it may not know (a JSON schema, a temperature: older
// OpenAI-compatible servers, reasoning models), it sends the request once
// more without them: who asks for a schema checks the answer too.
func Complete(ctx context.Context, p Provider, r Request) (*Response, error) {
	resp, err := completeRetrying(ctx, p, r)
	if err == nil || (r.Schema == nil && r.Temperature == nil) || !rejectedRequest(err) {
		return resp, err
	}
	r.Schema, r.Temperature = nil, nil
	return completeRetrying(ctx, p, r)
}

// completeRetrying sends a request, trying again up to three times when the
// provider is busy or briefly unreachable.
func completeRetrying(ctx context.Context, p Provider, r Request) (*Response, error) {
	return Retry(ctx, 4, func() (*Response, bool, error) {
		resp, err := StreamModels(ctx, p, r, func(Event) {})
		return resp, false, err
	}, nil)
}

// rejectedRequest tells whether an error is the server refusing the
// request's shape (HTTP 400/422), not a network or auth failure.
func rejectedRequest(err error) bool {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}
	s := err.Error()
	return strings.Contains(s, "HTTP 400") || strings.Contains(s, "HTTP 422") ||
		strings.Contains(s, "400 Bad Request") || strings.Contains(s, "invalid_request_error")
}

// SupportsTools tells whether a provider can call the tools of a request: API
// providers can; agents with their own loop (Codex CLI, Claude Code,
// Antigravity, OpenCode) reach the program's tools only in ExternalAgent.Turn.
func SupportsTools(p Provider) bool {
	_, external := p.(ExternalAgent)
	return !external
}
