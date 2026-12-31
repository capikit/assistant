package assistant

import (
	"strings"
	"time"

	"github.com/capikit/assistant/llm"
)

// Retries is how many times a turn sends a model call at most.
const Retries = 5

// Stream calls the model, trying again with growing waits when the
// provider is rate limited, overloaded or briefly unreachable, and tells
// the user about each wait (agent.retry). A call that already produced
// output is never repeated. tries is how many times it is sent at most. A
// program uses it too, for what it asks a model beside the turn (a summary).
func Stream(h Host, p llm.Provider, req llm.Request, tries int, onEvent func(llm.Event)) (*llm.Response, error) {
	return llm.Retry(h.Ctx(), tries, func() (*llm.Response, bool, error) {
		started := false
		resp, err := llm.StreamModels(h.Ctx(), p, req, func(ev llm.Event) {
			started = true
			onEvent(ev)
		})
		return resp, started, err
	}, func(n int, wait time.Duration, err error) {
		h.Warn("model call failed; trying again", "attempt", n, "wait", wait, "error", err)
		h.Emit("agent.retry", map[string]any{"reason": retryReason(err), "attempt": n, "max": tries - 1,
			"seconds": int(wait.Round(time.Second) / time.Second)})
	})
}

// retryReason names why a call is sent again, for the user.
func retryReason(err error) string {
	switch why := llm.Problem(err); why {
	case llm.ProblemRateLimit, llm.ProblemOverloaded, llm.ProblemServer:
		return why
	}
	msg := strings.ToLower(err.Error())
	switch {
	case strings.Contains(msg, "rate limit") || strings.Contains(msg, "429"):
		return llm.ProblemRateLimit
	case strings.Contains(msg, "overloaded") || strings.Contains(msg, "529"):
		return llm.ProblemOverloaded
	case strings.Contains(msg, "http 5") || strings.Contains(msg, "500 internal"):
		return llm.ProblemServer
	}
	return llm.ProblemNetwork
}

// coalescer batches streamed text into one event every deltaEvery.
type coalescer struct {
	emit  func(string, map[string]any)
	event string
	buf   strings.Builder
	last  time.Time
}

const deltaEvery = 40 * time.Millisecond

func newCoalescer(emit func(string, map[string]any), event string) *coalescer {
	return &coalescer{emit: emit, event: event, last: time.Now()}
}

func (c *coalescer) add(s string) {
	c.buf.WriteString(s)
	if time.Since(c.last) >= deltaEvery {
		c.flush()
	}
}

func (c *coalescer) flush() {
	if c.buf.Len() == 0 {
		return
	}
	c.emit(c.event, map[string]any{"text": c.buf.String()})
	c.buf.Reset()
	c.last = time.Now()
}

// emptyAnswer reports a model answer with nothing to show or do: no text
// and no tool call (thinking alone counts as nothing).
func emptyAnswer(resp *llm.Response) bool {
	if resp.StopReason == "refusal" {
		return false
	}
	for _, p := range resp.Message.Parts {
		if p.Type == "tool_call" || (p.Type == "text" && strings.TrimSpace(p.Text) != "") {
			return false
		}
	}
	return true
}
