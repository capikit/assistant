package assistant

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/capikit/assistant/llm"
)

// model answers each request with the next of its steps, then with "done".
type model struct {
	kind  string
	steps []step
	seen  []llm.Request
}

type step func(req llm.Request, on func(llm.Event)) (*llm.Response, error)

func (m *model) Kind() string                             { return m.kind }
func (m *model) DefaultModel() string                     { return "m" }
func (m *model) Models(context.Context) ([]string, error) { return nil, nil }
func (m *model) Stream(_ context.Context, req llm.Request, on func(llm.Event)) (*llm.Response, error) {
	m.seen = append(m.seen, req)
	if n := len(m.seen); n <= len(m.steps) {
		return m.steps[n-1](req, on)
	}
	return says("done")(req, on)
}

func says(text string) step {
	return func(_ llm.Request, on func(llm.Event)) (*llm.Response, error) {
		on(llm.Event{Type: "thinking_delta", Text: "hm"})
		on(llm.Event{Type: "text_delta", Text: text})
		return &llm.Response{Message: llm.Message{Role: "assistant", Parts: []llm.Part{{Type: "text", Text: text}}}, StopReason: "end_turn"}, nil
	}
}

func calls(names ...string) step {
	return func(_ llm.Request, on func(llm.Event)) (*llm.Response, error) {
		var parts []llm.Part
		for i, n := range names {
			on(llm.Event{Type: "tool_start", Name: n})
			parts = append(parts, llm.Part{Type: "tool_call", ID: fmt.Sprint(n, i), Name: n, Input: json.RawMessage(`{}`)})
		}
		return &llm.Response{Message: llm.Message{Role: "assistant", Parts: parts}, StopReason: "tool_use"}, nil
	}
}

func fails(err error) step {
	return func(llm.Request, func(llm.Event)) (*llm.Response, error) { return nil, err }
}

// host keeps a conversation in memory.
type host struct {
	ctx  context.Context
	plan Plan
	call func(c llm.Part) string
	left []Owed

	hist      []llm.Message
	compacted []bool // the force of each call
	noSummary error
	mu        sync.Mutex
	events    []string
	warned    []string
}

func (h *host) Ctx() context.Context            { return h.ctx }
func (h *host) Plan() (Plan, error)             { return h.plan, nil }
func (h *host) History() ([]llm.Message, error) { return slices.Clone(h.hist), nil }
func (h *host) Compact(_ int, force bool) error {
	h.compacted = append(h.compacted, force)
	if force {
		return h.noSummary
	}
	return nil
}
func (h *host) Save(role string, parts []llm.Part, _, _ string, _ llm.Usage) error {
	h.hist = append(h.hist, llm.Message{Role: role, Parts: parts})
	return nil
}
func (h *host) Emit(event string, p map[string]any) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if r, ok := p["reason"]; ok {
		event += " " + r.(string)
	}
	h.events = append(h.events, event)
}
func (h *host) Call(c llm.Part) llm.Part {
	out := "[]"
	if h.call != nil {
		out = h.call(c)
	}
	return llm.Part{Type: "tool_result", ID: c.ID, Name: c.Name, Content: out}
}
func (h *host) Left() (Owed, error) {
	if len(h.left) == 0 {
		return Owed{}, nil
	}
	next := h.left[0]
	h.left = h.left[1:]
	return next, nil
}
func (h *host) Warn(msg string, _ ...any) { h.warned = append(h.warned, msg) }

// has counts the events of a kind.
func (h *host) has(event string) int {
	n := 0
	for _, e := range h.events {
		if e == event {
			n++
		}
	}
	return n
}

func (h *host) last() string { return h.hist[len(h.hist)-1].Text() }

var models atomic.Int32

// turn runs a turn of the model's steps, with waits that take no time. Each
// has a kind of its own: what one model is learned to refuse is remembered.
func turn(t *testing.T, change func(*host), steps ...step) (*host, *model, error) {
	t.Helper()
	m := &model{kind: fmt.Sprint("fake ", models.Add(1)), steps: steps}
	h := &host{plan: Plan{Provider: m, Kind: m.kind, Model: "m", System: strings.Repeat("s", 400), MaxSteps: 10, MaxOut: 64000,
		Tools: []llm.Tool{{Name: "list_orders"}, {Name: "make_order"}}, ReadOnly: []string{"list_orders"}},
		hist: []llm.Message{{Role: "user", Parts: []llm.Part{{Type: "text", Text: "go"}}}}}
	if change != nil {
		change(h)
	}
	var err error
	synctest.Test(t, func(t *testing.T) {
		if h.ctx == nil {
			h.ctx = t.Context()
		}
		err = Run(h)
	})
	return h, m, err
}

func lastText(req llm.Request) string { return req.Messages[len(req.Messages)-1].Text() }

// The model's calls are run, their results go back to it, and its last words
// end the turn.
func TestTurn(t *testing.T) {
	h, m, err := turn(t, func(h *host) {
		h.call = func(c llm.Part) string { return "result of " + c.Name }
	}, calls("list_orders", "make_order"), says("Two orders."))
	if err != nil || h.last() != "Two orders." || len(h.hist) != 4 {
		t.Fatalf("%v %+v", err, h.hist)
	}
	if r := m.seen[1].Messages[2].Parts; len(r) != 2 || r[0].Content != "result of list_orders" || r[1].ID != "make_order1" {
		t.Errorf("what went back: %+v", r)
	}
	if h.has("agent.tool") != 2 || h.has("agent.delta") != 1 || h.has("agent.thinking") != 1 || len(h.compacted) != 2 {
		t.Errorf("events %v, summaries %v", h.events, h.compacted)
	}
	if h.hist[1].Role != "assistant" || h.hist[2].Role != "user" {
		t.Errorf("roles: %+v", h.hist)
	}
}

// What the plan says may run side by side does; the rest one after the other.
func TestParallelCalls(t *testing.T) {
	var mu sync.Mutex
	now, most := map[string]int{}, map[string]int{}
	h, _, err := turn(t, func(h *host) {
		h.plan.Parallel = []string{"hand_over"}
		h.call = func(c llm.Part) string {
			mu.Lock()
			now[c.Name]++
			most[c.Name] = max(most[c.Name], now[c.Name])
			mu.Unlock()
			time.Sleep(time.Second)
			mu.Lock()
			now[c.Name]--
			mu.Unlock()
			return c.ID
		}
	}, calls("hand_over", "make_order", "hand_over", "make_order"))
	if err != nil || most["hand_over"] != 2 || most["make_order"] != 1 {
		t.Fatalf("%v, at once: %v", err, most)
	}
	for i, p := range h.hist[2].Parts { // in the order they were asked for
		if p.Content != h.hist[1].Parts[i].ID {
			t.Errorf("result %d is of %s", i, p.Content)
		}
	}
}

// A call cut half way is not run: the model is told to send it again.
func TestCutOffCall(t *testing.T) {
	ran := 0
	h, _, err := turn(t, func(h *host) { h.call = func(llm.Part) string { ran++; return "" } },
		func(req llm.Request, on func(llm.Event)) (*llm.Response, error) {
			r, err := calls("make_order")(req, on)
			r.StopReason = "max_tokens"
			return r, err
		})
	if p := h.hist[2].Parts[0]; err != nil || ran != 0 || !p.IsError || p.ID != "make_order0" || !strings.Contains(p.Content, "cut off") {
		t.Fatalf("%v, ran %d times, %+v", err, ran, h.hist[2])
	}
}

// At the step limit the person gets a message saying what was done, written by
// the model; when it has nothing to say, a plain one. A subagent leaves none.
func TestStepLimit(t *testing.T) {
	for _, c := range []struct {
		says, want string
		sub        bool
	}{{"I made one order.", "I made one order.", false}, {"  ", "I stopped here before finishing", false}, {"unheard", "", true}} {
		h, m, err := turn(t, func(h *host) { h.plan.MaxSteps, h.plan.Sub = 2, c.sub },
			calls("list_orders"), calls("make_order"), says(c.says))
		if err == nil || !strings.Contains(err.Error(), "step limit") || !strings.HasPrefix(h.last(), c.want) {
			t.Fatalf("%v, last message %q", err, h.last())
		}
		if c.sub {
			if len(m.seen) != 2 || len(h.compacted) != 0 {
				t.Errorf("a subagent was asked %d times, summaries %v", len(m.seen), h.compacted)
			}
			continue
		}
		if ask := lastText(m.seen[2]); !strings.Contains(ask, "step limit") {
			t.Errorf("the model was not told: %q", ask)
		}
		if n := len(h.hist); h.hist[n-2].Role != "user" || len(h.hist[n-2].Parts) != 1 {
			t.Errorf("the note was kept in the conversation: %+v", h.hist[n-2])
		}
	}
}

// A model that takes little is asked for the closing message in a request that
// fits, like those of the steps, with the note and the newest result in it.
func TestStepLimitOfASmallModel(t *testing.T) {
	ran, steps := 0, []step{}
	for range 6 {
		steps = append(steps, calls("make_order"))
	}
	h, m, err := turn(t, func(h *host) {
		h.plan.MaxSteps = len(steps)
		h.plan.Fit(3000)
		h.call = func(llm.Part) string {
			ran++
			return fmt.Sprint("order ", ran, strings.Repeat(" r", 2000))
		}
	}, append(steps, says("Six orders."))...)
	if err == nil || !strings.Contains(err.Error(), "step limit") || h.last() != "Six orders." {
		t.Fatalf("%v, last message %q", err, h.last())
	}
	last := m.seen[len(steps)]
	if n, most := Size(last.Messages), smallBudget(h.plan); n > most {
		t.Errorf("a conversation of %d characters, where %d fit", n, most)
	}
	parts := last.Messages[len(last.Messages)-1].Parts
	if len(parts) != 2 || !strings.HasPrefix(parts[0].Content, "order 6") || !strings.Contains(parts[1].Text, "step limit") {
		t.Errorf("the last message: %+v", parts)
	}
}

// A model that only repeats itself is told, refused, and then stopped.
func TestStuckTurnEnds(t *testing.T) {
	ran := 0
	var steps []step
	for range 6 {
		steps = append(steps, calls("list_orders"))
	}
	h, m, err := turn(t, func(h *host) { h.call = func(llm.Part) string { ran++; return "[]" } }, append(steps, says("I am stuck."))...)
	if err == nil || !strings.Contains(err.Error(), "kept repeating") || ran != 3 || h.last() != "I am stuck." || len(m.seen) != 7 {
		t.Fatalf("%v, ran %d times, asked %d, last %q", err, ran, len(m.seen), h.last())
	}
}

// What goes wrong for a moment is asked again, some times; the person is told
// each time, and nothing half said is kept.
func TestAskedAgain(t *testing.T) {
	stall, silent := &llm.StallError{Provider: "x"}, &llm.SilentError{Provider: "x"}
	half := func(_ llm.Request, on func(llm.Event)) (*llm.Response, error) {
		on(llm.Event{Type: "text_delta", Text: "half an"})
		return nil, stall
	}
	nothing := says(" ")
	for _, c := range []struct {
		name, event string
		step        step
		times       int // how many are borne
		err         string
	}{
		{"stalled", "agent.retry stalled", half, 3, "stopped coming"},
		{"silent", "agent.retry silent", fails(silent), 3, "no answer after"},
		{"empty", "agent.retry empty", nothing, 2, "answered with nothing"},
		{"busy", "agent.retry overloaded", fails(&llm.HTTPError{Status: 503}), 4, "HTTP 503"},
		{"limited", "agent.retry rate_limit", fails(&llm.HTTPError{Status: 429}), 4, "HTTP 429"},
		{"broken", "agent.retry server", fails(&llm.HTTPError{Status: 500}), 4, "HTTP 500"},
	} {
		steps := slices.Repeat([]step{c.step}, c.times)
		h, _, err := turn(t, nil, append(steps, says("whole"))...)
		if err != nil || h.last() != "whole" || len(h.hist) != 2 || h.has(c.event) != c.times {
			t.Errorf("%s: %v %+v %v", c.name, err, h.hist, h.events)
		}
		_, _, err = turn(t, nil, append(steps, c.step)...)
		if err == nil || !strings.Contains(err.Error(), c.err) {
			t.Errorf("%s once more: %v", c.name, err)
		}
	}
	if h, _, err := turn(t, nil, fails(&llm.HTTPError{Status: 401})); err == nil || len(h.events) != 0 {
		t.Errorf("a refused key: %v %v", err, h.events)
	}
}

// A conversation the model refuses as too long is summarised once, whole.
func TestTooLongForTheModel(t *testing.T) {
	long := &llm.HTTPError{Status: 400, Body: "maximum context length is 8000 tokens"}
	h, _, err := turn(t, nil, fails(long), says("ok"))
	if err != nil || h.has("agent.retry context") != 1 || !slices.Contains(h.compacted, true) {
		t.Fatalf("%v %v %v", err, h.events, h.compacted)
	}
	if _, _, err := turn(t, nil, fails(long), fails(long)); !errors.Is(err, long) {
		t.Errorf("still too long: %v", err)
	}
	_, _, err = turn(t, func(h *host) { h.noSummary = errors.New("no room") }, fails(long))
	if !errors.Is(err, long) || !strings.Contains(err.Error(), "no room") {
		t.Errorf("no summary: %v", err)
	}
}

// A plan that takes only small requests gets smaller ones, with the short
// prompt and tools, and the next turn starts small.
func TestPlanThatTakesLittle(t *testing.T) {
	h, m, err := turn(t, func(h *host) {
		h.plan.Short = &Short{System: "short", Tools: []llm.Tool{{Name: "list_orders"}}}
	}, fails(&llm.HTTPError{Status: 413, Body: "tokens per minute (TPM): Limit 4000, Requested 9000"}), says("ok"))
	if err != nil || h.has("agent.retry smaller") != 1 {
		t.Fatalf("%v %v", err, h.events)
	}
	if r := m.seen[1]; r.System != "short" || len(r.Tools) != 1 || r.MaxTokens != 1000 {
		t.Errorf("the smaller request: %+v", r)
	}
	h.hist, m.steps = h.hist[:1], nil
	synctest.Test(t, func(t *testing.T) {
		h.ctx = t.Context()
		if err := Run(h); err != nil || m.seen[2].System != "short" {
			t.Errorf("the next turn: %v %+v", err, m.seen[2])
		}
	})
	// When nothing fits, the turn ends with the reason.
	never := fails(&llm.HTTPError{Status: 413, Body: "tokens per minute (TPM): Limit 1, Requested 9000"})
	h, m, err = turn(t, func(h *host) { h.plan.Model = "other" }, never, never, never, never, never)
	if llm.Problem(err) != llm.ProblemTooLarge || len(m.seen) != 4 {
		t.Errorf("%v after %d requests", err, len(m.seen))
	}
}

// What a turn still owes is asked for beside the conversation. A look that
// finds all well leaves no trace; one that leads to something is kept.
func TestWhatIsLeft(t *testing.T) {
	ask := Owed{Ask: "one more page"}
	h, m, err := turn(t, func(h *host) { h.left = []Owed{ask} }, says("first"), says("second"))
	if err != nil || len(h.hist) != 4 || !h.hist[2].Parts[0].Hidden || lastText(m.seen[1]) != ask.Ask || h.last() != "second" {
		t.Fatalf("%v %+v", err, h.hist)
	}
	for _, c := range []struct {
		name  string
		wrong bool
		look  step
		kept  int
	}{
		{"all well", false, says("OK."), 2},
		{"the same words again", false, says("I made it, as I said."), 2},
		{"known to be wrong, and nothing to add", true, says("ok"), 2},
		{"known to be wrong", true, says("One of them failed, I should have said so."), 4},
		{"it corrects something", false, calls("make_order"), 6},
		{"it cannot look", false, fails(&llm.HTTPError{Status: 401}), 2},
	} {
		h, _, err := turn(t, func(h *host) { h.left = []Owed{{Ask: "look", Look: true, Wrong: c.wrong}} }, says("I made it."), c.look, says("Corrected."))
		if err != nil || len(h.hist) != c.kept || h.has("agent.checking") != 1 {
			t.Errorf("%s: %v, %d messages, %v", c.name, err, len(h.hist), h.events)
		}
	}
}

// A model that declines ends the turn with what it said.
func TestRefusal(t *testing.T) {
	h, _, err := turn(t, nil, func(llm.Request, func(llm.Event)) (*llm.Response, error) {
		return &llm.Response{StopReason: "refusal", Message: llm.Message{Role: "assistant"}}, nil
	})
	if err != nil || len(h.hist) != 2 {
		t.Fatalf("%v %+v", err, h.hist)
	}
}

// A stopped turn ends at once, and what its tools gave is not kept.
func TestStoppedTurn(t *testing.T) {
	ctx, stop := context.WithCancel(context.Background())
	h, _, err := turn(t, func(h *host) {
		h.ctx = ctx
		h.call = func(llm.Part) string { stop(); return "" }
	}, calls("make_order", "make_order"))
	if !errors.Is(err, context.Canceled) || len(h.hist) != 2 {
		t.Fatalf("%v %+v", err, h.hist)
	}
}

// A plan reaches a process of its own whole, but for the provider.
func TestPlanCrossesAsJSON(t *testing.T) {
	p := Plan{Provider: &model{}, Kind: "k", Model: "m", System: "s", Tools: []llm.Tool{{Name: "a", Schema: map[string]any{"type": "object"}}},
		ReadOnly: []string{"a"}, Live: []string{"b"}, Parallel: []string{"c"}, Short: &Short{System: "x", Tools: []llm.Tool{{Name: "a"}}},
		MaxSteps: 1, MaxOut: 2, Small: 3, Effort: "low", Reasoning: "off", Sub: true}
	b, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var got Plan
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	p.Provider = nil
	if want, have := fmt.Sprintf("%+v %+v", p, *p.Short), fmt.Sprintf("%+v %+v", got, *got.Short); strings.ReplaceAll(want, fmt.Sprintf("%p", p.Short), "") != strings.ReplaceAll(have, fmt.Sprintf("%p", got.Short), "") {
		t.Errorf("sent %s\ngot  %s", want, have)
	}
}
