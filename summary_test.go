package assistant

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
	"testing/synctest"

	"github.com/capikit/assistant/llm"
)

func text(s string) llm.Part { return llm.Part{Type: "text", Text: s} }

func stored(id, role string, parts ...llm.Part) Stored {
	return Stored{ID: id, Role: role, Parts: parts}
}

func TestHistoryUsesLatestSummary(t *testing.T) {
	meta, _ := json.Marshal(summaryMeta{KeepFrom: "u2", Messages: 2})
	got := History([]Stored{
		stored("u1", "user", text("old request")),
		stored("a1", "assistant", text("old answer")),
		stored("u2", "user", text("recent request")),
		stored("a2", "assistant", text("recent answer")),
		stored("s1", "user", llm.Part{Type: SummaryPart, Text: "the gist", Meta: meta}),
		stored("x", "user"), // it could not be read
		stored("u3", "user", text("new request")),
	})
	if len(got) != 3 {
		t.Fatalf("want summary+u2, a2, u3; got %d messages: %+v", len(got), got)
	}
	if !strings.Contains(got[0].Parts[0].Text, "the gist") || got[0].Parts[1].Text != "recent request" {
		t.Fatalf("summary should open the history merged with the first kept user message: %+v", got[0])
	}
	if got[2].Role != "user" || got[2].Parts[0].Text != "new request" {
		t.Fatalf("messages after the summary follow: %+v", got[2])
	}
	for _, m := range got {
		for _, p := range m.Parts {
			if p.Type == SummaryPart || strings.Contains(p.Text, "old request") || strings.Contains(p.Text, "old answer") {
				t.Fatalf("summarised messages must not reach the model: %+v", got)
			}
		}
	}
	if got := History([]Stored{stored("u1", "user", text("hi"))}); len(got) != 1 || got[0].Parts[0].Text != "hi" {
		t.Fatalf("without a summary: %+v", got)
	}
}

// A tool call left without a result (the turn was stopped, or the person
// wrote instead of answering) gets one before the conversation goes to a model.
func TestCloseCalls(t *testing.T) {
	call := func(id string) llm.Part { return llm.Part{Type: "tool_call", ID: id, Name: "ask_user"} }
	msgs := closeCalls([]llm.Message{
		{Role: "user", Parts: []llm.Part{text("build it")}},
		{Role: "assistant", Parts: []llm.Part{call("a"), call("b")}},
		{Role: "user", Parts: []llm.Part{{Type: "tool_result", ID: "a", Content: "{}"}}},
		{Role: "assistant", Parts: []llm.Part{call("c")}},
		{Role: "user", Parts: []llm.Part{text("something else")}},
		{Role: "assistant", Parts: []llm.Part{call("d")}},
	})
	if len(msgs) != 7 {
		t.Fatalf("%d messages", len(msgs))
	}
	if p := msgs[2].Parts; len(p) != 2 || p[0].ID != "b" || !p[0].IsError || p[1].ID != "a" {
		t.Fatalf("second call of a message not closed: %+v", p)
	}
	if p := msgs[4].Parts; len(p) != 2 || p[0].Type != "tool_result" || p[0].ID != "c" || p[1].Text != "something else" {
		t.Fatalf("call before a new message not closed: %+v", p)
	}
	if p := msgs[6].Parts; msgs[6].Role != "user" || len(p) != 1 || p[0].ID != "d" {
		t.Fatalf("last call not closed: %+v", msgs[6])
	}
}

func TestTranscriptDropsOldestPastBudget(t *testing.T) {
	out := transcript("before", []Stored{
		stored("u1", "user", text(strings.Repeat("a", 500)), llm.Part{Type: "text", Text: "canvas note", Hidden: true}),
		stored("a1", "assistant", llm.Part{Type: "tool_call", Name: "get_order", Input: json.RawMessage(`{}`)}),
		stored("u2", "user", llm.Part{Type: "tool_result", Name: "get_order", Content: strings.Repeat("r", 5000)}),
	}, 2000, true)
	if !strings.HasPrefix(out, "Earlier summary:\nbefore") {
		t.Fatalf("the earlier summary must stay: %q", out[:40])
	}
	if strings.Contains(out, "canvas note") {
		t.Fatal("hidden context notes are left out")
	}
	if !strings.Contains(out, "get_order result") || len(out) > 2000 {
		t.Fatalf("tool results are cut and the text fits the budget (%d): %q", len(out), out)
	}
}

func TestPolicyBySize(t *testing.T) {
	small, big := policyFor(8192), policyFor(200000)
	if small.trigger >= big.trigger || small.words >= big.words || small.keep >= big.keep {
		t.Fatalf("small models summarise earlier and shorter: %+v %+v", small, big)
	}
}

// keeper is a host that keeps its messages with an ID.
type keeper struct {
	host
	msgs []Stored
}

func (k *keeper) Save(role string, parts []llm.Part, kind, model string, u llm.Usage) error {
	k.msgs = append(k.msgs, stored("s", role, parts...))
	return k.host.Save(role, parts, kind, model, u)
}

// summarise runs one summary over old turns of a conversation and a recent one.
func summarise(t *testing.T, ids bool, window int, do func(k *keeper, s Summary) error, steps ...step) (*keeper, *model, error) {
	t.Helper()
	m := &model{kind: "fake summary", steps: steps}
	k := &keeper{}
	for _, n := range []string{"1", "2", "3"} {
		id := ""
		if ids {
			id = "u" + n
		}
		long := strings.Repeat("a", 2*window)
		if n == "3" {
			long = "short"
		}
		k.msgs = append(k.msgs, stored(id, "user", text("request "+n)), stored("", "assistant", text(long)))
	}
	var err error
	synctest.Test(t, func(t *testing.T) {
		k.ctx = t.Context()
		err = do(k, Summary{Provider: m, Kind: m.kind, Model: "m", Window: window, System: "Summarise.", Focus: "the numbers"})
	})
	return k, m, err
}

func TestSummary(t *testing.T) {
	compact := func(k *keeper, s Summary) error { return s.Compact(k, k.msgs, 0, false) }
	k, m, err := summarise(t, true, 8000, compact, says(" the gist "))
	if err != nil || len(m.seen) != 1 || k.has("agent.compacting") != 1 {
		t.Fatalf("%v, asked %d, %v", err, len(m.seen), k.events)
	}
	ask := lastText(m.seen[0])
	for _, want := range []string{"User: request 2", "at most 150 words", "what is already done", "Keep in detail: the numbers"} {
		if !strings.Contains(ask, want) {
			t.Errorf("no %q in %s", want, ask)
		}
	}
	if strings.Contains(ask, "request 3") {
		t.Error("a recent turn was summarised")
	}
	if h := History(k.msgs); len(h) != 2 || !strings.HasSuffix(h[0].Parts[0].Text, "the gist") || h[0].Parts[1].Text != "request 3" {
		t.Errorf("the conversation is now %+v", h)
	}

	// There is nothing to do well under the window, and a person can still ask.
	k, m, err = summarise(t, true, 8000, func(k *keeper, s Summary) error { s.Window = 1000000; return s.Compact(k, k.msgs, 0, false) })
	if err != nil || len(m.seen) != 0 || len(k.msgs) != 6 {
		t.Errorf("a conversation far from the window: %v, asked %d", err, len(m.seen))
	}
	k, m, err = summarise(t, true, 200000, func(k *keeper, s Summary) error { s.State = "the orders"; return s.Now(k, k.msgs) }, says("gist"))
	if err != nil || !strings.Contains(lastText(m.seen[0]), "## Current state: the orders.\n") || len(k.msgs) != 7 {
		t.Errorf("because a person asked: %v", err)
	}
	// The model refused the length: all of it is summarised.
	k, _, err = summarise(t, true, 8000, func(k *keeper, s Summary) error { return s.Compact(k, k.msgs, 0, true) }, says("gist"))
	if h := History(k.msgs); err != nil || len(h) != 1 || len(h[0].Parts) != 1 {
		t.Errorf("a refused length: %v %+v", err, h)
	}
	// Messages without an ID cannot be kept apart, so they are in the summary.
	k, m, err = summarise(t, false, 8000, compact, says("gist"))
	if err != nil || !strings.Contains(lastText(m.seen[0]), "request 3") || len(History(k.msgs)) != 1 {
		t.Errorf("without IDs: %v", err)
	}
}

// A summary that fails leaves the conversation as it is.
func TestSummaryThatFails(t *testing.T) {
	compact := func(k *keeper, s Summary) error { return s.Compact(k, k.msgs, 0, false) }
	now := func(k *keeper, s Summary) error { return s.Now(k, k.msgs) }
	k, _, err := summarise(t, true, 8000, compact, says(" "))
	if err != nil || len(k.warned) != 1 || len(k.msgs) != 6 {
		t.Errorf("in a turn: %v, warned %v", err, k.warned)
	}
	if k, _, err = summarise(t, true, 8000, now, says(" ")); err == nil || len(k.msgs) != 6 {
		t.Errorf("an empty summary: %v", err)
	}
	refused := &llm.HTTPError{Status: 401}
	if _, _, err = summarise(t, true, 8000, now, fails(refused)); !errors.Is(err, refused) {
		t.Errorf("a refused key: %v", err)
	}
	if _, _, err = summarise(t, true, 8000, func(k *keeper, s Summary) error { return s.Now(k, nil) }); !errors.Is(err, ErrNothingToSummarise) {
		t.Errorf("an empty conversation: %v", err)
	}
}

type sized struct {
	model
	window int
}

func (s *sized) ContextWindow(context.Context, string) int { return s.window }

func TestWindow(t *testing.T) {
	for _, c := range []struct {
		p    llm.Provider
		kind string
		want int
	}{{&sized{window: 4096}, "ollama", 4096}, {&sized{}, "ollama", 128000}, {&model{}, "anthropic", 200000}, {&model{}, "openai", 272000}} {
		if got := Window(t.Context(), c.p, c.kind, "a, b"); got != c.want {
			t.Errorf("%s: %d, want %d", c.kind, got, c.want)
		}
	}
	if CompactAt(8192) != 4915 || CompactAt(128000) != 102400 || Tokens(700) != 200 {
		t.Error("the share of a window")
	}
}
