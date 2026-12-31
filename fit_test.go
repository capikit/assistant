package assistant

import (
	"strings"
	"testing"

	"github.com/capikit/assistant/llm"
)

func TestFitHistory(t *testing.T) {
	big := strings.Repeat("x", 5000)
	var hist []llm.Message
	for i := 0; i < 6; i++ {
		hist = append(hist,
			llm.Message{Role: "user", Parts: []llm.Part{{Type: "text", Text: "ask"}}},
			llm.Message{Role: "assistant", Parts: []llm.Part{{Type: "tool_call", ID: "c", Name: "get_order"}}},
			llm.Message{Role: "user", Parts: []llm.Part{{Type: "tool_result", ID: "c", Content: big}}},
		)
	}
	out := fitHistory(hist, 6000)
	if Size(out) > 6000 {
		t.Fatalf("history not fitted: %d", Size(out))
	}
	if !PlainUser(out[0]) {
		t.Fatal("must start at a plain user message, so no tool result is orphaned")
	}
	last := out[len(out)-1].Parts[0].Content
	if len(last) > 2600 || len(last) < 2000 {
		t.Fatalf("recent tool result should keep about 2500 chars, got %d", len(last))
	}
	if hist[2].Parts[0].Content != big {
		t.Fatal("the stored history must not change")
	}
}

// A small limit takes the short prompt and tools; a middling one only cuts the
// history, and a subagent or a plan with nothing short keeps what it has.
func TestFit(t *testing.T) {
	full := Plan{System: "a long prompt", Tools: []llm.Tool{{Name: "a"}, {Name: "b"}}, MaxOut: 64000,
		Short: &Short{System: "short", Tools: []llm.Tool{{Name: "a"}}}}
	for _, c := range []struct {
		name   string
		change func(*Plan)
		limit  int
		short  bool
		maxOut int
	}{
		{"small", func(*Plan) {}, 8000, true, 2000},
		{"smaller", func(*Plan) {}, 1000, true, 250},
		{"middling", func(*Plan) {}, 30000, false, 2048},
		{"subagent", func(p *Plan) { p.Sub = true }, 8000, false, 2000},
		{"nothing short", func(p *Plan) { p.Short = nil }, 8000, false, 2000},
	} {
		p := full
		c.change(&p)
		p.Fit(c.limit)
		p.Fit(c.limit) // again, as when the first was not small enough
		if (p.System == "short" && len(p.Tools) == 1) != c.short || (p.System == full.System && len(p.Tools) == 2) == c.short ||
			p.Small != c.limit || p.MaxOut != c.maxOut {
			t.Errorf("%s: %+v", c.name, p)
		}
		if n := smallBudget(p); n < 2000 || n > c.limit*3 {
			t.Errorf("%s: %d characters of history", c.name, n)
		}
	}
}

// One long turn loses its oldest steps, never the person's message, and
// every tool result keeps its call.
func TestDropSteps(t *testing.T) {
	hist := []llm.Message{{Role: "user", Parts: []llm.Part{{Type: "text", Text: "build it"}}}}
	for i := range 20 {
		id := string(rune('a' + i))
		hist = append(hist,
			llm.Message{Role: "assistant", Parts: []llm.Part{{Type: "tool_call", ID: id, Name: "x"}}},
			llm.Message{Role: "user", Parts: []llm.Part{{Type: "tool_result", ID: id, Content: strings.Repeat("r", 300)}}})
	}
	got := fitHistory(hist, 2500)
	if Size(got) > 2900 || got[0].Parts[0].Text != "build it" || !strings.Contains(got[0].Parts[1].Text, "left out") {
		t.Fatalf("%d characters, first %+v", Size(got), got[0])
	}
	if got[1].Parts[0].ID != got[2].Parts[0].ID || got[len(got)-1].Parts[0].ID != "t" || len(hist[0].Parts) != 1 {
		t.Fatal("a call lost its result, the newest step left, or the stored history changed")
	}
}

func TestTruncate(t *testing.T) {
	for _, c := range []struct {
		in   string
		n    int
		want string
	}{{"abc", 3, "abc"}, {"abcd", 3, "abc…[truncated]"}, {"ação", 2, "a…[truncated]"}, {"é", 0, "…[truncated]"}} {
		if got := Truncate(c.in, c.n); got != c.want {
			t.Errorf("%q cut to %d: %q", c.in, c.n, got)
		}
	}
}
