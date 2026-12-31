package assistant

import (
	"encoding/json"
	"unicode/utf8"

	"github.com/capikit/assistant/llm"
)

// Small local models (a few billion parameters, 4k–16k tokens of context)
// cannot take a full prompt and dozens of tools: together they fill an 8k
// window before the conversation starts, and a CPU reads them for minutes. For
// them, and for accounts whose plan takes only small requests, a turn uses the
// plan's short prompt and tools, with tool results cut and old turns dropped.

// SmallWindow is the size (tokens) under which a request is small.
const SmallWindow = 24576

// Fit turns a plan into one that fits requests of limit tokens: the history is
// cut to fit and, when the limit is under SmallWindow, the short prompt and
// tools take the place of the full ones. A subagent keeps its own few tools.
func (p *Plan) Fit(limit int) {
	p.Small = limit
	p.MaxOut = min(p.MaxOut, 2048, limit/4)
	if limit >= SmallWindow || p.Sub || p.Short == nil {
		return
	}
	p.System, p.Tools = p.Short.System, p.Short.Tools
}

// smallBudget is how many characters of history fit a small request beside
// the prompt, the tools and the answer (about 3 characters a token here:
// tool calls and other languages take more tokens than English prose).
func smallBudget(p Plan) int {
	return max(2000, (p.Small-p.MaxOut)*3-len(p.System)-ToolsSize(p.Tools))
}

// fitHistory makes a conversation fit about budget characters: tool results
// are cut (old ones hard), then the oldest turns are dropped, always starting
// again at a plain user message so tool calls keep their results.
func fitHistory(hist []llm.Message, budget int) []llm.Message {
	out := make([]llm.Message, len(hist))
	for i, m := range hist {
		limit := 400
		if i >= len(hist)-2 {
			limit = 2500
		}
		parts := make([]llm.Part, len(m.Parts))
		for j, p := range m.Parts {
			if p.Type == "tool_result" {
				p.Content = Truncate(p.Content, limit)
			}
			parts[j] = p
		}
		out[i] = llm.Message{Role: m.Role, Parts: parts}
	}
	for Size(out) > budget {
		next := -1
		for i := 1; i < len(out); i++ {
			if PlainUser(out[i]) {
				next = i
				break
			}
		}
		if next < 0 {
			break
		}
		out = out[next:]
	}
	return dropSteps(out, budget)
}

const droppedNote = "[Earlier steps of this message were left out to fit the model's limit. What they did stays done: look with the tools instead of repeating it.]"

// dropSteps shortens one long turn: the oldest pairs of tool calls and
// their results leave, the person's message and the newest pair stay.
func dropSteps(out []llm.Message, budget int) []llm.Message {
	dropped := false
	for len(out) > 3 && Size(out) > budget && out[1].Role == "assistant" && !PlainUser(out[2]) {
		out = append([]llm.Message{out[0]}, out[3:]...)
		dropped = true
	}
	if dropped {
		out[0].Parts = append(append([]llm.Part{}, out[0].Parts...), llm.Part{Type: "text", Text: "\n" + droppedNote, Hidden: true})
	}
	return out
}

// PlainUser reports whether a message is what a person wrote, not the results
// of tools: a conversation can be cut before it.
func PlainUser(m llm.Message) bool {
	if m.Role != "user" {
		return false
	}
	for _, p := range m.Parts {
		if p.Type == "tool_result" {
			return false
		}
	}
	return true
}

// Size is how many characters a conversation takes in a request.
func Size(ms []llm.Message) int {
	b, _ := json.Marshal(ms)
	return len(b)
}

// ToolsSize is how many characters tools take in a request.
func ToolsSize(tools []llm.Tool) int {
	b, _ := json.Marshal(tools)
	return len(b)
}

// Truncate cuts a text to about n bytes, never inside a character, and says
// that it was cut.
func Truncate(s string, n int) string {
	if len(s) > n {
		for n > 0 && !utf8.RuneStart(s[n]) {
			n--
		}
		return s[:n] + "…[truncated]"
	}
	return s
}
