package assistant

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/capikit/assistant/llm"
)

// Long conversations are summarised instead of cut: older turns become one
// summary message, recent turns stay word for word. Small models (a window
// under SmallWindow) summarise earlier and shorter, since every token of their
// window is precious and their summaries get worse when long; large models
// wait longer, keep more recent turns and write a structured summary.
//
// The summary is added to the conversation as a part of its own, so what is
// stored only grows and the person still sees every message; only what is sent
// to the model changes (see History).

// SummaryPart is the type of the part that holds a summary. It is in a message
// of its own, saved with the role user, and History never sends it as it is.
const SummaryPart = "summary"

// Stored is a message of a conversation as the program keeps it.
type Stored struct {
	ID    string // what tells it from the others of the conversation
	Role  string
	Parts []llm.Part // nil: it is left out
}

// Summary says how a conversation is summarised, and what for. A program makes
// one for its Host.Compact.
type Summary struct {
	Provider llm.Provider
	Kind     string // the provider's kind, kept with the summary
	Model    string
	Window   int // the model's context window, in tokens (see Window)
	// Reasoning is what is asked of models that can reason; "off" keeps them
	// from it.
	Reasoning string
	// System tells the model whose conversation it summarises, and to write
	// only the summary.
	System string
	// Built and State are what the summary has to say about the work itself.
	// Built is for a small model ("what is already ordered (numbers and
	// dates)"), State for the section on how things are now ("the orders as
	// last changed, with their numbers"); "" is what serves any program.
	Built, State string
	// Focus is what a person asked to keep in detail.
	Focus string
}

// ErrNothingToSummarise is returned when a conversation has no message yet.
var ErrNothingToSummarise = errors.New("there is nothing to summarise yet")

// summaryMeta is stored in the summary part's Meta.
type summaryMeta struct {
	KeepFrom string `json:"keepFrom,omitempty"` // first message kept word for word
	Auto     bool   `json:"auto"`
	Messages int    `json:"messages"` // how many messages it replaced
	Focus    string `json:"focus,omitempty"`
}

// policy says when and how a conversation is summarised.
type policy struct {
	trigger float64 // share of the window that starts a summary
	keep    int     // tokens of recent turns kept word for word
	words   int     // summary length
	maxOut  int     // output tokens for the summary call
}

func policyFor(window int) policy {
	if window < SmallWindow {
		return policy{trigger: 0.6, keep: window / 6, words: 150, maxOut: 600}
	}
	return policy{trigger: 0.8, keep: min(window/4, 40000), words: 900, maxOut: 4000}
}

// Tokens estimates tokens from characters of JSON (about 3.5 a token), as Size
// and ToolsSize count them.
func Tokens(chars int) int { return chars * 2 / 7 }

// CompactAt is how many tokens of a window a conversation may take, with the
// prompt and the tools, before older turns are summarised.
func CompactAt(window int) int { return int(policyFor(window).trigger * float64(window)) }

// Window is the model's context window: asked from local servers, otherwise a
// safe value for the kind of provider.
func Window(ctx context.Context, p llm.Provider, kind, model string) int {
	if cs, ok := p.(llm.ContextSizer); ok {
		if n := cs.ContextWindow(ctx, llm.FirstModel(model)); n > 0 {
			return n
		}
	}
	switch kind {
	case "anthropic":
		return 200000
	case "openai":
		return 272000
	}
	return 128000
}

// view is the part of a conversation the model sees.
type view struct {
	summary string   // the latest summary, if any
	msgs    []Stored // messages after it, plus those it kept
}

// viewOf finds the latest summary and keeps only what follows it (and the
// recent turns it chose to keep).
func viewOf(msgs []Stored) view {
	at, keepFrom := -1, ""
	var v view
	for i, m := range msgs {
		for _, p := range m.Parts {
			if p.Type == SummaryPart {
				var meta summaryMeta
				_ = json.Unmarshal(p.Meta, &meta)
				at, keepFrom, v.summary = i, meta.KeepFrom, p.Text
			}
		}
	}
	start := at + 1
	if at >= 0 && keepFrom != "" {
		for j := at - 1; j >= 0; j-- {
			if msgs[j].ID == keepFrom {
				start = j
				break
			}
		}
	}
	for i := start; i < len(msgs); i++ {
		if i == at || msgs[i].Parts == nil {
			continue
		}
		v.msgs = append(v.msgs, msgs[i])
	}
	return v
}

const summaryIntro = "Summary of the earlier conversation (older messages were summarised to save space):\n\n"

// History is what the model sees of a conversation: the latest summary, the
// turns it kept and what came after it. A call that has no result, because the
// turn was stopped, is given one that says so.
func History(msgs []Stored) []llm.Message { return viewOf(msgs).models() }

// models turns the view into model messages; the summary opens it as a user
// message, merged with the next one when that is also from the user.
func (v view) models() []llm.Message {
	out := make([]llm.Message, 0, len(v.msgs)+1)
	if v.summary != "" {
		out = append(out, llm.Message{Role: "user", Parts: []llm.Part{{Type: "text", Text: summaryIntro + v.summary}}})
	}
	for _, m := range v.msgs {
		if n := len(out); n > 0 && m.Role == "user" && out[n-1].Role == "user" && PlainUser(llm.Message{Role: "user", Parts: m.Parts}) {
			out[n-1].Parts = append(append([]llm.Part(nil), out[n-1].Parts...), m.Parts...)
			continue
		}
		out = append(out, llm.Message{Role: m.Role, Parts: m.Parts})
	}
	return closeCalls(out)
}

// interrupted is the result given to a tool call that never got one: the
// turn was stopped while the tool ran or waited for the person (who wrote a
// new message instead of answering a question, for one).
const interrupted = "interrupted: this did not finish. The user stopped the turn or sent a new message instead of answering; do not repeat it unless the new message asks for it."

// closeCalls gives every tool call a result. Providers refuse a
// conversation where a call has none, and a model that sees one hanging
// takes it as still open.
func closeCalls(msgs []llm.Message) []llm.Message {
	out := make([]llm.Message, 0, len(msgs))
	for i, m := range msgs {
		out = append(out, m)
		if m.Role != "assistant" {
			continue
		}
		answered := map[string]bool{}
		if i+1 < len(msgs) && msgs[i+1].Role == "user" {
			for _, p := range msgs[i+1].Parts {
				if p.Type == "tool_result" {
					answered[p.ID] = true
				}
			}
		}
		var missing []llm.Part
		for _, p := range m.Parts {
			if p.Type == "tool_call" && !answered[p.ID] {
				missing = append(missing, llm.Part{Type: "tool_result", ID: p.ID, Content: interrupted, IsError: true})
			}
		}
		if len(missing) == 0 {
			continue
		}
		if i+1 < len(msgs) && msgs[i+1].Role == "user" {
			// Results first: they answer the message before this one.
			msgs[i+1].Parts = append(missing, msgs[i+1].Parts...)
		} else {
			out = append(out, llm.Message{Role: "user", Parts: missing})
		}
	}
	return out
}

// Compact is what a Host.Compact does with the messages of its conversation:
// it summarises when they pass a share of the window, or at once when the model
// refused the length (force). A summary that fails is logged and the turn goes
// on: small models still have their history cut to fit.
func (s Summary) Compact(h Host, msgs []Stored, fixed int, force bool) error {
	v := viewOf(msgs)
	if force {
		return s.write(h, v, true, true)
	}
	if Tokens(fixed+Size(v.models())) < CompactAt(s.Window) {
		return nil
	}
	if err := s.write(h, v, true, false); err != nil {
		if h.Ctx().Err() != nil {
			return h.Ctx().Err()
		}
		h.Warn("conversation summary failed", "error", err)
	}
	return nil
}

// Now summarises because a person asked, whatever the conversation's size.
func (s Summary) Now(h Host, msgs []Stored) error { return s.write(h, viewOf(msgs), false, true) }

// write asks for a summary of the view's older turns and saves it. auto marks
// it as the assistant's own; force summarises even when no turn is old enough
// to leave out (on request, or when the model refused the length).
func (s Summary) write(h Host, v view, auto, force bool) error {
	pol, small := policyFor(s.Window), s.Window < SmallWindow
	// Keep the latest turns that fit pol.keep, starting at a user message
	// so tool calls keep their results. A turn too big to keep (a long run
	// of tool calls) is summarised too, and so is one without an ID to find
	// it again by.
	keep := len(v.msgs)
	for i := len(v.msgs) - 1; i >= 0; i-- {
		if Tokens(Size(view{msgs: v.msgs[i:]}.models())) > pol.keep {
			break
		}
		if v.msgs[i].ID != "" && PlainUser(llm.Message{Role: v.msgs[i].Role, Parts: v.msgs[i].Parts}) {
			keep = i
		}
	}
	switch {
	case force && auto:
		keep = len(v.msgs) // the model refused the length: summarise it all
	case keep == 0 && !force:
		return nil // nothing old enough to summarise
	case keep == 0:
		keep = len(v.msgs)
	}
	if keep == 0 && v.summary == "" {
		return ErrNothingToSummarise
	}
	h.Emit("agent.compacting", map[string]any{"auto": auto})
	// Room for the transcript: the window minus the answer and the prompt.
	budget := max(4000, (s.Window-pol.maxOut-600)*7/2)
	text := transcript(v.summary, v.msgs[:keep], budget, small)
	resp, err := Stream(h, s.Provider, llm.Request{Model: s.Model, System: s.System,
		Messages:  []llm.Message{{Role: "user", Parts: []llm.Part{{Type: "text", Text: s.ask(text, pol, small)}}}},
		MaxTokens: pol.maxOut, Effort: "low", Reasoning: s.Reasoning}, Retries, func(llm.Event) {})
	if err != nil {
		return err
	}
	summary := strings.TrimSpace(resp.Message.Text())
	if summary == "" {
		return errors.New("the model returned an empty summary")
	}
	meta := summaryMeta{Auto: auto, Messages: keep, Focus: s.Focus}
	if keep < len(v.msgs) {
		meta.KeepFrom = v.msgs[keep].ID
	}
	mb, _ := json.Marshal(meta)
	return h.Save("user", []llm.Part{{Type: SummaryPart, Text: summary, Meta: mb}}, s.Kind, s.Model, resp.Usage)
}

func (s Summary) ask(transcript string, pol policy, small bool) string {
	var b strings.Builder
	b.WriteString("<conversation>\n")
	b.WriteString(transcript)
	b.WriteString("\n</conversation>\n\n")
	if small {
		built := cmp.Or(s.Built, "what is already done (names and key values)")
		fmt.Fprintf(&b, "In at most %d words, write: what the user wants; %s; errors still open; the next step. Plain sentences.", pol.words, built)
	} else {
		state := cmp.Or(s.State, "how things are now, with the names, ids and values that matter")
		fmt.Fprintf(&b, `Summarise the conversation above in at most %d words, with these sections:
## Goal: what the user wants, in their words where it matters.
## Decisions: choices made, preferences, things the user asked to avoid.
## Current state: %s.
## Done: what was built and tested, with the results.
## Open: errors not yet solved, questions waiting for the user.
## Next step: what the assistant was about to do.
Be specific (names, ids, values, URLs) and leave out pleasantries.`, pol.words, state)
	}
	b.WriteString(" Write in the language the user writes in.")
	if focus := strings.TrimSpace(s.Focus); focus != "" {
		fmt.Fprintf(&b, "\nKeep in detail: %s", focus)
	}
	return b.String()
}

// transcript renders messages as plain text the summariser reads (no tool
// formats, so any model can read it). Tool results are cut; when it is still
// longer than budget, the oldest lines go (the previous summary stays).
func transcript(prev string, msgs []Stored, budget int, small bool) string {
	resultCut, inputCut := 1500, 800
	if small {
		resultCut, inputCut = 300, 300
	}
	var lines []string
	for _, m := range msgs {
		for _, p := range m.Parts {
			switch {
			case p.Type == "text" && !p.Hidden && strings.TrimSpace(p.Text) != "":
				who := "Assistant"
				if m.Role == "user" {
					who = "User"
				}
				lines = append(lines, who+": "+strings.TrimSpace(p.Text))
			case p.Type == "tool_call":
				lines = append(lines, fmt.Sprintf("Assistant called %s %s", p.Name, Truncate(string(p.Input), inputCut)))
			case p.Type == "tool_result":
				state := "result"
				if p.IsError {
					state = "error"
				}
				lines = append(lines, fmt.Sprintf("  %s %s: %s", p.Name, state, Truncate(p.Content, resultCut)))
			}
		}
	}
	head := ""
	if prev != "" {
		head = "Earlier summary:\n" + prev + "\n\n"
	}
	total := len(head)
	for _, l := range lines {
		total += len(l) + 1
	}
	for len(lines) > 1 && total > budget {
		total -= len(lines[0]) + 1
		lines = lines[1:]
	}
	return head + strings.Join(lines, "\n")
}
