// Package assistant is the loop of an AI assistant: it asks a model, runs the
// tools the model calls, gives it the results, and goes on until the model
// answers. What the assistant is for, its tools and its conversation belong to
// the program that uses it, its Host. Package llm has the models.
package assistant

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/capikit/assistant/llm"
)

// Host is everything one turn's model loop needs from the program. The loop
// (Run) talks to the model and decides what to do next; the program keeps the
// conversation, runs the tools and tells the people watching. Nothing else
// crosses between them, so the loop can run in the program's process or in a
// process of its own.
type Host interface {
	// Ctx ends when the turn is stopped.
	Ctx() context.Context
	// Plan says which model answers this turn and what it is told.
	Plan() (Plan, error)
	// History is the conversation as the model sees it now.
	History() ([]llm.Message, error)
	// Compact summarises older messages when the conversation nears the
	// model's window (fixed: the size of the prompt and tools, as Size and
	// ToolsSize count it), or at once when force is set (the model refused the
	// conversation as too long). Summary.Compact does it; a program that makes
	// no summaries returns nil.
	Compact(fixed int, force bool) error
	// Save adds a message to the conversation: the model's (role assistant,
	// with its provider's kind and the model that wrote it), or the results of
	// its calls and what it was asked beside them (role user).
	Save(role string, parts []llm.Part, kind, model string, u llm.Usage) error
	// Emit tells the people watching what is happening:
	//   agent.delta, agent.thinking  text: more of the answer, of the thinking
	//   agent.tool                   name, status "preparing": a call is being written
	//   agent.checking               the model looks over what it did
	//   agent.retry                  reason, attempt, max, seconds: it is asked again
	//   agent.compacting             auto: older messages are being summarised
	Emit(event string, payload map[string]any)
	// Call runs a tool and returns its result: a tool_result with the ID of
	// the call. It may be called from several goroutines (see Plan.Parallel).
	Call(c llm.Part) llm.Part
	// Left is what the turn still owes when the model says it is done.
	Left() (Owed, error)
	// Warn logs something that went wrong without ending the turn; args are
	// those of log/slog.
	Warn(msg string, args ...any)
}

// Owed is what the model is asked, without the person seeing it, when it
// says it is done. The zero value lets the turn end.
type Owed struct {
	Ask string `json:"ask,omitempty"`
	// Look: it is to look over what it did. When all is well it says so and
	// the turn ends with the message it had already written; the person sees
	// nothing of it.
	Look bool `json:"look,omitempty"`
	// Wrong: something is known to be wrong, so words alone count too: they
	// tell the person what the first message left out.
	Wrong bool `json:"wrong,omitempty"`
}

// Plan is what a turn runs with. All but the provider crosses to a process of
// its own as JSON; there it is built again from its llm.Spec.
type Plan struct {
	Provider llm.Provider `json:"-"`
	Kind     string       `json:"kind"` // the provider's kind, kept with each answer
	Model    string       `json:"model"`
	System   string       `json:"system"`
	Tools    []llm.Tool   `json:"tools"`
	// ReadOnly names the tools that change nothing: any other that works makes
	// every call worth making again.
	ReadOnly []string `json:"readOnly,omitempty"`
	// Live names those that read what changes by itself (a run that is going
	// on): the same call may be made more often, with a wait before it.
	Live []string `json:"live,omitempty"`
	// Parallel names those whose calls in one answer run side by side, instead
	// of one after the other.
	Parallel []string `json:"parallel,omitempty"`
	// Short takes the place of System and Tools when a request may hold little
	// (see Fit); nil: they stay.
	Short *Short `json:"short,omitempty"`
	// MaxSteps is how many times the model is asked at most.
	MaxSteps int `json:"maxSteps"`
	// MaxOut is the most tokens one answer may have.
	MaxOut int `json:"maxOut"`
	// Small is the most a request may hold, in tokens, when that is little: a
	// small local model's window, or what the account's plan takes (0
	// otherwise). The history is cut to fit. Fit sets it.
	Small int `json:"small,omitempty"`
	// Effort is what the model is asked for; Reasoning what the person chose.
	Effort    string `json:"effort,omitempty"`
	Reasoning string `json:"reasoning,omitempty"`
	// Sub marks a subagent's turn: no summaries, no closing message, and its
	// own few tools whatever a request may hold.
	Sub bool `json:"sub,omitempty"`
}

// Short is what a model with a small window gets: a short prompt and the few
// tools it needs.
type Short struct {
	System string     `json:"system"`
	Tools  []llm.Tool `json:"tools"`
}

// maxStalls is how many times one turn asks a step again after its answer
// stopped coming half way.
const maxStalls = 3

// maxSilent is how many times one turn asks a step again after no model
// of the list began to answer (a hosted queue that is full for a while).
const maxSilent = 3

// maxShrinks is how many times one turn makes its requests smaller for a
// provider that refuses them as too large.
const maxShrinks = 3

// Run is the model loop of one turn: ask the model, run the tools it
// calls, give it the results, until it answers without calling any.
func Run(h Host) error {
	p, err := h.Plan()
	if err != nil {
		return err
	}
	ctx := h.Ctx()
	overflowed := false
	empty := 0
	stalled, silent, shrunk := 0, 0, 0
	// The provider said lately that this account's plan takes only small
	// requests: do not send a large one to hear it again.
	if n := llm.RequestLimit(p.Provider, p.Model); n > 0 && (p.Small == 0 || n < p.Small) {
		p.Fit(n)
	}
	same := &repeats{reads: set(p.ReadOnly), live: set(p.Live)}
	parallel := set(p.Parallel)
	stuck := 0
	var look Owed // what this step was asked beside the conversation, not kept unless it leads to something
	for it := 0; it < p.MaxSteps; it++ {
		// Summarise older turns when the conversation nears the window.
		if !p.Sub {
			if err := h.Compact(len(p.System)+ToolsSize(p.Tools), false); err != nil {
				return err
			}
		}
		hist, err := h.History()
		if err != nil {
			return err
		}
		if look.Ask != "" {
			hist = append(hist, llm.Message{Role: "user", Parts: hidden(look.Ask)})
			h.Emit("agent.checking", map[string]any{})
		}
		if p.Small > 0 {
			hist = fitHistory(hist, smallBudget(p))
		}
		// Models send a few characters at a time; batch them so the event bus,
		// which drops events for slow listeners, never loses text.
		text, thinking := newCoalescer(h.Emit, "agent.delta"), newCoalescer(h.Emit, "agent.thinking")
		req := llm.Request{Model: p.Model, System: p.System, Messages: hist, Tools: p.Tools,
			MaxTokens: p.MaxOut, Effort: p.Effort, Reasoning: p.Reasoning}
		// What a look says is shown once it is known to say something, and a
		// busy provider is waited for once: the person has the message.
		quiet, tries := look.Ask != "", Retries
		if quiet && !look.Wrong {
			tries = 2
		}
		resp, err := Stream(h, p.Provider, req, tries, func(ev llm.Event) {
			switch ev.Type {
			case "text_delta":
				thinking.flush()
				if !quiet {
					text.add(ev.Text)
				}
			case "thinking_delta":
				if !quiet {
					thinking.add(ev.Text)
				}
			case "tool_start":
				thinking.flush()
				text.flush()
				h.Emit("agent.tool", map[string]any{"name": ev.Name, "status": "preparing"})
			}
		})
		thinking.flush()
		text.flush()
		// A look at work with nothing known to be wrong is not worth a failed
		// turn.
		if err != nil && quiet && !look.Wrong && ctx.Err() == nil {
			h.Warn("looking over the work failed; the turn ends with what it has", "error", err)
			return nil
		}
		// Longer than the model takes (our estimate was off, or the server's
		// window is smaller than it said): summarise everything once and
		// send again.
		if err != nil && llm.ContextOverflow(err) && !overflowed && !p.Sub {
			overflowed = true
			h.Emit("agent.retry", map[string]any{"reason": "context", "attempt": 1, "max": 1, "seconds": 0})
			if cerr := h.Compact(0, true); cerr != nil {
				return fmt.Errorf("%w (and summarising the conversation failed: %v)", err, cerr)
			}
			it--
			continue
		}
		// More than the account's plan takes at once: send a smaller request,
		// smaller again if our estimate was off.
		if limit, large := llm.TooLarge(err); large && shrunk < maxShrinks && ctx.Err() == nil {
			if p.Small > 0 && limit >= p.Small {
				limit = p.Small * 3 / 4
			}
			shrunk++
			h.Warn("the request is larger than the provider's plan takes; sending a smaller one", "limit", limit, "error", err)
			h.Emit("agent.retry", map[string]any{"reason": "smaller", "attempt": shrunk, "max": maxShrinks, "seconds": 0})
			p.Fit(limit)
			it--
			continue
		}
		// The answer began and then stopped coming: nothing of it was kept,
		// so the same step is asked again (what was already done in this
		// turn stays done) instead of ending the turn half way.
		var stall *llm.StallError
		if err != nil && errors.As(err, &stall) && stalled < maxStalls && ctx.Err() == nil {
			stalled++
			h.Warn("the model's answer stalled; asking again", "attempt", stalled, "error", err)
			h.Emit("agent.retry", map[string]any{"reason": "stalled", "attempt": stalled, "max": maxStalls, "seconds": 0})
			it--
			continue
		}
		// No model began to answer. Hosted queues fill up for minutes at a
		// time: the step is asked again rather than leaving the work half done.
		var mute *llm.SilentError
		if err != nil && errors.As(err, &mute) && silent < maxSilent && ctx.Err() == nil {
			silent++
			h.Warn("no model answered; asking again", "attempt", silent, "error", err)
			h.Emit("agent.retry", map[string]any{"reason": "silent", "attempt": silent, "max": maxSilent, "seconds": 0})
			it--
			continue
		}
		if err != nil {
			return err
		}
		// Some models now and then answer with nothing (no text, no tool
		// call): the turn would end in silence with the work half done.
		// Ask again; if it stays empty, say so.
		if look.Ask != "" {
			if nothingToAdd(resp, look) {
				return nil
			}
			if err := h.Save("user", hidden(look.Ask), "", "", llm.Usage{}); err != nil {
				return err
			}
			look = Owed{}
		}
		if emptyAnswer(resp) {
			if empty++; empty > 2 {
				return errors.New("the model answered with nothing, three times in a row; send the message again or choose another model")
			}
			h.Emit("agent.retry", map[string]any{"reason": "empty", "attempt": empty, "max": 2, "seconds": 0})
			it--
			continue
		}
		// The model that answered, not the list it was chosen from.
		answered := resp.Model
		if answered == "" {
			answered = p.Model
		}
		if err := h.Save("assistant", resp.Message.Parts, p.Kind, answered, resp.Usage); err != nil {
			return err
		}
		var calls []llm.Part
		for _, part := range resp.Message.Parts {
			if part.Type == "tool_call" {
				calls = append(calls, part)
			}
		}
		if resp.StopReason == "refusal" {
			return nil
		}
		if len(calls) == 0 {
			next, err := h.Left()
			if err != nil || next.Ask == "" {
				return err
			}
			if next.Look {
				look = next
				continue
			}
			if err := h.Save("user", hidden(next.Ask), "", "", llm.Usage{}); err != nil {
				return err
			}
			continue
		}
		cutOff := resp.StopReason == "max_tokens"
		results := make([]llm.Part, len(calls))
		var wg sync.WaitGroup
		var refused atomic.Int32
		exec := func(i int, c llm.Part) {
			if cutOff {
				results[i] = llm.Part{Type: "tool_result", ID: c.ID, Name: c.Name, IsError: true,
					Content: "Your response was cut off before this tool call was complete. Send it again, smaller."}
				return
			}
			wait, no := same.before(c)
			if no != "" {
				refused.Add(1)
				results[i] = llm.Part{Type: "tool_result", ID: c.ID, Name: c.Name, Content: no, IsError: true}
				return
			}
			pause(ctx, wait)
			res := h.Call(c)
			res.Content = same.note(c, res)
			results[i] = res
		}
		// What may run side by side does; everything else in order.
		for i, c := range calls {
			if parallel[c.Name] && !cutOff {
				wg.Add(1)
				go func() { defer wg.Done(); exec(i, c) }()
			}
		}
		for i, c := range calls {
			if ctx.Err() != nil {
				break
			}
			if !parallel[c.Name] || cutOff {
				exec(i, c)
			}
		}
		wg.Wait()
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err := h.Save("user", results, "", "", llm.Usage{}); err != nil {
			return err
		}
		if int(refused.Load()) < len(calls) {
			stuck = 0
		} else if stuck++; stuck == maxStuck {
			wrapUp(h, p, "You keep making calls that were already answered")
			return errors.New("the agent kept repeating the same calls, so this message ends here; say it in other words or choose another model")
		}
	}
	wrapUp(h, p, "You reached the step limit for this message")
	return errors.New("the agent reached its step limit for this message; send another message to continue")
}

// hidden is text for the model that the person is not shown.
func hidden(text string) []llm.Part { return []llm.Part{{Type: "text", Text: text, Hidden: true}} }

// nothingToAdd reports whether a model asked to look over its work found it
// well: it said so, or said something that is only the message the person
// already has.
func nothingToAdd(resp *llm.Response, look Owed) bool {
	var said strings.Builder
	for _, p := range resp.Message.Parts {
		switch p.Type {
		case "tool_call":
			return false
		case "text":
			said.WriteString(p.Text)
		}
	}
	text := strings.ToLower(strings.Trim(strings.TrimSpace(said.String()), "*_`.!\"' "))
	return !look.Wrong || text == "" || strings.HasPrefix(text, "ok") && len(text) < 40
}

// wrapUp leaves the person a message when a turn is ended for the model: what
// was done, what works, what is left. Without it the turn ends on a tool
// result and the conversation looks abandoned (the error itself is kept
// with the turn, not in the conversation).
func wrapUp(h Host, p Plan, why string) {
	if p.Sub || h.Ctx().Err() != nil {
		return
	}
	note := why + ": no more tool calls. Write the user a short summary in their language: what you built or changed, what works, what failed and why, and what is left (what they can do, or what to ask you next)."
	text := ""
	if hist, err := h.History(); err == nil {
		// The last turn holds the tool results: the note goes with them
		// (some providers refuse two user turns in a row).
		ask := llm.Part{Type: "text", Text: note, Hidden: true}
		if n := len(hist); n > 0 && hist[n-1].Role == "user" {
			hist[n-1].Parts = append(append([]llm.Part{}, hist[n-1].Parts...), ask)
		} else {
			hist = append(hist, llm.Message{Role: "user", Parts: []llm.Part{ask}})
		}
		if p.Small > 0 {
			hist = fitHistory(hist, smallBudget(p))
		}
		req := llm.Request{Model: p.Model, System: p.System, Messages: hist, Tools: p.Tools, MaxTokens: min(p.MaxOut, 4000), Effort: p.Effort, Reasoning: p.Reasoning}
		if resp, err := Stream(h, p.Provider, req, Retries, func(llm.Event) {}); err == nil {
			for _, part := range resp.Message.Parts {
				if part.Type == "text" {
					text += part.Text
				}
			}
		}
	}
	if strings.TrimSpace(text) == "" {
		text = "I stopped here before finishing (I reached the step limit for one message, or went round in circles). What I built so far stays as it is. Send another message to go on, or tell me what to change."
	}
	h.Save("assistant", []llm.Part{{Type: "text", Text: strings.TrimSpace(text)}}, "", p.Model, llm.Usage{})
}

// set makes a list of names quick to ask.
func set(names []string) map[string]bool {
	out := make(map[string]bool, len(names))
	for _, n := range names {
		out[n] = true
	}
	return out
}
