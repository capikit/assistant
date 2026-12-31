package assistant_test

import (
	"context"
	"fmt"
	"log/slog"
	"time"

	"github.com/capikit/assistant"
	"github.com/capikit/assistant/llm"
)

// clock is a program whose assistant can tell the time. It keeps the
// conversation in memory.
type clock struct {
	ctx   context.Context
	model llm.Provider
	talk  []llm.Message
}

func (c *clock) Plan() (assistant.Plan, error) {
	return assistant.Plan{
		Provider: c.model, Kind: c.model.Kind(), Model: c.model.DefaultModel(),
		System:   "You tell people the time. Answer in one sentence.",
		Tools:    []llm.Tool{{Name: "get_time", Description: "The time now.", Schema: map[string]any{"type": "object", "properties": map[string]any{}}}},
		ReadOnly: []string{"get_time"},
		MaxSteps: 10, MaxOut: 4000,
	}, nil
}

func (c *clock) Call(call llm.Part) llm.Part {
	return llm.Part{Type: "tool_result", ID: call.ID, Name: call.Name, Content: time.Now().Format(time.RFC1123)}
}

func (c *clock) Save(role string, parts []llm.Part, kind, model string, used llm.Usage) error {
	c.talk = append(c.talk, llm.Message{Role: role, Parts: parts})
	return nil
}

func (c *clock) Emit(event string, about map[string]any) {
	if event == "agent.delta" {
		fmt.Print(about["text"])
	}
}

func (c *clock) Ctx() context.Context            { return c.ctx }
func (c *clock) History() ([]llm.Message, error) { return append([]llm.Message(nil), c.talk...), nil }
func (c *clock) Compact(int, bool) error         { return nil }
func (c *clock) Left() (assistant.Owed, error)   { return assistant.Owed{}, nil }
func (c *clock) Warn(msg string, args ...any)    { slog.Warn(msg, args...) }

func Example() {
	shop := llm.Program{Name: "shop"}
	model, err := shop.Build(llm.Spec{Kind: "anthropic", APIKey: "..."})
	if err != nil {
		panic(err)
	}
	question := llm.Message{Role: "user", Parts: []llm.Part{{Type: "text", Text: "What time is it?"}}}
	c := &clock{ctx: context.Background(), model: model, talk: []llm.Message{question}}
	if err := assistant.Run(c); err != nil {
		slog.Error("the turn did not end well", "error", err)
	}
}
