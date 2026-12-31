# assistant

The AI assistant of a Go program: the loop that asks a model, runs the tools it calls and gives it the results, until it answers.

The program says what the assistant is for, which tools it has and where the conversation is kept. This library does what is the same in every one of them:

- It speaks to Claude, to OpenAI and the services with the same API, to local servers (Ollama, llama.cpp), and to the command-line tools of a plan (Codex, Claude Code, Antigravity, OpenCode).
- It waits and asks again when a provider is busy, stalls half way or answers with nothing.
- It makes the request smaller for a small model, or for an account whose plan takes little.
- It summarises the older part of a long conversation before the model's window is full.
- It lets the command-line tools use the program's tools, over MCP, while a turn runs.
- It stops a model that repeats the same call, and leaves the person a message when a turn has to end before the work does.

| Package | What it has |
|---|---|
| `assistant` | `Run`, the loop of a turn; `Host`, what it needs from the program; `Plan`, what a turn runs with; `Summary`, for long conversations; `MCP`, for the command-line tools |
| `assistant/llm` | the providers, and what is learned from their errors; `Manager`, those of each workspace |

```sh
go get github.com/capikit/assistant
```

## An example

An assistant that can tell the time:

```go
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
```

`Plan`, `Call` and `Save` are the ones that matter. A program whose conversations are short returns nil in `Compact`, and one that never asks the model to look over its work returns an empty `Owed` in `Left`.

## Long conversations

The same assistant, for a conversation that goes on for months:

```go
// diary is a clock that people talk with for months: its messages have an ID,
// and the older ones are summarised when the model's window fills up.
type diary struct {
	clock
	pages []assistant.Stored
}

func (d *diary) Save(role string, parts []llm.Part, kind, model string, used llm.Usage) error {
	d.pages = append(d.pages, assistant.Stored{ID: strconv.Itoa(len(d.pages)), Role: role, Parts: parts})
	return nil
}

func (d *diary) History() ([]llm.Message, error) { return assistant.History(d.pages), nil }

func (d *diary) Compact(fixed int, force bool) error {
	kind, model := d.model.Kind(), d.model.DefaultModel()
	return assistant.Summary{
		Provider: d.model, Kind: kind, Model: model, Window: assistant.Window(d.ctx, d.model, kind, model),
		System: "You summarise a conversation between a person and an assistant that tells the time. Write only the summary.",
	}.Compact(d, d.pages, fixed, force)
}
```

A summary is one more message, saved with `Save`: nothing is deleted, and the person still sees every message. `History` gives the model the latest summary, the turns it kept word for word, and what came after. `Summary.Now` makes one because a person asked.

## Command-line tools

Codex, Claude Code, Antigravity and OpenCode run a loop of their own, on the plan of whoever signed in on the computer. `MCP` runs their turns, and serves them the tools of the program:

```go
func ExampleMCP() {
	shop := llm.Program{Name: "shop"}
	tools := &assistant.MCP{Program: shop, URL: "http://127.0.0.1:8080/mcp", Instructions: "It tells the time."}
	routes := http.NewServeMux()
	routes.Handle("/mcp", tools)
	go http.ListenAndServe("127.0.0.1:8080", routes)

	codex, err := shop.Build(llm.Spec{Kind: "codex"})
	if err != nil {
		panic(err)
	}
	question := llm.Message{Role: "user", Parts: []llm.Part{{Type: "text", Text: "What time is it?"}}}
	c := &clock{ctx: context.Background(), model: codex, talk: []llm.Message{question}}
	if err := tools.Run(c); err != nil {
		slog.Error("the turn did not end well", "error", err)
	}
}
```

The handler needs no sign-in in front of it. Each turn has a token of its own, which reaches the tools of its `Plan` through `Host.Call` and ends with the turn. `llm.ExternalAgent` tells these providers from the others, whose turns go to `assistant.Run`.

## The name of the program

`llm.Program` is needed because a command-line tool runs on the server, as the user of the program. Its MCP server, agent and folders take that name, and it never sees the program's own settings: the variables that begin with the name in capitals (`SHOP_` for `shop`). A program without a name is refused.

## Connections

What goes out passes [netguard](https://github.com/capikit/netguard), because the address of a model server is often chosen by a person. A model on this computer or on the local network has to be allowed there.

[AGENTS.md](AGENTS.md) says how it is changed. The licence is [Apache-2.0](LICENSE).
