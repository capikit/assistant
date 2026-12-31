package assistant

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/capikit/assistant/llm"
)

// cli is a command-line tool that does what the test says in each turn.
type cli struct {
	model
	turn  func(t llm.ExternalTurn, on func(llm.ExternalEvent)) (llm.ExternalResult, error)
	turns []llm.ExternalTurn
}

func (c *cli) Turn(_ context.Context, t llm.ExternalTurn, on func(llm.ExternalEvent)) (llm.ExternalResult, error) {
	c.turns = append(c.turns, t)
	return c.turn(t, on)
}

// calledHost keeps the names of the tools it ran.
type calledHost struct {
	host
	mu   sync.Mutex
	ran  []string
	hold chan struct{} // a call of slow waits for it
	in   chan string   // the calls that began, when somebody listens
}

func (h *calledHost) Call(c llm.Part) llm.Part {
	h.mu.Lock()
	h.ran = append(h.ran, c.Name)
	h.mu.Unlock()
	if h.in != nil {
		h.in <- c.Name
	}
	if c.Name == "slow" {
		<-h.hold
	}
	return llm.Part{Type: "tool_result", ID: c.ID, Name: c.Name, Content: "result of " + c.Name}
}

func (h *calledHost) Save(role string, parts []llm.Part, kind, model string, u llm.Usage) error {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.host.Save(role, parts, kind, model, u)
}

func served(t *testing.T) *MCP {
	t.Helper()
	m := &MCP{Program: llm.Program{Name: "shop"}, Instructions: "Tools of the shop."}
	srv := httptest.NewServer(m)
	t.Cleanup(srv.Close)
	m.URL = srv.URL
	return m
}

func hostOf(t *testing.T, c *cli, tools ...string) *calledHost {
	h := &calledHost{host: host{ctx: t.Context(), plan: Plan{Provider: c, Kind: "fakecli", Model: "m", System: "sys", Reasoning: "low"},
		hist: []llm.Message{{Role: "user", Parts: []llm.Part{text("go")}}}}}
	for _, name := range tools {
		h.plan.Tools = append(h.plan.Tools, llm.Tool{Name: name, Description: "about " + name, Schema: map[string]any{"type": "object"}})
	}
	return h
}

// ask sends a request as a command-line tool does.
func ask(t *testing.T, m *MCP, token, body string) (int, string) {
	t.Helper()
	req, _ := http.NewRequest("POST", m.URL, strings.NewReader(body))
	req.Header.Set("Authorization", "Bearer "+token)
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Error(err)
		return 0, ""
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, strings.TrimSpace(string(b))
}

func callOf(name string) string {
	return fmt.Sprintf(`{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":%q}}`, name)
}

const listTools = `{"jsonrpc":"2.0","id":1,"method":"tools/list"}`

// A turn: the tool finds the program's tools, what it calls and says is kept
// in the conversation, and the next turn goes on from its session.
func TestMCPTurn(t *testing.T) {
	m := served(t)
	c := &cli{}
	c.turn = func(x llm.ExternalTurn, on func(llm.ExternalEvent)) (llm.ExternalResult, error) {
		on(llm.ExternalEvent{Type: "session", Text: "s1"})
		on(llm.ExternalEvent{Type: "thinking", Text: "hm"})
		if _, got := ask(t, m, x.MCPToken, `{"id":1,"method":"initialize"}`); !strings.Contains(got, `"instructions":"Tools of the shop."`) || !strings.Contains(got, `"name":"shop"`) {
			t.Errorf("initialize: %s", got)
		}
		if _, got := ask(t, m, x.MCPToken, listTools); got != `{"id":1,"jsonrpc":"2.0","result":{"tools":[{"description":"about list_orders","inputSchema":{"type":"object"},"name":"list_orders"}]}}` {
			t.Errorf("the tools: %s", got)
		}
		if _, got := ask(t, m, x.MCPToken, "["+callOf("list_orders")+`,{"method":"notifications/initialized"}]`); got != `[{"id":1,"jsonrpc":"2.0","result":{"content":[{"text":"result of list_orders","type":"text"}],"isError":false}}]` {
			t.Errorf("a call: %s", got)
		}
		on(llm.ExternalEvent{Type: "text", Text: "one order"})
		return llm.ExternalResult{Text: "one order"}, nil
	}
	h := hostOf(t, c, "list_orders")
	if err := m.Run(h); err != nil {
		t.Fatal(err)
	}
	x := c.turns[0]
	if x.SessionID != "" || x.Prompt != "go" || x.Effort != "low" || x.Model != "m" || !strings.HasPrefix(x.Instructions, "sys\n\n## Tools\nYour tools come from the \"shop\" MCP server.") {
		t.Errorf("the first turn: %+v", x)
	}
	kept, _ := json.Marshal(h.hist[1:])
	if len(h.hist) != 4 || h.hist[1].Parts[0].ID != h.hist[2].Parts[0].ID || string(h.hist[1].Parts[0].Input) != "{}" ||
		!strings.Contains(string(kept), `{"type":"session","id":"s1","name":"fakecli"}`) {
		t.Errorf("kept %s", kept)
	}
	h.hist = append(h.hist, llm.Message{Role: "user", Parts: []llm.Part{text("and now?")}})
	c.turn = func(llm.ExternalTurn, func(llm.ExternalEvent)) (llm.ExternalResult, error) {
		return llm.ExternalResult{}, nil
	}
	if err := m.Run(h); err != nil || c.turns[1].SessionID != "s1" || c.turns[1].Prompt != "and now?" {
		t.Errorf("the second turn: %v %+v", err, c.turns[1])
	}
	// The session is gone: another begins, with what was said.
	c.turn = func(x llm.ExternalTurn, _ func(llm.ExternalEvent)) (llm.ExternalResult, error) {
		if x.SessionID != "" {
			return llm.ExternalResult{}, llm.ErrSessionNotFound
		}
		return llm.ExternalResult{}, nil
	}
	if err := m.Run(h); err != nil || len(c.turns) != 4 || !strings.Contains(c.turns[3].Prompt, "[assistant] one order") {
		t.Errorf("a session that is gone: %v %+v", err, c.turns[len(c.turns)-1])
	}
	if h.has("agent.thinking") != 1 || h.has("agent.delta") != 1 {
		t.Errorf("events: %v", h.events)
	}
}

// The token of a turn that ended opens nothing, also when the turn failed.
func TestMCPTokenEndsWithTheTurn(t *testing.T) {
	m := served(t)
	broke := errors.New("it broke")
	for _, end := range []error{nil, broke} {
		c := &cli{}
		c.turn = func(x llm.ExternalTurn, _ func(llm.ExternalEvent)) (llm.ExternalResult, error) {
			if code, _ := ask(t, m, x.MCPToken, listTools); code != http.StatusOK {
				t.Errorf("while the turn runs: %d", code)
			}
			return llm.ExternalResult{}, end
		}
		h := hostOf(t, c, "list_orders")
		if err := m.Run(h); !errors.Is(err, end) {
			t.Fatal(err)
		}
		for _, body := range []string{listTools, callOf("list_orders")} {
			if code, got := ask(t, m, c.turns[0].MCPToken, body); code != http.StatusUnauthorized || got != "unauthorized" {
				t.Errorf("after the turn: %d %s", code, got)
			}
		}
		if len(h.ran) != 0 {
			t.Errorf("a turn that ended ran %v", h.ran)
		}
	}
	if len(m.turns) != 0 {
		t.Errorf("%d turns are kept", len(m.turns))
	}
	for _, token := range []string{"", "nope", strings.Repeat("0", 64)} {
		if code, _ := ask(t, m, token, listTools); code != http.StatusUnauthorized {
			t.Errorf("the token %q: %d", token, code)
		}
	}
}

// A call that waits for another does not begin once the turn ended, nor when it
// was stopped.
func TestMCPCallsStopWithTheTurn(t *testing.T) {
	m := served(t)
	h := hostOf(t, &cli{}, "slow", "make_order")
	h.hold, h.in = make(chan struct{}), make(chan string, 4)
	token, end := m.open(h, h.plan)
	answers := make(chan string, 2)
	send := func(name string) {
		go func() {
			_, got := ask(t, m, token, callOf(name))
			answers <- got
		}()
	}
	send("slow")
	<-h.in // it runs, and has the turn's tools for itself
	send("make_order")
	time.Sleep(50 * time.Millisecond) // the second request arrives and waits
	end()
	close(h.hold)
	got := []string{<-answers, <-answers}
	slices.Sort(got)
	if !strings.Contains(got[0], "result of slow") || !strings.Contains(got[1], "the turn was stopped") || !slices.Equal(h.ran, []string{"slow"}) {
		t.Errorf("ran %v, answered %v", h.ran, got)
	}

	ctx, stop := context.WithCancel(t.Context())
	h = hostOf(t, &cli{}, "make_order")
	h.ctx = ctx
	token, end = m.open(h, h.plan)
	defer end()
	stop()
	if _, got := ask(t, m, token, callOf("make_order")); !strings.Contains(got, "the turn was stopped") || len(h.ran) != 0 {
		t.Errorf("a stopped turn ran %v: %s", h.ran, got)
	}
}

// Two turns at once: each token has the tools of its own plan and acts on its
// own conversation. A tool that is not in the plan never reaches the program.
func TestMCPTokenIsOfOneTurn(t *testing.T) {
	m := served(t)
	reader, writer := hostOf(t, &cli{}, "list_orders"), hostOf(t, &cli{}, "list_orders", "make_order")
	one, endOne := m.open(reader, reader.plan)
	defer endOne()
	two, endTwo := m.open(writer, writer.plan)
	defer endTwo()
	if one == two || len(one) != 64 {
		t.Fatal("the tokens")
	}
	if _, got := ask(t, m, one, listTools); strings.Contains(got, "make_order") {
		t.Errorf("the tools of another turn: %s", got)
	}
	for _, name := range []string{"make_order", "delete_everything", "LIST_ORDERS"} {
		if _, got := ask(t, m, one, callOf(name)); got != `{"id":1,"jsonrpc":"2.0","result":{"content":[{"text":"unknown tool `+name+`","type":"text"}],"isError":true}}` {
			t.Errorf("%s: %s", name, got)
		}
	}
	if len(reader.ran) != 0 || len(writer.ran) != 0 || len(writer.hist) != 1 {
		t.Errorf("ran %v and %v", reader.ran, writer.ran)
	}
	_, _ = ask(t, m, two, callOf("make_order"))
	if len(reader.ran) != 0 || !slices.Equal(writer.ran, []string{"make_order"}) {
		t.Errorf("ran %v and %v", reader.ran, writer.ran)
	}
	endTwo()
	if code, _ := ask(t, m, one, listTools); code != http.StatusOK {
		t.Errorf("the end of another turn ended this one: %d", code)
	}
}

func TestMCPLargeBody(t *testing.T) {
	m := served(t)
	h := hostOf(t, &cli{}, "list_orders")
	token, end := m.open(h, h.plan)
	defer end()
	pad := func(n int) string { return callOf("list_orders") + strings.Repeat(" ", n-len(callOf("list_orders"))) }
	if code, _ := ask(t, m, token, pad(maxMCPBody)); code != http.StatusOK || len(h.ran) != 1 {
		t.Errorf("at the limit: %d", code)
	}
	if code, got := ask(t, m, token, pad(maxMCPBody+1)); code != http.StatusRequestEntityTooLarge || len(h.ran) != 1 {
		t.Errorf("over the limit: %d %s, ran %v", code, got, h.ran)
	}
}

// Tools the plan calls parallel do not wait for the others.
func TestMCPParallel(t *testing.T) {
	m := served(t)
	h := hostOf(t, &cli{}, "slow", "look")
	h.plan.Parallel = []string{"look"}
	h.hold, h.in = make(chan struct{}), make(chan string, 4)
	token, end := m.open(h, h.plan)
	defer end()
	done := make(chan struct{})
	go func() { defer close(done); _, _ = ask(t, m, token, callOf("slow")) }()
	<-h.in
	if _, got := ask(t, m, token, callOf("look")); !strings.Contains(got, "result of look") {
		t.Error(got)
	}
	close(h.hold)
	<-done
}

func TestMCPRunRefuses(t *testing.T) {
	m := served(t)
	if err := m.Run(hostWith(t, &model{kind: "openai"})); err == nil || !strings.Contains(err.Error(), "no loop of its own") {
		t.Errorf("an API: %v", err)
	}
	h := hostOf(t, &cli{})
	if err := (&MCP{Program: m.Program}).Run(h); err == nil || !strings.Contains(err.Error(), "the MCP URL is not configured") {
		t.Errorf("no address: %v", err)
	}
	if err := (&MCP{URL: m.URL}).Run(h); err == nil || !strings.Contains(err.Error(), "no program") {
		t.Errorf("no program: %v", err)
	}
	for _, c := range []struct{ body, want string }{
		{"{", "parse error"}, {"[{]", "parse error"}, {`{"id":1,"method":"x"}`, "method not found: x"}, {`{"id":1,"method":"tools/call"}`, "invalid params"},
	} {
		token, end := m.open(h, h.plan)
		if _, got := ask(t, m, token, c.body); !strings.Contains(got, c.want) {
			t.Errorf("%s: %s", c.body, got)
		}
		end()
	}
	resp, err := http.Get(m.URL)
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("GET: %d", resp.StatusCode)
	}
}

func hostWith(t *testing.T, p llm.Provider) *host {
	return &host{ctx: t.Context(), plan: Plan{Provider: p, Kind: p.Kind()}}
}
