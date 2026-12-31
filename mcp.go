package assistant

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/capikit/assistant/llm"
)

// Command-line tools that run a loop of their own (llm.ExternalAgent: Codex,
// Claude Code, Antigravity and OpenCode) reach the program's tools through a
// small MCP server (streamable HTTP, JSON responses). Each turn gets a one-off
// bearer token bound to its host and its plan, so what the tool does goes
// through the same Host.Call, with the same rules and the same questions to the
// person, as in the loop of Run.

// maxMCPBody is the largest request a command-line tool may send.
const maxMCPBody = 8 << 20

// MCP runs the turns of command-line tools, and serves them the program's tools
// while they run. One serves the whole program. The program mounts it at an
// address of its own server that these tools, which run on the same computer,
// reach: a request has no session of a person, only the token of its turn.
type MCP struct {
	// Program is the one that built the providers: its name is that of the
	// server in the settings of each command-line tool.
	Program llm.Program
	// URL is where this handler is reached (http://127.0.0.1:8080/mcp). It is
	// set before the first turn.
	URL string
	// Instructions says in a sentence or two what the tools are for.
	Instructions string

	mu    sync.Mutex
	turns map[string]*mcpTurn // by token
}

// mcpTurn is a turn that is running.
type mcpTurn struct {
	host     Host
	kind     string
	tools    []llm.Tool
	parallel map[string]bool
	mu       sync.Mutex  // its tools run one at a time
	ended    atomic.Bool // a call that was waiting for another does not begin
}

// open gives a turn its token, until end is called.
func (m *MCP) open(h Host, p Plan) (token string, end func()) {
	b := make([]byte, 32)
	_, _ = rand.Read(b)
	token = hex.EncodeToString(b)
	t := &mcpTurn{host: h, kind: p.Kind, tools: p.Tools, parallel: set(p.Parallel)}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.turns == nil {
		m.turns = map[string]*mcpTurn{}
	}
	m.turns[token] = t
	return token, func() {
		t.ended.Store(true)
		m.mu.Lock()
		defer m.mu.Unlock()
		delete(m.turns, token)
	}
}

// turn is the one whose token a request has; nil: none that is running.
func (m *MCP) turn(req *http.Request) *mcpTurn {
	token, ok := strings.CutPrefix(req.Header.Get("Authorization"), "Bearer ")
	if !ok || token == "" {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	for k, t := range m.turns {
		if subtle.ConstantTimeCompare([]byte(k), []byte(token)) == 1 {
			return t
		}
	}
	return nil
}

type rpcMsg struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

// ServeHTTP answers a command-line tool.
func (m *MCP) ServeHTTP(w http.ResponseWriter, req *http.Request) {
	if req.Method != http.MethodPost {
		w.Header().Set("Allow", "POST")
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	t := m.turn(req)
	if t == nil {
		http.Error(w, "unauthorized", http.StatusUnauthorized)
		return
	}
	body, err := io.ReadAll(http.MaxBytesReader(w, req.Body, maxMCPBody))
	if err != nil {
		var large *http.MaxBytesError
		if errors.As(err, &large) {
			http.Error(w, "the request is too large", http.StatusRequestEntityTooLarge)
			return
		}
		http.Error(w, "bad request", http.StatusBadRequest)
		return
	}
	var batch []rpcMsg
	single := !strings.HasPrefix(strings.TrimSpace(string(body)), "[")
	if single {
		var one rpcMsg
		if err := json.Unmarshal(body, &one); err != nil {
			writeRPC(w, rpcError(nil, -32700, "parse error"))
			return
		}
		batch = []rpcMsg{one}
	} else if err := json.Unmarshal(body, &batch); err != nil {
		writeRPC(w, rpcError(nil, -32700, "parse error"))
		return
	}
	var out []map[string]any
	for _, one := range batch {
		if len(one.ID) == 0 { // notification
			continue
		}
		out = append(out, m.answer(t, one))
	}
	if len(out) == 0 {
		w.WriteHeader(http.StatusAccepted)
		return
	}
	if single {
		writeRPC(w, out[0])
		return
	}
	writeRPC(w, out)
}

func writeRPC(w http.ResponseWriter, v any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(v)
}

func rpcError(id json.RawMessage, code int, msg string) map[string]any {
	return map[string]any{"jsonrpc": "2.0", "id": id, "error": map[string]any{"code": code, "message": msg}}
}

func rpcResult(id json.RawMessage, res any) map[string]any {
	return map[string]any{"jsonrpc": "2.0", "id": id, "result": res}
}

func (m *MCP) answer(t *mcpTurn, msg rpcMsg) map[string]any {
	switch msg.Method {
	case "initialize":
		var p struct {
			ProtocolVersion string `json:"protocolVersion"`
		}
		_ = json.Unmarshal(msg.Params, &p)
		if p.ProtocolVersion == "" {
			p.ProtocolVersion = "2025-06-18"
		}
		return rpcResult(msg.ID, map[string]any{
			"protocolVersion": p.ProtocolVersion,
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": m.Program.Name, "version": "1"},
			"instructions":    m.Instructions,
		})
	case "ping":
		return rpcResult(msg.ID, map[string]any{})
	case "tools/list":
		list := make([]map[string]any, len(t.tools))
		for i, tool := range t.tools {
			list[i] = map[string]any{"name": tool.Name, "description": tool.Description, "inputSchema": tool.Schema}
		}
		return rpcResult(msg.ID, map[string]any{"tools": list})
	case "tools/call":
		var p struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(msg.Params, &p); err != nil || p.Name == "" {
			return rpcError(msg.ID, -32602, "invalid params")
		}
		out, isErr := t.call(p.Name, p.Arguments)
		return rpcResult(msg.ID, map[string]any{
			"content": []map[string]any{{"type": "text", "text": out}},
			"isError": isErr,
		})
	}
	return rpcError(msg.ID, -32601, "method not found: "+msg.Method)
}

// call runs one tool and records it in the conversation as the loop of Run
// does. Only the tools of the plan are there.
func (t *mcpTurn) call(name string, args json.RawMessage) (string, bool) {
	if !t.parallel[name] {
		t.mu.Lock()
		defer t.mu.Unlock()
	}
	if t.ended.Load() || t.host.Ctx().Err() != nil {
		return "the turn was stopped", true
	}
	if len(args) == 0 || string(args) == "null" {
		args = json.RawMessage("{}")
	}
	c := llm.Part{Type: "tool_call", ID: "call_" + randID(), Name: name, Input: args}
	_ = t.host.Save("assistant", []llm.Part{c}, t.kind, "", llm.Usage{})
	res := llm.Part{Type: "tool_result", ID: c.ID, Name: name, Content: "unknown tool " + name, IsError: true}
	for _, tool := range t.tools {
		if tool.Name == name {
			res = t.host.Call(c)
			break
		}
	}
	_ = t.host.Save("user", []llm.Part{res}, "", "", llm.Usage{})
	return res.Content, res.IsError
}

func randID() string {
	b := make([]byte, 8)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}

// Run is a turn of a provider that has a loop of its own (llm.ExternalAgent),
// in the place of the other Run. It goes on from the session the conversation
// had with that provider, or begins one with what was said so far. The
// host is asked for the plan, the history and the tools; the loop, and what it
// owes in the end, are the command-line tool's.
func (m *MCP) Run(h Host) error {
	p, err := h.Plan()
	if err != nil {
		return err
	}
	ext, ok := p.Provider.(llm.ExternalAgent)
	if !ok {
		return fmt.Errorf("%s has no loop of its own", p.Kind)
	}
	if m.Program.Name == "" {
		return errors.New("the MCP server has no program: give it the one that built the providers")
	}
	if m.URL == "" {
		return fmt.Errorf("%s cannot reach %s's tools: the MCP URL is not configured", p.Kind, m.Program.Name)
	}
	hist, err := h.History()
	if err != nil {
		return err
	}
	session, prompt := externalPrompt(p.Kind, hist)
	token, end := m.open(h, p)
	defer end()

	var mu sync.Mutex // text events and tool calls persist in order
	sessionID := session
	onEvent := func(ev llm.ExternalEvent) {
		switch ev.Type {
		case "thinking":
			h.Emit("agent.thinking", map[string]any{"text": ev.Text})
		case "session":
			mu.Lock()
			sessionID = ev.Text
			mu.Unlock()
		case "text":
			mu.Lock()
			parts := []llm.Part{{Type: "text", Text: ev.Text}}
			if sessionID != "" {
				parts = append(parts, llm.Part{Type: "session", Name: p.Kind, ID: sessionID})
			}
			mu.Unlock()
			h.Emit("agent.delta", map[string]any{"text": ev.Text})
			_ = h.Save("assistant", parts, p.Kind, p.Model, llm.Usage{})
		}
	}
	turn := llm.ExternalTurn{SessionID: session, Instructions: p.System + fmt.Sprintf(externalNote, m.Program.Name),
		Prompt: prompt, Model: p.Model, Effort: p.Reasoning, MCPURL: m.URL, MCPToken: token}
	res, err := ext.Turn(h.Ctx(), turn, onEvent)
	if err != nil && session != "" && h.Ctx().Err() == nil && res.Text == "" &&
		(errors.Is(err, llm.ErrSessionNotFound) || strings.Contains(err.Error(), "thread")) {
		// The saved session is gone (e.g. another machine): start over with
		// the transcript, keeping the new session's answer and id.
		_, turn.Prompt = externalPrompt("", hist)
		turn.SessionID = ""
		mu.Lock()
		sessionID = ""
		mu.Unlock()
		_, err = ext.Turn(h.Ctx(), turn, onEvent)
	}
	return err
}

const externalNote = `

## Tools
Your tools come from the %q MCP server. They are the only tools you have: there is no shell or file system to work with.`

// externalPrompt picks the session to resume and the text to send. A new
// session receives the visible transcript so far; a resumed one only the
// newest user message with its context note.
func externalPrompt(kind string, hist []llm.Message) (string, string) {
	session := ""
	if kind != "" {
		for i := len(hist) - 1; i >= 0 && session == ""; i-- {
			for _, p := range hist[i].Parts {
				if p.Type == "session" && p.Name == kind {
					session = p.ID
				}
			}
		}
	}
	last := len(hist) - 1
	lastText := func(m llm.Message) string {
		var s []string
		for _, p := range m.Parts {
			if p.Type == "text" {
				s = append(s, p.Text)
			}
		}
		return strings.Join(s, "\n")
	}
	if last < 0 {
		return "", ""
	}
	if session != "" {
		return session, lastText(hist[last])
	}
	var b strings.Builder
	if last > 0 {
		b.WriteString("<conversation_so_far>\n")
		for _, m := range hist[:last] {
			var t []string
			for _, p := range m.Parts {
				if p.Type == "text" && !p.Hidden {
					t = append(t, p.Text)
				}
			}
			if len(t) > 0 {
				fmt.Fprintf(&b, "[%s] %s\n", m.Role, strings.Join(t, "\n"))
			}
		}
		b.WriteString("</conversation_so_far>\n\n")
	}
	b.WriteString(lastText(hist[last]))
	return "", b.String()
}
