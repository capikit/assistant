package llm

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// fakeOpenAI is an OpenAI-compatible server (the shape llama.cpp serves)
// that records request bodies and answers with scripted SSE streams.
type fakeOpenAI struct {
	mu     sync.Mutex
	bodies []map[string]any
	reply  func(n int, body map[string]any) (int, string)
}

func (f *fakeOpenAI) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	var body map[string]any
	_ = json.Unmarshal(b, &body)
	f.mu.Lock()
	f.bodies = append(f.bodies, body)
	n := len(f.bodies)
	f.mu.Unlock()
	code, out := f.reply(n, body)
	if code != 200 {
		w.WriteHeader(code)
		io.WriteString(w, out)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	io.WriteString(w, out)
}

func sseText(text string) string {
	b, _ := json.Marshal(map[string]any{"choices": []any{map[string]any{"delta": map[string]any{"content": text}}}})
	return "data: " + string(b) + "\n\ndata: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n"
}

func sseToolCall(id, name, args string) string {
	half := len(args) / 2
	return fmt.Sprintf(`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":%q,"type":"function","function":{"name":%q,"arguments":%q}}]}}]}`+"\n\n"+
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":%q}}]}}]}`+"\n\n"+
		`data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`+"\n\ndata: [DONE]\n\n", id, name, args[:half], args[half:])
}

func openAI(t *testing.T, f *fakeOpenAI) Provider {
	srv := httptest.NewServer(f)
	t.Cleanup(srv.Close)
	return NewOpenAICompat("openai", srv.URL, "test", "")
}

func ask(text string) []Message {
	return []Message{{Role: "user", Parts: []Part{{Type: "text", Text: text}}}}
}

func TestCompleteSendsSchemaAndTemperature(t *testing.T) {
	f := &fakeOpenAI{reply: func(int, map[string]any) (int, string) { return 200, sseText(`{"category":"bug"}`) }}
	temp := 0.0
	schema := map[string]any{"type": "object", "properties": map[string]any{"category": map[string]any{"type": "string"}}}
	out, err := Complete(t.Context(), openAI(t, f), Request{Model: "small", Messages: ask("x"), JSON: true, Schema: schema, Temperature: &temp})
	if err != nil || out.Message.Text() != `{"category":"bug"}` {
		t.Fatalf("out=%+v err=%v", out, err)
	}
	rf, _ := f.bodies[0]["response_format"].(map[string]any)
	if rf["type"] != "json_schema" {
		t.Fatalf("response_format = %v", rf)
	}
	js, _ := rf["json_schema"].(map[string]any)
	if js["schema"] == nil || js["name"] == "" {
		t.Fatalf("json_schema = %v", js)
	}
	if v, ok := f.bodies[0]["temperature"].(float64); !ok || v != 0 {
		t.Fatalf("temperature = %v", f.bodies[0]["temperature"])
	}
}

func TestCompleteRetriesWithoutSchemaWhenRejected(t *testing.T) {
	f := &fakeOpenAI{reply: func(_ int, body map[string]any) (int, string) {
		if body["response_format"] != nil {
			return 400, `{"error":{"message":"unknown response_format"}}`
		}
		return 200, sseText("plain")
	}}
	out, err := Complete(t.Context(), openAI(t, f), Request{Model: "m", Messages: ask("x"), Schema: map[string]any{"type": "object"}})
	if err != nil || out.Message.Text() != "plain" || len(f.bodies) != 2 {
		t.Fatalf("out=%+v err=%v requests=%d", out, err, len(f.bodies))
	}
	// Without such options there is nothing to leave out, and a refused key
	// is not about them.
	for _, c := range []struct {
		status int
		schema map[string]any
	}{{400, nil}, {401, map[string]any{"type": "object"}}} {
		f := &fakeOpenAI{reply: func(int, map[string]any) (int, string) { return c.status, `{"error":{"message":"no"}}` }}
		if _, err := Complete(t.Context(), openAI(t, f), Request{Model: "m", Messages: ask("x"), Schema: c.schema}); err == nil || len(f.bodies) != 1 {
			t.Errorf("HTTP %d: err=%v requests=%d", c.status, err, len(f.bodies))
		}
	}
}

func TestToolCallsAndResultsTravel(t *testing.T) {
	f := &fakeOpenAI{reply: func(n int, _ map[string]any) (int, string) {
		if n == 1 {
			return 200, sseToolCall("call_1", "lookup", `{"id":"42"}`)
		}
		return 200, sseText("done")
	}}
	p := openAI(t, f)
	req := Request{Model: "m", Messages: ask("find 42"), Tools: []Tool{{Name: "lookup", Description: "find", Schema: map[string]any{"type": "object",
		"properties": map[string]any{"id": map[string]any{"type": "string"}}, "required": []string{"id"}}}}}
	r, err := Complete(t.Context(), p, req)
	if err != nil {
		t.Fatal(err)
	}
	if c := r.Message.Parts; len(c) != 1 || c[0].Name != "lookup" || string(c[0].Input) != `{"id":"42"}` {
		t.Fatalf("calls = %+v", c)
	}
	req.Messages = append(req.Messages, r.Message, Message{Role: "user", Parts: []Part{{Type: "tool_result", ID: "call_1", Content: `{"name":"x"}`}}})
	r, err = Complete(t.Context(), p, req)
	if err != nil || r.Message.Text() != "done" {
		t.Fatalf("text=%q err=%v", r.Message.Text(), err)
	}
	sent, _ := json.Marshal(f.bodies[1]["messages"])
	for _, want := range []string{`"role":"tool"`, `"tool_call_id":"call_1"`, `"tool_calls"`, `"name":"lookup"`} {
		if !strings.Contains(string(sent), want) {
			t.Fatalf("second request misses %s: %s", want, sent)
		}
	}
	if f.bodies[0]["tools"] == nil {
		t.Fatal("tools were not sent")
	}
}

func TestToolsGatedForExternalAgents(t *testing.T) {
	for _, k := range Kinds {
		p, err := shop.Build(Spec{Kind: k.Kind, BaseURL: "http://x", APIKey: "k"})
		if err != nil {
			t.Fatal(err)
		}
		if SupportsTools(p) != (k.Access == AccessAPI) {
			t.Errorf("%s: takes tools = %v", k.Kind, SupportsTools(p))
		}
		if k.Access == AccessCLI {
			if _, err := p.Stream(t.Context(), Request{Tools: []Tool{{Name: "x"}}}, nil); err == nil || !strings.Contains(err.Error(), "tools are only available") {
				t.Errorf("%s took a tool: %v", k.Kind, err)
			}
		}
	}
}
