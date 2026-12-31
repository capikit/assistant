package llm

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// claudeEvents is an answer of Claude, as the API streams it.
func claudeEvents(stop string, blocks ...string) string {
	var b strings.Builder
	ev := func(kind, data string) { fmt.Fprintf(&b, "event: %s\ndata: {\"type\":%q%s}\n\n", kind, kind, data) }
	ev("message_start", `,"message":{"id":"m1","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":10,"cache_read_input_tokens":5,"output_tokens":1}}`)
	for i, block := range blocks {
		start, delta, _ := strings.Cut(block, "|")
		ev("content_block_start", fmt.Sprintf(`,"index":%d,"content_block":%s`, i, start))
		if delta != "" {
			ev("content_block_delta", fmt.Sprintf(`,"index":%d,"delta":%s`, i, delta))
		}
		ev("content_block_stop", fmt.Sprintf(`,"index":%d`, i))
	}
	ev("message_delta", fmt.Sprintf(`,"delta":{"stop_reason":%q},"usage":{"output_tokens":7}`, stop))
	ev("message_stop", "")
	return b.String()
}

// What Claude answers comes back in parts that can be sent to it again, with
// the thinking and its signature unchanged; those of another provider are not.
func TestAnthropicStream(t *testing.T) {
	var sent map[string]any
	answer := ""
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer made-up" {
			w.WriteHeader(http.StatusUnauthorized)
			_, _ = io.WriteString(w, `{"type":"error","error":{"type":"authentication_error","message":"invalid x-api-key"}}`)
			return
		}
		sent = nil
		_ = json.NewDecoder(r.Body).Decode(&sent)
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, answer)
	}))
	defer srv.Close()
	p := NewAnthropic("made-up", srv.URL, "claude-opus-5-5")

	answer = claudeEvents("tool_use",
		`{"type":"thinking","thinking":"","signature":""}|{"type":"thinking_delta","thinking":"look first"}`,
		`{"type":"redacted_thinking","data":"xyz"}`,
		`{"type":"text","text":""}|{"type":"text_delta","text":"One moment."}`,
		`{"type":"tool_use","id":"t1","name":"get_order","input":{}}|{"type":"input_json_delta","partial_json":"{\"id\":42}"}`)
	var events []string
	req := Request{System: "be brief", Effort: "low", Messages: ask("where is order 42?"), Schema: map[string]any{"type": "object"},
		Tools: []Tool{{Name: "get_order", Description: "one order", Schema: map[string]any{"properties": map[string]any{"id": map[string]any{"type": "integer"}}, "required": []any{"id"}}}}}
	resp, err := p.Stream(t.Context(), req, func(ev Event) { events = append(events, ev.Type+" "+ev.Text+ev.Name) })
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(events, "; "); got != "thinking_delta look first; text_delta One moment.; tool_start get_order" {
		t.Errorf("events: %s", got)
	}
	var kinds []string
	for _, part := range resp.Message.Parts {
		kinds = append(kinds, part.Type)
	}
	if strings.Join(kinds, ",") != "thinking,redacted_thinking,text,tool_call" || string(resp.Message.Parts[3].Input) != `{"id":42}` ||
		resp.StopReason != "tool_use" || resp.Usage != (Usage{InputTokens: 15, OutputTokens: 7}) {
		t.Fatalf("%+v", resp)
	}
	tool, _ := json.Marshal(sent["tools"])
	if !strings.Contains(string(tool), `"required":["id"]`) || sent["max_tokens"] != 64000.0 || sent["thinking"] == nil || sent["output_config"] == nil {
		t.Errorf("sent %v", sent)
	}

	answer = claudeEvents("refusal")
	req.Messages = append(req.Messages, resp.Message,
		Message{Role: "user", Parts: []Part{{Type: "tool_result", ID: "t1", Content: "shipped"}}},
		Message{Role: "assistant", Parts: []Part{{Type: "thinking", Text: "of another", Origin: "gemini"}, {Type: "text"}}},
		Message{Role: "assistant", Parts: []Part{{Type: "tool_call", ID: "t2", Name: "get_order", Input: json.RawMessage(`{"id":`)}}})
	resp, err = p.Stream(t.Context(), req, nil)
	if err != nil || resp.StopReason != "refusal" || resp.Message.Text() == "" {
		t.Fatalf("%v %+v", err, resp)
	}
	again, _ := json.Marshal(sent["messages"])
	for _, want := range []string{`"thinking":"look first"`, `"data":"xyz"`, `"tool_use_id":"t1"`, `"input":{}`} {
		if !strings.Contains(string(again), want) {
			t.Errorf("the next request lacks %s: %s", want, again)
		}
	}
	if strings.Contains(string(again), "of another") || len(sent["messages"].([]any)) != 4 {
		t.Errorf("thinking of another provider was sent: %s", again)
	}

	if _, err := NewAnthropic("wrong", srv.URL, "").Stream(t.Context(), req, nil); Problem(err) != ProblemAuth {
		t.Errorf("a refused key: %v", err)
	}
}
