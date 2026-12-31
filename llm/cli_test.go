package llm

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// lineCLI is a command-line tool that notes its arguments and prints these
// lines, one of them to the errors when the exit code is not 0.
func lineCLI(t *testing.T, exit string, lines ...string) (bin, args string) {
	t.Helper()
	dir := t.TempDir()
	t.Setenv("TMPDIR", dir)
	bin, args = filepath.Join(dir, "cli"), filepath.Join(dir, "args")
	out := filepath.Join(dir, "out")
	if err := os.WriteFile(out, []byte(strings.Join(lines, "\n")+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	script := "#!/bin/sh\nprintf '%s\\n' \"$@\" > '" + args + "'\ncat '" + out + "'\n"
	if exit != "0" {
		script += "echo 'it broke' >&2\nexit " + exit + "\n"
	}
	if err := os.WriteFile(bin, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return bin, args
}

// A turn of Codex and of OpenCode: the session, what is said and what it cost,
// with nothing allowed but the program's tools.
func TestCodexAndOpenCodeTurns(t *testing.T) {
	for _, c := range []struct {
		kind   string
		lines  []string
		only   []string // what keeps their own tools away
		failed string
	}{
		{"codex", []string{
			`{"type":"thread.started","thread_id":"s1"}`, `not json`,
			`{"type":"item.completed","item":{"type":"reasoning","text":"hm"}}`,
			`{"type":"item.completed","item":{"type":"agent_message","text":"One."}}`,
			`{"type":"item.completed","item":{"type":"agent_message","text":"Two."}}`,
			`{"type":"turn.completed","usage":{"input_tokens":11,"output_tokens":3}}`,
		}, []string{"--disable\nshell_tool\n", "--sandbox\nread-only\n", "mcp_servers.shop.url=\"http://127.0.0.1:1/mcp\"\n"},
			`{"type":"turn.failed","error":{"message":"no credit"}}`},
		{"opencode", []string{
			`{"type":"step_start","sessionID":"s1"}`, `not json`,
			`{"type":"reasoning","sessionID":"s1","part":{"text":"hm"}}`,
			`{"type":"text","sessionID":"s1","part":{"text":"One."}}`,
			`{"type":"text","sessionID":"s1","part":{"text":"Two."}}`,
			`{"type":"step_finish","sessionID":"s1","part":{"tokens":{"input":11,"output":3}}}`,
		}, []string{"--agent\nshop\n"}, `{"type":"error","error":{"message":"no credit"}}`},
	} {
		bin, args := lineCLI(t, "0", c.lines...)
		turn := func(bin string, in ExternalTurn) (ExternalResult, []string, error) {
			p, err := shop.Build(Spec{Kind: c.kind, BaseURL: bin, Model: "small"})
			if err != nil {
				t.Fatal(err)
			}
			var events []string
			res, err := p.(ExternalAgent).Turn(t.Context(), in, func(ev ExternalEvent) { events = append(events, ev.Type+" "+ev.Text) })
			return res, events, err
		}
		in := ExternalTurn{Instructions: "sys", Prompt: "--hi", MCPURL: "http://127.0.0.1:1/mcp", MCPToken: "tok123"}
		res, events, err := turn(bin, in)
		if err != nil || res.Text != "One.\n\nTwo." || res.SessionID != "s1" || res.Usage != (Usage{InputTokens: 11, OutputTokens: 3}) {
			t.Errorf("%s: %+v %v", c.kind, res, err)
		}
		if got := strings.Join(events, "; "); got != "session s1; thinking hm; text One.; text Two." {
			t.Errorf("%s: %s", c.kind, got)
		}
		given := readFile(t, args)
		for _, want := range append(c.only, "-m\nsmall\n", "--\n") { // the prompt is never read as an option
			if !strings.Contains(given, want) {
				t.Errorf("%s was not given %q:\n%s", c.kind, want, given)
			}
		}
		if strings.Contains(given, "tok123") {
			t.Errorf("%s: the token is on the command line", c.kind)
		}
		in.SessionID = "s1"
		if _, _, err := turn(bin, in); err != nil || !strings.Contains(readFile(t, args), "s1\n") {
			t.Errorf("%s does not go on from the session: %v", c.kind, err)
		}

		bin, _ = lineCLI(t, "0", c.failed)
		if _, _, err := turn(bin, in); err == nil || err.Error() != c.kind+": no credit" {
			t.Errorf("%s failed: %v", c.kind, err)
		}
		bin, _ = lineCLI(t, "3")
		if _, _, err := turn(bin, in); err == nil || !strings.Contains(err.Error(), "it broke") {
			t.Errorf("%s ended with an error: %v", c.kind, err)
		}
		if _, _, err := turn("a-tool-nobody-has", in); err == nil || !strings.Contains(err.Error(), "sign in there with") {
			t.Errorf("%s is not installed: %v", c.kind, err)
		}
		ctx, stop := context.WithCancel(t.Context())
		stop()
		p, _ := shop.Build(Spec{Kind: c.kind, BaseURL: bin})
		if _, err := p.Stream(ctx, Request{Messages: ask("hi"), JSON: true}, nil); err == nil {
			t.Errorf("%s: a stopped call answered", c.kind)
		}
	}
}
