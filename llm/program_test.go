package llm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Without a name nobody would know which variables are the program's, and a
// CLI would be handed its secrets: such a program gets no provider at all.
func TestProgramNeedsAName(t *testing.T) {
	for _, name := range []string{"", " ", "Shop", "shop_one", "1shop", "../shop", "shop'", "shop x", strings.Repeat("a", 33)} {
		p := Program{Name: name}
		if _, err := NewManager(p, nil, EnvConfig{}); err == nil {
			t.Errorf("a manager for the program %q", name)
		}
		for _, k := range Kinds {
			if _, err := p.Build(Spec{Kind: k.Kind, BaseURL: "http://x"}); err == nil {
				t.Errorf("%s for the program %q", k.Kind, name)
			}
		}
	}
	for _, name := range []string{"shop", "app-template", "a1"} {
		if _, err := NewManager(Program{Name: name}, nil, EnvConfig{}); err != nil {
			t.Errorf("%q: %v", name, err)
		}
	}
}

func TestBuildRefuses(t *testing.T) {
	for _, s := range []Spec{{Kind: "nope"}, {Kind: "openai_compat"}} {
		if _, err := shop.Build(s); err == nil {
			t.Errorf("%+v was built", s)
		}
	}
}

// Every command of a CLI, whatever it is for, runs without the settings of
// the program that starts it, and finds the turn's token where it was told.
func TestCLIsRunWithoutTheProgramsSettings(t *testing.T) {
	prog := Program{Name: "my-shop"}
	dir := t.TempDir()
	t.Setenv("HOME", dir)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(dir, "cache"))
	t.Setenv("TMPDIR", dir)
	t.Setenv("MY_SHOP_MASTER_KEY", "should-not-leak")
	t.Setenv("MY_SHOP_DATABASE_URL", "should-not-leak")
	seen := filepath.Join(dir, "seen")
	bin := filepath.Join(dir, "cli")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\necho \"run $*\" >> '"+seen+"'\nenv >> '"+seen+"'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	url := fakeMCP(t, "tok123")
	for _, k := range Kinds {
		if k.Access != AccessCLI {
			continue
		}
		p, err := prog.Build(Spec{Kind: k.Kind, BaseURL: bin})
		if err != nil {
			t.Fatal(err)
		}
		os.Remove(seen)
		_, _ = p.Models(t.Context())
		_, _ = p.Stream(t.Context(), Request{Messages: ask("hi")}, nil)
		_, _ = p.(ExternalAgent).Turn(t.Context(), ExternalTurn{Prompt: "hi", MCPURL: url, MCPToken: "tok123"}, func(ExternalEvent) {})
		got := readFile(t, seen)
		if n := strings.Count(got, "\nrun ") + 1; n < 2 {
			t.Errorf("%s ran %d times", k.Kind, n)
		}
		if strings.Contains(got, "should-not-leak") {
			t.Errorf("%s was given the program's settings:\n%s", k.Kind, got)
		}
		if k.Kind == "codex" || k.Kind == "opencode" {
			if !strings.Contains(got, "\nMY_SHOP_MCP_TOKEN=tok123\n") {
				t.Errorf("%s was not given the turn's token", k.Kind)
			}
		}
	}
	if _, err := os.Stat(filepath.Join(dir, "cache", "my-shop", "antigravity")); err != nil {
		t.Errorf("Antigravity's folder: %v", err)
	}
}
