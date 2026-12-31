package llm

import (
	"context"
	"errors"
	"testing"
)

// shop is the program of the tests.
var shop = Program{Name: "shop"}

func newManager(t *testing.T, store Store, env EnvConfig) *Manager {
	t.Helper()
	m, err := NewManager(shop, store, env)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

type providerStore []Config

func (s providerStore) ListProviders(context.Context, string) ([]Config, error) {
	return s, nil
}

func (s providerStore) Provider(_ context.Context, _, id string) (Config, error) {
	for _, p := range s {
		if p.ID == id {
			return p, nil
		}
	}
	return Config{}, errors.New("not found")
}

func TestGetByName(t *testing.T) {
	m := newManager(t, providerStore{{ID: "p1", Kind: "ollama", Name: "NVIDIA", BaseURL: "http://localhost:1"}}, EnvConfig{})
	for _, ref := range []string{"p1", "NVIDIA", "nvidia"} {
		_, info, err := m.Get(context.Background(), "ws", ref)
		if err != nil || info.ID != "p1" {
			t.Fatalf("%s: %+v %v", ref, info, err)
		}
	}
	if _, _, err := m.Get(context.Background(), "ws", "other"); err == nil {
		t.Fatal("an unknown provider was found")
	}
}

// A provider of the server's settings is found by the name people see too; one
// of the workspace with the same name comes first.
func TestGetByNameFromTheEnvironment(t *testing.T) {
	env := EnvConfig{OllamaBaseURL: "http://localhost:1", NvidiaKey: "made-up"}
	m := newManager(t, providerStore{}, env)
	for ref, want := range map[string]string{"env-ollama": "env-ollama", "Ollama (environment)": "env-ollama", " nvidia (Environment) ": "env-nvidia"} {
		p, info, err := m.Get(t.Context(), "ws", ref)
		if err != nil || p == nil || info.ID != want || !info.FromEnv {
			t.Errorf("%q: %+v %v", ref, info, err)
		}
	}
	if _, _, err := m.Get(t.Context(), "ws", "OpenAI (environment)"); !errors.Is(err, ErrProviderNotFound) {
		t.Errorf("a provider without a key was found: %v", err)
	}
	m = newManager(t, providerStore{{ID: "p1", Kind: "ollama", Name: "Ollama (environment)", BaseURL: "http://localhost:1"}}, env)
	if _, info, err := m.Get(t.Context(), "ws", "Ollama (environment)"); err != nil || info.ID != "p1" {
		t.Errorf("the workspace's own: %+v %v", info, err)
	}
}

// A provider the workspace does not have is ErrProviderNotFound, so callers
// can tell it from a provider that exists but fails.
func TestGetUnknownProvider(t *testing.T) {
	m := newManager(t, providerStore{{ID: "p1", Kind: "ollama", Name: "NVIDIA", BaseURL: "http://localhost:1"}}, EnvConfig{})
	if _, _, err := m.Get(context.Background(), "ws", "gone"); !errors.Is(err, ErrProviderNotFound) {
		t.Fatalf("err = %v, want ErrProviderNotFound", err)
	}
}

// A spec says how a provider was built, so another process builds the same
// one: from the workspace's providers and from the environment's.
func TestSpecBuildsTheSameProvider(t *testing.T) {
	ctx := context.Background()
	m := newManager(t, providerStore{{ID: "p1", Kind: "ollama", Name: "Local", BaseURL: "http://localhost:1", DefaultModel: "m1"}},
		EnvConfig{AnthropicKey: "ak", OpenAIKey: "ok", OpenAIBaseURL: "http://localhost:2", NvidiaKey: "nk", OllamaBaseURL: "http://localhost:3"})
	sp, err := m.Spec(ctx, "ws", "p1")
	if err != nil || sp.Kind != "ollama" || sp.BaseURL != "http://localhost:1" || sp.Model != "m1" {
		t.Fatalf("spec of a workspace provider: %+v %v", sp, err)
	}
	if p, err := shop.Build(sp); err != nil || p.Kind() != "ollama" || p.DefaultModel() != "m1" {
		t.Fatalf("built from the spec: %v", err)
	}
	for id, want := range map[string]Spec{
		"env-anthropic": {Kind: "anthropic", APIKey: "ak"},
		"env-openai":    {Kind: "openai", BaseURL: "http://localhost:2", APIKey: "ok"},
		"env-nvidia":    {Kind: "nvidia", APIKey: "nk"},
		"env-ollama":    {Kind: "ollama", BaseURL: "http://localhost:3"},
	} {
		got, err := m.Spec(ctx, "ws", id)
		if err != nil || got != want {
			t.Errorf("%s: %+v %v, want %+v", id, got, err, want)
		}
		if p, err := shop.Build(got); err != nil || p.Kind() != want.Kind {
			t.Errorf("%s built: %v", id, err)
		}
	}
	if _, err := m.Spec(ctx, "ws", "nope"); err == nil {
		t.Fatal("a spec for a provider that does not exist")
	}
	m.Invalidate("ws", "p1")
	if _, err := m.Spec(ctx, "ws", "p1"); err != nil {
		t.Fatalf("after invalidating: %v", err)
	}
}

// The key is asked for when the provider is first used, once, and why it
// could not be had is told.
func TestKeyIsAskedForOnce(t *testing.T) {
	asked := 0
	locked := errors.New("the vault is locked")
	m := newManager(t, providerStore{
		{ID: "p1", Kind: "groq", Name: "Groq", Key: func(context.Context) (string, error) { asked++; return "made-up", nil }},
		{ID: "p2", Kind: "groq", Name: "Other", Key: func(context.Context) (string, error) { return "", locked }},
	}, EnvConfig{NvidiaKey: "nk"})
	list, err := m.List(t.Context(), "ws")
	if err != nil || len(list) != 3 || list[0].ID != "p1" || !list[2].FromEnv || asked != 0 {
		t.Fatalf("listed: %+v %v, key asked for %d times", list, err, asked)
	}
	for range 2 {
		if sp, err := m.Spec(t.Context(), "ws", ""); err != nil || sp.APIKey != "made-up" { // none chosen: the first
			t.Fatalf("%v", err)
		}
	}
	if asked != 1 {
		t.Errorf("the key was asked for %d times", asked)
	}
	if _, _, err := m.Get(t.Context(), "ws", "p2"); !errors.Is(err, locked) {
		t.Errorf("a key that cannot be had: %v", err)
	}
	m = newManager(t, providerStore{}, EnvConfig{})
	if _, _, err := m.Get(t.Context(), "ws", ""); !errors.Is(err, ErrNoProvider) {
		t.Errorf("a workspace without providers: %v", err)
	}
}
