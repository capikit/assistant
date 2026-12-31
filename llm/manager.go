package llm

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
)

// Config is a provider that somebody set up, in plain values.
type Config struct {
	ID           string
	Kind         string // one of Kinds
	Name         string // what people call it
	BaseURL      string // its address, or the program of a CLI provider; "" is the usual one
	DefaultModel string
	// Key gives its API key. It is asked for when the provider is first used,
	// not when it is listed; nil: it has none.
	Key func(ctx context.Context) (string, error)
}

// Store has the providers people set up, each in a workspace ("" in a program
// that has no workspaces).
type Store interface {
	// ListProviders gives those of a workspace. The first is the one used
	// when none is chosen.
	ListProviders(ctx context.Context, workspaceID string) ([]Config, error)
	Provider(ctx context.Context, workspaceID, id string) (Config, error)
}

// EnvConfig describes providers configured through environment variables.
type EnvConfig struct {
	AnthropicKey  string
	OpenAIKey     string
	OpenAIBaseURL string
	OllamaBaseURL string
	NvidiaKey     string
	DefaultModel  string
}

// Info is the public view of an available provider.
type Info struct {
	ID           string `json:"id"`
	Kind         string `json:"kind"`
	Name         string `json:"name"`
	DefaultModel string `json:"defaultModel"`
	FromEnv      bool   `json:"fromEnv"`
}

// Manager resolves providers for a workspace (its store first, then env).
type Manager struct {
	prog  Program
	store Store
	env   EnvConfig
	mu    sync.Mutex
	cache map[string]Provider
	// specs is how each cached provider was built, for a process of its own
	// that must build the same one.
	specs map[string]Spec
}

// Spec is what Program.Build needs to construct a provider. It holds the API key:
// it never leaves the machine, and is never logged or stored.
type Spec struct {
	Kind    string `json:"kind"`
	BaseURL string `json:"baseUrl,omitempty"`
	APIKey  string `json:"apiKey,omitempty"`
	Model   string `json:"model,omitempty"`
}

// Spec resolves a provider as Get does and says how it was built.
func (m *Manager) Spec(ctx context.Context, workspaceID, id string) (Spec, error) {
	_, info, err := m.Get(ctx, workspaceID, id)
	if err != nil {
		return Spec{}, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if sp, ok := m.specs[info.ID]; ok && info.FromEnv {
		return sp, nil
	}
	if sp, ok := m.specs[workspaceID+"/"+info.ID]; ok {
		return sp, nil
	}
	return Spec{}, fmt.Errorf("provider %s cannot be built in another process", info.ID)
}

// NewManager creates a manager for a program, which must have a name.
func NewManager(prog Program, store Store, env EnvConfig) (*Manager, error) {
	if err := prog.check(); err != nil {
		return nil, err
	}
	return &Manager{prog: prog, store: store, env: env, cache: map[string]Provider{}, specs: map[string]Spec{}}, nil
}

// KindsWithStatus returns Kinds with what this server has of them.
func (m *Manager) KindsWithStatus() []KindInfo { return m.prog.KindsWithStatus() }

func (m *Manager) envProviders() []Info {
	var out []Info
	if m.env.AnthropicKey != "" {
		out = append(out, Info{ID: "env-anthropic", Kind: "anthropic", Name: "Claude (environment)", DefaultModel: "claude-opus-5-5", FromEnv: true})
	}
	if m.env.OpenAIKey != "" {
		out = append(out, Info{ID: "env-openai", Kind: "openai", Name: "OpenAI (environment)", FromEnv: true})
	}
	if m.env.NvidiaKey != "" {
		out = append(out, Info{ID: "env-nvidia", Kind: "nvidia", Name: "NVIDIA (environment)", FromEnv: true})
	}
	if m.env.OllamaBaseURL != "" {
		out = append(out, Info{ID: "env-ollama", Kind: "ollama", Name: "Ollama (environment)", FromEnv: true})
	}
	return out
}

// List returns every provider available to a workspace.
func (m *Manager) List(ctx context.Context, workspaceID string) ([]Info, error) {
	ps, err := m.store.ListProviders(ctx, workspaceID)
	if err != nil {
		return nil, err
	}
	out := make([]Info, 0, len(ps)+3)
	for _, p := range ps {
		out = append(out, Info{ID: p.ID, Kind: p.Kind, Name: p.Name, DefaultModel: p.DefaultModel})
	}
	return append(out, m.envProviders()...), nil
}

// Invalidate drops a workspace's cached provider after it changes.
func (m *Manager) Invalidate(workspaceID, id string) {
	id = workspaceID + "/" + id
	m.mu.Lock()
	delete(m.cache, id)
	delete(m.specs, id)
	m.mu.Unlock()
}

// ErrNoProvider says the workspace has no AI provider yet. It is the person's
// next step, not a fault of the server: the program says where that is done.
var ErrNoProvider = errors.New("no AI provider is configured")

// ErrProviderNotFound: the provider asked for by id or name does not exist
// in the workspace (deleted, or remembered by a browser from another server).
var ErrProviderNotFound = errors.New("AI provider not found")

// Get resolves a provider by id; an empty id picks the first available.
func (m *Manager) Get(ctx context.Context, workspaceID, id string) (Provider, Info, error) {
	if id == "" {
		list, err := m.List(ctx, workspaceID)
		if err != nil {
			return nil, Info{}, err
		}
		if len(list) == 0 {
			return nil, Info{}, ErrNoProvider
		}
		id = list[0].ID
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.get(ctx, workspaceID, id)
}

// get is Get with the lock held.
func (m *Manager) get(ctx context.Context, workspaceID, id string) (Provider, Info, error) {
	switch id {
	case "env-anthropic":
		if m.env.AnthropicKey != "" {
			m.specs[id] = Spec{Kind: "anthropic", APIKey: m.env.AnthropicKey, Model: m.env.DefaultModel}
			p := m.cached(id, func() Provider { return NewAnthropic(m.env.AnthropicKey, "", m.env.DefaultModel) })
			return p, Info{ID: id, Kind: "anthropic", Name: "Claude (environment)", DefaultModel: p.DefaultModel(), FromEnv: true}, nil
		}
	case "env-openai":
		if m.env.OpenAIKey != "" {
			m.specs[id] = Spec{Kind: "openai", BaseURL: m.env.OpenAIBaseURL, APIKey: m.env.OpenAIKey}
			p := m.cached(id, func() Provider { return NewOpenAICompat("openai", m.env.OpenAIBaseURL, m.env.OpenAIKey, "") })
			return p, Info{ID: id, Kind: "openai", Name: "OpenAI (environment)", FromEnv: true}, nil
		}
	case "env-nvidia":
		if m.env.NvidiaKey != "" {
			m.specs[id] = Spec{Kind: "nvidia", APIKey: m.env.NvidiaKey}
			p := m.cached(id, func() Provider { return NewOpenAICompat("nvidia", NvidiaBaseURL, m.env.NvidiaKey, "") })
			return p, Info{ID: id, Kind: "nvidia", Name: "NVIDIA (environment)", FromEnv: true}, nil
		}
	case "env-ollama":
		if m.env.OllamaBaseURL != "" {
			m.specs[id] = Spec{Kind: "ollama", BaseURL: m.env.OllamaBaseURL}
			p := m.cached(id, func() Provider { return NewOpenAICompat("ollama", m.env.OllamaBaseURL+"/v1", "", "") })
			return p, Info{ID: id, Kind: "ollama", Name: "Ollama (environment)", FromEnv: true}, nil
		}
	}
	if p, ok := m.cache[workspaceID+"/"+id]; ok {
		return p, Info{ID: id, Kind: p.Kind(), DefaultModel: p.DefaultModel()}, nil
	}
	cfg, err := m.store.Provider(ctx, workspaceID, id)
	if err != nil {
		// It may be named as people see it ("NVIDIA"): a provider of the
		// workspace first, then one of the server's settings.
		called := func(name string) bool { return strings.EqualFold(strings.TrimSpace(name), strings.TrimSpace(id)) }
		found := false
		if ps, lerr := m.store.ListProviders(ctx, workspaceID); lerr == nil {
			for _, p := range ps {
				if called(p.Name) {
					cfg, found = p, true
					break
				}
			}
		}
		if !found {
			for _, p := range m.envProviders() {
				if called(p.Name) {
					return m.get(ctx, workspaceID, p.ID)
				}
			}
			return nil, Info{}, fmt.Errorf("%w: %s", ErrProviderNotFound, id)
		}
		if p, ok := m.cache[workspaceID+"/"+cfg.ID]; ok {
			return p, Info{ID: cfg.ID, Kind: cfg.Kind, Name: cfg.Name, DefaultModel: cfg.DefaultModel}, nil
		}
	}
	id = cfg.ID
	key := ""
	if cfg.Key != nil {
		if key, err = cfg.Key(ctx); err != nil {
			return nil, Info{}, err
		}
	}
	spec := Spec{Kind: cfg.Kind, BaseURL: cfg.BaseURL, APIKey: key, Model: cfg.DefaultModel}
	p, err := m.prog.Build(spec)
	if err != nil {
		return nil, Info{}, err
	}
	m.cache[workspaceID+"/"+id] = p
	m.specs[workspaceID+"/"+id] = spec
	return p, Info{ID: cfg.ID, Kind: cfg.Kind, Name: cfg.Name, DefaultModel: cfg.DefaultModel}, nil
}

func (m *Manager) cached(id string, mk func() Provider) Provider {
	if p, ok := m.cache[id]; ok {
		return p
	}
	p := mk()
	m.cache[id] = p
	return p
}

// NvidiaBaseURL is NVIDIA's hosted, OpenAI-compatible API (build.nvidia.com).
const NvidiaBaseURL = "https://integrate.api.nvidia.com/v1"

// errNoBaseURL: only the person knows where such a server is.
var errNoBaseURL = errors.New("base URL is required for OpenAI-compatible providers")
