package llm

import (
	"fmt"
	"regexp"
	"strings"
)

// Program is the tool that uses the models. The command-line providers need
// its name: their MCP server, agent and folders carry it, and the settings of
// the program, whose variables begin with it in capitals (SHOP_ for shop), are
// taken out of the environment they run in.
type Program struct {
	Name string // lower-case letters, digits and dashes: shop
}

// programName is strict because the name goes into command lines, paths and
// the CLIs' own settings.
var programName = regexp.MustCompile(`^[a-z][a-z0-9-]{0,31}$`)

// check refuses a program without a name: a CLI run for it would be handed
// the program's own secrets, as nothing would say which they are.
func (p Program) check() error {
	if !programName.MatchString(p.Name) {
		return fmt.Errorf("the program that uses the models needs a name of lower-case letters, digits and dashes, not %q", p.Name)
	}
	return nil
}

// env is what the program's variables begin with.
func (p Program) env() string {
	return strings.ToUpper(strings.ReplaceAll(p.Name, "-", "_")) + "_"
}

// tokenVar is the variable that carries a turn's MCP token to a CLI.
func (p Program) tokenVar() string { return p.env() + "MCP_TOKEN" }

// environ is an environment without the program's own settings (its master
// key or database address, for example): a CLI needs its own sign-in, never
// the secrets of the server.
func (p Program) environ(env []string) []string {
	out := make([]string, 0, len(env))
	for _, kv := range env {
		if !strings.HasPrefix(kv, p.env()) {
			out = append(out, kv)
		}
	}
	return out
}

// Build constructs the provider a spec describes.
func (p Program) Build(s Spec) (Provider, error) {
	if err := p.check(); err != nil {
		return nil, err
	}
	if url, ok := hostedURLs[s.Kind]; ok {
		if s.BaseURL == "" {
			s.BaseURL = url
		}
		return NewOpenAICompat(s.Kind, s.BaseURL, s.APIKey, s.Model), nil
	}
	switch s.Kind {
	case "anthropic":
		return NewAnthropic(s.APIKey, s.BaseURL, s.Model), nil
	case "ollama":
		if s.BaseURL == "" {
			s.BaseURL = "http://localhost:11434"
		}
		return NewOpenAICompat("ollama", s.BaseURL+"/v1", s.APIKey, s.Model), nil
	case "codex":
		return newCodex(p, s.BaseURL, s.Model), nil
	case "opencode":
		return newOpenCode(p, s.BaseURL, s.Model), nil
	case "claudecode":
		return newClaudeCode(p, s.BaseURL, s.Model), nil
	case "antigravity":
		return newAntigravity(p, s.BaseURL, s.Model), nil
	case "openai_compat":
		if s.BaseURL == "" {
			return nil, errNoBaseURL
		}
		return NewOpenAICompat("openai_compat", s.BaseURL, s.APIKey, s.Model), nil
	}
	return nil, fmt.Errorf("unknown provider kind %q", s.Kind)
}
