//go:build ignore

// Command tpl-fixtures dumps chat-template rendering fixtures for the Rust
// template parser port.
//
// It walks an MCF model directory, reads the embedded tokenizer config and
// tokenizer for every container it can open, and renders a fixed battery of
// message sets through internal/tplparser. The result is one JSON document
// holding every input plus the exact Go output, so the Rust crate can prove
// byte-for-byte parity without importing Go code.
//
// Usage:
//
//	cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/tpl-fixtures \
//	    -out /work/apps/mantle/rust/tplparser/fixtures
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/samcharles93/mantle/internal/model"
	"github.com/samcharles93/mantle/internal/tokenizer"
	"github.com/samcharles93/mantle/internal/tplparser"
	"github.com/samcharles93/mantle/pkg/mcf"
)

type caseSpec struct {
	Name            string
	Messages        []tokenizer.Message
	Tools           []any
	AddGeneration   bool
	DisableThinking bool
	AddBOS          bool
}

type fixtureCase struct {
	Name                string              `json:"name"`
	Models              []string            `json:"models"`
	Template            string              `json:"template"`
	Arch                string              `json:"arch"`
	BOSToken            string              `json:"bos_token"`
	EOSToken            string              `json:"eos_token"`
	AddBOS              bool                `json:"add_bos"`
	AddGenerationPrompt bool                `json:"add_generation_prompt"`
	DisableThinking     bool                `json:"disable_thinking"`
	Today               string              `json:"today"`
	Messages            []tokenizer.Message `json:"messages"`
	Tools               []any               `json:"tools"`
	Output              string              `json:"output"`
	OK                  bool                `json:"ok"`
	Error               string              `json:"error"`
}

type skippedModel struct {
	File   string `json:"file"`
	Reason string `json:"reason"`
}

type numberFormat struct {
	BitsHex string `json:"bits_hex"`
	Sprint  string `json:"sprint"`
	JSON    string `json:"json"`
}

type fixtureFile struct {
	GeneratedAt  string         `json:"generated_at"`
	Today        string         `json:"today"`
	ModelFiles   int            `json:"model_files"`
	ConfigGroups int            `json:"config_groups"`
	NoTemplate   []string       `json:"no_template"`
	Cases        []fixtureCase  `json:"cases"`
	Skipped      []skippedModel `json:"skipped"`
	Numbers      []numberFormat `json:"numbers"`
}

type tokenizerInfo struct {
	template string
	bos      string
	eos      string
	addBOS   bool
	parseErr string
}

func main() {
	modelsDir := flag.String("models", "/work/models/mcf", "directory to walk for .mcf files")
	outDir := flag.String("out", "/work/apps/mantle/rust/tplparser/fixtures", "fixture output directory")
	flag.Parse()

	if err := run(*modelsDir, *outDir); err != nil {
		fmt.Fprintln(os.Stderr, "tpl-fixtures:", err)
		os.Exit(1)
	}
}

func run(modelsDir, outDir string) error {
	today := time.Now().Format("2006-01-02")

	var files []string
	err := filepath.WalkDir(modelsDir, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || filepath.Ext(path) != ".mcf" {
			return nil
		}
		files = append(files, path)
		return nil
	})
	if err != nil {
		return fmt.Errorf("walk %s: %w", modelsDir, err)
	}
	sort.Strings(files)

	out := fixtureFile{
		GeneratedAt: time.Now().UTC().Format(time.RFC3339),
		Today:       today,
		ModelFiles:  len(files),
	}

	type group struct {
		info  tokenizerInfo
		arch  string
		files []string
	}
	groups := map[string]*group{}
	var groupOrder []string

	tokCache := map[string]tokenizerInfo{}

	for _, path := range files {
		rel, relErr := filepath.Rel(modelsDir, path)
		if relErr != nil {
			rel = path
		}
		mf, openErr := mcf.Open(path)
		if openErr != nil {
			out.Skipped = append(out.Skipped, skippedModel{File: rel, Reason: openErr.Error()})
			continue
		}
		arch := ""
		if cfgBytes := mf.SectionData(mf.Section(mcf.SectionHFConfigJSON)); len(cfgBytes) > 0 {
			if cfg, err := model.LoadHFConfigBytes(cfgBytes); err == nil {
				if spec, err := model.DetectArch(cfg); err == nil {
					arch = spec.Name
				}
			}
		}
		tokJSON := mf.SectionData(mf.Section(mcf.SectionTokenizerJSON))
		tokCfg := mf.SectionData(mf.Section(mcf.SectionTokenizerConfigJSON))

		hash := sha256.Sum256(append(append(append([]byte{}, tokJSON...), 0), tokCfg...))
		cacheKey := hex.EncodeToString(hash[:])
		info, ok := tokCache[cacheKey]
		if !ok {
			info = loadTokenizerInfo(tokJSON, tokCfg)
			tokCache[cacheKey] = info
		}
		_ = mf.Close()

		if info.template == "" {
			out.NoTemplate = append(out.NoTemplate, rel)
			// Still record one case per such model so the Rust code proves it
			// returns ok=false (or the arch default) on an empty template.
			out.Cases = append(out.Cases, renderCase(caseSpec{
				Name:          "no-template",
				Messages:      basicMessages(),
				AddGeneration: true,
			}, []string{rel}, info, arch, today))
			continue
		}

		key := arch + "\x00" + info.template + "\x00" + info.bos + "\x00" + info.eos + "\x00" + fmt.Sprint(info.addBOS)
		g, ok := groups[key]
		if !ok {
			g = &group{info: info, arch: arch}
			groups[key] = g
			groupOrder = append(groupOrder, key)
		}
		g.files = append(g.files, rel)
	}

	sort.Strings(groupOrder)
	out.ConfigGroups = len(groupOrder)
	for _, key := range groupOrder {
		g := groups[key]
		sort.Strings(g.files)
		for _, spec := range modelCaseSpecs(g.info.addBOS) {
			out.Cases = append(out.Cases, renderCase(spec, g.files, g.info, g.arch, today))
		}
	}

	for _, spec := range syntheticCaseSpecs() {
		out.Cases = append(out.Cases, renderCase(spec.caseSpec, []string{"synthetic"}, tokenizerInfo{template: spec.Template, bos: spec.BOS, eos: spec.EOS, addBOS: spec.AddBOS}, spec.Arch, today))
	}

	out.Numbers = numberFormats()

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	path := filepath.Join(outDir, "render_cases.json")
	raw, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal fixtures: %w", err)
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(path, raw, 0o644); err != nil {
		return err
	}
	fmt.Printf("wrote %s: %d model files, %d config groups, %d cases, %d skipped, %d no-template\n",
		path, out.ModelFiles, out.ConfigGroups, len(out.Cases), len(out.Skipped), len(out.NoTemplate))
	for _, s := range out.Skipped {
		fmt.Printf("skipped %s: %s\n", s.File, s.Reason)
	}
	return nil
}

func loadTokenizerInfo(tokJSON, tokCfg []byte) tokenizerInfo {
	cfg, err := tokenizer.ParseHFTokenizerConfigBytes(tokJSON, tokCfg)
	if err != nil {
		return tokenizerInfo{parseErr: err.Error()}
	}
	info := tokenizerInfo{
		template: cfg.ChatTemplate,
		addBOS:   cfg.AddBOS,
		bos:      cfg.TokenString(cfg.BOSTokenID),
		eos:      cfg.TokenString(cfg.EOSTokenID),
	}
	// Match internal/inference/loader.go: the live tokenizer's resolved IDs and
	// AddBOS override the parsed config.
	if hfTok, err := tokenizer.LoadHFTokenizerBytes(tokJSON, tokCfg); err == nil {
		info.addBOS = hfTok.AddBOS()
		info.bos = hfTok.TokenString(hfTok.BOSID())
		info.eos = hfTok.TokenString(hfTok.EOSID())
	}
	return info
}

func renderCase(spec caseSpec, files []string, info tokenizerInfo, arch, today string) fixtureCase {
	messages := spec.Messages
	if messages == nil {
		messages = []tokenizer.Message{}
	}
	tools := spec.Tools
	if tools == nil {
		tools = []any{}
	}
	out, ok, err := tplparser.Render(tplparser.RenderOptions{
		Template:            info.template,
		Arch:                arch,
		BOSToken:            info.bos,
		EOSToken:            info.eos,
		AddBOS:              spec.AddBOS,
		AddGenerationPrompt: spec.AddGeneration,
		DisableThinking:     spec.DisableThinking,
		Messages:            messages,
		Tools:               tools,
	})
	c := fixtureCase{
		Name:                spec.Name,
		Models:              files,
		Template:            info.template,
		Arch:                arch,
		BOSToken:            info.bos,
		EOSToken:            info.eos,
		AddBOS:              spec.AddBOS,
		AddGenerationPrompt: spec.AddGeneration,
		DisableThinking:     spec.DisableThinking,
		Today:               today,
		Messages:            messages,
		Tools:               tools,
		Output:              out,
		OK:                  ok,
	}
	if err != nil {
		c.Error = err.Error()
	}
	return c
}

func stringToolMessages() []tokenizer.Message {
	return []tokenizer.Message{
		{Role: "system", Content: "You are a careful agent."},
		{Role: "user", Content: "What is the weather in Reykjavík?"},
		{
			Role:    "assistant",
			Content: "Let me check.",
			ToolCalls: []tokenizer.ToolCall{
				toolCall("call_1", "get_weather", map[string]any{"city": "Reykjavík", "unit": "celsius"}),
				toolCall("call_2", "search", "{\"query\":{\"terms\":[\"aurora\"]},\"limit\":10}"),
			},
		},
		{Role: "tool", Name: "get_weather", ToolCallID: "call_1", Content: "{\"temp_c\": 3.5}"},
		{Role: "tool", Name: "search", ToolCallID: "call_2", Content: "two results"},
		{Role: "user", Content: "Thanks! And tomorrow?"},
	}
}

func basicMessages() []tokenizer.Message {
	return []tokenizer.Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: "Hello"},
	}
}

func toolCall(id, name string, args any) tokenizer.ToolCall {
	return tokenizer.ToolCall{ID: id, Type: "function", Function: tokenizer.ToolCallFunction{Name: name, Arguments: args}}
}

func weatherTool() any {
	return map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "get_weather",
			"description": "Get the weather for a city. Use <metric> units & \"quotes\".",
			"parameters": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"city": map[string]any{"type": "string", "description": "City name"},
					"unit": map[string]any{"type": "string", "enum": []any{"celsius", "fahrenheit"}},
					"days": map[string]any{"type": "integer", "description": "Forecast length", "default": 3},
				},
				"required": []any{"city"},
			},
		},
	}
}

func searchTool() any {
	return map[string]any{
		"type": "function",
		"function": map[string]any{
			"name":        "search",
			"description": "Search a corpus",
			"parameters": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{
						"type":        "object",
						"description": "structured query",
						"properties": map[string]any{
							"terms": map[string]any{"type": "array", "items": map[string]any{"type": "string"}},
							"limit": map[string]any{"type": "integer", "default": 10},
						},
						"required": []any{"terms"},
					},
					"tags": map[string]any{
						"type":  "array",
						"items": map[string]any{"type": []any{"string", "null"}, "description": "tag"},
					},
				},
			},
		},
	}
}

// modelCaseSpecs is the fixed battery rendered for every distinct embedded
// template configuration.
func modelCaseSpecs(modelAddBOS bool) []caseSpec {
	longToolMessages := []tokenizer.Message{
		{Role: "system", Content: "You are a careful agent."},
		{Role: "user", Content: "What is the weather in Reykjavík?"},
		{
			Role:    "assistant",
			Content: "Let me check.",
			ToolCalls: []tokenizer.ToolCall{
				toolCall("call_1", "get_weather", map[string]any{"city": "Reykjavík", "unit": "celsius"}),
				toolCall("call_2", "search", "{\"query\":{\"terms\":[\"aurora\"]},\"limit\":10}"),
			},
		},
		{Role: "tool", Name: "get_weather", ToolCallID: "call_1", Content: map[string]any{"name": "get_weather", "response": map[string]any{"temp_c": 3.5, "summary": "snow"}}},
		{Role: "tool", Name: "search", ToolCallID: "call_2", Content: "two results"},
		{Role: "user", Content: "Thanks! And tomorrow?"},
	}
	return []caseSpec{
		{Name: "system-user", Messages: basicMessages(), AddGeneration: true, AddBOS: modelAddBOS},
		{Name: "system-user-no-generation-prompt", Messages: basicMessages(), AddGeneration: false, AddBOS: modelAddBOS},
		{
			Name: "system-user-assistant",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "You are a helpful assistant."},
				{Role: "user", Content: "Hello"},
				{Role: "assistant", Content: "Hi there."},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{Name: "tool-roundtrip", Messages: longToolMessages, Tools: []any{weatherTool(), searchTool()}, AddGeneration: true, AddBOS: modelAddBOS},
		{Name: "tool-roundtrip-no-tools-declared", Messages: longToolMessages, AddGeneration: true, AddBOS: modelAddBOS},
		{Name: "tool-roundtrip-strings", Messages: stringToolMessages(), Tools: []any{weatherTool(), searchTool()}, AddGeneration: true, AddBOS: modelAddBOS},
		{
			Name: "system-map-content",
			Messages: []tokenizer.Message{
				{Role: "system", Content: map[string]any{"policy": "strict", "n": 2, "html": "<&>"}},
				{Role: "user", Content: "hi"},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "assistant-block-content",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", Content: []any{
					map[string]any{"type": "text", "text": "block one"},
					map[string]any{"type": "text", "text": " block two"},
				}},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "empty-content",
			Messages: []tokenizer.Message{
				{Role: "system", Content: ""},
				{Role: "user", Content: ""},
				{Role: "assistant", Content: ""},
				{Role: "user", Content: nil},
			},
			AddGeneration: false,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "unicode",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "システム: 日本語のテキスト。改行\nと二行目。"},
				{Role: "user", Content: "emoji 😀🚀🧑‍🚀, combining é ä, RTL שלום עולם مرحبا بالعالم, CJK 漢字かな。"},
				{Role: "assistant", Content: "Привет! Здравствуйте. 你好世界。 nbsp thin"},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "braces-quotes",
			Messages: []tokenizer.Message{
				{Role: "user", Content: `{{ user }} {% if x %} "double" 'single' \backslash {curly} <tag> & amp`},
				{Role: "assistant", Content: `{"a": 1, "b": [true, null, "x"]}`},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "thinking-block",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "First question"},
				{Role: "assistant", Content: "Let me reason.\n</think>\nFirst answer."},
				{Role: "user", Content: "Second question"},
				{Role: "assistant", Content: "<think>\nmore\n</think>\nSecond answer."},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{Name: "thinking-off", Messages: basicMessages(), AddGeneration: true, DisableThinking: true, AddBOS: modelAddBOS},
		{Name: "thinking-on", Messages: basicMessages(), AddGeneration: true, DisableThinking: false, AddBOS: modelAddBOS},
		{
			Name:          "tools-schema-only",
			Messages:      basicMessages(),
			Tools:         []any{weatherTool(), searchTool()},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "assistant-toolcall-no-content",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "look it up"},
				{Role: "assistant", ToolCalls: []tokenizer.ToolCall{toolCall("c1", "lookup", map[string]any{"q": "hi", "n": 5, "x": 0.5, "big": 1e21, "small": 1e-7, "neg": -0.0})}},
				{Role: "tool", Name: "lookup", ToolCallID: "c1", Content: "done"},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{
			Name: "multimodal-blocks",
			Messages: []tokenizer.Message{
				{Role: "system", Content: []any{
					map[string]any{"type": "text", "text": "system text"},
					map[string]any{"type": "image"},
				}},
				{Role: "user", Content: []any{
					map[string]any{"type": "image", "image": "ignored"},
					map[string]any{"type": "video", "video": "ignored"},
					map[string]any{"type": "audio", "input_audio": map[string]any{"data": "AAAA", "format": "wav"}},
					map[string]any{"type": "text", "text": "describe all of it"},
				}},
				{Role: "assistant", Content: []any{
					map[string]any{"type": "text", "text": "Nothing to see."},
				}},
			},
			AddGeneration: true,
			AddBOS:        modelAddBOS,
		},
		{Name: "bos-override", Messages: basicMessages(), AddGeneration: true, AddBOS: !modelAddBOS},
	}
}

type syntheticSpec struct {
	caseSpec
	Template string
	Arch     string
	BOS      string
	EOS      string
}

func syntheticCaseSpecs() []syntheticSpec {
	const bos = "<s>"
	const eos = "</s>"
	chatmlTpl := "{{- bos_token }}{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
	miniCpmTpl := "{{- bos_token }}{%- if tools %}<tools></tools>{%- endif %}" +
		"{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}" +
		"{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
	withSwitch := "{{- bos_token }}{%- if tools %}<tools></tools>{%- endif %}" +
		"{%- if enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}"
	mistralTpl := "{{ bos_token }}{% for message in messages %}[SYSTEM_PROMPT]{{ message['content'] }}[/SYSTEM_PROMPT]{% endfor %}{% if tools %}[AVAILABLE_TOOLS][/AVAILABLE_TOOLS]{% endif %}[INST]x[/INST]"
	gemmaTpl := "<start_of_turn>{{ m.role }}\n{{ m.content }}<start_function_declaration>x<end_function_declaration><end_of_turn>"
	gemma4Tpl := "<|turn>{{ m.role }}\n{{ m.content }}<turn|>"

	return []syntheticSpec{
		{caseSpec: caseSpec{
			Name: "table-chatml-arch-default",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "hello"},
			},
			AddGeneration: true,
		}, Template: "", Arch: "lfm2", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name: "table-signature-fallback",
			Messages: []tokenizer.Message{
				{Role: "assistant", Content: "ok"},
			},
			AddGeneration: false,
		}, Template: "<|im_start|>{{ messages }}<|im_end|>", Arch: "unknown"},
		{caseSpec: caseSpec{
			Name: "table-gemma4",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "rules"},
				{Role: "user", Content: "hello"},
				{
					Role:    "assistant",
					Content: "ok",
					ToolCalls: []tokenizer.ToolCall{
						{Function: tokenizer.ToolCallFunction{Name: "lookup", Arguments: map[string]any{"q": "hi"}}},
					},
				},
				{Role: "tool", Name: "lookup", Content: map[string]any{"result": "done"}},
			},
			AddGeneration: true,
		}, Template: "", Arch: "gemma4", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name:     "table-unsupported",
			Messages: []tokenizer.Message{{Role: "user", Content: "x"}},
		}, Template: "unsupported-template", Arch: "unknown"},
		{caseSpec: caseSpec{
			Name:          "table-leading-bos-qwen-dispatch",
			Messages:      []tokenizer.Message{{Role: "user", Content: "hi"}},
			AddGeneration: true,
		}, Template: miniCpmTpl, BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:     "table-leading-bos-chatml-once",
			Messages: []tokenizer.Message{{Role: "user", Content: "hi"}},
		}, Template: chatmlTpl, BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:     "table-leading-bos-plain-none",
			Messages: []tokenizer.Message{{Role: "user", Content: "hi"}},
			AddBOS:   true,
		}, Template: "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:            "table-thinking-switch-disabled",
			Messages:        []tokenizer.Message{{Role: "user", Content: "hi"}},
			AddGeneration:   true,
			DisableThinking: true,
		}, Template: withSwitch, Arch: "llama", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "table-thinking-switch-enabled",
			Messages:      []tokenizer.Message{{Role: "user", Content: "hi"}},
			AddGeneration: true,
		}, Template: withSwitch, Arch: "llama", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:            "table-thinking-switch-absent",
			Messages:        []tokenizer.Message{{Role: "user", Content: "hi"}},
			AddGeneration:   true,
			DisableThinking: true,
		}, Template: miniCpmTpl, Arch: "llama", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name: "table-lfm3-omni-audio",
			Messages: []tokenizer.Message{
				{Role: "user", Content: []any{
					map[string]any{"type": "audio"},
					map[string]any{"type": "text", "text": "what do you hear?"},
				}},
			},
			AddGeneration: true,
		}, Template: "", Arch: "lfm3_omni", BOS: "<|startoftext|>", EOS: "<|im_end|>"},
		{caseSpec: caseSpec{
			Name: "table-lfm3-omni-input-audio",
			Messages: []tokenizer.Message{
				{Role: "user", Content: []any{
					map[string]any{"type": "input_audio", "input_audio": map[string]any{"data": "AAAA", "format": "wav"}},
					map[string]any{"type": "text", "text": "hi"},
				}},
			},
			AddGeneration: true,
		}, Template: "", Arch: "lfm3_omni"},
		{caseSpec: caseSpec{
			Name:          "mistral-default-system",
			Messages:      []tokenizer.Message{{Role: "user", Content: "hello"}, {Role: "assistant", Content: "hi"}},
			AddGeneration: true,
		}, Template: mistralTpl, Arch: "unknown", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name: "mistral-tools-and-calls",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "policy"},
				{Role: "user", Content: []any{
					map[string]any{"type": "text", "text": "weather?"},
					map[string]any{"type": "image_url"},
				}},
				{Role: "assistant", Content: "checking", ToolCalls: []tokenizer.ToolCall{
					toolCall("1", "get_weather", map[string]any{"city": "Paris"}),
					toolCall("2", "search", ""),
					toolCall("3", "nullargs", nil),
				}},
				{Role: "tool", Content: "sunny"},
				{Role: "user", Content: "thanks"},
			},
			Tools:         []any{weatherTool()},
			AddGeneration: true,
		}, Template: mistralTpl, Arch: "mistral3", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name: "mistral-tool-result-terminal",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "weather?"},
				{Role: "assistant", Content: "", ToolCalls: []tokenizer.ToolCall{
					toolCall("1", "get_weather", map[string]any{"city": "Paris"}),
				}},
				{Role: "tool", Content: "sunny"},
			},
			AddGeneration: true,
		}, Template: mistralTpl, Arch: "mistral3", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:     "mistral-alternation-error",
			Messages: []tokenizer.Message{{Role: "user", Content: "a"}, {Role: "user", Content: "b"}},
		}, Template: mistralTpl, Arch: "mistral3", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "mistral-unsupported-role",
			Messages:      []tokenizer.Message{{Role: "system", Content: "a"}, {Role: "observer", Content: "b"}},
			AddGeneration: true,
		}, Template: mistralTpl, Arch: "mistral3", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "gemma3-function-schema",
			Messages:      basicMessages(),
			Tools:         []any{weatherTool(), searchTool()},
			AddGeneration: true,
		}, Template: gemmaTpl, Arch: "unknown", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name:          "gemma4-function-schema",
			Messages:      basicMessages(),
			Tools:         []any{weatherTool(), searchTool()},
			AddGeneration: true,
		}, Template: gemma4Tpl, Arch: "unknown", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "gemma-tool-response-errors",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "s"},
				{Role: "user", Content: []any{map[string]any{"type": "text", "text": "u"}}},
				{Role: "tool", Content: map[string]any{"a": 1}},
			},
		}, Template: gemmaTpl, Arch: "unknown", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "gemma-invalid-content",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "s"},
				{Role: "user", Content: 5},
			},
		}, Template: gemmaTpl, Arch: "unknown", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "qwen-numeric-args-and-json-escape",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "<>&\"\\    "},
				{Role: "assistant", ToolCalls: []tokenizer.ToolCall{
					toolCall("1", "n", map[string]any{"n": 5, "x": 0.5, "big": 1e21, "small": 1e-7, "zero": 5.0, "negzero": -0.0, "html": "<&>"}),
				}},
			},
			AddGeneration: true,
		}, Template: "<tools></tools>", Arch: "unknown"},
		{caseSpec: caseSpec{
			Name:          "gemma-declaration-edges",
			Messages:      basicMessages(),
			AddGeneration: true,
			Tools: []any{
				map[string]any{
					"type": "function",
					"function": map[string]any{
						"name":        "noargs",
						"description": "no parameters at all",
					},
				},
				map[string]any{
					"type": "function",
					"function": map[string]any{
						"name":        "nested",
						"description": "edge cases",
						"parameters": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"outer": map[string]any{
									"type":        "object",
									"description": "outer desc",
									"custom": map[string]any{
										"type":        "string",
										"description": "custom desc",
										"enum":        "solo",
									},
								},
								"arr": map[string]any{
									"type": "array",
									"items": map[string]any{
										"type":   []any{"string", "null"},
										"extra":  5,
										"skipme": nil,
									},
								},
								"objarr": map[string]any{
									"type": "array",
									"items": map[string]any{
										"type": "object",
										"properties": map[string]any{
											"z": map[string]any{"type": "string"},
										},
										"required": []any{"z"},
									},
								},
								"skip": "not a map",
							},
							"required": []any{},
						},
					},
				},
			},
		}, Template: gemmaTpl, Arch: "unknown", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "gemma4-numeric-tool-args",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", ToolCalls: []tokenizer.ToolCall{
					toolCall("1", "t", map[string]any{"n": 5, "x": 0.5, "neg": -0.0}),
				}},
			},
			AddGeneration: true,
		}, Template: gemma4Tpl, Arch: "gemma4", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "gemma4-tool-string-no-name",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "hi"},
				{Role: "tool", Content: "orphan result"},
			},
			AddGeneration: true,
		}, Template: gemma4Tpl, Arch: "gemma4", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "gemma-tool-response-array-with-name",
			Messages: []tokenizer.Message{
				{Role: "system", Content: "s"},
				{Role: "user", Content: "u"},
				{Role: "tool", Name: "t", Content: []any{
					map[string]any{"a": 1},
					map[string]any{"name": "explicit", "response": map[string]any{"b": 2}},
				}},
			},
		}, Template: gemmaTpl, Arch: "unknown", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "chatml-content-block-defaults",
			Messages: []tokenizer.Message{
				{Role: "user", Content: []any{
					map[string]any{"type": "hologram", "x": 1},
					"loose string block",
					map[string]any{"type": "text", "text": "ok"},
				}},
			},
		}, Template: "", Arch: "lfm2", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "chatml-tools-as-strings",
			Messages:      basicMessages(),
			Tools:         []any{"raw tool text", map[string]any{"name": "obj"}},
			AddGeneration: true,
		}, Template: "<|im_start|>{{ messages }}<|im_end|>", Arch: "unknown", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name: "mistral-user-block-sort",
			Messages: []tokenizer.Message{
				{Role: "user", Content: []any{
					map[string]any{"type": "text", "text": "after"},
					map[string]any{"type": "image_url", "image_url": "ignored"},
				}},
			},
			AddGeneration: true,
		}, Template: mistralTpl, Arch: "mistral3", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name: "mistral-assistant-block-content",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "hi"},
				{Role: "assistant", Content: []any{
					map[string]any{"type": "text", "text": "a"},
					map[string]any{"type": "text", "text": "b"},
				}},
			},
			AddGeneration: true,
		}, Template: mistralTpl, Arch: "mistral3", BOS: bos, EOS: eos},
		syntheticErr("gemma-tool-not-map", gemmaTpl, "unknown", basicMessages(), []any{5}),
		syntheticErr("gemma-tool-missing-function", gemmaTpl, "unknown", basicMessages(), []any{map[string]any{"x": 1}}),
		syntheticErr("gemma-tool-function-not-map", gemmaTpl, "unknown", basicMessages(), []any{map[string]any{"function": 5}}),
		syntheticErr("gemma-params-not-map", gemmaTpl, "unknown", basicMessages(), []any{
			map[string]any{"function": map[string]any{"name": "f", "parameters": 5}},
		}),
		syntheticErr("gemma-params-properties-not-map", gemmaTpl, "unknown", basicMessages(), []any{
			map[string]any{"function": map[string]any{"name": "f", "parameters": map[string]any{"properties": 5}}},
		}),
		syntheticErr("gemma-params-required-not-array", gemmaTpl, "unknown", basicMessages(), []any{
			map[string]any{"function": map[string]any{"name": "f", "parameters": map[string]any{"required": 5}}},
		}),
		syntheticErr("gemma-system-number", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "system", Content: 5},
			{Role: "user", Content: "hi"},
		}, nil),
		syntheticErr("gemma-content-item", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: []any{5}},
		}, nil),
		syntheticErr("gemma-tool-response-bad-name", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "tool", Content: map[string]any{"name": 5, "response": map[string]any{"a": 1}}},
		}, nil),
		syntheticErr("gemma-tool-response-bad-response", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "tool", Content: map[string]any{"name": "x", "response": 5}},
		}, nil),
		syntheticErr("gemma-tool-response-item-bad", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "tool", Content: []any{5}},
		}, nil),
		syntheticErr("gemma-tool-response-name-missing", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "tool", Content: "value"},
		}, nil),
		syntheticErr("qwen-system-map", "<tools></tools>", "qwen3", []tokenizer.Message{
			{Role: "system", Content: map[string]any{"a": 1}},
			{Role: "user", Content: "hi"},
		}, nil),
		syntheticErr("qwen-assistant-number", "<tools></tools>", "qwen3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "assistant", Content: 5},
		}, nil),
		syntheticErr("mistral-system-invalid", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "system", Content: 5},
			{Role: "user", Content: "hi"},
		}, nil),
		syntheticErr("mistral-system-block", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "system", Content: []any{5}},
			{Role: "user", Content: "hi"},
		}, nil),
		syntheticErr("mistral-system-nontext", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "system", Content: []any{map[string]any{"type": "image"}}},
			{Role: "user", Content: "hi"},
		}, nil),
		syntheticErr("mistral-user-block", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "user", Content: []any{5}},
		}, nil),
		syntheticErr("mistral-user-unsupported", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "user", Content: []any{map[string]any{"type": "video"}}},
		}, nil),
		syntheticErr("mistral-user-invalid", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "user", Content: 5},
		}, nil),
		syntheticErr("mistral-assistant-empty", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "assistant", Content: ""},
		}, nil),
		syntheticErr("mistral-assistant-block", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "assistant", Content: []any{5}},
		}, nil),
		syntheticErr("mistral-assistant-nontext", mistralTpl, "mistral3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "assistant", Content: []any{map[string]any{"type": "image"}}},
		}, nil),
		syntheticErr("gemma-tool-response-invalid-content", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "tool", Content: 5},
		}, nil),
		syntheticErr("gemma-tool-response-item-name-missing", gemmaTpl, "gemma3", []tokenizer.Message{
			{Role: "user", Content: "hi"},
			{Role: "tool", Content: []any{map[string]any{"a": 1}}},
		}, nil),
		{caseSpec: caseSpec{
			Name: "gemma4-tool-response-invalid-content",
			Messages: []tokenizer.Message{
				{Role: "user", Content: "hi"},
				{Role: "tool", Content: 5},
			},
			AddGeneration: true,
		}, Template: gemma4Tpl, Arch: "gemma4", BOS: "<bos>", EOS: "<eos>"},
		{caseSpec: caseSpec{
			Name: "chatml-audio-url-block",
			Messages: []tokenizer.Message{
				{Role: "user", Content: []any{
					map[string]any{"type": "audio_url", "audio_url": map[string]any{"url": "ignored"}},
					map[string]any{"type": "text", "text": "listen"},
				}},
			},
			AddGeneration: true,
		}, Template: "", Arch: "lfm2", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "chatml-tools-no-system",
			Messages:      []tokenizer.Message{{Role: "user", Content: "hi"}},
			Tools:         []any{map[string]any{"name": "solo"}},
			AddGeneration: true,
		}, Template: "", Arch: "lfm2", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "qwen-tools-no-system",
			Messages:      []tokenizer.Message{{Role: "user", Content: "hi"}},
			Tools:         []any{map[string]any{"name": "solo"}},
			AddGeneration: true,
		}, Template: "<tools></tools>", Arch: "qwen3", BOS: bos, EOS: eos},
		{caseSpec: caseSpec{
			Name:          "mistral-arch-default-empty-template",
			Messages:      []tokenizer.Message{{Role: "user", Content: "hi"}, {Role: "assistant", Content: "ok"}},
			AddGeneration: true,
		}, Template: "", Arch: "mistral3", BOS: bos, EOS: eos},
	}
}

func syntheticErr(name, tpl, arch string, msgs []tokenizer.Message, tools []any) syntheticSpec {
	return syntheticSpec{
		caseSpec: caseSpec{
			Name:          name,
			Messages:      msgs,
			Tools:         tools,
			AddGeneration: true,
		},
		Template: tpl,
		Arch:     arch,
	}
}

func numberFormats() []numberFormat {
	vals := []float64{
		0, math.Copysign(0, -1), 1, -1, 5, 5.5, 0.5, 0.1, 0.30000000000000004,
		123.456, 100000, 1234567, 1e6, 1e7, 1e20, 1e21, 1e22,
		1e-4, 1e-5, 1e-6, 1e-7, 2.5e-10, 5e-324,
		1.7976931348623157e308, 9007199254740993, 1.0000000000000002,
	}
	out := make([]numberFormat, 0, len(vals))
	for _, v := range vals {
		j, err := json.Marshal(v)
		jstr := string(j)
		if err != nil {
			jstr = "ERROR: " + err.Error()
		}
		out = append(out, numberFormat{
			BitsHex: fmt.Sprintf("%016x", math.Float64bits(v)),
			Sprint:  fmt.Sprint(v),
			JSON:    jstr,
		})
	}
	return out
}
