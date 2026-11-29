//go:build ignore

// Command tokenizer-fixtures dumps golden tokenization fixtures for the Rust
// tokenizer port.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Each
// case is a deterministic input string plus the ids and decoded text produced
// by the Go tokenizer, so the Rust port can be checked id-for-id.
//
// Run from the reference tree:
//
//	go run ./tools/tokenizer-fixtures -out /work/apps/mantle/rust/tokenizer/fixtures
package main

import (
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"unicode/utf8"

	"github.com/samcharles93/mantle/internal/tokenizer"
	"github.com/samcharles93/mantle/pkg/mcf"
)

type modelEntry struct {
	Model  string `json:"model"`
	Path   string `json:"path"`
	AddBOS bool   `json:"add_bos"`
	AddEOS bool   `json:"add_eos"`
	BOSID  int    `json:"bos_id"`
	EOSID  int    `json:"eos_id"`
}

type caseEntry struct {
	Model string `json:"model"`
	Name  string `json:"name"`
	Text  string `json:"text"`
	// TextBytes is set only when Text is not valid UTF-8, so the Rust side can
	// feed the exact same bytes.
	TextBytes string `json:"text_bytes,omitempty"`
	IDs       []int  `json:"ids"`
	Decoded   string `json:"decoded"`
	// DecodedBytes is set only when Decoded is not valid UTF-8.
	DecodedBytes string `json:"decoded_bytes,omitempty"`
	Error        string `json:"error,omitempty"`
}

type meta struct {
	Generator string       `json:"generator"`
	Commit    string       `json:"commit"`
	Models    []modelEntry `json:"models"`
	Cases     []caseEntry  `json:"cases"`
}

// corpus is the shared set of inputs fed to every model. It deliberately
// covers ASCII, whitespace, Unicode scripts, special tokens and invalid UTF-8.
var corpus = []struct {
	name string
	text string
}{
	{"empty", ""},
	{"space", " "},
	{"spaces", "   "},
	{"tab", "\t"},
	{"tabs", "\t\t\t"},
	{"newline", "\n"},
	{"newlines", "\n\n\n"},
	{"crlf", "\r\n"},
	{"mixed_ws", " \t\n \r\n\t "},
	{"vertical_tab", "a\x0bb"},
	{"form_feed", "a\x0cb"},
	{"line_separator", "a b"},
	{"paragraph_separator", "a b"},
	{"leading_newline", "\nhello\n"},
	{"ascii_hello", "Hello, world!"},
	{"ascii_lower", "hello world"},
	{"ascii_upper", "HELLO WORLD"},
	{"ascii_punct", "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"},
	{"numbers", "0123456789"},
	{"number_runs", "123456789012345678901234567890"},
	{"decimal", "3.141592653589793"},
	{"contractions", "It's don't we're I've they'll he'd she's"},
	{"contractions_upper", "'S 'T 'RE 'VE 'M 'LL 'D"},
	{"apostrophe_curly", "’s ’t ’re"},
	{"backslash_path", "C:\\path\\to\\file.txt"},
	{"identifier", "foo_bar_baz123 _private __dunder__"},
	{"single_letters", "a b c d e f g"},
	{"leading_space", "  leading spaces"},
	{"trailing_space", "trailing spaces  "},
	{"double_spaces", "word  word   word    word"},
	{"sentence", "The quick brown fox jumps over the lazy dog."},
	{"paragraph", "First line.\nSecond line.\n\nThird paragraph after a blank line."},
	{"code", "func main() { fmt.Println(\"hi\", 42) }"},
	{"json", "{\"key\": [1, 2, 3], \"nested\": {\"a\": true}}"},
	{"markdown", "# Heading\n\n- item one\n- item two\n\n```go\nx := 1\n```"},
	{"url", "https://example.com/path?query=1&other=two#frag"},
	{"email", "someone@example.com"},
	{"long_word", "pneumonoultramicroscopicsilicovolcanoconiosis"},
	{"long_mixed", "aaaabbbbccccddddeeeeffffgggghhhhiiiijjjjkkkkllllmmmmnnnn"},
	{"cjk", "你好，世界。这是一个测试。"},
	{"cjk_mixed", "Hello 世界 123 混合 text"},
	{"japanese", "こんにちは、世界。カタカナとひらがな。"},
	{"korean", "안녕하세요 세계"},
	{"accented", "café naïve résumé coöperate"},
	{"combining", "éäôü"},
	{"greek", "Ελληνικά γράμματα"},
	{"cyrillic", "Привет, мир"},
	{"arabic", "مرحبا بالعالم"},
	{"hebrew", "שלום עולם"},
	{"thai", "สวัสดีชาวโลก"},
	{"emoji", "😀😃😄😁😆"},
	{"emoji_zwj", "👨‍👩‍👧‍👦"},
	{"emoji_skin", "👍🏽 👩🏿‍🚀"},
	{"emoji_text", "hello 👋 world 🌍!"},
	{"turkish", "İstanbul ıstanbul I i İ ı"},
	{"kelvin", "K K k k"},
	{"long_s", "ſ s"},
	{"fullwidth", "１２３ＡＢＣ"},
	{"degrees", "25°C 77°F"},
	{"math", "∑ ∫ ≈ ≤ ≥ ∞ ± × ÷"},
	{"control_nul", "a\x00b"},
	{"control_bell", "a\x07b"},
	{"latin1_high", "a\x7fb"},
	{"nbsp", "a b"},
	{"zero_width", "a​b‌c‍d"},
	{"variation_selector", "❤️ ❤"},
	{"special_gemma_turn", "<start_of_turn>user\nHi<end_of_turn>\n<start_of_turn>model\n"},
	{"special_gemma_tokens", "<bos><eos><pad><unk>"},
	{"special_chatml", "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"},
	{"special_chatml_extra", "<|endoftext|><|end|><|system|><|user|><|assistant|>"},
	{"special_llama", "<|begin_of_text|><|start_header_id|>user<|end_header_id|>"},
	{"special_tool", "<|tool_call|><|tool_response|><|python_tag|>"},
	{"special_image", "<image><image_soft_token><|vision_start|><|vision_end|>"},
	{"special_lfm", "<|startoftext|><|endoftext|><|pad|>"},
	{"special_llama_ids", "<|eot_id|><|eom_id|><|end_of_text|><|begin_of_text|>"},
	{"special_abstract", ">>ABSTRACT<< and >>INTRODUCTION<<"},
	{"special_unused", "<unused0><unused1><unused2>"},
	{"special_layout", "<|start_header_id|><|end_header_id|><|object_ref_start|><|object_ref_end|>"},
	{"special_mixed_text", "before <end_of_turn> after"},
	{"special_mixed_chatml", "before <|im_end|> after"},
	{"special_repeat", "<end_of_turn><end_of_turn><end_of_turn>"},
	{"special_unknown_angle", "<not_a_real_special_token>"},
	{"angle_short", "<> <a> <ab> <abc>"},
	{"empty_angle_run", "a<b>c<d>e"},
	{"long_repeat", repeat("the quick brown fox jumps over the lazy dog. ", 20)},
	{"long_repeat_ws", repeat("abc   ", 40)},
	{"long_repeat_cjk", repeat("你好世界", 30)},
	{"long_repeat_emoji", repeat("😀", 50)},
	{"long_paragraph", repeat("Lorem ipsum dolor sit amet, consectetur adipiscing elit. ", 8)},
	{"forced_utf8_ff", "a\xffb"},
	{"forced_utf8_truncated", "abc\xc3"},
	{"forced_utf8_invalid_seq", "\x80\x81\xfe\xff"},
	{"forced_utf8_overlong", "\xc0\xaf"},
	{"forced_utf8_surrogate", "\xed\xa0\x80"},
	{"mixed_all", "ASCII 世界 café 😀 مرحبا <end_of_turn> <|im_end|> 123.45\t\n"},
}

func repeat(s string, n int) string {
	out := make([]byte, 0, len(s)*n)
	for range n {
		out = append(out, s...)
	}
	return string(out)
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/tokenizer/fixtures", "fixture output directory")
	models := flag.String("models", "", "comma-separated MCF paths (default: built-in model set)")
	inspect := flag.String("inspect", "", "write tokenizer JSONs for the listed models to this directory")
	flag.Parse()

	mcfPaths := defaultModels()
	if *models != "" {
		mcfPaths = splitList(*models)
	}

	if *inspect != "" {
		if err := inspectModels(*inspect, mcfPaths); err != nil {
			fail("%v", err)
		}
		return
	}

	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("create output dir: %v", err)
	}

	m := meta{Generator: "tools/tokenizer-fixtures", Commit: "599c250"}
	for _, path := range mcfPaths {
		entry, cases, err := dumpModel(path)
		if err != nil {
			fail("%s: %v", path, err)
		}
		m.Models = append(m.Models, entry)
		m.Cases = append(m.Cases, cases...)
		fmt.Printf("%-34s %3d cases\n", entry.Model, len(cases))
	}

	sort.Slice(m.Models, func(i, j int) bool { return m.Models[i].Model < m.Models[j].Model })

	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		fail("marshal fixtures: %v", err)
	}
	data = append(data, '\n')
	dst := filepath.Join(*out, "tokenizer_cases.json")
	if err := os.WriteFile(dst, data, 0o644); err != nil {
		fail("write fixtures: %v", err)
	}
	info, err := os.Stat(dst)
	if err != nil {
		fail("stat fixtures: %v", err)
	}
	fmt.Printf("wrote %s (%d bytes, %d models, %d cases)\n", dst, info.Size(), len(m.Models), len(m.Cases))
	if info.Size() >= 1<<20 {
		fail("fixtures exceed 1 MB: %d bytes", info.Size())
	}
}

func defaultModels() []string {
	return []string{
		"/work/models/mcf/gemma-3-270m-it.mcf",
		"/work/models/mcf/gemma-4-E2B-it.mcf",
		"/work/models/mcf/functiongemma-270m-it.mcf",
		"/work/models/mcf/Qwen3-0.6B.mcf",
		"/work/models/mcf/Qwen3.5-0.8B.mcf",
		"/work/models/mcf/LFM2.5-1.2B-Instruct.mcf",
		"/work/models/mcf/LFM3-1.7B.mcf",
		"/work/models/mcf/LFM3-Omni-2B.mcf",
		"/work/models/mcf/LFM3-VL-2B.mcf",
		"/work/models/mcf/Falcon-H1-Tiny-90M-Instruct.mcf",
		"/work/models/mcf/granite-4.0-350M.mcf",
		"/work/models/mcf/MiniCPM5-2B.mcf",
		"/work/models/mcf/LiquidAI--LFM2.5-350M.mcf",
	}
}

func splitList(s string) []string {
	var out []string
	start := 0
	for i := 0; i <= len(s); i++ {
		if i == len(s) || s[i] == ',' {
			if i > start {
				out = append(out, s[start:i])
			}
			start = i + 1
		}
	}
	return out
}

func readTokenizerSections(path string) (tokJSON, tokCfg []byte, err error) {
	f, err := mcf.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	tokJSON = append([]byte(nil), f.SectionData(f.Section(mcf.SectionTokenizerJSON))...)
	tokCfg = append([]byte(nil), f.SectionData(f.Section(mcf.SectionTokenizerConfigJSON))...)
	if len(tokJSON) == 0 {
		return nil, nil, fmt.Errorf("no tokenizer.json section")
	}
	return tokJSON, tokCfg, nil
}

func dumpModel(path string) (modelEntry, []caseEntry, error) {
	tokJSON, tokCfg, err := readTokenizerSections(path)
	if err != nil {
		return modelEntry{}, nil, err
	}
	tok, err := tokenizer.LoadHFTokenizerBytes(tokJSON, tokCfg)
	if err != nil {
		return modelEntry{}, nil, err
	}

	name := filepath.Base(path)
	if i := len(name); i > 4 && name[i-4:] == ".mcf" {
		name = name[:len(name)-4]
	}
	entry := modelEntry{
		Model:  name,
		Path:   path,
		AddBOS: tok.AddBOS(),
		AddEOS: tok.AddEOS(),
		BOSID:  tok.BOSID(),
		EOSID:  tok.EOSID(),
	}

	cases := make([]caseEntry, 0, len(corpus))
	for _, c := range corpus {
		ce := caseEntry{Model: name, Name: c.name, Text: c.text}
		if !utf8.ValidString(c.text) {
			ce.TextBytes = hex.EncodeToString([]byte(c.text))
			ce.Text = ""
		}
		ids, err := tok.Encode(c.text)
		if err != nil {
			ce.Error = err.Error()
			cases = append(cases, ce)
			continue
		}
		ce.IDs = ids
		decoded, err := tok.Decode(ids)
		if err != nil {
			ce.Error = err.Error()
			cases = append(cases, ce)
			continue
		}
		ce.Decoded = decoded
		if !utf8.ValidString(decoded) {
			ce.DecodedBytes = hex.EncodeToString([]byte(decoded))
			ce.Decoded = ""
		}
		cases = append(cases, ce)
	}
	return entry, cases, nil
}

func inspectModels(dir string, paths []string) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	for _, path := range paths {
		tokJSON, tokCfg, err := readTokenizerSections(path)
		if err != nil {
			fmt.Printf("%s: %v\n", path, err)
			continue
		}
		base := filepath.Base(path)
		if err := os.WriteFile(filepath.Join(dir, base+".tokenizer.json"), tokJSON, 0o644); err != nil {
			return err
		}
		if len(tokCfg) > 0 {
			if err := os.WriteFile(filepath.Join(dir, base+".tokenizer_config.json"), tokCfg, 0o644); err != nil {
				return err
			}
		}
		fmt.Printf("%s: tokenizer %d bytes, config %d bytes\n", base, len(tokJSON), len(tokCfg))
	}
	return nil
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "tokenizer-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
