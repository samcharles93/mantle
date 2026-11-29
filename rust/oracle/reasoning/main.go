//go:build ignore

// Command reasoning-fixtures dumps deterministic splitter cases from the Go
// implementation for the Rust parity test.
//
// Run from the reference tree:
//
//	go run ./tools/reasoning-fixtures -out /work/apps/mantle/rust/decoding/fixtures
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/samcharles93/mantle/internal/reasoning"
)

type deltaJSON struct {
	Kind string `json:"kind"`
	Text string `json:"text"`
}

type step struct {
	Chunk  string      `json:"chunk"`
	Deltas []deltaJSON `json:"deltas"`
}

type fixture struct {
	Name      string      `json:"name"`
	BudgetSet bool        `json:"budget_set"`
	Budget    int         `json:"budget"`
	Steps     []step      `json:"steps"`
	Flush     []deltaJSON `json:"flush"`
	Content   string      `json:"content"`
	Reasoning string      `json:"reasoning"`
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/decoding/fixtures", "output directory")
	flag.Parse()
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("mkdir: %v", err)
	}

	inputs := []struct {
		name string
		text string
	}{
		{"plain", "plain text no tags"},
		{"single", "<think>reasoning</think>content"},
		{"open", "<think>open think"},
		{"multiple", "A<think>r1</think>B<think>r2</think>C"},
		{"mixed_open_closed", "<think>R1</think>X<think>R2"},
		{"surrounded", "before<think>mid</think>after"},
		{"uppercase", "<THINK>Reasoning</ThInK>Content"},
		{"nesting_literal", "<think>a<think>b</think>c"},
		{"partial_tag_end", "hello<th"},
		{"unicode", "héllo 世界 🎉<think>思考</think>ok"},
		{"combining", "é<think>ŕ</think>c"},
		{"emoji_tag_adjacent", "🎉<think>🎉</think>🎉"},
		{"long_reasoning", "<think>" + repeat("word ", 60) + "</think>done"},
	}

	budgets := []struct {
		name string
		set  bool
		val  int
	}{
		{"nobudget", false, 0},
		{"budget0", true, 0},
		{"budget5", true, 5},
		{"budgetneg", true, -1},
	}

	var cases []fixture
	for _, in := range inputs {
		for _, b := range budgets {
			for ci, chunks := range chunkings(in.text) {
				var s reasoning.Splitter
				if b.set {
					s.SetReasoningBudget(b.val)
				}
				f := fixture{
					Name:      fmt.Sprintf("%s/%s/chunk%d", in.name, b.name, ci),
					BudgetSet: b.set,
					Budget:    b.val,
				}
				for _, ch := range chunks {
					ds := s.Push(ch)
					f.Steps = append(f.Steps, step{Chunk: ch, Deltas: toJSON(ds)})
				}
				f.Flush = toJSON(s.Flush())
				res := s.Result()
				f.Content = res.Content
				f.Reasoning = res.Reasoning
				cases = append(cases, f)
			}
		}
	}

	data, err := json.Marshal(struct {
		Cases []fixture `json:"cases"`
	}{cases})
	if err != nil {
		fail("marshal: %v", err)
	}
	if err := os.WriteFile(filepath.Join(*out, "reasoning_cases.json"), data, 0o644); err != nil {
		fail("write: %v", err)
	}
	fmt.Printf("wrote %d cases to %s\n", len(cases), *out)
}

// chunkings returns deterministic ways to split text: whole, and every 1, 3 or
// 5 runes. Splits land on rune boundaries so every chunk is valid UTF-8, which
// is what the runtime hands the splitter after token decoding. Tags are still
// cut across chunks, which is the interesting case.
func chunkings(text string) [][]string {
	if text == "" {
		return [][]string{{}}
	}
	var out [][]string
	out = append(out, []string{text})
	out = append(out, splitEveryRunes(text, 1))
	out = append(out, splitEveryRunes(text, 3))
	out = append(out, splitEveryRunes(text, 5))
	return out
}

func splitEveryRunes(text string, n int) []string {
	runes := []rune(text)
	var chunks []string
	for i := 0; i < len(runes); i += n {
		end := min(i+n, len(runes))
		chunks = append(chunks, string(runes[i:end]))
	}
	return chunks
}

func toJSON(ds []reasoning.Delta) []deltaJSON {
	if len(ds) == 0 {
		return []deltaJSON{}
	}
	out := make([]deltaJSON, len(ds))
	for i, d := range ds {
		out[i] = deltaJSON{Kind: string(d.Kind), Text: d.Text}
	}
	return out
}

func repeat(s string, n int) string {
	out := ""
	for range n {
		out += s
	}
	return out
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "reasoning-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
