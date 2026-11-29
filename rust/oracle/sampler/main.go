//go:build ignore

// Command sampler-fixtures dumps deterministic sampler cases from the Go
// implementation for the Rust parity test.
//
// Run from the reference tree:
//
//	go run ./tools/sampler-fixtures -out /work/apps/mantle/rust/decoding/fixtures
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/samcharles93/mantle/internal/logits"
)

type cfgJSON struct {
	Seed          int64  `json:"seed"`
	Temperature   uint32 `json:"temperature"`
	TopK          int    `json:"top_k"`
	TopP          uint32 `json:"top_p"`
	MinP          uint32 `json:"min_p"`
	RepeatPenalty uint32 `json:"repeat_penalty"`
	RepeatLastN   int    `json:"repeat_last_n"`
}

type call struct {
	Logits   []uint32 `json:"logits"`
	Recent   []int    `json:"recent"`
	Exclude  []int    `json:"exclude"`
	Selected int      `json:"selected"`
	After    []uint32 `json:"after"`
}

type fixture struct {
	Name   string    `json:"name"`
	Config cfgJSON   `json:"config"`
	Draws  []float64 `json:"draws"`
	Calls  []call    `json:"calls"`
}

func bits(v float32) uint32 { return math.Float32bits(v) }

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/decoding/fixtures", "output directory")
	flag.Parse()
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("mkdir: %v", err)
	}

	configs := []struct {
		name string
		cfg  logits.SamplerConfig
	}{
		{"greedy_temp0", logits.SamplerConfig{Seed: 1, Temperature: 0}},
		{"greedy_topk1", logits.SamplerConfig{Seed: 7, Temperature: 1.0, TopK: 1, TopP: 1.0}},
		{"topk4_topp095", logits.SamplerConfig{Seed: 42, Temperature: 0.9, TopK: 4, TopP: 0.95}},
		{"topk20_topp095", logits.SamplerConfig{Seed: 42, Temperature: 0.7, TopK: 20, TopP: 0.95}},
		{"minp005", logits.SamplerConfig{Seed: 99, Temperature: 1.2, TopK: 40, TopP: 1.0, MinP: 0.05}},
		{"penalty_light", logits.SamplerConfig{Seed: 5, Temperature: 0.8, TopK: 10, TopP: 0.9, RepeatPenalty: 1.1, RepeatLastN: 8}},
		{"penalty_heavy_topp06", logits.SamplerConfig{Seed: 11, Temperature: 2.0, TopK: 5, TopP: 0.6, RepeatPenalty: 1.3, RepeatLastN: 4}},
		{"minp020_penalty", logits.SamplerConfig{Seed: 3, Temperature: 0.5, TopK: 100, TopP: 1.0, MinP: 0.2, RepeatPenalty: 1.05, RepeatLastN: 32}},
	}

	const vocab = 256
	const callsPerCase = 32
	cases := make([]fixture, 0, len(configs))

	for _, c := range configs {
		s := logits.NewSampler(c.cfg)

		// A separate generator with the same seed yields exactly the draws the
		// sampler consumes, one per non-greedy call.
		drawRng := rand.New(rand.NewSource(c.cfg.Seed))
		draws := make([]float64, callsPerCase)
		for i := range draws {
			draws[i] = drawRng.Float64()
		}

		state := uint64(c.cfg.Seed) + 1
		history := make([]int, 0, callsPerCase)
		calls := make([]call, 0, callsPerCase)
		for i := range callsPerCase {
			logs := make([]float32, vocab)
			for j := range logs {
				state = state*6364136223846793005 + 1442695040888963407
				v := float32(int64(state>>40)%2000-1000) / 100
				if j%7 == 0 {
					v = 1.25
				}
				logs[j] = v
			}
			start := max(len(history)-16, 0)
			recent := append([]int{}, history[start:]...)
			exclude := []int{}
			if i%5 == 4 {
				exclude = []int{0, 1}
			}
			before := append([]float32(nil), logs...)
			sel := s.Sample(logs, recent, exclude)

			entry := call{
				Logits:   make([]uint32, len(before)),
				Recent:   recent,
				Exclude:  exclude,
				Selected: sel,
				After:    make([]uint32, len(logs)),
			}
			for k := range before {
				entry.Logits[k] = bits(before[k])
				entry.After[k] = bits(logs[k])
			}
			calls = append(calls, entry)
			history = append(history, sel)
		}

		cases = append(cases, fixture{
			Name: c.name,
			Config: cfgJSON{
				Seed:          c.cfg.Seed,
				Temperature:   bits(c.cfg.Temperature),
				TopK:          c.cfg.TopK,
				TopP:          bits(c.cfg.TopP),
				MinP:          bits(c.cfg.MinP),
				RepeatPenalty: bits(c.cfg.RepeatPenalty),
				RepeatLastN:   c.cfg.RepeatLastN,
			},
			Draws: draws,
			Calls: calls,
		})
		fmt.Printf("%-24s %d calls\n", c.name, callsPerCase)
	}

	data, err := json.Marshal(struct {
		Cases []fixture `json:"cases"`
	}{cases})
	if err != nil {
		fail("marshal: %v", err)
	}
	if err := os.WriteFile(filepath.Join(*out, "sampler_cases.json"), data, 0o644); err != nil {
		fail("write: %v", err)
	}
	fmt.Printf("wrote %d cases to %s\n", len(cases), *out)
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "sampler-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
