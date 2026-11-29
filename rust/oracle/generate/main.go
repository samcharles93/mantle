//go:build ignore

// Command generate-fixtures dumps generation-loop cases from the Go
// implementation, driven by a fake model, for the Rust parity test.
//
// Run from the reference tree:
//
//	go run ./tools/generate-fixtures -out /work/apps/mantle/rust/engine/fixtures
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"

	"github.com/samcharles93/mantle/internal/inference"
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

type runJSON struct {
	Tokens    []int  `json:"tokens"`
	Steps     int    `json:"steps"`
	Out       []int  `json:"out"`
	Generated int    `json:"generated"`
	Stream    string `json:"stream"`
	Resets    int    `json:"resets"`
}

type caseJSON struct {
	Name   string     `json:"name"`
	Seq    [][]uint32 `json:"seq"`
	Config cfgJSON    `json:"config"`
	Stop   []int      `json:"stop"`
	Vocab  int        `json:"vocab"` // 0 means the tokenizer exposes no Decoder()
	Draws  []float64  `json:"draws"`
	Runs   []runJSON  `json:"runs"`
}

type fakeModel struct {
	seq    [][]float32
	i      int
	resets int
}

func (f *fakeModel) ForwardToken(int) ([]float32, error) {
	if f.i >= len(f.seq) {
		return nil, fmt.Errorf("exhausted")
	}
	out := f.seq[f.i]
	f.i++
	return out, nil
}

func (f *fakeModel) Reset() {
	f.i = 0
	f.resets++
}

type fakeTok struct{}

func (t *fakeTok) Decode(ids []int) (string, error) { return fmt.Sprintf("<%d>", ids[0]), nil }

type fakeTokVocab struct{ vocab int }

func (t *fakeTokVocab) Decode(ids []int) (string, error) {
	return fmt.Sprintf("<%d>", ids[0]), nil
}
func (t *fakeTokVocab) Decoder() []string { return make([]string, t.vocab) }

func oneHot(picks []int) [][]uint32 {
	out := make([][]uint32, len(picks))
	for i, p := range picks {
		v := make([]float32, 8)
		v[p] = 10
		out[i] = bits(v)
	}
	return out
}

func pattern(n int) [][]uint32 {
	out := make([][]uint32, n)
	for i := range n {
		v := make([]float32, 8)
		for j := range v {
			v[j] = float32((i*3+j*5)%7) * 0.25
		}
		v[0] = 1
		out[i] = bits(v)
	}
	return out
}

func bits(v []float32) []uint32 {
	out := make([]uint32, len(v))
	for i, x := range v {
		out[i] = math.Float32bits(x)
	}
	return out
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/engine/fixtures", "output directory")
	flag.Parse()
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("mkdir: %v", err)
	}

	cases := []caseJSON{
		{Name: "greedy_stop", Seq: oneHot([]int{3, 5, 2, 7, 7, 7, 7, 7}), Config: greedyCfg(), Stop: []int{2},
			Runs: []runJSON{{Tokens: []int{0}, Steps: 10}}},
		{Name: "sampled_topk", Seq: pattern(24), Config: cfgSeed(42, 0.9, 4, 0.95), Stop: nil,
			Runs: []runJSON{{Tokens: []int{1, 2}, Steps: 5}}},
		{Name: "steps_zero", Seq: oneHot([]int{3, 4}), Config: greedyCfg(), Stop: nil,
			Runs: []runJSON{{Tokens: []int{0, 1}, Steps: 0}}},
		{Name: "steps_cap", Seq: oneHot([]int{3, 4, 5, 6, 7}), Config: greedyCfg(), Stop: nil,
			Runs: []runJSON{{Tokens: []int{0}, Steps: 3}}},
		{Name: "reuse_context", Seq: oneHot([]int{3, 4, 5, 6, 7, 7}), Config: greedyCfg(), Stop: nil,
			Runs: []runJSON{{Tokens: []int{0}, Steps: 1}, {Tokens: []int{0, 3, 1}, Steps: 1}}},
		{Name: "mismatch_reset", Seq: oneHot([]int{3, 4, 5, 6, 7, 7}), Config: greedyCfg(), Stop: nil,
			Runs: []runJSON{{Tokens: []int{0}, Steps: 1}, {Tokens: []int{9, 9}, Steps: 1}}},
		{Name: "stop_outside_vocab", Seq: oneHot([]int{3, 4, 5, 6, 7, 7}), Config: greedyCfg(), Stop: []int{100}, Vocab: 8,
			Runs: []runJSON{{Tokens: []int{0}, Steps: 4}}},
		{Name: "no_decoder_map_path", Seq: oneHot([]int{1, 1, 1, 1}), Config: greedyCfg(), Stop: []int{1}, Vocab: 0,
			Runs: []runJSON{{Tokens: []int{0}, Steps: 4}}},
		{Name: "streaming", Seq: oneHot([]int{3, 4, 5, 6, 7}), Config: greedyCfg(), Stop: []int{5},
			Runs: []runJSON{{Tokens: []int{0}, Steps: 10}}},
	}

	for ci := range cases {
		c := &cases[ci]
		if c.Stop == nil {
			c.Stop = []int{}
		}
		seq := make([][]float32, len(c.Seq))
		for i, row := range c.Seq {
			seq[i] = fromBits(row)
		}
		model := &fakeModel{seq: seq}
		cfgIn := logits.SamplerConfig{
			Seed:          c.Config.Seed,
			Temperature:   math.Float32frombits(c.Config.Temperature),
			TopK:          c.Config.TopK,
			TopP:          math.Float32frombits(c.Config.TopP),
			MinP:          math.Float32frombits(c.Config.MinP),
			RepeatPenalty: math.Float32frombits(c.Config.RepeatPenalty),
			RepeatLastN:   c.Config.RepeatLastN,
		}
		sampler := logits.NewSampler(cfgIn)
		var tok any
		if c.Vocab > 0 {
			tok = &fakeTokVocab{vocab: c.Vocab}
		} else {
			tok = &fakeTok{}
		}
		drawRng := rand.New(rand.NewSource(c.Config.Seed))
		c.Draws = make([]float64, 256)
		for i := range c.Draws {
			c.Draws[i] = drawRng.Float64()
		}

		g := &inference.Generator{Model: model, Sampler: sampler, Tokenizer: tok.(interface {
			Decode([]int) (string, error)
		}), StopTokens: c.Stop}

		for ri := range c.Runs {
			r := &c.Runs[ri]
			var stream string
			outTokens, stats, err := g.Run(r.Tokens, r.Steps, func(s string) { stream += s })
			if err != nil {
				fail("%s run %d: %v", c.Name, ri, err)
			}
			// Run returns a slice that aliases the generator's context; copy it so
			// later runs cannot overwrite this result.
			r.Out = append([]int(nil), outTokens...)
			r.Generated = stats.TokensGenerated
			r.Stream = stream
			r.Resets = model.resets
		}
		fmt.Printf("%-22s %d runs\n", c.Name, len(c.Runs))
	}

	data, err := json.Marshal(struct {
		Cases []caseJSON `json:"cases"`
	}{cases})
	if err != nil {
		fail("marshal: %v", err)
	}
	if err := os.WriteFile(filepath.Join(*out, "generate_cases.json"), data, 0o644); err != nil {
		fail("write: %v", err)
	}
	fmt.Printf("wrote %d cases to %s\n", len(cases), *out)
}

func fromBits(v []uint32) []float32 {
	out := make([]float32, len(v))
	for i, b := range v {
		out[i] = math.Float32frombits(b)
	}
	return out
}

func cfgSeed(seed int64, temp float32, topK int, topP float32) cfgJSON {
	return cfgJSON{
		Seed:        seed,
		Temperature: math.Float32bits(temp),
		TopK:        topK,
		TopP:        math.Float32bits(topP),
	}
}

// greedyCfg leaves every field zero, which NewSampler turns into greedy
// sampling with its defaults.
func greedyCfg() cfgJSON { return cfgJSON{} }

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "generate-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
