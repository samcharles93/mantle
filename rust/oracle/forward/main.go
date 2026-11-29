//go:build ignore

// Command forward-fixtures dumps the dense single-token forward of the Go
// reference for two BF16 models, so the Rust port can be checked per layer and
// on greedy continuation.
//
// It loads the model through the same loader the runtime uses, enables hidden
// taps for the embedding output and every decoder layer, forwards a fixed
// eight-token prompt one token at a time (`ForwardToken`, the path this unit
// ports), and writes:
//
//   - meta.json: model, prompt ids, tap layout, greedy continuation
//   - hidden.bin: token-major, then tap-slot-major, then Hidden floats
//   - logits.bin: token-major, Vocab floats per prompt token
//
// All floats are raw little-endian f32 bits.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Run
// from the reference tree:
//
//	GOEXPERIMENT=simd go run ./tools/forward-fixtures -out /work/apps/mantle/rust/engine/fixtures/forward
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/samcharles93/mantle/internal/backend/simd"
	"github.com/samcharles93/mantle/internal/mcfstore"
	"github.com/samcharles93/mantle/internal/model"
	"github.com/samcharles93/mantle/internal/tokenizer"
	"github.com/samcharles93/mantle/pkg/mcf"
)

var models = []string{
	"Qwen3-0.6B.mcf",
	"MiniCPM5-2B.mcf",
	"Qwen3-0.6B.k4.mcf",
	"MiniCPM5-2B.k4m.mcf",
}

const (
	promptText = "The quick brown fox jumps over the lazy dog."
	promptLen  = 8
	greedyLen  = 16
	commit     = "599c250"
)

type meta struct {
	Generator  string `json:"generator"`
	Commit     string `json:"commit"`
	Model      string `json:"model"`
	Arch       string `json:"arch"`
	Prompt     []int  `json:"prompt"`
	LayerCount int    `json:"layer_count"`
	TapLayers  []int  `json:"tap_layers"`
	Hidden     int    `json:"hidden"`
	Vocab      int    `json:"vocab"`
	Greedy     []int  `json:"greedy"`
	HiddenFile string `json:"hidden_file"`
	LogitsFile string `json:"logits_file"`
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/engine/fixtures/forward", "fixture output directory")
	modelsDir := flag.String("models", "/work/models/mcf", "model directory")
	flag.Parse()

	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("create output dir: %v", err)
	}
	for _, name := range models {
		t0 := time.Now()
		fx, hidden, logits, err := dump(*modelsDir, name)
		if err != nil {
			fail("%s: %v", name, err)
		}
		dir := filepath.Join(*out, strings.TrimSuffix(name, ".mcf"))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fail("%s: create dir: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(dir, fx.HiddenFile), hidden, 0o644); err != nil {
			fail("%s: write hidden: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(dir, fx.LogitsFile), logits, 0o644); err != nil {
			fail("%s: write logits: %v", name, err)
		}
		data, err := json.MarshalIndent(fx, "", "  ")
		if err != nil {
			fail("%s: marshal meta: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(dir, "meta.json"), data, 0o644); err != nil {
			fail("%s: write meta: %v", name, err)
		}
		fmt.Printf("%-24s %d layers, %d prompt tokens, %.1fs\n",
			name, fx.LayerCount, len(fx.Prompt), time.Since(t0).Seconds())
	}
}

func dump(modelsDir, name string) (meta, []byte, []byte, error) {
	var fx meta
	path := filepath.Join(modelsDir, name)
	mf, err := mcfstore.Open(path)
	if err != nil {
		return fx, nil, nil, fmt.Errorf("open: %w", err)
	}
	defer mf.Close()

	cfgBytes := mf.SectionData(mcf.SectionHFConfigJSON)
	if len(cfgBytes) == 0 {
		return fx, nil, nil, fmt.Errorf("missing HF config section")
	}
	cfg, err := model.LoadHFConfigBytes(cfgBytes)
	if err != nil {
		return fx, nil, nil, fmt.Errorf("parse config: %w", err)
	}
	layers := int(cfg.NumHiddenLayers)
	if layers <= 0 {
		return fx, nil, nil, fmt.Errorf("config has %d layers", layers)
	}
	taps := make([]int, 0, layers+1)
	taps = append(taps, -1)
	for i := range layers {
		taps = append(taps, i)
	}

	inst, err := simd.LoadModelMCF(mf, cfgBytes, 0, simd.LoadModelOptions{HiddenTapLayers: taps})
	if err != nil {
		return fx, nil, nil, fmt.Errorf("load: %w", err)
	}
	mc := inst.ModelConfig()
	if mc == nil {
		return fx, nil, nil, fmt.Errorf("no model config")
	}

	prompt, err := promptIDs(mf)
	if err != nil {
		return fx, nil, nil, err
	}

	hidden := int(cfg.HiddenSize)
	vocab := int(cfg.VocabSize)
	hiddenBuf := bytes.NewBuffer(make([]byte, 0, len(prompt)*len(taps)*hidden*4))
	logitsBuf := bytes.NewBuffer(make([]byte, 0, len(prompt)*vocab*4))

	var last []float32
	for _, tok := range prompt {
		logits, err := inst.ForwardToken(tok)
		if err != nil {
			return fx, nil, nil, fmt.Errorf("forward token %d: %w", tok, err)
		}
		last = append(last[:0], logits...)
		if err := binary.Write(logitsBuf, binary.LittleEndian, last); err != nil {
			return fx, nil, nil, fmt.Errorf("write logits: %w", err)
		}
		t := &inst.HiddenTaps
		if t.Rows != 1 {
			return fx, nil, nil, fmt.Errorf("hidden taps captured %d rows, want 1", t.Rows)
		}
		for slot := range t.Layers {
			off := slot * t.Capacity * t.Hidden
			row := t.Host[off : off+t.Hidden]
			if err := binary.Write(hiddenBuf, binary.LittleEndian, row); err != nil {
				return fx, nil, nil, fmt.Errorf("write hidden: %w", err)
			}
		}
	}

	greedy := make([]int, 0, greedyLen)
	cur := append([]float32(nil), last...)
	for range greedyLen {
		id := argmax(cur)
		greedy = append(greedy, id)
		logits, err := inst.ForwardToken(id)
		if err != nil {
			return fx, nil, nil, fmt.Errorf("greedy forward %d: %w", id, err)
		}
		cur = append(cur[:0], logits...)
	}

	fx = meta{
		Generator:  "tools/forward-fixtures",
		Commit:     commit,
		Model:      name,
		Arch:       mc.Arch,
		Prompt:     prompt,
		LayerCount: layers,
		TapLayers:  taps,
		Hidden:     hidden,
		Vocab:      vocab,
		Greedy:     greedy,
		HiddenFile: "hidden.bin",
		LogitsFile: "logits.bin",
	}
	return fx, hiddenBuf.Bytes(), logitsBuf.Bytes(), nil
}

func promptIDs(mf *mcfstore.File) ([]int, error) {
	tokJSON := mf.SectionData(mcf.SectionTokenizerJSON)
	tokCfg := mf.SectionData(mcf.SectionTokenizerConfigJSON)
	if len(tokJSON) == 0 {
		return nil, fmt.Errorf("missing tokenizer section")
	}
	tok, err := tokenizer.LoadHFTokenizerBytes(tokJSON, tokCfg)
	if err != nil {
		return nil, fmt.Errorf("load tokenizer: %w", err)
	}
	ids, err := tok.Encode(promptText)
	if err != nil {
		return nil, fmt.Errorf("encode prompt: %w", err)
	}
	if len(ids) < promptLen {
		return nil, fmt.Errorf("prompt encoded to %d tokens, want at least %d", len(ids), promptLen)
	}
	return ids[:promptLen], nil
}

func argmax(x []float32) int {
	bestI := 0
	bestV := x[0]
	for i := 1; i < len(x); i++ {
		if x[i] > bestV {
			bestV = x[i]
			bestI = i
		}
	}
	return bestI
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, format+"\n", args...)
	os.Exit(1)
}
