//go:build ignore

// Command graph-fixtures dumps deterministic JSON descriptions of the graph the
// Go reference builds for every valid MCF in a model directory.
//
// For each file it reads only the HF config JSON section, detects the
// architecture with the public Go entry point, reconstructs the graph-relevant
// part of the backend instance state from the config (the loader would otherwise read every
// weight tensor), and calls the public builder for the detected architecture.
//
// Usage:
//
//	cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/graph-fixtures \
//	    -out /work/apps/mantle/rust/graph/fixtures
package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/graph"
	"github.com/samcharles93/mantle/internal/graph/archs"
	"github.com/samcharles93/mantle/internal/mcfstore"
	"github.com/samcharles93/mantle/internal/model"
	"github.com/samcharles93/mantle/pkg/mcf"
)

func main() {
	modelsDir := flag.String("models", "/work/models/mcf", "directory containing .mcf files")
	outDir := flag.String("out", "/work/apps/mantle/rust/graph/fixtures", "output fixture directory")
	flag.Parse()

	if err := run(*modelsDir, *outDir); err != nil {
		fmt.Fprintf(os.Stderr, "graph-fixtures: %v\n", err)
		os.Exit(1)
	}
}

type graphDescription struct {
	File        string             `json:"file"`
	Arch        string             `json:"arch"`
	Builder     string             `json:"builder"`
	LayerCount  int                `json:"layer_count"`
	Config      configDescription  `json:"config"`
	MaxKVStride int                `json:"max_kv_stride"`
	Layers      []layerDescription `json:"layers"`
	Nodes       []nodeDescription  `json:"nodes"`
}

type configDescription struct {
	BlockCount          int              `json:"block_count"`
	EmbeddingLength     int              `json:"embedding_length"`
	FFNLength           int              `json:"ffn_length"`
	HeadCount           int              `json:"head_count"`
	HeadDim             int              `json:"head_dim"`
	RotaryDim           int              `json:"rotary_dim"`
	RMSEpsilon          float64          `json:"rms_epsilon"`
	RopeFreqBase        float64          `json:"rope_freq_base"`
	RopeFreqBaseLocal   float64          `json:"rope_freq_base_local"`
	RopeScaling         *ropeScalingDesc `json:"rope_scaling"`
	ContextLength       int              `json:"context_length"`
	VocabSize           int              `json:"vocab_size"`
	NumDenseLayers      int              `json:"num_dense_layers"`
	MoEIntermediateSize int              `json:"moe_intermediate_size"`
	NumExperts          int              `json:"num_experts"`
	NumExpertsPerTok    int              `json:"num_experts_per_tok"`
	NumSharedExperts    int              `json:"num_shared_experts"`
	RouteScale          float64          `json:"route_scale"`
	SlidingWindow       int              `json:"sliding_window"`
	AttnLogitSoftcap    float64          `json:"attn_logit_softcap"`
	FinalLogitSoftcap   float64          `json:"final_logit_softcap"`
	AttentionBias       bool             `json:"attention_bias"`
	HiddenAct           string           `json:"hidden_act"`
	LayerTypes          []string         `json:"layer_types"`
}

type ropeScalingDesc struct {
	Type            string  `json:"type"`
	Factor          float64 `json:"factor"`
	OrigMaxCtx      int     `json:"orig_max_ctx"`
	LowFactor       float64 `json:"low_factor"`
	HighFactor      float64 `json:"high_factor"`
	AttentionFactor float64 `json:"attention_factor"`
	BetaFast        float64 `json:"beta_fast"`
	BetaSlow        float64 `json:"beta_slow"`
	MScale          float64 `json:"mscale"`
	MScaleAllDim    float64 `json:"mscale_all_dim"`
	Truncate        bool    `json:"truncate"`
	HasTruncate     bool    `json:"has_truncate"`
}

type layerDescription struct {
	Index         int       `json:"index"`
	HeadKV        int       `json:"head_kv"`
	HeadDim       int       `json:"head_dim"`
	AttnWindow    int       `json:"attn_window"`
	AttnScale     float64   `json:"attn_scale"`
	IsRecurrent   bool      `json:"is_recurrent"`
	FFNActivation string    `json:"ffn_activation"`
	HasDeltaNet   bool      `json:"has_delta_net"`
	HasMoE        bool      `json:"has_moe"`
	RopeInvFreq   []float64 `json:"rope_inv_freq"`
}

type nodeDescription struct {
	Op     string `json:"op"`
	Branch string `json:"branch"`
	Name   string `json:"name"`
	Input  []int  `json:"input"`
	Output int    `json:"output"`
	Params any    `json:"params"`
}

type attentionParamsDesc struct {
	Kind             string    `json:"kind"`
	NHeadKV          int       `json:"nhead_kv"`
	HeadDim          int       `json:"head_dim"`
	KVStride         int       `json:"kv_stride"`
	SlidingWin       int       `json:"sliding_win"`
	LayerIndex       int       `json:"layer_index"`
	InvFreq          []float64 `json:"inv_freq"`
	AttnScale        float64   `json:"attn_scale"`
	AttnLogitSoftcap float64   `json:"attn_logit_softcap"`
}

type ffnParamsDesc struct {
	Kind       string `json:"kind"`
	Activation string `json:"activation"`
	HasBias    bool   `json:"has_bias"`
}

type moeParamsDesc struct {
	Kind         string `json:"kind"`
	TopK         int    `json:"top_k"`
	NumExperts   int    `json:"num_experts"`
	SharedExpert bool   `json:"shared_expert"`
}

type mambaParamsDesc struct {
	Kind string `json:"kind"`
}

type deltaParamsDesc struct {
	Kind string `json:"kind"`
}

type embedParamsDesc struct {
	Kind      string `json:"kind"`
	VocabSize int    `json:"vocab_size"`
	EmbDim    int    `json:"emb_dim"`
}

type outputParamsDesc struct {
	Kind    string  `json:"kind"`
	Softcap float64 `json:"softcap"`
}

type reportEntry struct {
	File        string `json:"file"`
	Status      string `json:"status"`
	Arch        string `json:"arch,omitempty"`
	Builder     string `json:"builder,omitempty"`
	Fixture     string `json:"fixture,omitempty"`
	DetectError string `json:"detect_error,omitempty"`
	Reason      string `json:"reason,omitempty"`
}

type report struct {
	ModelsDir string        `json:"models_dir"`
	Entries   []reportEntry `json:"entries"`
}

func run(modelsDir, outDir string) error {
	entries, err := os.ReadDir(modelsDir)
	if err != nil {
		return err
	}
	names := make([]string, 0, len(entries))
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".mcf") {
			continue
		}
		names = append(names, entry.Name())
	}
	sort.Strings(names)

	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}

	rep := report{ModelsDir: modelsDir}
	for _, name := range names {
		path := filepath.Join(modelsDir, name)
		entry := processFile(path, name, outDir)
		rep.Entries = append(rep.Entries, entry)
	}

	data, err := json.MarshalIndent(rep, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	return os.WriteFile(filepath.Join(outDir, "report.json"), data, 0o644)
}

func processFile(path, name, outDir string) reportEntry {
	entry := reportEntry{File: name}

	magic, err := readMagic(path)
	if err != nil {
		entry.Status = "open_error"
		entry.Reason = err.Error()
		return entry
	}
	if magic != "MCF\x00" {
		entry.Status = "invalid_magic"
		entry.Reason = fmt.Sprintf("magic %q", magic)
		return entry
	}

	file, err := mcfstore.Open(path)
	if err != nil {
		entry.Status = "open_error"
		entry.Reason = err.Error()
		return entry
	}
	defer file.Close()

	configJSON := file.SectionData(mcf.SectionHFConfigJSON)
	if len(configJSON) == 0 {
		entry.Status = "config_error"
		entry.Reason = "missing HFConfigJSON section"
		return entry
	}

	cfg, err := model.LoadHFConfigBytes(configJSON)
	if err != nil {
		entry.Status = "config_error"
		entry.Reason = err.Error()
		return entry
	}
	spec, err := model.DetectArch(cfg)
	if err != nil {
		entry.Status = "detect_error"
		entry.DetectError = classifyDetectError(err)
		entry.Reason = err.Error()
		return entry
	}
	entry.Arch = spec.Name

	builderName, build := builderFor(spec.Name)
	if build == nil {
		entry.Status = "skipped"
		entry.Reason = fmt.Sprintf("no graph builder for architecture %q", spec.Name)
		return entry
	}
	entry.Builder = builderName

	inst, err := deriveInstance(cfg, spec)
	if err != nil {
		entry.Status = "derive_error"
		entry.Reason = err.Error()
		return entry
	}

	g, err := build(&inst.Config.Config, inst)
	if err != nil {
		entry.Status = "build_error"
		entry.Reason = err.Error()
		return entry
	}
	if err := g.Validate(); err != nil {
		entry.Status = "validate_error"
		entry.Reason = err.Error()
		return entry
	}

	desc := describe(name, spec.Name, builderName, &inst.Config.Config, inst, g)
	data, err := json.MarshalIndent(desc, "", "  ")
	if err != nil {
		entry.Status = "encode_error"
		entry.Reason = err.Error()
		return entry
	}
	data = append(data, '\n')
	fixtureName := strings.TrimSuffix(name, ".mcf") + ".json"
	if err := os.WriteFile(filepath.Join(outDir, fixtureName), data, 0o644); err != nil {
		entry.Status = "write_error"
		entry.Reason = err.Error()
		return entry
	}
	entry.Status = "built"
	entry.Fixture = fixtureName
	return entry
}

func readMagic(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	var magic [4]byte
	if _, err := f.Read(magic[:]); err != nil {
		return "", err
	}
	return string(magic[:]), nil
}

func classifyDetectError(err error) string {
	msg := err.Error()
	switch {
	case strings.Contains(msg, "DSpark"):
		return "dspark"
	case strings.Contains(msg, "moe models are not supported"):
		return "moe_unsupported"
	case strings.Contains(msg, "unsupported model_type"):
		return "unsupported"
	default:
		return "other"
	}
}

func builderFor(arch string) (string, func(*core.Config, *core.Instance) (*graph.Graph, error)) {
	switch arch {
	case "llama":
		return "llama", (&archs.LlamaBuilder{}).BuildGraph
	case "qwen2", "qwen3":
		return "qwen3", (&archs.Qwen3Builder{}).BuildGraph
	case "mistral":
		return "mistral", (&archs.MistralBuilder{}).BuildGraph
	case "mamba":
		return "mamba", (&archs.MambaBuilder{}).BuildGraph
	case "deltanet":
		return "deltanet", (&archs.DeltaNetBuilder{}).BuildGraph
	default:
		return "", nil
	}
}

// ---- graph-relevant subset of simd's loader derivation ----

type layerLoadConfig struct {
	AttnType       string
	AttnWindow     int
	HeadKV         int
	HeadDim        int
	AttnScale      float32
	ValueFromKey   bool
	ApplyVNorm     bool
	SharedKVSource int
	StoreFullKV    bool
	RopeInvFreq    []float64
	RopeAttnScale  float32
}

func blockCountForConfig(cfg *model.HFConfig, spec *model.ArchSpec) (int, error) {
	if spec.UseLayerTypes && len(cfg.LayerTypes) > 0 {
		return len(cfg.LayerTypes), nil
	}
	if cfg.NumHiddenLayers > 0 {
		return cfg.NumHiddenLayers, nil
	}
	if len(cfg.FeedForwardLength) > 0 {
		return len(cfg.FeedForwardLength), nil
	}
	if len(cfg.LayerTypes) > 0 {
		return len(cfg.LayerTypes), nil
	}
	return 0, errors.New("could not determine layer count from config")
}

func rmsEpsilonForConfig(cfg *model.HFConfig) float64 {
	if cfg.RMSNormEps != 0 {
		return cfg.RMSNormEps
	}
	if cfg.LayerNormEps != 0 {
		return cfg.LayerNormEps
	}
	return cfg.NormEps
}

func deriveLayerTypes(cfg *model.HFConfig, blockCount int) []string {
	if len(cfg.LayerTypes) == blockCount {
		out := make([]string, blockCount)
		copy(out, cfg.LayerTypes)
		return out
	}
	if len(cfg.SlidingWindowPattern.Pattern) == blockCount && cfg.SlidingWindow > 0 {
		out := make([]string, blockCount)
		for i := range cfg.SlidingWindowPattern.Pattern {
			if cfg.SlidingWindowPattern.Pattern[i] {
				out[i] = "sliding_attention"
			} else {
				out[i] = "full_attention"
			}
		}
		return out
	}
	if cfg.GlobalAttnEveryN > 0 && cfg.SlidingWindow > 0 {
		out := make([]string, blockCount)
		for i := range blockCount {
			if (i+1)%cfg.GlobalAttnEveryN == 0 {
				out[i] = "full_attention"
			} else {
				out[i] = "sliding_attention"
			}
		}
		return out
	}
	return nil
}

func isNonAttentionLayerType(layerType string) bool {
	switch strings.ToLower(strings.TrimSpace(layerType)) {
	case "", "attention", "full_attention", "sliding_attention":
		return false
	case "linear_attention", "conv":
		return true
	default:
		normalized := strings.ToLower(strings.TrimSpace(layerType))
		return strings.Contains(normalized, "linear") || strings.Contains(normalized, "conv")
	}
}

func usesGemmaAttentionFeatures(spec *model.ArchSpec) bool {
	return spec.Name == "gemma4" || spec.Name == "gemma3n_text"
}

func applyGemmaAttentionConfig(lc *layerLoadConfig, cfg *model.HFConfig, spec *model.ArchSpec) error {
	if !usesGemmaAttentionFeatures(spec) {
		return nil
	}
	lc.ApplyVNorm = true
	lc.AttnScale = 1
	if spec.Name == "gemma4" && lc.AttnType == "full_attention" && cfg.GlobalHeadDim > 0 {
		lc.HeadDim = cfg.GlobalHeadDim
	}
	if spec.Name == "gemma4" && lc.AttnType == "full_attention" && cfg.AttentionKEqualV {
		lc.ValueFromKey = true
		if cfg.NumGlobalKeyValueHeads > 0 {
			lc.HeadKV = cfg.NumGlobalKeyValueHeads
		}
	}
	invFreq, attnScale, err := model.LayerRoPEForConfig(cfg, lc.AttnType, lc.HeadDim)
	if err != nil {
		return err
	}
	lc.RopeInvFreq = invFreq
	lc.RopeAttnScale = attnScale
	return nil
}

func applyGemmaSharedKVConfig(out []layerLoadConfig, layerTypes []string, cfg *model.HFConfig, spec *model.ArchSpec) error {
	if !usesGemmaAttentionFeatures(spec) || cfg.NumKVSharedLayers <= 0 || len(layerTypes) != len(out) {
		return nil
	}
	firstShared := len(out) - cfg.NumKVSharedLayers
	if firstShared <= 0 {
		return nil
	}
	prevLayers := layerTypes[:firstShared]
	for i := range prevLayers {
		if i == lastIndexOfLayerType(prevLayers, prevLayers[i]) {
			out[i].StoreFullKV = true
		}
	}
	for i := firstShared; i < len(out); i++ {
		layerType := layerTypes[i]
		for j := firstShared - 1; j >= 0; j-- {
			if prevLayers[j] == layerType {
				out[i].SharedKVSource = j
				break
			}
		}
		if out[i].SharedKVSource < 0 {
			return fmt.Errorf("layer %d: no shared kv source for type %q", i, layerType)
		}
	}
	return nil
}

func lastIndexOfLayerType(layerTypes []string, want string) int {
	for i := len(layerTypes) - 1; i >= 0; i-- {
		if layerTypes[i] == want {
			return i
		}
	}
	return -1
}

func buildLayerLoadConfigs(cfg *model.HFConfig, spec *model.ArchSpec, blockCount, defaultHeadDim int) ([]layerLoadConfig, []string, error) {
	layerTypes := deriveLayerTypes(cfg, blockCount)
	headCount := cfg.NumAttentionHeads
	if headCount <= 0 {
		return nil, nil, errors.New("num_attention_heads must be set")
	}
	defaultKVHeads := cfg.NumKeyValueHeads
	if defaultKVHeads <= 0 {
		defaultKVHeads = headCount
	}

	out := make([]layerLoadConfig, blockCount)
	for i := range blockCount {
		lc := layerLoadConfig{
			AttnType:       "full_attention",
			HeadKV:         defaultKVHeads,
			HeadDim:        defaultHeadDim,
			AttnScale:      float32(1.0 / math.Sqrt(float64(defaultHeadDim))),
			SharedKVSource: -1,
		}
		if len(layerTypes) == blockCount && layerTypes[i] != "" {
			lc.AttnType = layerTypes[i]
		}
		if lc.AttnType == "sliding_attention" && cfg.SlidingWindow > 0 {
			lc.AttnWindow = cfg.SlidingWindow
		}
		if cfg.AttentionMultiplier != 0 {
			lc.AttnScale = float32(cfg.AttentionMultiplier)
		}
		if spec.UseLayerTypes && isNonAttentionLayerType(lc.AttnType) {
			lc.HeadKV = 0
			lc.AttnScale = 0
			out[i] = lc
			continue
		}
		if err := applyGemmaAttentionConfig(&lc, cfg, spec); err != nil {
			return nil, nil, err
		}
		if spec.ZeroTailPartialRoPE {
			invFreq, attnScale, err := model.LayerZeroTailRoPEForConfig(cfg, lc.AttnType, lc.HeadDim)
			if err != nil {
				return nil, nil, err
			}
			lc.RopeInvFreq, lc.RopeAttnScale = invFreq, attnScale
		}
		out[i] = lc
	}
	if err := applyGemmaSharedKVConfig(out, layerTypes, cfg, spec); err != nil {
		return nil, nil, err
	}
	return out, layerTypes, nil
}

func deriveInstance(cfg *model.HFConfig, spec *model.ArchSpec) (*core.Instance, error) {
	blockCount, err := blockCountForConfig(cfg, spec)
	if err != nil {
		return nil, err
	}
	if cfg.NumAttentionHeads <= 0 {
		return nil, errors.New("num_attention_heads must be set (tensor-shape inference unavailable)")
	}
	if cfg.HiddenSize <= 0 {
		return nil, errors.New("hidden_size must be set")
	}
	if cfg.MaxPosition <= 0 {
		return nil, errors.New("max_position_embeddings must be set")
	}
	if cfg.VocabSize <= 0 {
		return nil, errors.New("vocab_size must be set (tensor-shape inference unavailable)")
	}

	headCount := cfg.NumAttentionHeads
	headDim := cfg.HeadDim
	if headDim <= 0 {
		if cfg.HiddenSize%headCount != 0 {
			return nil, errors.New("hidden_size must be divisible by num_attention_heads when head_dim is unset")
		}
		headDim = cfg.HiddenSize / headCount
	}
	if headDim <= 0 {
		return nil, fmt.Errorf("invalid head_dim %d", headDim)
	}

	layerCfgs, layerTypes, err := buildLayerLoadConfigs(cfg, spec, blockCount, headDim)
	if err != nil {
		return nil, err
	}

	headKVArr := make([]int, blockCount)
	maxHeadDim := headDim
	maxKVStride := 0
	maxRotaryDim := 0
	for i, lc := range layerCfgs {
		headKVArr[i] = lc.HeadKV
		maxHeadDim = max(maxHeadDim, lc.HeadDim)
		maxKVStride = max(maxKVStride, lc.HeadKV*lc.HeadDim)
		maxRotaryDim = max(maxRotaryDim, len(lc.RopeInvFreq)*2)
	}

	ffnLength := int(cfg.IntermediateSize)
	for _, n := range cfg.FeedForwardLength {
		ffnLength = max(ffnLength, n)
	}
	if ffnLength <= 0 {
		return nil, errors.New("intermediate_size missing (tensor-shape inference unavailable)")
	}
	if cfg.MoEIntermediateSize > 0 {
		numShared := cfg.NumSharedExperts
		if numShared <= 0 {
			numShared = 1
		}
		ffnLength = max(ffnLength, cfg.MoEIntermediateSize*numShared)
		ffnLength = max(ffnLength, cfg.MoEIntermediateSize)
	}

	rmsEps := rmsEpsilonForConfig(cfg)
	if rmsEps == 0 {
		return nil, errors.New("norm epsilon missing in config")
	}

	ropeBase := cfg.RopeTheta
	if ropeBase == 0 && cfg.RopeParameters != nil && cfg.RopeParameters.RopeTheta > 0 {
		ropeBase = cfg.RopeParameters.RopeTheta
	}
	if ropeBase == 0 {
		ropeBase = 10000
	}
	ropeLocalBase := cfg.RopeLocalBaseFreq
	if ropeLocalBase == 0 {
		ropeLocalBase = ropeBase
	}
	ropeScaling := model.RopeScalingForConfig(cfg)
	rotaryDim := max(maxRotaryDim, model.RotaryDimForConfig(cfg))
	routeScale := cfg.RouteScale
	if routeScale == 0 {
		routeScale = 1
	}
	numDenseLayers := min(max(cfg.NumDenseLayers, 0), blockCount)

	modelCfg := &core.ModelConfig{
		Arch: spec.Name,
		Config: core.Config{
			BlockCount:          blockCount,
			EmbeddingLength:     cfg.HiddenSize,
			FFNLength:           ffnLength,
			HeadCount:           headCount,
			HeadDim:             maxHeadDim,
			RotaryDim:           rotaryDim,
			HeadCountKV:         headKVArr,
			RMSEpsilon:          rmsEps,
			RopeFreqBase:        ropeBase,
			RopeFreqBaseLocal:   ropeLocalBase,
			RopeScaling:         ropeScaling,
			ContextLength:       cfg.MaxPosition,
			VocabSize:           cfg.VocabSize,
			NumDenseLayers:      numDenseLayers,
			MoEIntermediateSize: cfg.MoEIntermediateSize,
			NumExperts:          cfg.NumExperts,
			NumExpertsPerTok:    cfg.NumExpertsPerTok,
			NumSharedExperts:    cfg.NumSharedExperts,
			RouteScale:          routeScale,
			SlidingWindow:       cfg.SlidingWindow,
			LayerTypes:          layerTypes,
			AttentionBias:       cfg.AttentionBias,
			AttnLogitSoftcap:    float32(cfg.AttnLogitSoftcapping),
			FinalLogitSoftcap:   float32(cfg.FinalLogitSoftcapping),
			HiddenAct:           cfg.HiddenActivation,
		},
	}

	layers := make([]core.Layer, blockCount)
	for i := range blockCount {
		layer := &layers[i]
		layer.HeadKV = layerCfgs[i].HeadKV
		layer.HeadDim = layerCfgs[i].HeadDim
		layer.KVHeadDim = layerCfgs[i].HeadDim
		layer.AttnScale = layerCfgs[i].AttnScale
		layer.ValueFromKey = layerCfgs[i].ValueFromKey
		layer.ApplyVNorm = layerCfgs[i].ApplyVNorm
		layer.SharedKVSource = layerCfgs[i].SharedKVSource
		layer.StoreFullKV = layerCfgs[i].StoreFullKV
		layer.RopeInvFreq = layerCfgs[i].RopeInvFreq
		layer.RopeAttnScale = layerCfgs[i].RopeAttnScale
		layer.LayerScale = 1
		layer.FFNActivation = cfg.HiddenActivation
		layer.IsRecurrent = layer.HeadKV == 0
		layer.AttnType = layerCfgs[i].AttnType
		layer.AttnWindow = layerCfgs[i].AttnWindow
		if layer.IsRecurrent && spec.Names.DeltaQKVProj != nil {
			layer.DeltaNet = &core.DeltaNetLayer{}
		}
		if spec.Name == "afmoe" && cfg.NumExperts > 0 && i >= numDenseLayers {
			layer.MoE = &core.MoELayer{}
		}
	}

	return &core.Instance{
		Config:      modelCfg,
		Layers:      layers,
		MaxKVStride: maxKVStride,
	}, nil
}

// ---- description ----

func describe(file, arch, builder string, cfg *core.Config, inst *core.Instance, g *graph.Graph) graphDescription {
	desc := graphDescription{
		File:        file,
		Arch:        arch,
		Builder:     builder,
		LayerCount:  cfg.BlockCount,
		Config:      describeConfig(cfg),
		MaxKVStride: inst.MaxKVStride,
		Layers:      make([]layerDescription, 0, len(inst.Layers)),
		Nodes:       make([]nodeDescription, 0, len(g.Nodes)),
	}
	for i, layer := range inst.Layers {
		desc.Layers = append(desc.Layers, layerDescription{
			Index:         i,
			HeadKV:        layer.HeadKV,
			HeadDim:       layer.HeadDim,
			AttnWindow:    layer.AttnWindow,
			AttnScale:     float64(layer.AttnScale),
			IsRecurrent:   layer.IsRecurrent,
			FFNActivation: layer.FFNActivation,
			HasDeltaNet:   layer.DeltaNet != nil,
			HasMoE:        layer.MoE != nil,
			RopeInvFreq:   nonNil(layer.RopeInvFreq),
		})
	}
	for _, node := range g.Nodes {
		input := make([]int, len(node.Input))
		for i, id := range node.Input {
			input[i] = int(id)
		}
		desc.Nodes = append(desc.Nodes, nodeDescription{
			Op:     node.Op.String(),
			Branch: node.Branch.String(),
			Name:   node.Name,
			Input:  input,
			Output: int(node.Output),
			Params: describeParams(node.Params),
		})
	}
	return desc
}

func describeConfig(cfg *core.Config) configDescription {
	var scaling *ropeScalingDesc
	if cfg.RopeScaling != nil {
		scaling = &ropeScalingDesc{
			Type:            cfg.RopeScaling.Type,
			Factor:          cfg.RopeScaling.Factor,
			OrigMaxCtx:      cfg.RopeScaling.OrigMaxCtx,
			LowFactor:       cfg.RopeScaling.LowFactor,
			HighFactor:      cfg.RopeScaling.HighFactor,
			AttentionFactor: cfg.RopeScaling.AttentionFactor,
			BetaFast:        cfg.RopeScaling.BetaFast,
			BetaSlow:        cfg.RopeScaling.BetaSlow,
			MScale:          cfg.RopeScaling.MScale,
			MScaleAllDim:    cfg.RopeScaling.MScaleAllDim,
			Truncate:        cfg.RopeScaling.Truncate,
			HasTruncate:     cfg.RopeScaling.HasTruncate,
		}
	}
	return configDescription{
		BlockCount:          cfg.BlockCount,
		EmbeddingLength:     cfg.EmbeddingLength,
		FFNLength:           cfg.FFNLength,
		HeadCount:           cfg.HeadCount,
		HeadDim:             cfg.HeadDim,
		RotaryDim:           cfg.RotaryDim,
		RMSEpsilon:          cfg.RMSEpsilon,
		RopeFreqBase:        cfg.RopeFreqBase,
		RopeFreqBaseLocal:   cfg.RopeFreqBaseLocal,
		RopeScaling:         scaling,
		ContextLength:       cfg.ContextLength,
		VocabSize:           cfg.VocabSize,
		NumDenseLayers:      cfg.NumDenseLayers,
		MoEIntermediateSize: cfg.MoEIntermediateSize,
		NumExperts:          cfg.NumExperts,
		NumExpertsPerTok:    cfg.NumExpertsPerTok,
		NumSharedExperts:    cfg.NumSharedExperts,
		RouteScale:          cfg.RouteScale,
		SlidingWindow:       cfg.SlidingWindow,
		AttnLogitSoftcap:    float64(cfg.AttnLogitSoftcap),
		FinalLogitSoftcap:   float64(cfg.FinalLogitSoftcap),
		AttentionBias:       cfg.AttentionBias,
		HiddenAct:           cfg.HiddenAct,
		LayerTypes:          nonNil(cfg.LayerTypes),
	}
}

func describeParams(params graph.NodeParams) any {
	switch p := params.(type) {
	case graph.AttentionParams:
		return attentionParamsDesc{
			Kind:             "Attention",
			NHeadKV:          p.NHeadKV,
			HeadDim:          p.HeadDim,
			KVStride:         p.KVStride,
			SlidingWin:       p.SlidingWin,
			LayerIndex:       p.LayerIndex,
			InvFreq:          nonNil(p.InvFreq),
			AttnScale:        float64(p.AttnScale),
			AttnLogitSoftcap: float64(p.AttnLogitSoftcap),
		}
	case graph.FFNParams:
		return ffnParamsDesc{Kind: "FFN", Activation: p.Activation, HasBias: p.HasBias}
	case graph.MoEParams:
		return moeParamsDesc{Kind: "MoE", TopK: p.TopK, NumExperts: p.NumExperts, SharedExpert: p.SharedExpert}
	case graph.MambaParams:
		return mambaParamsDesc{Kind: "Mamba"}
	case graph.DeltaNetParams:
		return deltaParamsDesc{Kind: "DeltaNet"}
	case graph.EmbedParams:
		return embedParamsDesc{Kind: "Embed", VocabSize: p.VocabSize, EmbDim: p.EmbDim}
	case graph.OutputParams:
		return outputParamsDesc{Kind: "Output", Softcap: float64(p.Softcap)}
	default:
		return map[string]string{"kind": fmt.Sprintf("%T", params)}
	}
}

func nonNil[T any](s []T) []T {
	if s == nil {
		return []T{}
	}
	return s
}
