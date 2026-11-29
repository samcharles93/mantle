//go:build ignore

// Command model-fixtures dumps the HF config, detected architecture and load
// time RoPE tables of every valid MCF in a model directory.
//
// For each file it reads only the HF config JSON section, parses it with the
// public LoadHFConfigBytes function, detects the architecture, and records
// every exported HFConfig field, every ArchSpec and ArchNames field, and the
// RoPE inverse frequencies plus the tables produced by the backend instance's
// PrecomputeRoPETables method.
//
// Usage:
//
//	cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/model-fixtures \
//	    -out /work/apps/mantle/rust/model/fixtures
package main

import (
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strconv"
	"strings"

	"github.com/samcharles93/mantle/internal/backend/simd"
	"github.com/samcharles93/mantle/internal/mcfstore"
	"github.com/samcharles93/mantle/internal/model"
	"github.com/samcharles93/mantle/pkg/mcf"
)

func main() {
	modelsDir := flag.String("models", "/work/models/mcf", "directory containing .mcf files")
	outDir := flag.String("out", "/work/apps/mantle/rust/model/fixtures", "output fixture directory")
	flag.Parse()

	if err := run(*modelsDir, *outDir); err != nil {
		fmt.Fprintf(os.Stderr, "model-fixtures: %v\n", err)
		os.Exit(1)
	}
}

type report struct {
	ModelsDir string        `json:"models_dir"`
	Entries   []reportEntry `json:"entries"`
}

type reportEntry struct {
	File        string `json:"file"`
	Status      string `json:"status"`
	Arch        string `json:"arch,omitempty"`
	DetectError string `json:"detect_error,omitempty"`
	Reason      string `json:"reason,omitempty"`
	Fixture     string `json:"fixture,omitempty"`
}

type modelFixture struct {
	File         string                     `json:"file"`
	Status       string                     `json:"status"`
	Reason       string                     `json:"reason,omitempty"`
	DetectError  string                     `json:"detect_error,omitempty"`
	ConfigRawHex string                     `json:"config_raw_hex,omitempty"`
	Config       map[string]json.RawMessage `json:"config,omitempty"`
	Arch         string                     `json:"arch,omitempty"`
	Spec         *specFixture               `json:"spec,omitempty"`
	SpecError    string                     `json:"spec_error,omitempty"`
	RopeProfiles []ropeProfile              `json:"rope_profiles,omitempty"`
	RopeError    string                     `json:"rope_error,omitempty"`
}

type specFixture struct {
	Name                string                     `json:"name"`
	HasQKNorm           bool                       `json:"has_qk_norm"`
	UseLayerTypes       bool                       `json:"use_layer_types"`
	RopeLocalOnly       bool                       `json:"rope_local_only"`
	ZeroTailPartialRoPE bool                       `json:"zero_tail_partial_rope"`
	Names               map[string]json.RawMessage `json:"names"`
}

// syntheticFixture exercises scaling modes that no model in the corpus uses.
// The config is embedded as raw bytes so the port runs its own parser on it.
type syntheticFixture struct {
	Name                string      `json:"name"`
	ConfigRawHex        string      `json:"config_raw_hex"`
	LayerType           string      `json:"layer_type"`
	HeadDim             int         `json:"head_dim"`
	SpecName            string      `json:"spec_name"`
	ZeroTailPartialRoPE bool        `json:"zero_tail_partial_rope"`
	Profile             ropeProfile `json:"profile"`
}

type ropeProfile struct {
	LayerType     string     `json:"layer_type"`
	Base          float64    `json:"base"`
	InvFreqBits   []string   `json:"inv_freq_bits"`
	AttnScaleBits string     `json:"attn_scale_bits"`
	Positions     []int      `json:"positions"`
	CosBits       [][]string `json:"cos_bits"`
	SinBits       [][]string `json:"sin_bits"`
	FullMaxCtx    int        `json:"full_max_context"`
	FullCosBits   []string   `json:"full_cos_bits"`
	FullSinBits   []string   `json:"full_sin_bits"`
	Error         string     `json:"error,omitempty"`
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
	if err := os.WriteFile(filepath.Join(outDir, "report.json"), data, 0o644); err != nil {
		return err
	}

	synthetic, err := syntheticCases()
	if err != nil {
		return err
	}
	data, err = json.MarshalIndent(map[string]any{"cases": synthetic}, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(outDir, "synthetic_rope.json"), data, 0o644); err != nil {
		return err
	}

	specs, err := syntheticSpecCases()
	if err != nil {
		return err
	}
	data, err = json.MarshalIndent(map[string]any{"cases": specs}, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(outDir, "synthetic_specs.json"), data, 0o644); err != nil {
		return err
	}

	allFields, err := syntheticConfigCases()
	if err != nil {
		return err
	}
	data, err = json.MarshalIndent(map[string]any{"cases": allFields}, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	if err := os.WriteFile(filepath.Join(outDir, "synthetic_configs.json"), data, 0o644); err != nil {
		return err
	}
	for _, entry := range rep.Entries {
		fmt.Printf("%-40s %-14s %-14s %s\n", entry.File, entry.Status, entry.Arch, entry.Reason)
	}
	return nil
}

func processFile(path, name, outDir string) reportEntry {
	entry := reportEntry{File: name}
	fixture := modelFixture{File: name}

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
		fixture.Status = "open_error"
		fixture.Reason = err.Error()
		writeFixture(outDir, name, fixture, &entry)
		return entry
	}
	defer func() { _ = file.Close() }()

	configJSON := file.SectionData(mcf.SectionHFConfigJSON)
	if len(configJSON) == 0 {
		entry.Status = "config_error"
		entry.Reason = "missing HFConfigJSON section"
		fixture.Status = "config_error"
		fixture.Reason = entry.Reason
		writeFixture(outDir, name, fixture, &entry)
		return entry
	}
	fixture.ConfigRawHex = hex.EncodeToString(configJSON)

	cfg, err := model.LoadHFConfigBytes(configJSON)
	if err != nil {
		entry.Status = "config_error"
		entry.Reason = err.Error()
		fixture.Status = "config_error"
		fixture.Reason = entry.Reason
		writeFixture(outDir, name, fixture, &entry)
		return entry
	}

	spec, detectErr := model.DetectArch(cfg)

	// The config is dumped after detection so that the fields detection fills
	// in (embedding multiplier, Gemma 3 defaults, LFM3-Omni vision markers)
	// are part of the comparison.
	cfgJSON, err := dumpConfig(cfg)
	if err != nil {
		entry.Status = "config_error"
		entry.Reason = err.Error()
		fixture.Status = "config_error"
		fixture.Reason = entry.Reason
		writeFixture(outDir, name, fixture, &entry)
		return entry
	}
	fixture.Config = cfgJSON

	if detectErr != nil {
		entry.Status = "detect_error"
		entry.DetectError = classifyDetectError(detectErr)
		entry.Reason = detectErr.Error()
		fixture.Status = "detect_error"
		fixture.DetectError = entry.DetectError
		fixture.SpecError = detectErr.Error()
		writeFixture(outDir, name, fixture, &entry)
		return entry
	}

	entry.Status = "ok"
	entry.Arch = spec.Name
	fixture.Status = "ok"
	fixture.Arch = spec.Name
	specJSON, err := dumpSpec(spec)
	if err != nil {
		entry.Status = "spec_error"
		entry.Reason = err.Error()
		fixture.SpecError = err.Error()
		writeFixture(outDir, name, fixture, &entry)
		return entry
	}
	fixture.Spec = specJSON

	profiles, ropeErr := ropeProfiles(cfg, spec)
	if ropeErr != nil {
		fixture.RopeError = ropeErr.Error()
	}
	fixture.RopeProfiles = profiles

	writeFixture(outDir, name, fixture, &entry)
	return entry
}

func writeFixture(outDir, name string, fixture modelFixture, entry *reportEntry) {
	data, err := json.MarshalIndent(fixture, "", "  ")
	if err != nil {
		entry.Status = "encode_error"
		entry.Reason = err.Error()
		return
	}
	data = append(data, '\n')
	fixtureName := strings.TrimSuffix(name, ".mcf") + ".json"
	if err := os.WriteFile(filepath.Join(outDir, fixtureName), data, 0o644); err != nil {
		entry.Status = "write_error"
		entry.Reason = err.Error()
		return
	}
	entry.Fixture = fixtureName
}

func readMagic(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer func() { _ = f.Close() }()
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

// dumpConfig marshals every exported HFConfig field, keyed by its Go field
// name. Nested values keep their struct json tags, exactly as the standard
// JSON encoder would emit them.
func dumpConfig(cfg *model.HFConfig) (map[string]json.RawMessage, error) {
	v := reflect.ValueOf(cfg).Elem()
	t := v.Type()
	out := make(map[string]json.RawMessage, t.NumField())
	for i := range t.NumField() {
		field := t.Field(i)
		if field.PkgPath != "" {
			continue
		}
		data, err := json.Marshal(v.Field(i).Interface())
		if err != nil {
			return nil, fmt.Errorf("field %s: %w", field.Name, err)
		}
		out[field.Name] = data
	}
	return out, nil
}

// dumpSpec reflects over ArchSpec (no methods, only exported fields) and
// ArchNames, calling each naming function at fixed layer/expert slots.
func dumpSpec(spec *model.ArchSpec) (*specFixture, error) {
	names, err := dumpNames(spec.Names)
	if err != nil {
		return nil, err
	}
	return &specFixture{
		Name:                spec.Name,
		HasQKNorm:           spec.HasQKNorm,
		UseLayerTypes:       spec.UseLayerTypes,
		RopeLocalOnly:       spec.RopeLocalOnly,
		ZeroTailPartialRoPE: spec.ZeroTailPartialRoPE,
		Names:               names,
	}, nil
}

func dumpNames(names model.ArchNames) (map[string]json.RawMessage, error) {
	v := reflect.ValueOf(names)
	t := v.Type()
	out := make(map[string]json.RawMessage, t.NumField())
	for i := range t.NumField() {
		field := t.Field(i)
		fv := v.Field(i)
		switch fv.Kind() {
		case reflect.String:
			data, err := json.Marshal(fv.String())
			if err != nil {
				return nil, err
			}
			out[field.Name] = data
		case reflect.Func:
			if fv.IsNil() {
				out[field.Name] = json.RawMessage(`{"set":false}`)
				continue
			}
			value, err := callNameFunc(fv)
			if err != nil {
				return nil, fmt.Errorf("field %s: %w", field.Name, err)
			}
			data, err := json.Marshal(map[string]any{"set": true, "value": value})
			if err != nil {
				return nil, err
			}
			out[field.Name] = data
		default:
			return nil, fmt.Errorf("field %s: unsupported kind %s", field.Name, fv.Kind())
		}
	}
	return out, nil
}

func callNameFunc(fv reflect.Value) (any, error) {
	switch fv.Type().NumIn() {
	case 0:
		return callAndEncode(fv)
	case 1:
		result := make(map[string]any, 3)
		for _, layer := range []int{0, 1, 2} {
			value, err := callAndEncode(fv, reflect.ValueOf(layer))
			if err != nil {
				return nil, err
			}
			result[strconv.Itoa(layer)] = value
		}
		return result, nil
	case 2:
		result := make(map[string]any, 3)
		for _, pair := range [][2]int{{0, 0}, {1, 2}, {3, 4}} {
			value, err := callAndEncode(fv, reflect.ValueOf(pair[0]), reflect.ValueOf(pair[1]))
			if err != nil {
				return nil, err
			}
			result[fmt.Sprintf("%d,%d", pair[0], pair[1])] = value
		}
		return result, nil
	default:
		return nil, fmt.Errorf("unsupported arity %d", fv.Type().NumIn())
	}
}

func callAndEncode(fv reflect.Value, args ...reflect.Value) (any, error) {
	outs := fv.Call(args)
	if len(outs) != 1 {
		return nil, fmt.Errorf("unsupported return count %d", len(outs))
	}
	out := outs[0]
	switch out.Kind() {
	case reflect.String:
		return out.String(), nil
	case reflect.Slice:
		if out.IsNil() {
			return nil, nil
		}
		items := make([]string, out.Len())
		for i := range out.Len() {
			item := out.Index(i)
			if item.Kind() != reflect.String {
				return nil, fmt.Errorf("unsupported slice element %s", item.Kind())
			}
			items[i] = item.String()
		}
		return items, nil
	default:
		return nil, fmt.Errorf("unsupported return kind %s", out.Kind())
	}
}

// ---- RoPE tables ----

func ropeProfiles(cfg *model.HFConfig, spec *model.ArchSpec) ([]ropeProfile, error) {
	headDim := cfg.HeadDim
	if headDim <= 0 && cfg.NumAttentionHeads > 0 && cfg.HiddenSize > 0 {
		headDim = cfg.HiddenSize / cfg.NumAttentionHeads
	}
	if headDim <= 0 {
		return nil, fmt.Errorf("head_dim unavailable")
	}

	typeSet := map[string]bool{"full_attention": true}
	for name := range cfg.RopeParametersByType {
		typeSet[name] = true
	}
	for _, layerType := range cfg.LayerTypes {
		if layerType == "sliding_attention" {
			typeSet[layerType] = true
		}
	}
	layerTypes := make([]string, 0, len(typeSet))
	for name := range typeSet {
		layerTypes = append(layerTypes, name)
	}
	sort.Strings(layerTypes)

	profiles := make([]ropeProfile, 0, len(layerTypes))
	for _, layerType := range layerTypes {
		profiles = append(profiles, buildRopeProfile(cfg, spec, layerType, headDim))
	}
	return profiles, nil
}

func buildRopeProfile(cfg *model.HFConfig, spec *model.ArchSpec, layerType string, headDim int) ropeProfile {
	profile := ropeProfile{LayerType: layerType}
	profile.Base = ropeBaseForLayerType(cfg, layerType)

	var invFreq []float64
	var attnScale float32
	var err error
	if spec.ZeroTailPartialRoPE {
		invFreq, attnScale, err = model.LayerZeroTailRoPEForConfig(cfg, layerType, headDim)
	} else {
		invFreq, attnScale, err = model.LayerRoPEForConfig(cfg, layerType, headDim)
	}
	if err != nil {
		profile.Error = err.Error()
		return profile
	}
	profile.AttnScaleBits = f32Hex(attnScale)
	profile.InvFreqBits = make([]string, len(invFreq))
	for i, value := range invFreq {
		profile.InvFreqBits[i] = f64Hex(value)
	}

	positions := ropePositions(cfg.MaxPosition)
	profile.Positions = positions
	maxPosition := 0
	for _, position := range positions {
		maxPosition = max(maxPosition, position)
	}

	if len(invFreq) > 0 {
		inst := &simd.Instance{
			RopeInvFreq:   invFreq,
			RopeAttnScale: attnScale,
			MaxContext:    maxPosition + 1,
		}
		inst.PrecomputeRoPETables()
		half := len(invFreq)
		profile.CosBits = make([][]string, len(positions))
		profile.SinBits = make([][]string, len(positions))
		for row, position := range positions {
			cosRow := inst.RopeCosTable[position*half : (position+1)*half]
			sinRow := inst.RopeSinTable[position*half : (position+1)*half]
			profile.CosBits[row] = f32SliceHex(cosRow)
			profile.SinBits[row] = f32SliceHex(sinRow)
		}

		full := &simd.Instance{
			RopeInvFreq:   invFreq,
			RopeAttnScale: attnScale,
			MaxContext:    fullTableContext,
		}
		full.PrecomputeRoPETables()
		profile.FullMaxCtx = fullTableContext
		profile.FullCosBits = f32SliceHex(full.RopeCosTable)
		profile.FullSinBits = f32SliceHex(full.RopeSinTable)
	}
	return profile
}

const fullTableContext = 8

func ropeBaseForLayerType(cfg *model.HFConfig, layerType string) float64 {
	rp := cfg.RopeParameters
	if len(cfg.RopeParametersByType) > 0 {
		if candidate, ok := cfg.RopeParametersByType[layerType]; ok && candidate != nil {
			rp = candidate
		}
	}
	base := cfg.RopeTheta
	if rp != nil && rp.RopeTheta > 0 {
		base = rp.RopeTheta
	}
	if base <= 0 {
		base = 10000
	}
	return base
}

func ropePositions(maxPosition int) []int {
	long := 32768
	if maxPosition > 0 && long > maxPosition-1 {
		long = maxPosition - 1
	}
	if long < 0 {
		long = 0
	}
	candidates := []int{0, 1, 7, 1024, long}
	seen := make(map[int]bool, len(candidates))
	out := make([]int, 0, len(candidates))
	for _, position := range candidates {
		if seen[position] {
			continue
		}
		seen[position] = true
		out = append(out, position)
	}
	return out
}

// syntheticCases feeds fixed configs through the same parse, detection and
// table path as the models, covering the rope scaling modes and partial
// rotation shapes that the corpus does not contain.
func syntheticCases() ([]syntheticFixture, error) {
	lfm3Keyed := map[string]any{
		"model_type": "lfm3", "hidden_size": 2048, "num_attention_heads": 16, "head_dim": 128,
		"max_position_embeddings": 8192,
		"rope_parameters": map[string]any{
			"full_attention":    map[string]any{"partial_rotary_factor": 0.5, "rope_theta": 1000000.0, "rope_type": "default"},
			"sliding_attention": map[string]any{"rope_theta": 10000.0, "rope_type": "default"},
		},
	}
	type syntheticInput struct {
		name      string
		config    map[string]any
		layerType string
	}
	inputs := []syntheticInput{
		{
			name: "linear_rope_scaling",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 8192, "rope_theta": 10000.0,
				"rope_scaling": map[string]any{"type": "linear", "factor": 4.0},
			},
			layerType: "full_attention",
		},
		{
			name: "default_type_with_factor",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 8192, "rope_theta": 10000.0,
				"rope_scaling": map[string]any{"rope_type": "default", "factor": 8.0},
			},
			layerType: "full_attention",
		},
		{
			name: "llama3_rope_scaling",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 8192, "rope_theta": 500000.0,
				"rope_scaling": map[string]any{
					"type": "llama3", "factor": 4.0,
					"original_max_position_embeddings": 4096,
					"low_freq_factor":                  1.0,
					"high_freq_factor":                 4.0,
				},
			},
			layerType: "full_attention",
		},
		{
			name: "llama3_clamped_band",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 8192, "rope_theta": 10000.0,
				"rope_scaling": map[string]any{
					"type": "llama3", "factor": 8.0,
					"original_max_position_embeddings": 2048,
					"low_freq_factor":                  2.0,
					"high_freq_factor":                 4.0,
				},
			},
			layerType: "full_attention",
		},
		{
			name: "yarn_rope_scaling",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 8192, "rope_theta": 10000.0,
				"rope_scaling": map[string]any{
					"type": "yarn", "factor": 16.0,
					"original_max_position_embeddings": 4096,
					"beta_fast":                        32.0,
					"beta_slow":                        1.0,
					"mscale":                           1.0,
					"mscale_all_dim":                   1.0,
				},
			},
			layerType: "full_attention",
		},
		{
			name: "yarn_no_truncate",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 16384, "rope_theta": 1000000.0,
				"rope_scaling": map[string]any{
					"type": "yarn", "factor": 32.0,
					"original_max_position_embeddings": 4096,
					"beta_fast":                        8.0,
					"beta_slow":                        0.5,
					"mscale":                           2.0,
					"mscale_all_dim":                   2.0,
					"attention_factor":                 1.5,
					"truncate":                         false,
				},
			},
			layerType: "full_attention",
		},
		{
			name: "proportional",
			config: map[string]any{
				"model_type": "gemma4", "hidden_size": 256, "num_attention_heads": 4,
				"head_dim": 64, "max_position_embeddings": 8192,
				"rope_parameters": map[string]any{
					"rope_type": "proportional", "rope_theta": 1000000.0,
					"partial_rotary_factor": 0.25,
				},
			},
			layerType: "full_attention",
		},
		{
			name: "per_layer_type_profiles",
			config: map[string]any{
				"model_type": "llama", "hidden_size": 128, "num_attention_heads": 4,
				"head_dim": 32, "max_position_embeddings": 8192, "rope_theta": 10000.0,
				"rope_parameters": map[string]any{
					"full_attention": map[string]any{
						"rope_type": "yarn", "factor": 4.0,
						"original_max_position_embeddings": 2048,
						"beta_fast":                        32.0,
						"beta_slow":                        1.0,
					},
					"sliding_attention": map[string]any{
						"rope_type": "linear", "factor": 2.0,
					},
				},
			},
			layerType: "full_attention",
		},
		{
			name:      "zero_tail_partial_rope",
			config:    lfm3Keyed,
			layerType: "full_attention",
		},
	}

	out := make([]syntheticFixture, 0, len(inputs))
	for _, input := range inputs {
		raw, err := json.Marshal(input.config)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		cfg, err := model.LoadHFConfigBytes(raw)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		spec, err := model.DetectArch(cfg)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		headDim := cfg.HeadDim
		if headDim <= 0 && cfg.NumAttentionHeads > 0 && cfg.HiddenSize > 0 {
			headDim = cfg.HiddenSize / cfg.NumAttentionHeads
		}
		profile := buildRopeProfile(cfg, spec, input.layerType, headDim)
		if profile.Error != "" {
			return nil, fmt.Errorf("%s: rope: %s", input.name, profile.Error)
		}
		out = append(out, syntheticFixture{
			Name:                input.name,
			ConfigRawHex:        hex.EncodeToString(raw),
			LayerType:           input.layerType,
			HeadDim:             headDim,
			SpecName:            spec.Name,
			ZeroTailPartialRoPE: spec.ZeroTailPartialRoPE,
			Profile:             profile,
		})
	}
	return out, nil
}

// syntheticSpecFixture covers architectures that no MCF in the corpus uses, so
// every ArchSpec and ArchNames table is compared.
type syntheticSpecFixture struct {
	Name         string       `json:"name"`
	ConfigRawHex string       `json:"config_raw_hex"`
	Arch         string       `json:"arch"`
	Spec         *specFixture `json:"spec"`
}

func syntheticSpecCases() ([]syntheticSpecFixture, error) {
	inputs := []struct {
		name   string
		config map[string]any
	}{
		{name: "mistral", config: map[string]any{"model_type": "mistral", "hidden_size": 128}},
		{name: "smollm3", config: map[string]any{"model_type": "smollm3", "hidden_size": 128}},
		{name: "mistral3", config: map[string]any{"model_type": "mistral3", "hidden_size": 128}},
		{name: "granite", config: map[string]any{"model_type": "granite", "hidden_size": 128}},
		{name: "gemma", config: map[string]any{"model_type": "gemma", "hidden_size": 128}},
		{
			name: "gemma3_conditional",
			config: map[string]any{
				"model_type":    "gemma3",
				"architectures": []string{"Gemma3ForConditionalGeneration"},
				"hidden_size":   128,
			},
		},
		{
			name: "gemma3n",
			config: map[string]any{
				"model_type":    "gemma3n",
				"architectures": []string{"Gemma3nForConditionalGeneration"},
				"hidden_size":   128,
			},
		},
		{name: "afmoe", config: map[string]any{"model_type": "afmoe", "hidden_size": 128}},
	}

	out := make([]syntheticSpecFixture, 0, len(inputs))
	for _, input := range inputs {
		raw, err := json.Marshal(input.config)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		cfg, err := model.LoadHFConfigBytes(raw)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		spec, err := model.DetectArch(cfg)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		dumped, err := dumpSpec(spec)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		out = append(out, syntheticSpecFixture{
			Name:         input.name,
			ConfigRawHex: hex.EncodeToString(raw),
			Arch:         spec.Name,
			Spec:         dumped,
		})
	}
	return out, nil
}

// syntheticConfigFixture proves every JSON tag and every text_config merge
// branch, including fields no model in the corpus sets.
type syntheticConfigFixture struct {
	Name         string                     `json:"name"`
	ConfigRawHex string                     `json:"config_raw_hex"`
	Config       map[string]json.RawMessage `json:"config"`
}

func syntheticConfigCases() ([]syntheticConfigFixture, error) {
	all, err := generatedConfigObject(reflect.TypeOf(model.HFConfig{}))
	if err != nil {
		return nil, err
	}
	top, err := json.Marshal(all)
	if err != nil {
		return nil, err
	}
	nested := map[string]any{
		"model_type":    "all_fields_text",
		"architectures": []string{"AllFieldsForCausalLM"},
		"text_config":   all,
	}
	merged, err := json.Marshal(nested)
	if err != nil {
		return nil, err
	}

	inputs := []struct {
		name string
		raw  []byte
	}{
		{name: "all_fields_top_level", raw: top},
		{name: "all_fields_in_text_config", raw: merged},
	}
	out := make([]syntheticConfigFixture, 0, len(inputs))
	for _, input := range inputs {
		cfg, err := model.LoadHFConfigBytes(input.raw)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		dumped, err := dumpConfig(cfg)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", input.name, err)
		}
		out = append(out, syntheticConfigFixture{
			Name:         input.name,
			ConfigRawHex: hex.EncodeToString(input.raw),
			Config:       dumped,
		})
	}
	return out, nil
}

var slidingWindowPatternType = reflect.TypeOf(model.SlidingWindowPatternConfig{})

// generatedConfigObject builds a JSON object with one distinctive value for
// every exported field of t, keyed by the field's json tag.
func generatedConfigObject(t reflect.Type) (map[string]any, error) {
	obj := make(map[string]any, t.NumField())
	for i := range t.NumField() {
		field := t.Field(i)
		if field.PkgPath != "" {
			continue
		}
		tag := strings.Split(field.Tag.Get("json"), ",")[0]
		if tag == "" || tag == "-" {
			continue
		}
		value, err := generatedValue(field.Type, tag, i)
		if err != nil {
			return nil, fmt.Errorf("field %s: %w", field.Name, err)
		}
		obj[tag] = value
	}
	return obj, nil
}

func generatedValue(t reflect.Type, tag string, seed int) (any, error) {
	switch t.Kind() {
	case reflect.String:
		return "value_" + tag, nil
	case reflect.Bool:
		return true, nil
	case reflect.Int:
		return 1000 + seed, nil
	case reflect.Float64:
		return 100.25 + float64(seed)*0.5, nil
	case reflect.Slice:
		switch t.Elem().Kind() {
		case reflect.String:
			return []string{"alpha", "beta"}, nil
		case reflect.Int:
			return []int{1, 2, 3}, nil
		case reflect.Float64:
			return []float64{0.125, 0.375}, nil
		case reflect.Bool:
			return []bool{true, false}, nil
		}
	case reflect.Struct:
		if t == slidingWindowPatternType {
			return 3, nil
		}
	case reflect.Pointer:
		switch t.Elem().Name() {
		case "ropeScaling":
			return ropeObject(false), nil
		case "ropeParams":
			return ropeObject(true), nil
		default:
			return generatedConfigObject(t.Elem())
		}
	}
	return nil, fmt.Errorf("unsupported type %s", t)
}

func ropeObject(withTheta bool) map[string]any {
	obj := map[string]any{
		"type":                             "yarn",
		"rope_type":                        "yarn",
		"factor":                           2.5,
		"original_max_position_embeddings": 4096,
		"partial_rotary_factor":            0.5,
		"low_freq_factor":                  1.5,
		"high_freq_factor":                 3.5,
		"attention_factor":                 1.25,
		"beta_fast":                        16.0,
		"beta_slow":                        2.0,
		"mscale":                           1.5,
		"mscale_all_dim":                   1.25,
		"truncate":                         true,
	}
	if withTheta {
		obj["rope_theta"] = 250000.0
		obj["llama_4_scaling_beta"] = 0.75
	}
	return obj
}

func f64Hex(value float64) string { return fmt.Sprintf("%016x", math.Float64bits(value)) }
func f32Hex(value float32) string { return fmt.Sprintf("%08x", math.Float32bits(value)) }

func f32SliceHex(values []float32) []string {
	out := make([]string, len(values))
	for i, value := range values {
		out[i] = f32Hex(value)
	}
	return out
}
