//go:build ignore

// Command lfm-fixtures dumps the hybrid (short-conv plus attention) forward of
// the Go reference for LFM2 and LFM3, together with the tensor the loader
// resolves for every layer.
//
// It loads each model through the same loader the runtime uses, enables hidden
// taps for the embedding output and every decoder layer, forwards a fixed
// eight-token prompt one token at a time (`ForwardToken`, the path this unit
// ports), and writes per model:
//
//   - meta.json: model, prompt ids, tap layout, greedy continuation
//   - hidden.bin: token-major, then tap-slot-major, then Hidden floats
//   - logits.bin: token-major, Vocab floats per prompt token
//   - loader.json: per-layer metadata and every resolved tensor (name, dtype,
//     rows, cols, stride), so the Rust loader can be checked name for name
//
// All floats are raw little-endian f32 bits.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Run
// from the reference tree:
//
//	GOEXPERIMENT=simd go run ./tools/lfm-fixtures -out /work/apps/mantle/rust/engine/fixtures/lfm
package main

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/backend/simd"
	"github.com/samcharles93/mantle/internal/mcfstore"
	"github.com/samcharles93/mantle/internal/model"
	"github.com/samcharles93/mantle/internal/tokenizer"
	"github.com/samcharles93/mantle/pkg/mcf"
)

var models = []string{
	"LFM3-1.7B.mcf",
	"LFM2.5-1.2B-Instruct.mcf",
	"LFM3-1.7B.k4.mcf",
	"LFM2.5-1.2B-Instruct.k4.mcf",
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
	LoaderFile string `json:"loader_file"`
}

// loaderFixture is the loader half: the per-layer metadata and every tensor the
// loader attached, in the order the Rust manifest emits them.
type loaderFixture struct {
	File           string         `json:"file"`
	Arch           string         `json:"arch"`
	LayerCount     int            `json:"layer_count"`
	HiddenSize     int            `json:"hidden_size"`
	HeadCount      int            `json:"head_count"`
	HeadDim        int            `json:"head_dim"`
	MaxHeadKV      int            `json:"max_head_kv"`
	MaxQDim        int            `json:"max_q_dim"`
	MaxKVStride    int            `json:"max_kv_stride"`
	VocabSize      int            `json:"vocab_size"`
	ReferenceCount int            `json:"reference_count"`
	Layers         []layerFixture `json:"layers"`
}

type layerFixture struct {
	Index       int         `json:"index"`
	IsRecurrent bool        `json:"is_recurrent"`
	HeadKV      int         `json:"head_kv"`
	HeadDim     int         `json:"head_dim"`
	AttnType    string      `json:"attn_type"`
	AttnWindow  int         `json:"attn_window"`
	KvStride    int         `json:"kv_stride"`
	CacheLen    int         `json:"cache_len"`
	Tensors     []tensorRef `json:"tensors"`
}

type tensorRef struct {
	Field  string `json:"field"`
	Name   string `json:"name"`
	DType  string `json:"dtype"`
	Rows   int    `json:"rows"`
	Cols   int    `json:"cols"`
	Stride int    `json:"stride"`
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/engine/fixtures/lfm", "fixture output directory")
	modelsDir := flag.String("models", "/work/models/mcf", "model directory")
	flag.Parse()

	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("create output dir: %v", err)
	}
	start := time.Now()
	for _, name := range models {
		t0 := time.Now()
		fx, hidden, logits, loader, err := dump(*modelsDir, name)
		if err != nil {
			fail("%s: %v", name, err)
		}
		dir := filepath.Join(*out, strings.TrimSuffix(name, ".mcf"))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fail("%s: create dir: %v", name, err)
		}
		write := func(file string, data []byte) {
			if err := os.WriteFile(filepath.Join(dir, file), data, 0o644); err != nil {
				fail("%s: write %s: %v", name, file, err)
			}
		}
		write(fx.HiddenFile, hidden)
		write(fx.LogitsFile, logits)
		loaderData, err := json.MarshalIndent(loader, "", "  ")
		if err != nil {
			fail("%s: marshal loader: %v", name, err)
		}
		write(fx.LoaderFile, append(loaderData, '\n'))
		metaData, err := json.MarshalIndent(fx, "", "  ")
		if err != nil {
			fail("%s: marshal meta: %v", name, err)
		}
		write("meta.json", append(metaData, '\n'))
		fmt.Printf("%-26s %-5s layers=%-3d refs=%-4d prompt=%d greedy=%d %.1fs\n",
			name, fx.Arch, fx.LayerCount, loader.ReferenceCount, len(fx.Prompt),
			len(fx.Greedy), time.Since(t0).Seconds())
	}
	fmt.Printf("wrote fixtures in %.1fs\n", time.Since(start).Seconds())
}

func dump(modelsDir, name string) (meta, []byte, []byte, loaderFixture, error) {
	var fx meta
	var lf loaderFixture
	path := filepath.Join(modelsDir, name)
	mf, err := mcfstore.Open(path)
	if err != nil {
		return fx, nil, nil, lf, fmt.Errorf("open: %w", err)
	}
	defer mf.Close()

	cfgBytes := mf.SectionData(mcf.SectionHFConfigJSON)
	if len(cfgBytes) == 0 {
		return fx, nil, nil, lf, fmt.Errorf("missing HF config section")
	}
	cfg, err := model.LoadHFConfigBytes(cfgBytes)
	if err != nil {
		return fx, nil, nil, lf, fmt.Errorf("parse config: %w", err)
	}
	spec, err := model.DetectArch(cfg)
	if err != nil {
		return fx, nil, nil, lf, fmt.Errorf("detect arch: %w", err)
	}
	layers := int(cfg.NumHiddenLayers)
	if layers <= 0 {
		return fx, nil, nil, lf, fmt.Errorf("config has %d layers", layers)
	}
	taps := make([]int, 0, layers+1)
	taps = append(taps, -1)
	for i := range layers {
		taps = append(taps, i)
	}

	inst, err := simd.LoadModelMCF(mf, cfgBytes, 0, simd.LoadModelOptions{HiddenTapLayers: taps})
	if err != nil {
		return fx, nil, nil, lf, fmt.Errorf("load: %w", err)
	}
	mc := inst.ModelConfig()
	if mc == nil {
		return fx, nil, nil, lf, fmt.Errorf("no model config")
	}

	lf, err = dumpLoader(mf, spec, inst, name)
	if err != nil {
		return fx, nil, nil, lf, fmt.Errorf("loader fixture: %w", err)
	}

	prompt, err := promptIDs(mf)
	if err != nil {
		return fx, nil, nil, lf, err
	}

	hidden := int(cfg.HiddenSize)
	vocab := int(cfg.VocabSize)
	hiddenBuf := bytes.NewBuffer(make([]byte, 0, len(prompt)*len(taps)*hidden*4))
	logitsBuf := bytes.NewBuffer(make([]byte, 0, len(prompt)*vocab*4))

	var last []float32
	for _, tok := range prompt {
		logits, err := inst.ForwardToken(tok)
		if err != nil {
			return fx, nil, nil, lf, fmt.Errorf("forward token %d: %w", tok, err)
		}
		last = append(last[:0], logits...)
		if err := binary.Write(logitsBuf, binary.LittleEndian, last); err != nil {
			return fx, nil, nil, lf, fmt.Errorf("write logits: %w", err)
		}
		t := &inst.HiddenTaps
		if t.Rows != 1 {
			return fx, nil, nil, lf, fmt.Errorf("hidden taps captured %d rows, want 1", t.Rows)
		}
		for slot := range t.Layers {
			off := slot * t.Capacity * t.Hidden
			row := t.Host[off : off+t.Hidden]
			if err := binary.Write(hiddenBuf, binary.LittleEndian, row); err != nil {
				return fx, nil, nil, lf, fmt.Errorf("write hidden: %w", err)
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
			return fx, nil, nil, lf, fmt.Errorf("greedy forward %d: %w", id, err)
		}
		cur = append(cur[:0], logits...)
	}

	fx = meta{
		Generator:  "tools/lfm-fixtures",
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
		LoaderFile: "loader.json",
	}
	return fx, hiddenBuf.Bytes(), logitsBuf.Bytes(), lf, nil
}

func dumpLoader(mf *mcfstore.File, spec *model.ArchSpec, inst *simd.Instance, file string) (loaderFixture, error) {
	var out loaderFixture
	out.File = file
	out.Arch = inst.Config.Arch
	out.LayerCount = len(inst.Layers)
	out.HiddenSize = inst.Config.Config.EmbeddingLength
	out.HeadCount = inst.Config.Config.HeadCount
	out.HeadDim = inst.Config.Config.HeadDim
	out.MaxHeadKV = inst.MaxHeadKV
	out.MaxQDim = inst.MaxQDim
	out.MaxKVStride = inst.MaxKVStride
	out.VocabSize = inst.Config.Config.VocabSize
	out.Layers = make([]layerFixture, 0, len(inst.Layers))

	for i := range inst.Layers {
		l := &inst.Layers[i]
		layer := layerFixture{
			Index:       i,
			IsRecurrent: l.IsRecurrent,
			HeadKV:      l.HeadKV,
			HeadDim:     l.HeadDim,
			AttnType:    l.AttnType,
			AttnWindow:  l.AttnWindow,
			KvStride:    l.AttnCache.KvStride,
			CacheLen:    l.AttnCache.CacheLen,
			Tensors:     []tensorRef{},
		}
		field := func(name string) string { return fmt.Sprintf("layers.%d.%s", i, name) }

		addMat := func(name, tensor string, mat *core.Mat) error {
			if mat == nil {
				return nil
			}
			ref, err := resolveTensor(mf, tensor, mat)
			if err != nil {
				return fmt.Errorf("layer %d %s (%s): %w", i, name, tensor, err)
			}
			ref.Field = field(name)
			layer.Tensors = append(layer.Tensors, *ref)
			return nil
		}
		addVec := func(name, tensor string, values []float32) error {
			if len(values) == 0 {
				return nil
			}
			info, err := mf.Tensor(tensor)
			if err != nil {
				return fmt.Errorf("layer %d %s (%s): %w", i, name, tensor, err)
			}
			layer.Tensors = append(layer.Tensors, tensorRef{
				Field: field(name), Name: tensor, DType: dtypeName(info.DType),
				Rows: 1, Cols: len(values), Stride: len(values),
			})
			return nil
		}
		addFirstVec := func(name string, candidates []string, values []float32) error {
			if len(values) == 0 {
				return nil
			}
			tensor := firstExisting(mf, candidates)
			if tensor == "" {
				return fmt.Errorf("layer %d %s: no candidate exists (%v)", i, name, candidates)
			}
			return addVec(name, tensor, values)
		}
		addSpecMat := func(name string, nameFn func(int) string, mat *core.Mat) error {
			tensor := nameFn(i)
			return addMat(name, tensor, mat)
		}

		if err := addFirstVec("attn_norm", normCandidates(spec.Names.AttnNorm, spec.Names.AttnNormCandidates, i), l.AttnNorm); err != nil {
			return out, err
		}
		if spec.Names.PostAttnNormCandidates != nil {
			if err := addFirstVec("post_attn_norm", spec.Names.PostAttnNormCandidates(i), l.PostAttnNorm); err != nil {
				return out, err
			}
		}
		if err := addFirstVec("ffn_norm", normCandidates(spec.Names.FfnNorm, spec.Names.FfnNormCandidates, i), l.FfnNorm); err != nil {
			return out, err
		}
		if spec.Names.PostFfnNormCandidates != nil {
			if err := addFirstVec("post_ffn_norm", spec.Names.PostFfnNormCandidates(i), l.PostFfnNorm); err != nil {
				return out, err
			}
		}

		if !l.IsRecurrent {
			if spec.HasQKNorm {
				if spec.Names.QNormCandidates != nil {
					if err := addFirstVec("attn_q_norm", spec.Names.QNormCandidates(i), l.AttnQNorm); err != nil {
						return out, err
					}
				}
				if spec.Names.KNormCandidates != nil {
					if err := addFirstVec("attn_k_norm", spec.Names.KNormCandidates(i), l.AttnKNorm); err != nil {
						return out, err
					}
				}
			}
			if err := addSpecMat("wq", spec.Names.Wq, l.Wq); err != nil {
				return out, err
			}
			if err := addSpecMat("wk", spec.Names.Wk, l.Wk); err != nil {
				return out, err
			}
			if l.Wv != nil {
				if err := addSpecMat("wv", spec.Names.Wv, l.Wv); err != nil {
					return out, err
				}
			}
			if err := addSpecMat("wo", spec.Names.Wo, l.Wo); err != nil {
				return out, err
			}
			if spec.Names.WqBias != nil {
				if err := addFirstVec("wq_bias", []string{spec.Names.WqBias(i)}, l.WqBias); err != nil {
					return out, err
				}
			}
			if spec.Names.WkBias != nil {
				if err := addFirstVec("wk_bias", []string{spec.Names.WkBias(i)}, l.WkBias); err != nil {
					return out, err
				}
			}
			if spec.Names.WvBias != nil {
				if err := addFirstVec("wv_bias", []string{spec.Names.WvBias(i)}, l.WvBias); err != nil {
					return out, err
				}
			}
			if l.AttnGate != nil {
				if spec.Names.AttnGate == nil {
					return out, fmt.Errorf("layer %d: attention gate present without a name", i)
				}
				if err := addSpecMat("attn_gate", spec.Names.AttnGate, l.AttnGate); err != nil {
					return out, err
				}
			}
		}

		if err := addSpecMat("ffn_gate", spec.Names.FfnGate, l.FfnGate); err != nil {
			return out, err
		}
		if err := addSpecMat("ffn_down", spec.Names.FfnDown, l.FfnDown); err != nil {
			return out, err
		}
		if err := addSpecMat("ffn_up", spec.Names.FfnUp, l.FfnUp); err != nil {
			return out, err
		}

		if l.IsRecurrent {
			if err := addSpecMat("short_conv_kernel", spec.Names.ShortConvKernel, l.ShortConvKernel); err != nil {
				return out, err
			}
			if err := addSpecMat("short_conv_in_proj", spec.Names.ShortConvInProj, l.ShortConvInProj); err != nil {
				return out, err
			}
			if err := addSpecMat("short_conv_out_proj", spec.Names.ShortConvOutProj, l.ShortConvOutProj); err != nil {
				return out, err
			}
		}

		out.ReferenceCount += len(layer.Tensors)
		out.Layers = append(out.Layers, layer)
	}
	return out, nil
}

// resolveTensor matches a loaded Mat back to the tensor it was read from.
func resolveTensor(mf *mcfstore.File, name string, mat *core.Mat) (*tensorRef, error) {
	raw, info, err := mf.ReadTensorRaw(name)
	if err != nil {
		return nil, err
	}
	dtype := dtypeName(info.DType)
	if mat.Data != nil {
		// loadConvKernel decodes to f32, so report the decoded representation.
		decoded, err := decodeRawF32(raw, info.DType)
		if err != nil {
			return nil, err
		}
		if !isSubSliceF32(decoded, mat.Data) {
			return nil, fmt.Errorf("f32 data does not match tensor %s", name)
		}
		dtype = "f32"
	} else if !isSubSlice(raw, mat.Raw) {
		return nil, fmt.Errorf("raw bytes do not match tensor %s", name)
	}
	return &tensorRef{
		Name: name, DType: dtype,
		Rows: mat.R, Cols: mat.C, Stride: mat.Stride,
	}, nil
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

func normCandidates(single func(int) string, list func(int) []string, layer int) []string {
	var out []string
	if single != nil {
		out = append(out, single(layer))
	}
	if list != nil {
		out = append(out, list(layer)...)
	}
	return out
}

func firstExisting(mf *mcfstore.File, candidates []string) string {
	for _, name := range candidates {
		if name == "" {
			continue
		}
		if _, err := mf.Tensor(name); err == nil {
			return name
		}
	}
	return ""
}

func decodeRawF32(raw []byte, dt mcf.TensorDType) ([]float32, error) {
	switch dt {
	case mcf.DTypeF32:
		if len(raw)%4 != 0 {
			return nil, fmt.Errorf("f32 payload not 4-byte aligned")
		}
		out := make([]float32, len(raw)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	case mcf.DTypeBF16:
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("bf16 payload not 2-byte aligned")
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = core.BF16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
		return out, nil
	case mcf.DTypeF16:
		if len(raw)%2 != 0 {
			return nil, fmt.Errorf("f16 payload not 2-byte aligned")
		}
		out := make([]float32, len(raw)/2)
		for i := range out {
			out[i] = core.FP16ToFloat32(binary.LittleEndian.Uint16(raw[i*2:]))
		}
		return out, nil
	default:
		return nil, fmt.Errorf("unsupported dtype %d for f32 decode", dt)
	}
}

func isSubSlice(big, small []byte) bool {
	if len(small) == 0 || len(small) > len(big) {
		return false
	}
	return bytes.Equal(big[:len(small)], small) || bytes.Equal(big[len(big)-len(small):], small)
}

func isSubSliceF32(big, small []float32) bool {
	if len(small) == 0 || len(small) > len(big) {
		return false
	}
	same := func(a, b []float32) bool {
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				return false
			}
		}
		return true
	}
	return same(big[:len(small)], small) || same(big[len(big)-len(small):], small)
}

func dtypeName(dt mcf.TensorDType) string {
	switch dt {
	case mcf.DTypeF32:
		return "f32"
	case mcf.DTypeF16:
		return "f16"
	case mcf.DTypeBF16:
		return "bf16"
	case mcf.DTypeF64:
		return "f64"
	case mcf.DTypeI8:
		return "i8"
	case mcf.DTypeU8:
		return "u8"
	case mcf.DTypeI16:
		return "i16"
	case mcf.DTypeU16:
		return "u16"
	case mcf.DTypeI32:
		return "i32"
	case mcf.DTypeU32:
		return "u32"
	case mcf.DTypeI64:
		return "i64"
	case mcf.DTypeU64:
		return "u64"
	case mcf.DTypeInt8:
		return "int8"
	case mcf.DTypeInt4:
		return "int4"
	case mcf.DTypeQ8:
		return "q8"
	case mcf.DTypeQ4:
		return "q4"
	case mcf.DTypeK6:
		return "k6"
	case mcf.DTypeK4:
		return "k4"
	case mcf.DTypeK3:
		return "k3"
	case mcf.DTypeK2:
		return "k2"
	case mcf.DTypeUQ2:
		return "uq2"
	case mcf.DTypeUQ3:
		return "uq3"
	case mcf.DTypeUQ4:
		return "uq4"
	case mcf.DTypeUQ5:
		return "uq5"
	case mcf.DTypeUQ6:
		return "uq6"
	case mcf.DTypeUQ7:
		return "uq7"
	case mcf.DTypeUQ8:
		return "uq8"
	}
	if bits, group, ok := mcf.GQParams(dt); ok {
		return fmt.Sprintf("gq%d-%d", bits, group)
	}
	return fmt.Sprintf("dtype(0x%04X)", uint16(dt))
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "lfm-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
