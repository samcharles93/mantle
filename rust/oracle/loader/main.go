//go:build ignore

// Command loader-fixtures dumps the state the Go dense loader builds for a
// small, fixed set of real MCF models, so the Rust loader can be checked
// against it name for name and bit for bit.
//
// It lives in the frozen Go reference tree and writes into the Rust tree.
// Loading reads every attached weight, so the list is deliberately short.
//
// Run from the reference tree:
//
//	go run ./tools/loader-fixtures -out /work/apps/mantle/rust/fixtures/loader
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
	"sort"
	"time"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/backend/simd"
	"github.com/samcharles93/mantle/internal/mcfstore"
	"github.com/samcharles93/mantle/internal/model"
	"github.com/samcharles93/mantle/pkg/mcf"
)

var models = []string{
	"Qwen3-0.6B.mcf",
	"Qwen3-0.6B.k4.mcf",
	"MiniCPM5-2B.mcf",
	"MiniCPM5-2B.k4m.mcf",
}

// checksumLayers is the number of leading decoder layers whose quant caches
// and packed-4 repacks are hashed. Layer 0 is small relative to a full model.
const checksumLayers = 1

type fixture struct {
	Generator string         `json:"generator"`
	Commit    string         `json:"commit"`
	Models    []modelFixture `json:"models"`
}

type modelFixture struct {
	File                   string            `json:"file"`
	Arch                   string            `json:"arch"`
	LayerCount             int               `json:"layer_count"`
	MaxContext             int               `json:"max_context"`
	HiddenSize             int               `json:"hidden_size"`
	FFNLength              int               `json:"ffn_length"`
	HeadCount              int               `json:"head_count"`
	HeadDim                int               `json:"head_dim"`
	RotaryDim              int               `json:"rotary_dim"`
	MaxHeadKV              int               `json:"max_head_kv"`
	MaxQDim                int               `json:"max_q_dim"`
	MaxKVStride            int               `json:"max_kv_stride"`
	VocabSize              int               `json:"vocab_size"`
	RMSEpsilonBits         string            `json:"rms_epsilon_bits"`
	RopeFreqBaseBits       string            `json:"rope_freq_base_bits"`
	RopeFreqBaseLocalBits  string            `json:"rope_freq_base_local_bits"`
	RopeScalingType        string            `json:"rope_scaling_type"`
	RopeInvFreqBits        []string          `json:"rope_inv_freq_bits"`
	RopeAttnScaleBits      string            `json:"rope_attn_scale_bits"`
	RopeInvFreqLocalBits   []string          `json:"rope_inv_freq_local_bits"`
	RopeAttnScaleLocalBits string            `json:"rope_attn_scale_local_bits"`
	MuPScaleBits           string            `json:"mup_scale_bits"`
	RopeLocalOnly          bool              `json:"rope_local_only"`
	LayerTypes             []string          `json:"layer_types"`
	Embeddings             *tensorRef        `json:"embeddings"`
	OutputNorm             *tensorRef        `json:"output_norm"`
	Output                 *tensorRef        `json:"output"`
	Layers                 []layerFixture    `json:"layers"`
	Checksums              []checksumFixture `json:"checksums"`
}

type layerFixture struct {
	Index             int         `json:"index"`
	IsRecurrent       bool        `json:"is_recurrent"`
	HeadKV            int         `json:"head_kv"`
	HeadDim           int         `json:"head_dim"`
	KVHeadDim         int         `json:"kv_head_dim"`
	AttnType          string      `json:"attn_type"`
	AttnWindow        int         `json:"attn_window"`
	AttnScaleBits     string      `json:"attn_scale_bits"`
	NoRoPE            bool        `json:"no_rope"`
	FusedQGate        bool        `json:"fused_q_gate"`
	ValueFromKey      bool        `json:"value_from_key"`
	ApplyVNorm        bool        `json:"apply_v_norm"`
	SharedKVSource    int         `json:"shared_kv_source"`
	StoreFullKV       bool        `json:"store_full_kv"`
	RopeInvFreqBits   []string    `json:"rope_inv_freq_bits"`
	RopeAttnScaleBits string      `json:"rope_attn_scale_bits"`
	LayerScaleBits    string      `json:"layer_scale_bits"`
	FFNActivation     string      `json:"ffn_activation"`
	KvStride          int         `json:"kv_stride"`
	CacheLen          int         `json:"cache_len"`
	CacheK            string      `json:"cache_k"`
	CacheV            string      `json:"cache_v"`
	Tensors           []tensorRef `json:"tensors"`
}

// tensorRef names one tensor the loader attached and its resolved geometry.
type tensorRef struct {
	Field  string `json:"field"`
	Name   string `json:"name"`
	DType  string `json:"dtype"`
	Rows   int    `json:"rows"`
	Cols   int    `json:"cols"`
	Stride int    `json:"stride"`
}

// checksumFixture hashes the load-time quant cache and packed-4 repack bytes of
// one layer-0 matrix, whichever the loader built.
type checksumFixture struct {
	Field               string `json:"field"`
	Name                string `json:"name"`
	QuantCacheFNV       string `json:"quant_cache_fnv,omitempty"`
	QuantBlocksPerRow   int    `json:"quant_blocks_per_row,omitempty"`
	Packed4FNV          string `json:"packed4_fnv,omitempty"`
	Packed4Groups       int    `json:"packed4_groups,omitempty"`
	Packed4BlocksPerRow int    `json:"packed4_blocks_per_row,omitempty"`
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/fixtures/loader", "fixture output directory")
	modelsDir := flag.String("models", "/work/models/mcf", "model directory")
	flag.Parse()

	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("create output dir: %v", err)
	}

	start := time.Now()
	all := fixture{Generator: "tools/loader-fixtures", Commit: "599c250"}
	for _, name := range models {
		path := filepath.Join(*modelsDir, name)
		t0 := time.Now()
		mf, err := mcfstore.Open(path)
		if err != nil {
			fail("%s: open: %v", name, err)
		}
		cfgBytes := mf.SectionData(mcf.SectionHFConfigJSON)
		if len(cfgBytes) == 0 {
			_ = mf.Close()
			fail("%s: missing HF config section", name)
		}
		inst, err := simd.LoadModelMCF(mf, cfgBytes, 0, simd.LoadModelOptions{})
		if err != nil {
			_ = mf.Close()
			fail("%s: load: %v", name, err)
		}
		fx, err := dumpModel(name, mf, inst)
		if err != nil {
			_ = mf.Close()
			fail("%s: dump: %v", name, err)
		}
		_ = mf.Close()
		all.Models = append(all.Models, *fx)
		fmt.Printf("%-26s %-12s layers=%-3d ctx=%-7d tensors=%-4d %.1fs\n",
			name, fx.Arch, fx.LayerCount, fx.MaxContext, countTensors(fx),
			time.Since(t0).Seconds())
	}

	data, err := json.MarshalIndent(all, "", "  ")
	if err != nil {
		fail("encode: %v", err)
	}
	data = append(data, '\n')
	dest := filepath.Join(*out, "loader.json")
	if err := os.WriteFile(dest, data, 0o644); err != nil {
		fail("write %s: %v", dest, err)
	}
	fmt.Printf("wrote %s (%d bytes) in %.1fs\n", dest, len(data), time.Since(start).Seconds())
}

func countTensors(fx *modelFixture) int {
	n := 0
	if fx.Embeddings != nil {
		n++
	}
	if fx.OutputNorm != nil {
		n++
	}
	if fx.Output != nil {
		n++
	}
	for _, l := range fx.Layers {
		n += len(l.Tensors)
	}
	return n
}

func dumpModel(name string, mf *mcfstore.File, inst *simd.Instance) (*modelFixture, error) {
	cfg, err := model.LoadHFConfigBytes(mf.SectionData(mcf.SectionHFConfigJSON))
	if err != nil {
		return nil, err
	}
	spec, err := model.DetectArch(cfg)
	if err != nil {
		return nil, err
	}

	fx := &modelFixture{
		File:                   name,
		Arch:                   inst.Config.Arch,
		LayerCount:             len(inst.Layers),
		MaxContext:             inst.MaxContext,
		HiddenSize:             inst.Config.Config.EmbeddingLength,
		FFNLength:              inst.Config.Config.FFNLength,
		HeadCount:              inst.Config.Config.HeadCount,
		HeadDim:                inst.Config.Config.HeadDim,
		RotaryDim:              inst.Config.Config.RotaryDim,
		MaxHeadKV:              inst.MaxHeadKV,
		MaxQDim:                inst.MaxQDim,
		MaxKVStride:            inst.MaxKVStride,
		VocabSize:              inst.Config.Config.VocabSize,
		RMSEpsilonBits:         bits32(float32(inst.Config.Config.RMSEpsilon)),
		RopeFreqBaseBits:       bits64(inst.Config.Config.RopeFreqBase),
		RopeFreqBaseLocalBits:  bits64(inst.Config.Config.RopeFreqBaseLocal),
		RopeInvFreqBits:        f64Bits(inst.RopeInvFreq),
		RopeAttnScaleBits:      bits32(inst.RopeAttnScale),
		RopeInvFreqLocalBits:   f64Bits(inst.RopeInvFreqLocal),
		RopeAttnScaleLocalBits: bits32(inst.RopeAttnScaleLocal),
		MuPScaleBits:           bits32(inst.MuPScale),
		RopeLocalOnly:          inst.RopeLocalOnly,
		LayerTypes:             append([]string(nil), inst.Config.Config.LayerTypes...),
	}
	if fx.LayerTypes == nil {
		fx.LayerTypes = []string{}
	}
	if inst.Config.Config.RopeScaling != nil {
		fx.RopeScalingType = inst.Config.Config.RopeScaling.Type
	}

	emb, err := resolveTensor(mf, spec, spec.Names.Embedding, inst.Embeddings)
	if err != nil {
		return nil, fmt.Errorf("embeddings: %w", err)
	}
	fx.Embeddings = emb
	outNorm, err := resolveVec(mf, spec, spec.Names.OutputNorm, inst.OutputNorm)
	if err != nil {
		return nil, fmt.Errorf("output norm: %w", err)
	}
	fx.OutputNorm = outNorm
	outName, err := resolveOutputName(mf, spec)
	if err != nil {
		return nil, err
	}
	out, err := resolveTensor(mf, spec, outName, inst.Output)
	if err != nil {
		return nil, fmt.Errorf("output: %w", err)
	}
	fx.Output = out

	for i := range inst.Layers {
		l := &inst.Layers[i]
		lf := layerFixture{
			Index:             i,
			IsRecurrent:       l.IsRecurrent,
			HeadKV:            l.HeadKV,
			HeadDim:           l.HeadDim,
			KVHeadDim:         l.KVHeadDim,
			AttnType:          l.AttnType,
			AttnWindow:        l.AttnWindow,
			AttnScaleBits:     bits32(l.AttnScale),
			NoRoPE:            l.NoRoPE,
			FusedQGate:        l.FusedQGate,
			ValueFromKey:      l.ValueFromKey,
			ApplyVNorm:        l.ApplyVNorm,
			SharedKVSource:    l.SharedKVSource,
			StoreFullKV:       l.StoreFullKV,
			RopeInvFreqBits:   f64Bits(l.RopeInvFreq),
			RopeAttnScaleBits: bits32(l.RopeAttnScale),
			LayerScaleBits:    bits32(l.LayerScale),
			FFNActivation:     l.FFNActivation,
			KvStride:          l.AttnCache.KvStride,
			CacheLen:          l.AttnCache.CacheLen,
			CacheK:            cacheKind(l.AttnCache.K != nil, l.AttnCache.K16 != nil, l.AttnCache.KQ8 != nil),
			CacheV:            cacheKind(l.AttnCache.V != nil, l.AttnCache.V16 != nil, l.AttnCache.VQ8 != nil),
			Tensors:           []tensorRef{},
		}

		add := func(field, name string, mat *core.Mat) error {
			ref, err := resolveTensor(mf, spec, name, mat)
			if err != nil {
				return fmt.Errorf("layer %d %s (%s): %w", i, field, name, err)
			}
			ref.Field = fmt.Sprintf("layers.%d.%s", i, field)
			lf.Tensors = append(lf.Tensors, *ref)
			return nil
		}
		addVec := func(field, name string, values []float32) error {
			if len(values) == 0 {
				return nil
			}
			info, err := mf.Tensor(name)
			if err != nil {
				return fmt.Errorf("layer %d %s (%s): %w", i, field, name, err)
			}
			decoded, err := decodeTensorF32(mf, name)
			if err != nil {
				return err
			}
			if !sameF32(decoded, values) {
				return fmt.Errorf("layer %d %s (%s): vector bytes do not match resolved tensor", i, field, name)
			}
			lf.Tensors = append(lf.Tensors, tensorRef{
				Field: fmt.Sprintf("layers.%d.%s", i, field),
				Name:  name, DType: dtypeName(info.DType),
				Rows: 1, Cols: len(values), Stride: len(values),
			})
			return nil
		}
		addFirstVec := func(field string, candidates []string, values []float32) error {
			if len(values) == 0 {
				return nil
			}
			name := firstExisting(mf, candidates)
			if name == "" {
				return fmt.Errorf("layer %d %s: no candidate exists (%v)", i, field, candidates)
			}
			return addVec(field, name, values)
		}

		// Attention norm.
		attnCandidates := normCandidates(spec.Names.AttnNorm, spec.Names.AttnNormCandidates, i)
		if err := addFirstVec("attn_norm", attnCandidates, l.AttnNorm); err != nil {
			return nil, err
		}
		if spec.Names.PostAttnNormCandidates != nil {
			if err := addFirstVec("post_attn_norm", spec.Names.PostAttnNormCandidates(i), l.PostAttnNorm); err != nil {
				return nil, err
			}
		}
		ffnCandidates := normCandidates(spec.Names.FfnNorm, spec.Names.FfnNormCandidates, i)
		if err := addFirstVec("ffn_norm", ffnCandidates, l.FfnNorm); err != nil {
			return nil, err
		}
		if spec.Names.PostFfnNormCandidates != nil {
			if err := addFirstVec("post_ffn_norm", spec.Names.PostFfnNormCandidates(i), l.PostFfnNorm); err != nil {
				return nil, err
			}
		}
		if spec.HasQKNorm {
			if spec.Names.QNormCandidates != nil {
				if err := addFirstVec("attn_q_norm", spec.Names.QNormCandidates(i), l.AttnQNorm); err != nil {
					return nil, err
				}
			}
			if spec.Names.KNormCandidates != nil {
				if err := addFirstVec("attn_k_norm", spec.Names.KNormCandidates(i), l.AttnKNorm); err != nil {
					return nil, err
				}
			}
		}
		if !l.IsRecurrent {
			wqName := spec.Names.Wq(i)
			if cfg.AttnOutputGate {
				qDim := inst.HeadCount * l.HeadDim
				if info, err := mf.Tensor(wqName); err == nil && len(info.Shape) == 2 &&
					info.Shape[0] == 2*qDim &&
					info.Shape[1] == inst.Config.Config.EmbeddingLength {
					if mcf.DTypeRequiresAligned64(info.DType) {
						// Full fused mat; the runtime splits the rows.
						if err := add("wq", wqName, l.Wq); err != nil {
							return nil, err
						}
					} else {
						return nil, fmt.Errorf("layer %d: interleaved fused Q/gate split is not fixtured", i)
					}
				} else if err := add("wq", wqName, l.Wq); err != nil {
					return nil, err
				}
			} else if err := add("wq", wqName, l.Wq); err != nil {
				return nil, err
			}
			if err := add("wk", spec.Names.Wk(i), l.Wk); err != nil {
				return nil, err
			}
			if l.Wv != nil {
				if err := add("wv", spec.Names.Wv(i), l.Wv); err != nil {
					return nil, err
				}
			}
			if err := add("wo", spec.Names.Wo(i), l.Wo); err != nil {
				return nil, err
			}
			if spec.Names.WqBias != nil {
				if err := addFirstVec("wq_bias", []string{spec.Names.WqBias(i)}, l.WqBias); err != nil {
					return nil, err
				}
			}
			if spec.Names.WkBias != nil {
				if err := addFirstVec("wk_bias", []string{spec.Names.WkBias(i)}, l.WkBias); err != nil {
					return nil, err
				}
			}
			if spec.Names.WvBias != nil {
				if err := addFirstVec("wv_bias", []string{spec.Names.WvBias(i)}, l.WvBias); err != nil {
					return nil, err
				}
			}
			if l.AttnGate != nil {
				if spec.Names.AttnGate != nil {
					if err := add("attn_gate", spec.Names.AttnGate(i), l.AttnGate); err != nil {
						return nil, err
					}
				} else {
					return nil, fmt.Errorf("layer %d: attention gate present without a name", i)
				}
			}
			if !(spec.Name == "afmoe" && cfg.NumExperts > 0) {
				if spec.Names.FfnGateUp != nil {
					// gate and up are row halves of the same fused tensor.
					if err := add("ffn_gate", spec.Names.FfnGateUp(i), l.FfnGate); err != nil {
						return nil, err
					}
					if err := add("ffn_up", spec.Names.FfnGateUp(i), l.FfnUp); err != nil {
						return nil, err
					}
					if err := add("ffn_down", spec.Names.FfnDown(i), l.FfnDown); err != nil {
						return nil, err
					}
				} else {
					if err := add("ffn_gate", spec.Names.FfnGate(i), l.FfnGate); err != nil {
						return nil, err
					}
					if err := add("ffn_down", spec.Names.FfnDown(i), l.FfnDown); err != nil {
						return nil, err
					}
					if err := add("ffn_up", spec.Names.FfnUp(i), l.FfnUp); err != nil {
						return nil, err
					}
				}
			}
		}

		if i < checksumLayers {
			checks := checksumLayer(i, l)
			fx.Checksums = append(fx.Checksums, checks...)
		}
		fx.Layers = append(fx.Layers, lf)
	}
	// Stable order regardless of construction path.
	sort.SliceStable(fx.Checksums, func(a, b int) bool {
		return fx.Checksums[a].Field < fx.Checksums[b].Field
	})
	if fx.Checksums == nil {
		fx.Checksums = []checksumFixture{}
	}
	return fx, nil
}

func checksumLayer(i int, l *core.Layer) []checksumFixture {
	type item struct {
		field string
		mat   *core.Mat
	}
	items := []item{
		{"attn_gate", l.AttnGate},
		{"ffn_down", l.FfnDown},
		{"ffn_gate", l.FfnGate},
		{"ffn_up", l.FfnUp},
		{"wk", l.Wk},
		{"wo", l.Wo},
		{"wq", l.Wq},
		{"wv", l.Wv},
	}
	var out []checksumFixture
	for _, it := range items {
		if it.mat == nil {
			continue
		}
		c := checksumFixture{Field: fmt.Sprintf("layers.%d.%s", i, it.field)}
		if it.mat.Quant != nil {
			c.QuantCacheFNV = quantCacheFNV(it.mat.Quant)
			c.QuantBlocksPerRow = it.mat.Quant.BlocksPerRow
		}
		if it.mat.Packed4x8 != nil {
			c.Packed4FNV = packed4FNV(it.mat.Packed4x8)
			c.Packed4Groups = it.mat.Packed4x8.Groups
			c.Packed4BlocksPerRow = it.mat.Packed4x8.BlocksPerRow
		}
		if c.QuantCacheFNV != "" || c.Packed4FNV != "" {
			out = append(out, c)
		}
	}
	return out
}

// quantCacheFNV hashes blocks_per_row, the int8 data, and the f32 scales as
// little-endian bits, matching the Rust test helper.
func quantCacheFNV(q *core.QuantCache) string {
	h := newFNV()
	if q.UQ {
		// The Rust loader rejects UQ caches, so no fixture can be compared.
		return ""
	}
	writeU64(h, uint64(q.BlocksPerRow))
	for _, v := range q.Q {
		h.byte(byte(v))
	}
	for _, v := range q.Scales {
		writeU32(h, math.Float32bits(v))
	}
	return h.sum()
}

func packed4FNV(p *core.Packed4x8) string {
	h := newFNV()
	writeU64(h, uint64(p.Groups))
	writeU64(h, uint64(p.BlocksPerRow))
	for _, b := range p.Data {
		h.byte(b)
	}
	return h.sum()
}

// resolveTensor matches a loaded Mat back to the tensor it was read from and
// verifies the payload, so a wrong name cannot slip into the fixture.
func resolveTensor(mf *mcfstore.File, spec *model.ArchSpec, name string, mat *core.Mat) (*tensorRef, error) {
	if mat == nil {
		return nil, nil
	}
	raw, info, err := mf.ReadTensorRaw(name)
	if err != nil {
		return nil, err
	}
	dtype := dtypeName(info.DType)
	if mat.Data != nil {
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

func resolveVec(mf *mcfstore.File, spec *model.ArchSpec, name string, values []float32) (*tensorRef, error) {
	if values == nil {
		return nil, nil
	}
	info, err := mf.Tensor(name)
	if err != nil {
		return nil, err
	}
	decoded, err := decodeTensorF32(mf, name)
	if err != nil {
		return nil, err
	}
	if !sameF32(decoded, values) {
		return nil, fmt.Errorf("vector does not match tensor %s", name)
	}
	return &tensorRef{
		Name: name, DType: dtypeName(info.DType),
		Rows: 1, Cols: len(values), Stride: len(values),
	}, nil
}

func resolveOutputName(mf *mcfstore.File, spec *model.ArchSpec) (string, error) {
	candidates := []string{spec.Names.Embedding}
	if spec.Names.OutputCandidates != nil {
		candidates = spec.Names.OutputCandidates()
	}
	name := firstExisting(mf, candidates)
	if name == "" {
		return "", fmt.Errorf("no output projection candidate exists (%v)", candidates)
	}
	return name, nil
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

func decodeTensorF32(mf *mcfstore.File, name string) ([]float32, error) {
	raw, info, err := mf.ReadTensorRaw(name)
	if err != nil {
		return nil, err
	}
	return decodeRawF32(raw, info.DType)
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

func sameF32(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return false
		}
	}
	return true
}

// isSubSlice reports whether small is a prefix or suffix of big.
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
	return sameF32(big[:len(small)], small) || sameF32(big[len(big)-len(small):], small)
}

func cacheKind(f32, f16, q8 bool) string {
	switch {
	case f32:
		return "f32"
	case f16:
		return "f16"
	case q8:
		return "q8"
	default:
		return ""
	}
}

func bits32(v float32) string { return fmt.Sprintf("0x%08x", math.Float32bits(v)) }
func bits64(v float64) string { return fmt.Sprintf("0x%016x", math.Float64bits(v)) }

func f64Bits(values []float64) []string {
	if values == nil {
		return []string{}
	}
	out := make([]string, len(values))
	for i, v := range values {
		out[i] = bits64(v)
	}
	return out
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

// FNV-1a 64, matching the Rust test helper.
type fnv struct {
	value uint64
}

func newFNV() *fnv { return &fnv{value: 14695981039346656037} }

func (f *fnv) byte(b byte) {
	f.value ^= uint64(b)
	f.value *= 1099511628211
}

func (f *fnv) bytes(data []byte) {
	for _, b := range data {
		f.byte(b)
	}
}

func (f *fnv) sum() string { return fmt.Sprintf("%016x", f.value) }

func writeU64(h *fnv, v uint64) {
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], v)
	h.bytes(buf[:])
}

func writeU32(h *fnv, v uint32) {
	var buf [4]byte
	binary.LittleEndian.PutUint32(buf[:], v)
	h.bytes(buf[:])
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "loader-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
