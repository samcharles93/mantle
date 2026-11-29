//go:build ignore

// Command attn-fixtures dumps golden fixtures for the Rust attention port.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Each
// case constructs an AttnContext directly (the same way attn_test.go does),
// calls RunAttnHeads, and dumps every input plus the resulting AttnOut.
// Bench cases additionally record the single-core Go call time.
//
// Run from the reference tree:
//
//	cd /work/apps/mantle-go && GOEXPERIMENT=simd go run ./tools/attn-fixtures \
//	    -out /work/apps/mantle/rust/attn/fixtures
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/backend/simd"
)

type caseSpec struct {
	Name      string  `json:"name"`
	HeadDim   int     `json:"head_dim"`
	NHead     int     `json:"n_head"`
	KvHeads   int     `json:"kv_heads"`
	Pos       int     `json:"pos"`
	Start     int     `json:"start"`
	CacheLen  int     `json:"cache_len"`
	KvStride  int     `json:"kv_stride"`
	Scale     float32 `json:"scale"`
	Softcap   float32 `json:"softcap"`
	Dtype     string  `json:"dtype"`
	Ops       string  `json:"ops"`
	RS        int     `json:"rs"`
	RE        int     `json:"re"`
	ScoresLen int     `json:"scores_len"`

	Q        string `json:"q"`
	CacheK   string `json:"cache_k,omitempty"`
	CacheV   string `json:"cache_v,omitempty"`
	CacheK16 string `json:"cache_k16,omitempty"`
	CacheV16 string `json:"cache_v16,omitempty"`
	CacheKQ8 string `json:"cache_kq8,omitempty"`
	CacheVQ8 string `json:"cache_vq8,omitempty"`
	KQ8S     string `json:"cache_kq8s,omitempty"`
	VQ8S     string `json:"cache_vq8s,omitempty"`
	Out      string `json:"out"`

	GoNs int64 `json:"go_ns,omitempty"`
}

type meta struct {
	Generator string     `json:"generator"`
	Cases     []caseSpec `json:"cases"`
	Benches   []caseSpec `json:"benches"`
}

// scaleSoftmaxOps delegates to the default softmax and then scales the result.
// It exists to prove that RunAttnHeads routes through the caller-provided ops
// interface when one is set.
type scaleSoftmaxOps struct {
	*simd.DefaultOps
	factor float32
}

func (s *scaleSoftmaxOps) Softmax(x []float32) {
	simd.Softmax(x)
	for i := range x {
		x[i] *= s.factor
	}
}

func opsFor(name string) simd.Ops {
	switch name {
	case "none":
		return nil
	case "default":
		return &simd.DefaultOps{}
	case "scale":
		return &scaleSoftmaxOps{DefaultOps: &simd.DefaultOps{}, factor: 0.5}
	default:
		panic("unknown ops mode " + name)
	}
}

type built struct {
	spec   caseSpec
	q      []float32
	k, v   []float32
	k16    []uint16
	v16    []uint16
	kq8    []int8
	vq8    []int8
	kq8s   []float32
	vq8s   []float32
	out    []float32
	scores []float32
}

func fillF32(x []float32, scale float32) {
	for i := range x {
		x[i] = scale * float32((i%29)-14)
	}
}

func newBuilt(spec caseSpec) *built {
	win := spec.Pos - spec.Start + 1
	slots := spec.Pos + 1
	if spec.CacheLen > 0 && spec.CacheLen < spec.Pos+1 {
		slots = spec.CacheLen
	}
	b := &built{spec: spec}
	b.q = make([]float32, spec.NHead*spec.HeadDim)
	fillF32(b.q, 0.013)
	b.out = make([]float32, spec.NHead*spec.HeadDim)
	for i := range b.out {
		b.out[i] = -7.0 // confirms the kernel writes every head
	}
	if spec.ScoresLen > 0 {
		b.scores = make([]float32, spec.ScoresLen)
	} else {
		b.scores = make([]float32, win)
	}
	for i := range b.scores {
		b.scores[i] = 3.0 // overwritten before it is read
	}

	n := slots * spec.KvStride
	switch spec.Dtype {
	case "f32":
		b.k = make([]float32, n)
		b.v = make([]float32, n)
		fillF32(b.k, 0.021)
		fillF32(b.v, 0.031)
	case "f16":
		srcK := make([]float32, n)
		srcV := make([]float32, n)
		fillF32(srcK, 0.021)
		fillF32(srcV, 0.031)
		b.k16 = make([]uint16, n)
		b.v16 = make([]uint16, n)
		for i := range srcK {
			b.k16[i] = core.Float32ToFloat16(srcK[i])
			b.v16[i] = core.Float32ToFloat16(srcV[i])
		}
	case "q8":
		b.kq8 = make([]int8, n)
		b.vq8 = make([]int8, n)
		for i := range b.kq8 {
			b.kq8[i] = int8((i % 241) - 120)
			b.vq8[i] = int8((i % 197) - 98)
		}
		b.kq8s = make([]float32, slots)
		b.vq8s = make([]float32, slots)
		for i := range b.kq8s {
			b.kq8s[i] = 0.004 + float32(i%13)*0.0011
			b.vq8s[i] = 0.003 + float32(i%11)*0.0009
		}
	default:
		panic("unknown dtype " + spec.Dtype)
	}
	return b
}

func (b *built) run() {
	ctx := simd.AttnContext{
		Q:         b.q,
		CacheK:    b.k,
		CacheV:    b.v,
		CacheK16:  b.k16,
		CacheV16:  b.v16,
		CacheKQ8:  b.kq8,
		CacheVQ8:  b.vq8,
		CacheKQ8S: b.kq8s,
		CacheVQ8S: b.vq8s,
		AttnOut:   b.out,
		Pos:       b.spec.Pos,
		Start:     b.spec.Start,
		KvStride:  b.spec.KvStride,
		HeadDim:   b.spec.HeadDim,
		NHead:     b.spec.NHead,
		KvHeads:   b.spec.KvHeads,
		Scale:     b.spec.Scale,
		Softcap:   b.spec.Softcap,
		CacheLen:  b.spec.CacheLen,
		Ops:       opsFor(b.spec.Ops),
	}
	simd.RunAttnHeads(&ctx, b.scores, b.spec.RS, b.spec.RE)
}

func makeSpec(name, dtype, ops string, nHead, kvHeads, headDim, pos, start, cacheLen int, softcap float32) caseSpec {
	rs, re := 0, nHead
	return caseSpec{
		Name:      name,
		HeadDim:   headDim,
		NHead:     nHead,
		KvHeads:   kvHeads,
		Pos:       pos,
		Start:     start,
		CacheLen:  cacheLen,
		KvStride:  kvHeads * headDim,
		Scale:     float32(1.0 / math.Sqrt(float64(headDim))),
		Softcap:   softcap,
		Dtype:     dtype,
		Ops:       ops,
		RS:        rs,
		RE:        re,
		ScoresLen: pos - start + 1,
	}
}

func parityCases() []caseSpec {
	cases := []caseSpec{
		makeSpec("full_f32_hd8", "f32", "none", 4, 2, 8, 5, 0, 6, 0),
		makeSpec("sliding_f32_hd8", "f32", "none", 6, 3, 8, 9, 6, 10, 0),
		makeSpec("ops_custom_f32_hd4", "f32", "scale", 2, 1, 4, 3, 0, 4, 0),
		makeSpec("ops_default_f32_hd8", "f32", "default", 4, 2, 8, 5, 0, 6, 0),
		makeSpec("ring_f32_hd8", "f32", "none", 4, 2, 8, 9, 0, 4, 0),
		makeSpec("ring_sliding_f32_hd8", "f32", "none", 6, 3, 8, 9, 6, 4, 0),
		makeSpec("softcap_f32_hd8", "f32", "none", 4, 2, 8, 5, 0, 6, 5),
		makeSpec("full_f16_hd8", "f16", "none", 4, 2, 8, 5, 0, 6, 0),
		makeSpec("sliding_f16_hd8", "f16", "none", 6, 3, 8, 9, 6, 10, 0),
		makeSpec("ring_f16_hd8", "f16", "none", 4, 2, 8, 9, 0, 4, 0),
		makeSpec("ring_sliding_f16_hd8", "f16", "none", 6, 3, 8, 9, 6, 4, 0),
		makeSpec("softcap_f16_hd8", "f16", "none", 4, 2, 8, 5, 0, 6, 5),
		makeSpec("full_q8_hd8", "q8", "none", 4, 2, 8, 5, 0, 6, 0),
		makeSpec("sliding_q8_hd8", "q8", "none", 6, 3, 8, 9, 6, 10, 0),
		makeSpec("ring_q8_hd8", "q8", "none", 4, 2, 8, 9, 0, 4, 0),
		makeSpec("ring_sliding_q8_hd8", "q8", "none", 6, 3, 8, 9, 6, 4, 0),
		makeSpec("softcap_q8_hd8", "q8", "none", 4, 2, 8, 5, 0, 6, 5),
		makeSpec("full_f32_hd12", "f32", "none", 4, 2, 12, 6, 0, 7, 0),
		makeSpec("sliding_f32_hd12", "f32", "none", 4, 2, 12, 8, 4, 9, 0),
		makeSpec("full_f16_hd12", "f16", "none", 4, 2, 12, 6, 0, 7, 0),
		makeSpec("full_q8_hd12", "q8", "none", 4, 2, 12, 6, 0, 7, 0),
		makeSpec("full_f32_hd4", "f32", "none", 4, 2, 4, 5, 0, 6, 0),
		makeSpec("gqa8_f32_hd8", "f32", "none", 8, 1, 8, 7, 0, 8, 0),
		makeSpec("full_f32_hd64", "f32", "none", 8, 2, 64, 31, 0, 32, 0),
		makeSpec("sliding_f16_hd64", "f16", "none", 8, 2, 64, 31, 16, 32, 0),
		makeSpec("full_q8_hd128", "q8", "none", 8, 2, 128, 31, 0, 32, 0),
	}
	// Head subset: only heads 1..2, and a scores buffer with slack.
	subset := makeSpec("subset_heads_f32_hd8", "f32", "none", 4, 2, 8, 5, 0, 6, 0)
	subset.RS, subset.RE = 1, 3
	cases = append(cases, subset)
	slack := makeSpec("extra_scores_f32_hd8", "f32", "none", 4, 2, 8, 5, 0, 6, 0)
	slack.ScoresLen = 6 + 9
	cases = append(cases, slack)
	// Signalling NaNs in the f16 cache; see injectSNaN.
	cases = append(cases, makeSpec("snan_f16_hd16", "f16", "none", 4, 2, 16, 5, 0, 6, 0))
	return cases
}

// patches adjust a built case's inputs after newBuilt fills them. Lookup only,
// so map order never matters.
var patches = map[string]func(*built){
	"snan_f16_hd16": injectSNaN,
}

// injectSNaN plants two signalling NaN halves (exponent all ones, quiet bit 9
// clear, nonzero payload) inside the eight-wide blocks the vector kernels
// convert. fp16ToF32 keeps the quiet bit clear; a hardware vcvtph2ps sets it.
// The K NaN sits in KV head 0, so it reaches every head of that group through
// the score dot and softmax; the V NaN sits in KV head 1, where only the
// value product and add see it, so the first group's NaNs cannot hide it.
func injectSNaN(b *built) {
	kv := b.spec.KvStride
	hd := b.spec.HeadDim
	b.k16[2*kv+0*hd+5] = 0x7d23 // +sNaN, payload 0x123
	b.v16[4*kv+1*hd+3] = 0xfd55 // -sNaN, payload 0x155
}

func benchCases() []caseSpec {
	var out []caseSpec
	for _, headDim := range []int{64, 128} {
		for _, window := range []struct {
			name string
			win  int
		}{{"full", 0}, {"slide", 128}} {
			start := 0
			if window.win > 0 {
				start = 256 - window.win + 1
			}
			for _, dtype := range []string{"f32", "f16", "q8"} {
				name := fmt.Sprintf("bench_hd%d_%s_%s", headDim, window.name, dtype)
				out = append(out, makeSpec(name, dtype, "none", 16, 4, headDim, 256, start, 257, 0))
			}
		}
	}
	return out
}

func writeF32(path string, x []float32) error {
	buf := make([]byte, 4*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return os.WriteFile(path, buf, 0o644)
}

func writeU16(path string, x []uint16) error {
	buf := make([]byte, 2*len(x))
	for i, v := range x {
		binary.LittleEndian.PutUint16(buf[i*2:], v)
	}
	return os.WriteFile(path, buf, 0o644)
}

func writeI8(path string, x []int8) error {
	buf := make([]byte, len(x))
	for i, v := range x {
		buf[i] = byte(v)
	}
	return os.WriteFile(path, buf, 0o644)
}

func dumpCase(outDir string, b *built) (caseSpec, error) {
	spec := b.spec
	join := func(name string) string { return filepath.Join(outDir, name) }
	assign := func(dst *string, suffix string) {
		*dst = spec.Name + suffix
	}
	assign(&spec.Q, ".q.bin")
	if err := writeF32(join(spec.Q), b.q); err != nil {
		return spec, err
	}
	switch spec.Dtype {
	case "f32":
		assign(&spec.CacheK, ".k.bin")
		assign(&spec.CacheV, ".v.bin")
		if err := writeF32(join(spec.CacheK), b.k); err != nil {
			return spec, err
		}
		if err := writeF32(join(spec.CacheV), b.v); err != nil {
			return spec, err
		}
	case "f16":
		assign(&spec.CacheK16, ".k16.bin")
		assign(&spec.CacheV16, ".v16.bin")
		if err := writeU16(join(spec.CacheK16), b.k16); err != nil {
			return spec, err
		}
		if err := writeU16(join(spec.CacheV16), b.v16); err != nil {
			return spec, err
		}
	case "q8":
		assign(&spec.CacheKQ8, ".kq8.bin")
		assign(&spec.CacheVQ8, ".vq8.bin")
		assign(&spec.KQ8S, ".kq8s.bin")
		assign(&spec.VQ8S, ".vq8s.bin")
		if err := writeI8(join(spec.CacheKQ8), b.kq8); err != nil {
			return spec, err
		}
		if err := writeI8(join(spec.CacheVQ8), b.vq8); err != nil {
			return spec, err
		}
		if err := writeF32(join(spec.KQ8S), b.kq8s); err != nil {
			return spec, err
		}
		if err := writeF32(join(spec.VQ8S), b.vq8s); err != nil {
			return spec, err
		}
	}
	assign(&spec.Out, ".out.bin")
	if err := writeF32(join(spec.Out), b.out); err != nil {
		return spec, err
	}
	return spec, nil
}

// timeCase returns the best single-call wall time over n timed runs.
func timeCase(b *built, n int) int64 {
	for range 20 {
		b.run()
	}
	best := int64(math.MaxInt64)
	for range n {
		start := time.Now()
		b.run()
		if d := time.Since(start).Nanoseconds(); d < best {
			best = d
		}
	}
	return best
}

func main() {
	outDir := flag.String("out", "", "output directory")
	iters := flag.Int("iters", 200, "timed runs per bench case")
	flag.Parse()
	if *outDir == "" {
		fmt.Fprintln(os.Stderr, "-out is required")
		os.Exit(2)
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	runtime.GOMAXPROCS(1)

	m := meta{Generator: "tools/attn-fixtures"}

	for _, spec := range parityCases() {
		b := newBuilt(spec)
		if patch, ok := patches[spec.Name]; ok {
			patch(b)
		}
		b.run()
		got, err := dumpCase(*outDir, b)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		m.Cases = append(m.Cases, got)
	}

	for _, spec := range benchCases() {
		b := newBuilt(spec)
		ns := timeCase(b, *iters)
		got, err := dumpCase(*outDir, b)
		if err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		got.GoNs = ns
		m.Benches = append(m.Benches, got)
	}

	data, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := os.WriteFile(filepath.Join(*outDir, "meta.json"), append(data, '\n'), 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}

	fmt.Printf("wrote %d parity cases and %d bench cases to %s\n", len(m.Cases), len(m.Benches), *outDir)
	for _, c := range m.Benches {
		fmt.Printf("  %-28s %8d ns\n", c.Name, c.GoNs)
	}
}
