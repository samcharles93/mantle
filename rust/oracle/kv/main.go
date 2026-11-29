//go:build ignore

// Command kv-fixtures dumps KV cache store cases from the Go implementation
// for the Rust parity test.
//
// Run from the reference tree:
//
//	go run ./tools/kv-fixtures -out /work/apps/mantle/rust/engine/fixtures
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/backend/simd"
)

const dtypeF32 = "f32"
const dtypeF16 = "f16"
const dtypeQ8 = "q8"

type storeJSON struct {
	Pos int      `json:"pos"`
	K   []uint32 `json:"k"`
	V   []uint32 `json:"v"`
}

type caseJSON struct {
	Name    string      `json:"name"`
	Dtype   string      `json:"dtype"`
	Stride  int         `json:"stride"`
	CacheL  int         `json:"cache_len"`
	Stores  []storeJSON `json:"stores"`
	Cap     int         `json:"cap"`
	KF32    []uint32    `json:"k_f32,omitempty"`
	VF32    []uint32    `json:"v_f32,omitempty"`
	K16     []uint16    `json:"k_f16,omitempty"`
	V16     []uint16    `json:"v_f16,omitempty"`
	KQ8     []int32     `json:"k_q8,omitempty"`
	VQ8     []int32     `json:"v_q8,omitempty"`
	KScales []uint32    `json:"k_q8_scales,omitempty"`
	VScales []uint32    `json:"v_q8_scales,omitempty"`
}

func fbits(v float32) uint32 { return math.Float32bits(v) }

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/engine/fixtures", "output directory")
	flag.Parse()
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("mkdir: %v", err)
	}

	nan := math.Float32frombits(0x7FC00001)
	inf := float32(math.Inf(1))

	cases := []caseJSON{}

	cases = append(cases, run("f32_full", dtypeF32, 8, 1024, []storeInput{
		{pos: 0, k: vec8(0.1, -0.2, 0.3, -0.4, 0.0, -0.0, 1.5, -1.5)},
		{pos: 1, k: vec8(2.0, -3.0, 0.25, -0.125, 7.0, -7.0, 0.5, -0.5)},
		{pos: 2, k: vec8(1, 2, 3, 4, 5, 6, 7, 8)},
		{pos: 300, k: vec8(-1, -2, -3, -4, -5, -6, -7, -8)},
	}))
	cases = append(cases, run("f16_specials", dtypeF16, 16, 1024, []storeInput{
		{pos: 0, k: []float32{0, float32(math.Copysign(0, -1)), 1.0 / 3.0, 1e-8, 70000, -70000, nan, inf, -inf, 0.1, 65504, 65520, -1.5, 1e-5, 2.0, -2.0}},
		{pos: 1, k: []float32{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}},
	}))
	cases = append(cases, run("q8_mixed", dtypeQ8, 8, 1024, []storeInput{
		{pos: 0, k: vec8(1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.0, 0.0)},
		{pos: 1, k: vec8(0, 0, 0, 0, 0, 0, 0, 0)},
		{pos: 2, k: vec8(-10, -9, -8, -7, -6, -5, -4, -3)},
		{pos: 300, k: vec8(0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008)},
	}))
	cases = append(cases, run("f32_ring", dtypeF32, 4, 4, []storeInput{
		{pos: 0, k: vec4(1, 2, 3, 4)},
		{pos: 1, k: vec4(5, 6, 7, 8)},
		{pos: 2, k: vec4(9, 10, 11, 12)},
		{pos: 3, k: vec4(13, 14, 15, 16)},
		{pos: 4, k: vec4(17, 18, 19, 20)},
		{pos: 5, k: vec4(21, 22, 23, 24)},
	}))
	cases = append(cases, run("f16_ring", dtypeF16, 4, 4, []storeInput{
		{pos: 0, k: vec4(1.0/3.0, -1e-8, 70000, 0.1)},
		{pos: 4, k: vec4(2.0/3.0, -0.5, 65520, -0.1)},
		{pos: 5, k: vec4(-1.0/3.0, 1e-8, -70000, 0.0)},
	}))
	cases = append(cases, run("q8_ring", dtypeQ8, 4, 4, []storeInput{
		{pos: 0, k: vec4(1, -1, 0.5, -0.5)},
		{pos: 4, k: vec4(0, 0, 0, 0)},
		{pos: 5, k: vec4(-100, 50, -25, 12.5)},
	}))

	data, err := json.Marshal(struct {
		Cases []caseJSON `json:"cases"`
	}{cases})
	if err != nil {
		fail("marshal: %v", err)
	}
	if err := os.WriteFile(filepath.Join(*out, "kv_cases.json"), data, 0o644); err != nil {
		fail("write: %v", err)
	}
	fmt.Printf("wrote %d cases to %s\n", len(cases), *out)
}

type storeInput struct {
	pos int
	k   []float32
}

func run(name, dtype string, stride, cacheLen int, inputs []storeInput) caseJSON {
	cache := core.AttnCache{KvStride: stride, CacheLen: cacheLen}
	switch dtype {
	case dtypeF32:
		cache.K, cache.V = []float32{}, []float32{}
	case dtypeF16:
		cache.K16, cache.V16 = []uint16{}, []uint16{}
	case dtypeQ8:
		cache.KQ8, cache.VQ8 = []int8{}, []int8{}
		cache.KQ8S, cache.VQ8S = []float32{}, []float32{}
	default:
		fail("unknown dtype %q", dtype)
	}
	ops := &simd.DefaultOps{}
	c := caseJSON{Name: name, Dtype: dtype, Stride: stride, CacheL: cacheLen}
	for i, in := range inputs {
		cp := in.pos
		if cacheLen > 0 {
			cp = in.pos % cacheLen
		}
		cache.EnsurePos(cp)
		// Distinct K and V so a swapped write would show.
		v := make([]float32, len(in.k))
		for j, x := range in.k {
			v[j] = x * 0.5
		}
		ops.StoreKV(0, cp, stride, cache.K, cache.V, cache.K16, cache.V16,
			cache.KQ8, cache.VQ8, cache.KQ8S, cache.VQ8S, in.k, v)
		c.Stores = append(c.Stores, storeJSON{Pos: cp, K: bits(in.k), V: bits(v)})
		_ = i
	}
	c.Cap = cache.Cap
	switch dtype {
	case dtypeF32:
		c.KF32, c.VF32 = bits(cache.K), bits(cache.V)
	case dtypeF16:
		c.K16, c.V16 = cache.K16, cache.V16
	case dtypeQ8:
		c.KQ8 = i8to32(cache.KQ8)
		c.VQ8 = i8to32(cache.VQ8)
		c.KScales, c.VScales = bits(cache.KQ8S), bits(cache.VQ8S)
	}
	return c
}

func bits(v []float32) []uint32 {
	out := make([]uint32, len(v))
	for i, x := range v {
		out[i] = fbits(x)
	}
	return out
}

func i8to32(v []int8) []int32 {
	out := make([]int32, len(v))
	for i, x := range v {
		out[i] = int32(x)
	}
	return out
}

func vec4(a, b, c, d float32) []float32 { return []float32{a, b, c, d} }
func vec8(a, b, c, d, e, f, g, h float32) []float32 {
	return []float32{a, b, c, d, e, f, g, h}
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "kv-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
