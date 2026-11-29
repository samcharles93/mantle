//go:build ignore

// Command ops-fixtures dumps golden fixtures for the Rust elementwise and
// reduction ops port.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Each
// case is a deterministic input plus the output of the Go kernel, so the Rust
// port can be checked bit-for-bit and benchmarked on identical data.
//
// Run from the reference tree:
//
//	GOEXPERIMENT=simd go run ./tools/ops-fixtures -out /work/apps/mantle/rust/ops/fixtures
//
// Two helpers have no exported Go entry point and are transcribed from the
// source in this tool: layerNorm (vision_lfm3vl.go) and addScaled
// (attn_batch.go). Their transcriptions are line-for-line copies; the fixture
// records those outputs and is labelled as transcribed in the case name.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/backend/simd"
	"github.com/samcharles93/mantle/pkg/mcf"
)

type fixtureCase struct {
	Name string `json:"name"`
	Kind string `json:"kind"`
	Len  int    `json:"len,omitempty"`

	NHead   int `json:"n_head,omitempty"`
	HeadDim int `json:"head_dim,omitempty"`
	Pos     int `json:"pos,omitempty"`

	EpsBits       uint32 `json:"eps_bits,omitempty"`
	AttnScaleBits uint32 `json:"attn_scale_bits,omitempty"`
	ScaleBits     uint32 `json:"scale_bits,omitempty"`

	NormBeforeGate bool `json:"norm_before_gate,omitempty"`
	HasBias        bool `json:"has_bias,omitempty"`

	Dst     string `json:"dst,omitempty"`
	Src     string `json:"src,omitempty"`
	Weight  string `json:"weight,omitempty"`
	Bias    string `json:"bias,omitempty"`
	Gate    string `json:"gate,omitempty"`
	X       string `json:"x,omitempty"`
	B       string `json:"b,omitempty"`
	InvFreq string `json:"inv_freq,omitempty"`
	Out     string `json:"out"`
}

type meta struct {
	Generator string        `json:"generator"`
	Commit    string        `json:"commit"`
	Cases     []fixtureCase `json:"cases"`
}

var (
	outDir  string
	rng     *rand.Rand
	fixture meta
	timings = map[string]int64{}
	sink    float32

	// Iteration counts follow the kernel fixtures: bigger vectors get fewer
	// repeats so the whole run stays bounded.
	itersOverride int
)

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/ops/fixtures", "fixture output directory")
	iters := flag.Int("iters", 0, "override timing iterations (0 = size dependent)")
	flag.Parse()
	outDir = *out
	itersOverride = *iters

	runtime.GOMAXPROCS(1)
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		fail("create output dir: %v", err)
	}

	rng = rand.New(rand.NewSource(0xC0FFEE))
	fixture = meta{Generator: "tools/ops-fixtures", Commit: "599c250"}

	genScalarUnary()
	genSoftmax()
	genAdd()
	genAddScaled()
	genDot()
	genRMSNorm()
	genRMSNormGated()
	genLayerNorm()
	genRoPE()
	genVecActivations()

	writeJSON(filepath.Join(outDir, "meta.json"), fixture)
	writeJSON(filepath.Join(outDir, "go_timings.json"), timings)
	fmt.Printf("wrote %d cases to %s\n", len(fixture.Cases), outDir)
}

func addCase(c fixtureCase, ns int64) {
	fixture.Cases = append(fixture.Cases, c)
	timings[c.Name] = ns
	fmt.Printf("%-32s %8d ns\n", c.Name, ns)
}

func iters(n int) int {
	if itersOverride > 0 {
		return itersOverride
	}
	switch {
	case n >= 1<<20:
		return 60
	case n >= 1<<14:
		return 400
	default:
		return 4000
	}
}

func timeWithRestore(n int, restore func(), f func()) int64 {
	it := iters(n)
	for range 3 {
		if restore != nil {
			restore()
		}
		f()
	}
	best := int64(math.MaxInt64)
	for range it {
		if restore != nil {
			restore()
		}
		start := time.Now()
		f()
		if d := time.Since(start).Nanoseconds(); d < best {
			best = d
		}
	}
	return best
}

// edgeValues mixes the values the port must reproduce exactly: signed zeros,
// subnormals, the fast-exp clamp boundaries, and ordinary magnitudes. The tail
// is a deterministic pseudo-random fill.
func edgeValues(n int) []float32 {
	base := []float32{
		0,
		float32(math.Copysign(0, -1)),
		math.SmallestNonzeroFloat32,
		-math.SmallestNonzeroFloat32,
		1e-45, -1e-45,
		1e-38, -1e-38,
		1e-30, -1e-30,
		1, -1,
		0.5, -0.5,
		2, -2,
		10, -10,
		10.000001, -10.000001,
		20, -20,
		88, -88,
		88.00001, -88.00001,
		3.4028235e38, -3.4028235e38,
		1e30, -1e30,
		1e20, -1e20,
		0.1, -0.1,
		0.33333334, 3.1415927, -3.1415927,
		2.7182817, 1234.5, -1234.5,
		0.0001, -0.0001,
		0.7071068, -0.7071068,
	}
	out := make([]float32, n)
	for i := range out {
		if i < len(base) {
			out[i] = base[i]
		} else {
			out[i] = rng.Float32()*4 - 2
		}
	}
	return out
}

// moderateValues avoids overflowing a sum of products while still covering
// zeros, subnormals and both signs.
func moderateValues(n int) []float32 {
	base := []float32{
		0, float32(math.Copysign(0, -1)),
		math.SmallestNonzeroFloat32, -math.SmallestNonzeroFloat32,
		1e-30, -1e-30, 1e-20, -1e-20,
		1, -1, 0.5, -0.5, 2, -2,
		1e10, -1e10, 1e15, -1e15,
		0.1, -0.1, 3.1415927, -3.1415927,
	}
	out := make([]float32, n)
	for i := range out {
		if i < len(base) {
			out[i] = base[i]
		} else {
			out[i] = rng.Float32()*4 - 2
		}
	}
	return out
}

func weightValues(n int) []float32 {
	base := []float32{
		0, 1, -1, 0.5, -0.5, 2, -2,
		1e-8, -1e-8, 1e-30, -1e-30,
		0.1, -0.1, 3.1415927, -3.1415927,
	}
	out := make([]float32, n)
	for i := range out {
		if i < len(base) {
			out[i] = base[i]
		} else {
			out[i] = rng.Float32()*2 - 1
		}
	}
	return out
}

func genScalarUnary() {
	const n = 4096
	x := edgeValues(n)
	unary := func(name, kind string, fn func(float32) float32) {
		out := make([]float32, n)
		for i, v := range x {
			out[i] = fn(v)
		}
		c := fixtureCase{Name: name, Kind: kind, Len: n, X: name + ".x.bin", Out: name + ".out.bin"}
		writeF32(filepath.Join(outDir, c.X), x)
		writeF32(filepath.Join(outDir, c.Out), out)
		ns := timeWithRestore(n, nil, func() {
			var s float32
			for _, v := range x {
				s += fn(v)
			}
			sink = s
		})
		addCase(c, ns)
	}
	unary("fast_exp", "fast_exp", core.FastExp)
	unary("sigmoid", "sigmoid", simd.Sigmoid)
	unary("silu", "silu", simd.Silu)
	unary("gelu", "gelu", simd.Gelu)
	unary("softplus", "softplus", simd.Softplus)
}

func genSoftmax() {
	for _, n := range []int{1, 7, 8, 9, 33, 128, 1000} {
		name := fmt.Sprintf("softmax_%d", n)
		x := edgeValues(n)
		work := make([]float32, n)
		copy(work, x)
		simd.Softmax(work)
		c := fixtureCase{Name: name, Kind: "softmax", Len: n, X: name + ".x.bin", Out: name + ".out.bin"}
		writeF32(filepath.Join(outDir, c.X), x)
		writeF32(filepath.Join(outDir, c.Out), work)
		restore := func() { copy(work, x) }
		ns := timeWithRestore(n, restore, func() { simd.Softmax(work) })
		addCase(c, ns)
	}
}

func genAdd() {
	for _, n := range []int{1, 7, 8, 40, 1000, 4096} {
		name := fmt.Sprintf("add_%d", n)
		dst := edgeValues(n)
		src := moderateValues(n)
		work := make([]float32, n)
		copy(work, dst)
		simd.Add(work, src)
		c := fixtureCase{Name: name, Kind: "add", Len: n, Dst: name + ".dst.bin", Src: name + ".src.bin", Out: name + ".out.bin"}
		writeF32(filepath.Join(outDir, c.Dst), dst)
		writeF32(filepath.Join(outDir, c.Src), src)
		writeF32(filepath.Join(outDir, c.Out), work)
		restore := func() { copy(work, dst) }
		ns := timeWithRestore(n, restore, func() { simd.Add(work, src) })
		addCase(c, ns)
	}
}

// addScaled has no exported entry point; transcribed from attn_batch.go:220.
func addScaledGo(dst, src []float32, scale float32) {
	if scale == 1 {
		simd.Add(dst, src)
		return
	}
	for i := range src {
		dst[i] += src[i] * scale
	}
}

func genAddScaled() {
	n := 4096
	for _, scale := range []float32{1, 0.5, -1.5, 2} {
		name := fmt.Sprintf("add_scaled_%g", scale)
		dst := edgeValues(n)
		src := moderateValues(n)
		work := make([]float32, n)
		copy(work, dst)
		addScaledGo(work, src, scale)
		c := fixtureCase{
			Name: name, Kind: "add_scaled", Len: n,
			ScaleBits: math.Float32bits(scale),
			Dst:       name + ".dst.bin", Src: name + ".src.bin", Out: name + ".out.bin",
		}
		writeF32(filepath.Join(outDir, c.Dst), dst)
		writeF32(filepath.Join(outDir, c.Src), src)
		writeF32(filepath.Join(outDir, c.Out), work)
		restore := func() { copy(work, dst) }
		ns := timeWithRestore(n, restore, func() { addScaledGo(work, src, scale) })
		addCase(c, ns)
	}
}

func genDot() {
	for _, n := range []int{1, 7, 8, 16, 40, 1000, 4096} {
		name := fmt.Sprintf("dot_%d", n)
		a := moderateValues(n)
		b := moderateValues(n)
		out := []float32{simd.Dot(a, b)}
		c := fixtureCase{Name: name, Kind: "dot", Len: n, X: name + ".a.bin", B: name + ".b.bin", Out: name + ".out.bin"}
		writeF32(filepath.Join(outDir, c.X), a)
		writeF32(filepath.Join(outDir, c.B), b)
		writeF32(filepath.Join(outDir, c.Out), out)
		ns := timeWithRestore(n, nil, func() { sink = simd.Dot(a, b) })
		addCase(c, ns)
	}
}

func genRMSNorm() {
	cases := []struct {
		n   int
		eps float32
	}{
		{1, 1e-6}, {7, 1e-6}, {8, 1e-6}, {9, 1e-6}, {40, 1e-5}, {512, 1e-6},
	}
	for _, tc := range cases {
		name := fmt.Sprintf("rms_norm_%d", tc.n)
		src := edgeValues(tc.n)
		weight := weightValues(tc.n)
		dst := make([]float32, tc.n)
		simd.RMSNorm(dst, src, weight, tc.eps)
		c := fixtureCase{
			Name: name, Kind: "rms_norm", Len: tc.n,
			EpsBits: math.Float32bits(tc.eps),
			Src:     name + ".src.bin", Weight: name + ".weight.bin", Out: name + ".out.bin",
		}
		writeF32(filepath.Join(outDir, c.Src), src)
		writeF32(filepath.Join(outDir, c.Weight), weight)
		writeF32(filepath.Join(outDir, c.Out), dst)
		ns := timeWithRestore(tc.n, nil, func() { simd.RMSNorm(dst, src, weight, tc.eps) })
		addCase(c, ns)
	}

	// All-zero input exercises the eps-only denominator.
	name := "rms_norm_zeros_40"
	src := make([]float32, 40)
	weight := weightValues(40)
	dst := make([]float32, 40)
	eps := float32(1e-6)
	simd.RMSNorm(dst, src, weight, eps)
	c := fixtureCase{
		Name: name, Kind: "rms_norm", Len: 40,
		EpsBits: math.Float32bits(eps),
		Src:     name + ".src.bin", Weight: name + ".weight.bin", Out: name + ".out.bin",
	}
	writeF32(filepath.Join(outDir, c.Src), src)
	writeF32(filepath.Join(outDir, c.Weight), weight)
	writeF32(filepath.Join(outDir, c.Out), dst)
	addCase(c, 0)
}

func genRMSNormGated() {
	n := 40
	eps := float32(1e-5)
	src := edgeValues(n)
	gate := edgeValues(n)
	weight := weightValues(n)
	for _, before := range []bool{true, false} {
		name := fmt.Sprintf("rms_norm_gated_before_%t", before)
		dst := make([]float32, n)
		simd.RMSNormGated(dst, src, gate, weight, eps, before)
		c := fixtureCase{
			Name: name, Kind: "rms_norm_gated", Len: n,
			EpsBits: math.Float32bits(eps), NormBeforeGate: before,
			Src: name + ".src.bin", Gate: name + ".gate.bin",
			Weight: name + ".weight.bin", Out: name + ".out.bin",
		}
		writeF32(filepath.Join(outDir, c.Src), src)
		writeF32(filepath.Join(outDir, c.Gate), gate)
		writeF32(filepath.Join(outDir, c.Weight), weight)
		writeF32(filepath.Join(outDir, c.Out), dst)
		ns := timeWithRestore(n, nil, func() {
			simd.RMSNormGated(dst, src, gate, weight, eps, before)
		})
		addCase(c, ns)
	}
}

// layerNorm has no exported entry point; transcribed from vision_lfm3vl.go:631.
// The signature keeps the Go order (src, dst) and writes into a caller-provided
// dst so timing measures the kernel rather than an allocation.
func layerNormGo(src, dst, weight, bias []float32, eps float32) {
	n := len(src)
	var mean float32
	for _, v := range src {
		mean += v
	}
	mean /= float32(n)
	var varAcc float32
	for _, v := range src {
		d := v - mean
		varAcc += d * d
	}
	varAcc /= float32(n)
	scale := 1.0 / float32(math.Sqrt(float64(varAcc+eps)))
	for i, v := range src {
		b := float32(0)
		if len(bias) > i {
			b = bias[i]
		}
		dst[i] = (v-mean)*scale*weight[i] + b
	}
}

func genLayerNorm() {
	for _, tc := range []struct {
		n        int
		withBias bool
		eps      float32
	}{
		{1, true, 1e-5},
		{7, false, 1e-5},
		{8, true, 1e-5},
		{40, true, 1e-6},
		{40, false, 1e-6},
	} {
		name := fmt.Sprintf("layer_norm_%d_bias_%t", tc.n, tc.withBias)
		src := edgeValues(tc.n)
		weight := weightValues(tc.n)
		var bias []float32
		if tc.withBias {
			bias = weightValues(tc.n)
		}
		out := make([]float32, tc.n)
		layerNormGo(src, out, weight, bias, tc.eps)
		c := fixtureCase{
			Name: name, Kind: "layer_norm", Len: tc.n,
			EpsBits: math.Float32bits(tc.eps), HasBias: tc.withBias,
			Src: name + ".src.bin", Weight: name + ".weight.bin", Out: name + ".out.bin",
		}
		if tc.withBias {
			c.Bias = name + ".bias.bin"
			writeF32(filepath.Join(outDir, c.Bias), bias)
		}
		writeF32(filepath.Join(outDir, c.Src), src)
		writeF32(filepath.Join(outDir, c.Weight), weight)
		writeF32(filepath.Join(outDir, c.Out), out)
		ns := timeWithRestore(tc.n, nil, func() {
			layerNormGo(src, out, weight, bias, tc.eps)
			var s float32
			for _, v := range out {
				s += v
			}
			sink = s
		})
		addCase(c, ns)
	}
}

func ropeInvFreq(headDim, half int) []float64 {
	inv := make([]float64, half)
	for i := range inv {
		inv[i] = 1.0 / math.Pow(10000, float64(2*i)/float64(headDim))
	}
	return inv
}

func genRoPE() {
	cases := []struct {
		name    string
		nHead   int
		headDim int
		half    int
		pos     int
		scale   float32
	}{
		{"rope_hd8_half4_scalar", 2, 8, 4, 7, 1},
		{"rope_hd16_half8", 2, 16, 8, 12345, 1},
		{"rope_hd32_half16_scaled", 3, 32, 16, 42, 0.5},
		{"rope_hd32_half8_zerotail", 2, 32, 8, 99, 1},
		{"rope_scale_zero_means_one", 1, 16, 8, 5, 0},
		{"rope_pos0", 2, 16, 8, 0, 1},
		// Above 2^29 Go's trig reduction switches to Payne-Hanek; the decoders
		// never get there, but the port includes it and this pins it down.
		{"rope_huge_pos", 2, 16, 8, 1 << 40, 1},
	}
	for _, tc := range cases {
		xlen := tc.nHead * tc.headDim
		x := edgeValues(xlen)
		inv := ropeInvFreq(tc.headDim, tc.half)
		work := make([]float32, xlen)
		copy(work, x)
		simd.ApplyRoPE(work, tc.nHead, tc.headDim, tc.pos, inv, tc.scale)
		c := fixtureCase{
			Name: tc.name, Kind: "rope", Len: xlen,
			NHead: tc.nHead, HeadDim: tc.headDim, Pos: tc.pos,
			AttnScaleBits: math.Float32bits(tc.scale),
			X:             tc.name + ".x.bin", InvFreq: tc.name + ".inv_freq.bin",
			Out: tc.name + ".out.bin",
		}
		writeF32(filepath.Join(outDir, c.X), x)
		writeF64(filepath.Join(outDir, c.InvFreq), inv)
		writeF32(filepath.Join(outDir, c.Out), work)
		restore := func() { copy(work, x) }
		ns := timeWithRestore(xlen, restore, func() {
			simd.ApplyRoPE(work, tc.nHead, tc.headDim, tc.pos, inv, tc.scale)
		})
		addCase(c, ns)
	}
}

// activationDriverOps replaces the FFN projections around the activation with
// pass-through copies, so the fixture records the activation kernel's exact
// output (including the sign of zero) instead of a matvec of it. The shared
// FFN code still runs its real AVX2 fastSigmoid/fastSilu/fastGelu loop.
type activationDriverOps struct {
	simd.DefaultOps
	gate, up, down *simd.Mat
}

func (o *activationDriverOps) MatVec(dst []float32, w *simd.Mat, x []float32) {
	switch w {
	case o.gate, o.up:
		// Both projections are R x 1; the single input is 1.0.
		for i := range dst {
			dst[i] = w.Data[i*w.Stride]
		}
	case o.down:
		copy(dst, x)
	default:
		o.DefaultOps.MatVec(dst, w, x)
	}
}

func (o *activationDriverOps) MatVecWithQuant(dst []float32, w *simd.Mat, x []float32, qx *core.QuantVec) {
	o.MatVec(dst, w, x)
}

// genVecActivations drives the AVX2 fastSigmoid/fastSilu/fastGelu vector path
// through the exported FFN entry point. Pass-through projections make the FFN's
// output equal to the activation of the gate row. Chunks of 8 use the vector
// kernel, the tail uses the scalar one, exactly as FFN does.
func genVecActivations() {
	for _, act := range []string{"silu", "gelu"} {
		for _, n := range []int{8, 13, 40} {
			name := fmt.Sprintf("%s_vec_%d", act, n)
			gate := edgeValues(n)

			inst := &simd.Instance{
				Config: &simd.ModelConfig{Config: simd.Config{HiddenAct: act}},
				Scratch: simd.ScratchBuffers{
					FfnUp:   make([]float32, n),
					FfnGate: make([]float32, n),
					FfnAct:  make([]float32, n),
					Tmp2:    make([]float32, n),
				},
			}
			inst.BindDefaultOps()

			upData := make([]float32, n)
			for i := range upData {
				upData[i] = 1
			}
			downData := make([]float32, n*n)
			for i := range n {
				downData[i*n+i] = 1
			}
			up := simd.Mat{R: n, C: 1, Stride: 1, DType: mcf.DTypeF32, Data: upData}
			gateMat := simd.Mat{R: n, C: 1, Stride: 1, DType: mcf.DTypeF32, Data: gate}
			down := simd.Mat{R: n, C: n, Stride: n, DType: mcf.DTypeF32, Data: downData}
			layer := simd.Layer{FfnUp: &up, FfnGate: &gateMat, FfnDown: &down}
			inst.SetOps(&activationDriverOps{gate: &gateMat, up: &up, down: &down})

			out := simd.FFN(inst, &layer, []float32{1})

			c := fixtureCase{
				Name: name, Kind: act + "_vec", Len: n,
				X: name + ".gate.bin", Out: name + ".out.bin",
			}
			writeF32(filepath.Join(outDir, c.X), gate)
			writeF32(filepath.Join(outDir, c.Out), out)
			// Timed through FFN, which includes the two input projections and
			// the down projection. The Rust bench does not have those kernels,
			// so this case is parity-only (ns 0) and is omitted from the table.
			addCase(c, 0)
		}
	}
}

func writeJSON(path string, v any) {
	data, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		fail("marshal %s: %v", path, err)
	}
	if err := os.WriteFile(path, append(data, '\n'), 0o644); err != nil {
		fail("write %s: %v", path, err)
	}
}

func writeF32(path string, v []float32) {
	buf := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	writeFile(path, buf)
}

func writeF64(path string, v []float64) {
	buf := make([]byte, len(v)*8)
	for i, f := range v {
		binary.LittleEndian.PutUint64(buf[i*8:], math.Float64bits(f))
	}
	writeFile(path, buf)
}

func writeFile(path string, buf []byte) {
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		fail("write %s: %v", path, err)
	}
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "ops-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
