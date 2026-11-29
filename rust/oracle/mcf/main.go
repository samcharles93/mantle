//go:build ignore

// Command mcf-fixtures dumps golden fixtures for the Rust kernel port.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Each
// case is a deterministic input plus the output of the Go kernel, so the Rust
// port can be checked bit-for-bit and benchmarked on identical data.
//
// Run from the reference tree:
//
//	go run ./tools/mcf-fixtures -out /work/apps/mantle/rust/fixtures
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
	Name         string `json:"name"`
	Kind         string `json:"kind"`
	Rows         int    `json:"rows"`
	Cols         int    `json:"cols"`
	Stride       int    `json:"stride,omitempty"`
	BlocksPerRow int    `json:"blocks_per_row,omitempty"`
	Weights      string `json:"weights,omitempty"`
	X            string `json:"x,omitempty"`
	Q            string `json:"q,omitempty"`
	WScales      string `json:"w_scales,omitempty"`
	XQ16         string `json:"x_q16,omitempty"`
	XScales      string `json:"x_scales,omitempty"`
	Out          string `json:"out"`
}

type meta struct {
	Generator string        `json:"generator"`
	Commit    string        `json:"commit"`
	Cases     []fixtureCase `json:"cases"`
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/fixtures", "fixture output directory")
	iters := flag.Int("iters", 0, "override timing iterations (0 = size dependent)")
	procs := flag.Int("procs", 1, "GOMAXPROCS used for timings (negative = all cores)")
	timingsName := flag.String("timings", "go_timings.json", "timings file name inside -out")
	flag.Parse()

	if *procs < 0 {
		runtime.GOMAXPROCS(runtime.NumCPU())
	} else {
		runtime.GOMAXPROCS(*procs)
	}

	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("create output dir: %v", err)
	}

	rng := rand.New(rand.NewSource(0xC0FFEE))
	m := meta{Generator: "tools/mcf-fixtures", Commit: "599c250"}
	timings := map[string]int64{}

	add := func(c fixtureCase, ns int64) {
		m.Cases = append(m.Cases, c)
		timings[c.Name] = ns
		fmt.Printf("%-22s %5dx%-5d %8d ns\n", c.Name, c.Rows, c.Cols, ns)
	}

	for _, sz := range []struct{ rows, cols int }{
		{2048, 2048},
		{9, 40},
		{37, 37},
		{3, 13},
	} {
		c, ns := bf16Case(*out, rng, fmt.Sprintf("bf16_%dx%d", sz.rows, sz.cols), sz.rows, sz.cols, *iters)
		add(c, ns)
	}

	for _, sz := range []struct{ rows, cols int }{
		{2048, 2048},
		{5, 96},
		{3, 32},
	} {
		c, ns := quantCase(*out, rng, fmt.Sprintf("q8_%dx%d", sz.rows, sz.cols), sz.rows, sz.cols, *iters)
		add(c, ns)
	}

	writeJSON(filepath.Join(*out, "meta.json"), m)
	writeJSON(filepath.Join(*out, *timingsName), timings)
	fmt.Printf("wrote %d cases to %s\n", len(m.Cases), *out)
}

func bf16Case(dir string, rng *rand.Rand, name string, rows, cols, iters int) (fixtureCase, int64) {
	u16s := make([]uint16, rows*cols)
	raw := make([]byte, rows*cols*2)
	for i := range u16s {
		v := randBF16(rng)
		u16s[i] = v
		binary.LittleEndian.PutUint16(raw[i*2:], v)
	}
	x := make([]float32, cols)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	dst := make([]float32, rows)
	w := simd.Mat{R: rows, C: cols, Stride: cols, DType: mcf.DTypeBF16, Raw: raw}

	ns := timeKernel(rows, cols, iters, func() {
		simd.MatVec(dst, &w, x)
	})

	c := fixtureCase{Name: name, Kind: "bf16", Rows: rows, Cols: cols, Stride: cols}
	c.Weights = name + ".weights.bin"
	c.X = name + ".x.bin"
	c.Out = name + ".out.bin"
	writeU16(filepath.Join(dir, c.Weights), u16s)
	writeF32(filepath.Join(dir, c.X), x)
	writeF32(filepath.Join(dir, c.Out), dst)
	return c, ns
}

func quantCase(dir string, rng *rand.Rand, name string, rows, cols, iters int) (fixtureCase, int64) {
	bpr := (cols + 31) / 32
	if cols%32 != 0 {
		fail("quant case %s: cols must be a multiple of 32", name)
	}

	q := make([]int8, rows*cols)
	wscales := make([]float32, rows*bpr)
	block := make([]float32, 32)
	idx := make([]int32, 32)
	for r := range rows {
		for b := range bpr {
			for i := range block {
				block[i] = rng.Float32()*2 - 1
			}
			scale := quantizeBlock(block, 127, idx)
			base := r*cols + b*32
			for i := range 32 {
				q[base+i] = int8(clamp(idx[i], -127, 127))
			}
			wscales[r*bpr+b] = scale
		}
	}

	x := make([]float32, cols)
	for i := range x {
		x[i] = rng.Float32()*2 - 1
	}
	xq8 := make([]int8, cols)
	xq16 := make([]int16, cols)
	xscales := make([]float32, bpr)
	for b := range bpr {
		blk := x[b*32 : b*32+32]
		scale := quantizeBlock(blk, 32767, idx)
		for i := range 32 {
			xq16[b*32+i] = int16(idx[i])
			xq8[b*32+i] = int8(clamp(idx[i], -127, 127))
		}
		xscales[b] = scale
	}

	dst := make([]float32, rows)
	w := simd.Mat{
		R: rows, C: cols, Stride: cols, DType: mcf.DTypeQ8,
		Raw:   make([]byte, 64),
		Quant: &core.QuantCache{Q: q, Scales: wscales, BlocksPerRow: bpr},
	}
	sv := core.QuantVec{Q: xq8, Q16: xq16, Scales: xscales, Blocks: bpr}

	ns := timeKernel(rows, cols, iters, func() {
		simd.MatVecWithQuant(dst, &w, x, &sv)
	})

	c := fixtureCase{Name: name, Kind: "quant_cached", Rows: rows, Cols: cols, BlocksPerRow: bpr}
	c.Q = name + ".q.bin"
	c.WScales = name + ".w_scales.bin"
	c.XQ16 = name + ".x_q16.bin"
	c.XScales = name + ".x_scales.bin"
	c.Out = name + ".out.bin"
	writeI8(filepath.Join(dir, c.Q), q)
	writeF32(filepath.Join(dir, c.WScales), wscales)
	writeI16(filepath.Join(dir, c.XQ16), xq16)
	writeF32(filepath.Join(dir, c.XScales), xscales)
	writeF32(filepath.Join(dir, c.Out), dst)
	return c, ns
}

func randBF16(rng *rand.Rand) uint16 {
	sign := uint16(rng.Intn(2)) << 15
	exp := uint16(118+rng.Intn(14)) << 7
	mant := uint16(rng.Intn(128))
	return sign | exp | mant
}

func quantizeBlock(x []float32, denom float32, out []int32) float32 {
	var amax float32
	for _, v := range x {
		if a := float32(math.Abs(float64(v))); a > amax {
			amax = a
		}
	}
	scale := amax / denom
	if scale == 0 {
		scale = 1
	}
	for i, v := range x {
		out[i] = int32(math.Round(float64(v / scale)))
	}
	return scale
}

func clamp(v, lo, hi int32) int32 {
	return min(max(v, lo), hi)
}

func timeKernel(rows, cols, iters int, f func()) int64 {
	if iters <= 0 {
		work := rows * cols
		switch {
		case work >= 1<<20:
			iters = 60
		case work >= 1<<14:
			iters = 400
		default:
			iters = 4000
		}
	}
	for range 3 {
		f()
	}
	best := time.Duration(math.MaxInt64)
	for range iters {
		start := time.Now()
		f()
		if d := time.Since(start); d < best {
			best = d
		}
	}
	return best.Nanoseconds()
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

func writeU16(path string, v []uint16) {
	buf := make([]byte, len(v)*2)
	for i, x := range v {
		binary.LittleEndian.PutUint16(buf[i*2:], x)
	}
	writeFile(path, buf)
}

func writeI16(path string, v []int16) {
	buf := make([]byte, len(v)*2)
	for i, x := range v {
		binary.LittleEndian.PutUint16(buf[i*2:], uint16(x))
	}
	writeFile(path, buf)
}

func writeF32(path string, v []float32) {
	buf := make([]byte, len(v)*4)
	for i, f := range v {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(f))
	}
	writeFile(path, buf)
}
func writeI8(path string, v []int8) {
	buf := make([]byte, len(v))
	for i, b := range v {
		buf[i] = byte(b)
	}
	writeFile(path, buf)
}

func writeFile(path string, buf []byte) {
	if err := os.WriteFile(path, buf, 0o644); err != nil {
		fail("write %s: %v", path, err)
	}
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "mcf-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
