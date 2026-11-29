//go:build ignore

// Command gemm-fixtures dumps golden fixtures for the Rust port of the batched
// (multi-row activation) GEMM family, and records the Go timings the Rust
// benchmark compares against.
//
// It lives in the frozen Go reference tree and writes into the Rust tree. Each
// case is a deterministic input plus the output of the Go entry point, so the
// Rust port can be checked bit-for-bit.
//
// Run from the reference tree:
//
//	GOEXPERIMENT=simd go run ./tools/gemm-fixtures \
//	    -out /work/apps/mantle/rust/gemm/fixtures
//
// The first process times single-core (GOMAXPROCS=1) and then re-executes
// itself with GOMAXPROCS set to the physical core count to time the all-core
// path into go_timings_multi.json. Two processes are needed because the Go
// matvec pool is created lazily from GOMAXPROCS and cannot shrink.
package main

import (
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/samcharles93/mantle/internal/backend/core"
	"github.com/samcharles93/mantle/internal/backend/simd"
	"github.com/samcharles93/mantle/pkg/mcf"
)

type fixture struct {
	Name   string `json:"name"`
	Kind   string `json:"kind"`
	Rows   int    `json:"rows,omitempty"`
	Cols   int    `json:"cols,omitempty"`
	Stride int    `json:"stride,omitempty"`
	N      int    `json:"n,omitempty"`

	DType    uint16 `json:"dtype,omitempty"`
	Encoding string `json:"encoding,omitempty"`
	Variant  string `json:"variant,omitempty"`

	Raw         string `json:"raw,omitempty"`
	QuantQ      string `json:"quant_q,omitempty"`
	QuantScales string `json:"quant_scales,omitempty"`
	Packed4x8   string `json:"packed4x8,omitempty"`
	Weights     string `json:"weights,omitempty"`
	X           string `json:"x,omitempty"`

	M      int     `json:"m,omitempty"`
	K      int     `json:"k,omitempty"`
	NCols  int     `json:"ncols,omitempty"`
	Alpha  float32 `json:"alpha,omitempty"`
	Beta   float32 `json:"beta,omitempty"`
	TileM  int     `json:"tile_m,omitempty"`
	TileN  int     `json:"tile_n,omitempty"`
	TileK  int     `json:"tile_k,omitempty"`
	WK     string  `json:"weight_kind,omitempty"`
	AFile  string  `json:"a,omitempty"`
	BFile  string  `json:"b,omitempty"`
	CFile  string  `json:"c_in,omitempty"`
	WFile  string  `json:"w,omitempty"`
	Out    string  `json:"out"`
	OutPar string  `json:"out_parallel,omitempty"`
}

type benchCase struct {
	fixture fixture
	work    int
	run     func()
}

type builder struct {
	out    string
	dump   bool
	rng    *rand.Rand
	cases  []benchCase
	files  map[string]bool
	xcache map[string][]float32
	timing map[string]int64
}

func main() {
	out := flag.String("out", "/work/apps/mantle/rust/gemm/fixtures", "fixture output directory")
	procs := flag.Int("procs", 1, "GOMAXPROCS for this process")
	timingsName := flag.String("timings", "go_timings.json", "timings file name inside -out")
	dump := flag.Bool("dump", true, "write fixture inputs and outputs")
	spawnMulti := flag.Bool("spawn-multi", true, "re-execute with physical-core GOMAXPROCS for the all-core timings")
	multiProcs := flag.Int("multi-procs", 0, "GOMAXPROCS for the spawned all-core run (0 = physical cores)")
	flag.Parse()

	if *multiProcs <= 0 {
		*multiProcs = physicalCores()
	}
	runtime.GOMAXPROCS(*procs)
	if *procs <= 1 {
		gemmWorkers = 1
	} else {
		gemmWorkers = 0
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fail("create output dir: %v", err)
	}

	b := &builder{
		out:    *out,
		dump:   *dump,
		rng:    rand.New(rand.NewSource(0x6E11)),
		files:  map[string]bool{},
		xcache: map[string][]float32{},
		timing: map[string]int64{},
	}
	buildBF16(b)
	buildQuant(b)
	buildGemm(b)
	// Last, so the shared RNG stream (and every earlier fixture) is unchanged.
	buildMatVecPacked4(b)

	for _, c := range b.cases {
		iters := itersFor(c.work)
		ns := timeBest(iters, c.run)
		b.timing[c.fixture.Name] = ns
		fmt.Printf("%-34s %8d ns\n", c.fixture.Name, ns)
	}

	writeJSON(filepath.Join(*out, *timingsName), b.timing)
	if b.dump {
		writeJSON(filepath.Join(*out, "meta.json"), map[string]any{
			"generator": "tools/gemm-fixtures",
			"commit":    "599c250",
			"cases":     fixturesOf(b.cases),
		})
		fmt.Printf("wrote %d cases to %s\n", len(b.cases), *out)
	}

	if *spawnMulti && *procs == 1 {
		spawnSelf(*out, *multiProcs)
	}
}

func fixturesOf(cases []benchCase) []fixture {
	out := make([]fixture, len(cases))
	for i, c := range cases {
		out[i] = c.fixture
	}
	return out
}

func spawnSelf(out string, procs int) {
	exe, err := os.Executable()
	if err != nil {
		fail("locate self: %v", err)
	}
	cmd := exec.Command(exe,
		"-out", out,
		"-procs", strconv.Itoa(procs),
		"-timings", "go_timings_multi.json",
		"-dump=false",
		"-spawn-multi=false",
	)
	cmd.Env = append(os.Environ(), fmt.Sprintf("GOMAXPROCS=%d", procs))
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		fail("all-core timing run: %v", err)
	}
}

func physicalCores() int {
	paths, _ := filepath.Glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")
	set := map[string]bool{}
	for _, p := range paths {
		data, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		first := strings.TrimSpace(string(data))
		first = strings.Split(first, ",")[0]
		first = strings.Split(first, "-")[0]
		if first != "" {
			set[first] = true
		}
	}
	if len(set) == 0 || len(set) > runtime.NumCPU() {
		return runtime.NumCPU()
	}
	return len(set)
}

func itersFor(work int) int {
	switch {
	case work >= 1<<26:
		return 4
	case work >= 1<<22:
		return 15
	case work >= 1<<18:
		return 80
	case work >= 1<<14:
		return 400
	default:
		return 4000
	}
}

func timeBest(iters int, f func()) int64 {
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

// --- BF16 ------------------------------------------------------------------

func buildBF16(b *builder) {
	shapes := []struct {
		rows, cols int
		batches    []int
	}{
		{256, 1024, []int{1, 2, 3, 7, 16}},
		{37, 37, []int{1, 2, 3, 7}},
		{33, 67, []int{2, 3, 7, 16}},
		{2048, 2048, []int{1, 2, 16}},
	}
	const maxN = 16
	for _, s := range shapes {
		tag := fmt.Sprintf("%dx%d", s.rows, s.cols)
		raw := make([]byte, s.rows*s.cols*2)
		for i := 0; i < s.rows*s.cols; i++ {
			binary.LittleEndian.PutUint16(raw[i*2:], randBF16(b.rng))
		}
		x := make([]float32, maxN*s.cols)
		for i := range x {
			x[i] = b.rng.Float32()*2 - 1
		}
		weights := "bf16_" + tag + ".weights.bin"
		xFile := "bf16_" + tag + ".x.bin"
		if b.dump {
			b.write("bf16_"+tag+".weights.bin", raw)
			b.write("bf16_"+tag+".x.bin", f32Bytes(x))
		}
		w := simd.Mat{R: s.rows, C: s.cols, Stride: s.cols, DType: mcf.DTypeBF16, Raw: raw}
		for _, n := range s.batches {
			name := fmt.Sprintf("bf16_%s_n%d", tag, n)
			dst := make([]float32, n*s.rows)
			run := func() {
				simd.MatMatBF16(dst, &w, x[:n*s.cols], n)
			}
			run()
			out := name + ".out.bin"
			if b.dump {
				b.write(out, f32Bytes(dst))
			}
			b.add(benchCase{
				fixture: fixture{
					Name: name, Kind: "matmat_bf16",
					Rows: s.rows, Cols: s.cols, Stride: s.cols, N: n,
					Weights: weights, X: xFile, Out: out,
				},
				work: n * s.rows * s.cols,
				run:  run,
			})
		}
	}
}

func randBF16(rng *rand.Rand) uint16 {
	sign := uint16(rng.Intn(2)) << 15
	exp := uint16(118+rng.Intn(14)) << 7
	mant := uint16(rng.Intn(128))
	return sign | exp | mant
}

// --- Quant -----------------------------------------------------------------

type quantSpec struct {
	encoding string
	dtype    mcf.TensorDType
	raw      []byte
	rows     int
	cols     int
}

func encodeQuant(b *builder, encoding string, rows, cols int) quantSpec {
	src := make([]float32, rows*cols)
	for i := range src {
		src[i] = b.rng.Float32()*2 - 1
	}
	var (
		dtype mcf.TensorDType
		raw   []byte
		err   error
	)
	switch {
	case encoding == "q8":
		dtype = mcf.DTypeQ8
		raw, err = mcf.EncodeQTensor(src, rows, cols, 8)
	case encoding == "q4":
		dtype = mcf.DTypeQ4
		raw, err = mcf.EncodeQTensor(src, rows, cols, 4)
	case encoding == "k4":
		dtype = mcf.DTypeK4
		raw, err = mcf.EncodeKTensor(src, rows, cols, 4)
	case strings.HasPrefix(encoding, "gq4-"):
		group, perr := strconv.Atoi(strings.TrimPrefix(encoding, "gq4-"))
		if perr != nil {
			fail("bad gq4 group %q: %v", encoding, perr)
		}
		dtype, raw, err = mcf.EncodeGQTensor(src, rows, cols, 4, group)
	default:
		fail("unknown encoding %q", encoding)
	}
	if err != nil {
		fail("encode %s %dx%d: %v", encoding, rows, cols, err)
	}
	return quantSpec{encoding: encoding, dtype: dtype, raw: raw, rows: rows, cols: cols}
}

func (s quantSpec) tag() string {
	return strings.ReplaceAll(s.encoding, "-", "_") + fmt.Sprintf("_%dx%d", s.rows, s.cols)
}

func buildQuant(b *builder) {
	const maxN = 129
	allBatches := []int{1, 2, 3, 7, 16, 17, 64, 129}

	specs := []quantSpec{
		encodeQuant(b, "q8", 256, 1024),
		encodeQuant(b, "q8", 2048, 2048),
		encodeQuant(b, "k4", 256, 1024),
		encodeQuant(b, "k4", 1024, 2048),
		encodeQuant(b, "k4", 129, 256),
		encodeQuant(b, "gq4-32", 256, 1024),
		encodeQuant(b, "gq4-64", 256, 1024),
		encodeQuant(b, "gq4-128", 256, 1024),
	}

	type variant struct {
		name      string
		useCache  bool
		useRepack bool
	}
	schedule := []struct {
		spec     quantSpec
		variants []variant
		batches  []int
	}{
		{specs[0], []variant{{"cached", true, false}}, allBatches},
		{specs[1], []variant{{"cached", true, false}}, []int{1, 2, 7, 17, 129}},
		{specs[2], []variant{{"cached", true, false}, {"packed", false, false}, {"repacked", false, true}}, allBatches},
		{specs[3], []variant{{"packed", false, false}}, []int{2, 16, 129}},
		{specs[4], []variant{{"packed", false, false}}, []int{1, 7, 129}},
		{specs[5], []variant{{"cached", true, false}, {"packed", false, false}}, []int{3, 17, 64}},
		{specs[6], []variant{{"cached", true, false}, {"packed", false, false}}, []int{3, 17, 64}},
		{specs[7], []variant{{"cached", true, false}, {"packed", false, false}}, []int{3, 17, 64}},
	}

	for _, sched := range schedule {
		spec := sched.spec
		tag := spec.tag()
		shapeTag := fmt.Sprintf("%dx%d", spec.rows, spec.cols)
		// Every encoding of the same shape shares one activation file, so the
		// activation must be generated once, not once per encoding.
		x, ok := b.xcache[shapeTag]
		if !ok {
			x = make([]float32, maxN*spec.cols)
			for i := range x {
				x[i] = b.rng.Float32()*2 - 1
			}
			b.xcache[shapeTag] = x
		}
		rawFile := "quant_" + tag + ".raw.bin"
		xFile := "quant_" + shapeTag + ".x.bin"
		if b.dump {
			b.write(rawFile, spec.raw)
			b.write(xFile, f32Bytes(x))
		}
		for _, v := range sched.variants {
			w := simd.Mat{
				R: spec.rows, C: spec.cols, Stride: spec.cols,
				DType: spec.dtype, Raw: spec.raw,
			}
			qFile, sFile, pFile := "", "", ""
			if v.useCache {
				cache, err := core.BuildQuantCache(&w)
				if err != nil {
					fail("build cache %s: %v", tag, err)
				}
				w.Quant = cache
				// Keep the fixture set under 30 MB: the large q8 cache is
				// 4 MB, and the Rust port rebuilds it from the raw payload
				// when the dump is absent. Small caches are dumped so the
				// rebuild itself can be checked against Go's bytes.
				if spec.rows*spec.cols <= 1<<20 {
					qFile = "quant_" + tag + ".cache_q.bin"
					sFile = "quant_" + tag + ".cache_scales.bin"
					if b.dump {
						b.write(qFile, i8Bytes(cache.Q))
						b.write(sFile, f32Bytes(cache.Scales))
					}
				}
			}
			if v.useRepack {
				packed, err := simd.BuildPacked4x8(&w)
				if err != nil {
					fail("repack %s: %v", tag, err)
				}
				w.Packed4x8 = packed
				pFile = "quant_" + tag + ".packed4x8.bin"
				if b.dump {
					b.write(pFile, packed.Data)
				}
			}
			for _, n := range sched.batches {
				name := fmt.Sprintf("quant_%s_%s_n%d", tag, v.name, n)
				dst := make([]float32, n*spec.rows)
				run := func() {
					simd.MatMatQuant(dst, &w, x[:n*spec.cols], n)
				}
				run()
				out := name + ".out.bin"
				if b.dump {
					b.write(out, f32Bytes(dst))
				}
				b.add(benchCase{
					fixture: fixture{
						Name: name, Kind: "matmat_quant",
						Rows: spec.rows, Cols: spec.cols, Stride: spec.cols, N: n,
						DType: uint16(spec.dtype), Encoding: spec.encoding, Variant: v.name,
						Raw: rawFile, QuantQ: qFile, QuantScales: sFile, Packed4x8: pFile,
						X: xFile, Out: out,
					},
					work: n * spec.rows * spec.cols,
					run:  run,
				})
			}
		}
	}
}

// --- Packed 4-bit decode matvec ---------------------------------------------

// buildMatVecPacked4 records single-row decode products of packed 4-bit
// weights through the exported MatVec: no quant cache and no Packed4x8, so Go
// runs matVecRangePacked4 with a freshly quantized QuantVec. The shapes reach
// every branch of that kernel: 8-row groups with vectorised k scales
// (blocks % 8 == 0), groups with scalar scales (q, gq, and k with
// blocks % 8 != 0), the per-row tail (rows % 8 != 0), and the per-row path
// for rows wider than 256 blocks.
func buildMatVecPacked4(b *builder) {
	specs := []quantSpec{
		encodeQuant(b, "k4", 2048, 2048),
		encodeQuant(b, "k4", 512, 7680),
		encodeQuant(b, "k4", 129, 256),
		encodeQuant(b, "k4", 37, 320),
		encodeQuant(b, "k4", 24, 9216),
		encodeQuant(b, "q4", 256, 1024),
		encodeQuant(b, "q4", 13, 96),
		encodeQuant(b, "gq4-32", 256, 1024),
		encodeQuant(b, "gq4-128", 136, 1024),
	}
	for _, spec := range specs {
		tag := spec.tag()
		x := make([]float32, spec.cols)
		for i := range x {
			x[i] = b.rng.Float32()*2 - 1
		}
		w := simd.Mat{
			R: spec.rows, C: spec.cols, Stride: spec.cols,
			DType: spec.dtype, Raw: spec.raw,
		}
		name := "matvec_packed4_" + tag
		rawFile := name + ".raw.bin"
		xFile := name + ".x.bin"
		dst := make([]float32, spec.rows)
		run := func() { simd.MatVec(dst, &w, x) }
		run()
		out := name + ".out.bin"
		if b.dump {
			b.write(rawFile, spec.raw)
			b.write(xFile, f32Bytes(x))
			b.write(out, f32Bytes(dst))
		}
		b.add(benchCase{
			fixture: fixture{
				Name: name, Kind: "matvec_packed4",
				Rows: spec.rows, Cols: spec.cols, Stride: spec.cols, N: 1,
				DType: uint16(spec.dtype), Encoding: spec.encoding,
				Raw: rawFile, X: xFile, Out: out,
			},
			work: spec.rows * spec.cols,
			run:  run,
		})
	}
}

// --- GEMM ------------------------------------------------------------------

var gemmWorkers = 1

func buildGemm(b *builder) {
	type gemmSpec struct {
		name        string
		m, k, n     int
		alpha, beta float32
	}
	specs := []gemmSpec{
		{"gemm_64x64x64_a1_b0", 64, 64, 64, 1, 0},
		{"gemm_70x53x100_a2_b1", 70, 53, 100, 2, 1},
		{"gemm_37x100x37_a05_b025", 37, 100, 37, 0.5, 0.25},
		{"gemm_128x192x160_a1_b05", 128, 192, 160, 1, 0.5},
		{"gemm_384x384x384_a1_b0", 384, 384, 384, 1, 0},
	}
	for _, s := range specs {
		a := make([]float32, s.m*s.k)
		for i := range a {
			a[i] = b.rng.Float32()*2 - 1
		}
		bm := make([]float32, s.k*s.n)
		for i := range bm {
			bm[i] = b.rng.Float32()*2 - 1
		}
		cin := make([]float32, s.m*s.n)
		for i := range cin {
			cin[i] = b.rng.Float32()*2 - 1
		}
		aFile := s.name + ".a.bin"
		bFile := s.name + ".b.bin"
		cFile := s.name + ".c_in.bin"
		if b.dump {
			b.write(aFile, f32Bytes(a))
			b.write(bFile, f32Bytes(bm))
			b.write(cFile, f32Bytes(cin))
		}
		cfg := simd.SelectGemmConfig(s.m, s.k, s.n)
		av := simd.Mat{R: s.m, C: s.k, Stride: s.k, DType: mcf.DTypeF32, Data: a}
		bv := simd.Mat{R: s.k, C: s.n, Stride: s.n, DType: mcf.DTypeF32, Data: bm}

		serial := append([]float32(nil), cin...)
		cSerial := simd.Mat{R: s.m, C: s.n, Stride: s.n, DType: mcf.DTypeF32, Data: serial}
		simd.GemmPar(cfg, &cSerial, &av, &bv, s.alpha, s.beta, 1)

		// The reference parallel result uses a fixed worker count so it does
		// not depend on this process's GOMAXPROCS; the result is the packed
		// path and is identical for any count >= 2.
		par := append([]float32(nil), cin...)
		cPar := simd.Mat{R: s.m, C: s.n, Stride: s.n, DType: mcf.DTypeF32, Data: par}
		simd.GemmPar(cfg, &cPar, &av, &bv, s.alpha, s.beta, min(4, s.m))

		out := s.name + ".out.bin"
		outPar := s.name + ".out_parallel.bin"
		if b.dump {
			b.write(out, f32Bytes(serial))
			b.write(outPar, f32Bytes(par))
		}

		// Timing uses the process's worker choice: 1 in the single-core
		// process, 0 (GOMAXPROCS) in the spawned all-core process.
		timingBuf := append([]float32(nil), cin...)
		cTiming := simd.Mat{R: s.m, C: s.n, Stride: s.n, DType: mcf.DTypeF32, Data: timingBuf}
		run := func() {
			simd.GemmPar(cfg, &cTiming, &av, &bv, s.alpha, s.beta, gemmWorkers)
		}
		b.add(benchCase{
			fixture: fixture{
				Name: s.name, Kind: "gemm",
				M: s.m, K: s.k, NCols: s.n,
				Alpha: s.alpha, Beta: s.beta,
				TileM: cfg.TileM, TileN: cfg.TileN, TileK: cfg.TileK,
				AFile: aFile, BFile: bFile, CFile: cFile,
				Out: out, OutPar: outPar,
			},
			work: s.m * s.k * s.n,
			run:  run,
		})
	}

	buildGemmWT(b)
}

func buildGemmWT(b *builder) {
	type wtSpec struct {
		name        string
		m, k, n     int
		alpha, beta float32
		kind        string
	}
	specs := []wtSpec{
		{"gemm_wt_64x96x48_f32_a1_b0", 64, 96, 48, 1, 0, "f32"},
		{"gemm_wt_64x96x48_bf16_a1_b05", 64, 96, 48, 1, 0.5, "bf16"},
		{"gemm_wt_48x64x40_f32_a05_b0", 48, 64, 40, 0.5, 0, "f32"},
		{"gemm_wt_32x64x24_f16_a1_b0", 32, 64, 24, 1, 0, "f16"},
	}
	for _, s := range specs {
		a := make([]float32, s.m*s.k)
		for i := range a {
			a[i] = b.rng.Float32()*2 - 1
		}
		wf := make([]float32, s.n*s.k)
		for i := range wf {
			wf[i] = b.rng.Float32()*2 - 1
		}
		cin := make([]float32, s.m*s.n)
		for i := range cin {
			cin[i] = b.rng.Float32()*2 - 1
		}
		aFile := s.name + ".a.bin"
		wFile := s.name + ".w.bin"
		cFile := s.name + ".c_in.bin"
		if b.dump {
			b.write(aFile, f32Bytes(a))
			b.write(cFile, f32Bytes(cin))
		}
		var w simd.Mat
		switch s.kind {
		case "f32":
			w = simd.Mat{R: s.n, C: s.k, Stride: s.k, DType: mcf.DTypeF32, Data: wf}
			if b.dump {
				b.write(wFile, f32Bytes(wf))
			}
		case "bf16":
			raw := make([]byte, s.n*s.k*2)
			for i, v := range wf {
				binary.LittleEndian.PutUint16(raw[i*2:], bf16FromF32(v))
			}
			w = simd.Mat{R: s.n, C: s.k, Stride: s.k, DType: mcf.DTypeBF16, Raw: raw}
			if b.dump {
				b.write(wFile, raw)
			}
		case "f16":
			raw := make([]byte, s.n*s.k*2)
			for i, v := range wf {
				binary.LittleEndian.PutUint16(raw[i*2:], f16FromF32(v))
			}
			w = simd.Mat{R: s.n, C: s.k, Stride: s.k, DType: mcf.DTypeF16, Raw: raw}
			if b.dump {
				b.write(wFile, raw)
			}
		default:
			fail("unknown weight kind %q", s.kind)
		}
		cfg := simd.SelectGemmConfig(s.m, s.k, s.n)
		av := simd.Mat{R: s.m, C: s.k, Stride: s.k, DType: mcf.DTypeF32, Data: a}

		c := append([]float32(nil), cin...)
		cm := simd.Mat{R: s.m, C: s.n, Stride: s.n, DType: mcf.DTypeF32, Data: c}
		simd.GemmParWT(cfg, &cm, &av, &w, s.alpha, s.beta, 1)
		out := s.name + ".out.bin"
		if b.dump {
			b.write(out, f32Bytes(c))
		}

		timingBuf := append([]float32(nil), cin...)
		ct := simd.Mat{R: s.m, C: s.n, Stride: s.n, DType: mcf.DTypeF32, Data: timingBuf}
		run := func() {
			simd.GemmParWT(cfg, &ct, &av, &w, s.alpha, s.beta, gemmWorkers)
		}
		b.add(benchCase{
			fixture: fixture{
				Name: s.name, Kind: "gemm_wt",
				M: s.m, K: s.k, NCols: s.n,
				Alpha: s.alpha, Beta: s.beta,
				TileM: cfg.TileM, TileN: cfg.TileN, TileK: cfg.TileK,
				WK: s.kind, AFile: aFile, WFile: wFile, CFile: cFile, Out: out,
			},
			work: s.m * s.k * s.n,
			run:  run,
		})
	}
}

func bf16FromF32(v float32) uint16 {
	bits := math.Float32bits(v)
	round := uint32(0x7FFF) + ((bits >> 16) & 1)
	return uint16((bits + round) >> 16)
}

func f16FromF32(v float32) uint16 {
	bits := math.Float32bits(v)
	sign := uint16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF)
	frac := bits & 0x007FFFFF
	switch exp {
	case 0xFF:
		if frac != 0 {
			return sign | 0x7E00
		}
		return sign | 0x7C00
	case 0:
		return sign
	}
	e := exp - 127 + 15
	if e >= 31 {
		return sign | 0x7C00
	}
	if e <= 0 {
		if e < -10 {
			return sign
		}
		m := frac | 0x00800000
		shift := uint(14 - e)
		round := uint32(1) << (shift - 1)
		m = (m + round - 1 + ((m >> shift) & 1))
		return sign | uint16(m>>shift)
	}
	m := frac
	m = m + 0x0FFF + ((m >> 13) & 1)
	if m&0x00800000 != 0 {
		m = 0
		e++
		if e >= 31 {
			return sign | 0x7C00
		}
	}
	return sign | uint16(e)<<10 | uint16(m>>13)
}

// --- plumbing --------------------------------------------------------------

func (b *builder) add(c benchCase) { b.cases = append(b.cases, c) }

func (b *builder) write(name string, data []byte) {
	if b.files[name] {
		return
	}
	b.files[name] = true
	if err := os.WriteFile(filepath.Join(b.out, name), data, 0o644); err != nil {
		fail("write %s: %v", name, err)
	}
}

func f32Bytes(v []float32) []byte {
	data := make([]byte, len(v)*4)
	for i, x := range v {
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(x))
	}
	return data
}

func i8Bytes(v []int8) []byte {
	data := make([]byte, len(v))
	for i, x := range v {
		data[i] = byte(x)
	}
	return data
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

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "gemm-fixtures: "+format+"\n", args...)
	os.Exit(1)
}
