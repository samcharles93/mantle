//go:build ignore

// Command mcf-golden writes a tiny synthetic MCF container with pkg/mcf's
// writer plus a JSON manifest describing every section and tensor. The Rust
// port parses the committed fixture and re-encodes it to prove byte parity.
package main

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/samcharles93/mantle/pkg/mcf"
)

type sectionJSON struct {
	Type    uint32 `json:"type"`
	Name    string `json:"name"`
	Version uint32 `json:"version"`
	Offset  uint64 `json:"offset"`
	Size    uint64 `json:"size"`
}

type quantJSON struct {
	TensorIndex uint32  `json:"tensor_index"`
	Method      uint8   `json:"method"`
	Domain      uint8   `json:"domain"`
	BlockSize   uint16  `json:"block_size"`
	SuperSize   uint16  `json:"super_size"`
	MinClip     float32 `json:"min_clip"`
	MaxClip     float32 `json:"max_clip"`
}

type tensorJSON struct {
	Name       string     `json:"name"`
	DType      uint16     `json:"dtype"`
	DTypeHex   string     `json:"dtype_hex"`
	Shape      []uint64   `json:"shape"`
	DataOff    uint64     `json:"data_off"`
	DataSize   uint64     `json:"data_size"`
	PayloadHex string     `json:"payload_hex"`
	Quant      *quantJSON `json:"quant"`
}

type audioJSON struct {
	Config         string `json:"config"`
	SafetensorsHex string `json:"safetensors_hex"`
}

type manifest struct {
	File             string        `json:"file"`
	MagicHex         string        `json:"magic_hex"`
	Major            uint16        `json:"major"`
	Minor            uint16        `json:"minor"`
	HeaderSize       uint32        `json:"header_size"`
	SectionCount     uint32        `json:"section_count"`
	SectionDirOffset uint64        `json:"section_dir_offset"`
	FileSize         uint64        `json:"file_size"`
	Flags            uint64        `json:"flags"`
	Sections         []sectionJSON `json:"sections"`
	Tensors          []tensorJSON  `json:"tensors"`
	QuantRecords     []quantJSON   `json:"quant_records"`
	HFConfig         string        `json:"hf_config"`
	AudioTokenizer   audioJSON     `json:"audio_tokenizer"`
	ModelInfoHex     string        `json:"model_info_hex"`
}

type tensorSpec struct {
	name    string
	dtype   mcf.TensorDType
	shape   []uint64
	payload []byte
	dataOff uint64
}

func main() {
	outDir := flag.String("out", "", "output directory for golden.mcf and golden.json")
	flag.Parse()
	if *outDir == "" {
		fmt.Fprintln(os.Stderr, "usage: mcf-golden -out <dir>")
		os.Exit(2)
	}
	if err := run(*outDir); err != nil {
		fmt.Fprintln(os.Stderr, "mcf-golden:", err)
		os.Exit(1)
	}
}

func run(outDir string) error {
	if err := os.MkdirAll(outDir, 0o755); err != nil {
		return err
	}
	specs, err := buildTensors()
	if err != nil {
		return err
	}
	// TensorData is written first, so it starts immediately after the 40-byte
	// header. Each tensor payload is 64-byte aligned in the file.
	const dataStart uint64 = 40
	var dataBuf []byte
	cursor := dataStart
	for i := range specs {
		abs := (cursor + 63) &^ 63
		if uint64(len(dataBuf)) < abs-dataStart {
			dataBuf = append(dataBuf, make([]byte, abs-dataStart-uint64(len(dataBuf)))...)
		}
		dataBuf = append(dataBuf, specs[i].payload...)
		specs[i].dataOff = abs
		cursor = abs + uint64(len(specs[i].payload))
	}

	records := make([]mcf.TensorIndexRecord, 0, len(specs))
	quantRecords := make([]mcf.QuantRecord, 0, len(specs))
	for i, spec := range specs {
		records = append(records, mcf.TensorIndexRecord{
			Name:     spec.name,
			DType:    spec.dtype,
			Shape:    spec.shape,
			DataOff:  spec.dataOff,
			DataSize: uint64(len(spec.payload)),
		})
		if rec, ok, err := quantRecordFor(i, spec); err != nil {
			return err
		} else if ok {
			quantRecords = append(quantRecords, rec)
		}
	}
	indexBytes, err := mcf.EncodeTensorIndexSection(records)
	if err != nil {
		return err
	}
	quantBytes, err := mcf.EncodeQuantInfoSection(quantRecords)
	if err != nil {
		return err
	}

	modelInfo := &mcf.ModelInfo{
		Arch:          mcf.ArchGranite,
		ModelName:     "mcf-golden",
		BaseModel:     "synthetic",
		VocabSize:     64,
		HiddenSize:    32,
		LayerCount:    1,
		HeadCount:     4,
		HeadCountKV:   2,
		ContextLength: 128,
		TrainContext:  96,
		RopeType:      mcf.RopeStandard,
		RopeFreqBase:  10000,
		RopeScale:     1,
		Extras: map[string]any{
			"alpha": uint32(7),
			"beta":  float32(0.5),
			"blob":  []byte{1, 2, 3},
			"gamma": "hello",
			"skip":  nil,
		},
	}
	modelInfoBytes, err := mcf.EncodeModelInfo(modelInfo)
	if err != nil {
		return err
	}
	hfConfig := []byte(`{"model_type":"granite","architectures":["GraniteForCausalLM"]}`)
	audioConfig := []byte(`{"model_type":"liquid_codec"}`)
	audioSafetensors := []byte("fake-safetensors-bytes")
	audioBytes := mcf.EncodeAudioTokenizerSection(audioConfig, audioSafetensors)
	unknownBytes := []byte("future-section")

	outPath := filepath.Join(outDir, "golden.mcf")
	file, err := os.Create(outPath)
	if err != nil {
		return err
	}
	writer, err := mcf.NewWriter(file)
	if err != nil {
		_ = file.Close()
		return err
	}
	if err := writer.AddFlags(mcf.FlagTensorDataAligned64); err != nil {
		_ = file.Close()
		return err
	}
	sections := []struct {
		typ     mcf.SectionType
		version uint32
		data    []byte
	}{
		{mcf.SectionTensorData, 1, dataBuf},
		{mcf.SectionTensorIndex, mcf.TensorIndexVersion, indexBytes},
		{mcf.SectionQuantInfo, mcf.QuantInfoVersion, quantBytes},
		{mcf.SectionModelInfo, 1, modelInfoBytes},
		{mcf.SectionHFConfigJSON, 1, hfConfig},
		{mcf.SectionAudioTokenizer, mcf.AudioTokenizerSectionVersion, audioBytes},
		{mcf.SectionType(0x0200), 1, unknownBytes},
	}
	for _, section := range sections {
		if err := writer.WriteSection(section.typ, section.version, section.data); err != nil {
			_ = file.Close()
			return err
		}
	}
	if err := writer.Finalise(); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}

	// Read it back through the reference reader so the manifest describes what
	// was actually written, not what we intended to write.
	parsed, err := mcf.Open(outPath)
	if err != nil {
		return err
	}
	defer func() { _ = parsed.Close() }()
	if parsed.Header == nil {
		return fmt.Errorf("no header")
	}
	man := manifest{
		File:             "golden.mcf",
		MagicHex:         hex.EncodeToString(parsed.Header.Magic[:]),
		Major:            parsed.Header.Major,
		Minor:            parsed.Header.Minor,
		HeaderSize:       parsed.Header.HeaderSize,
		SectionCount:     parsed.Header.SectionCount,
		SectionDirOffset: parsed.Header.SectionDirOffset,
		FileSize:         parsed.Header.FileSize,
		Flags:            parsed.Header.Flags,
		HFConfig:         string(hfConfig),
		AudioTokenizer: audioJSON{
			Config:         string(audioConfig),
			SafetensorsHex: hex.EncodeToString(audioSafetensors),
		},
	}
	for _, section := range parsed.Sections {
		man.Sections = append(man.Sections, sectionJSON{
			Type:    section.Type,
			Name:    sectionName(section.Type),
			Version: section.Version,
			Offset:  section.Offset,
			Size:    section.Size,
		})
	}
	quantByTensor := map[uint32]mcf.QuantRecord{}
	for _, rec := range quantRecords {
		quantByTensor[rec.TensorIndex] = rec
	}
	for i, spec := range specs {
		tensor := tensorJSON{
			Name:       spec.name,
			DType:      uint16(spec.dtype),
			DTypeHex:   fmt.Sprintf("0x%04X", uint16(spec.dtype)),
			Shape:      spec.shape,
			DataOff:    spec.dataOff,
			DataSize:   uint64(len(spec.payload)),
			PayloadHex: hex.EncodeToString(spec.payload),
		}
		if rec, ok := quantByTensor[uint32(i)]; ok {
			tensor.Quant = &quantJSON{
				TensorIndex: rec.TensorIndex,
				Method:      rec.Method,
				Domain:      rec.Domain,
				BlockSize:   rec.BlockSize,
				SuperSize:   rec.SuperSize,
				MinClip:     rec.MinClip,
				MaxClip:     rec.MaxClip,
			}
			man.QuantRecords = append(man.QuantRecords, *tensor.Quant)
		}
		man.Tensors = append(man.Tensors, tensor)
	}
	if sec := parsed.Section(mcf.SectionModelInfo); sec != nil {
		man.ModelInfoHex = hex.EncodeToString(parsed.SectionData(sec))
	}

	raw, err := json.MarshalIndent(man, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	if err := os.WriteFile(filepath.Join(outDir, "golden.json"), raw, 0o644); err != nil {
		return err
	}
	fmt.Printf("wrote %s (%d bytes) and golden.json\n", outPath, man.FileSize)
	return nil
}

func quantRecordFor(index int, spec tensorSpec) (mcf.QuantRecord, bool, error) {
	rec := mcf.QuantRecord{
		TensorIndex: uint32(index),
		Method:      uint8(spec.dtype),
		Domain:      uint8(mcf.DomainWeights),
		MinClip:     -1,
		MaxClip:     1,
	}
	switch spec.dtype {
	case mcf.DTypeQ4, mcf.DTypeQ8:
		rec.BlockSize = uint16(mcf.QuantBlockSize)
	case mcf.DTypeK2, mcf.DTypeK3, mcf.DTypeK4, mcf.DTypeK6,
		mcf.DTypeUQ2, mcf.DTypeUQ3, mcf.DTypeUQ4, mcf.DTypeUQ5,
		mcf.DTypeUQ6, mcf.DTypeUQ7, mcf.DTypeUQ8:
		rec.BlockSize = uint16(mcf.QuantBlockSize)
		rec.SuperSize = uint16(mcf.QuantSuperSize)
	default:
		bits, group, ok := mcf.GQParams(spec.dtype)
		if !ok {
			return mcf.QuantRecord{}, false, nil
		}
		_ = bits
		rec.BlockSize = uint16(group)
	}
	if _, err := mcf.EncodeQuantInfoSection([]mcf.QuantRecord{rec}); err != nil {
		return mcf.QuantRecord{}, false, err
	}
	return rec, true, nil
}

func buildTensors() ([]tensorSpec, error) {
	const rows, cols = 8, 64
	specs := make([]tensorSpec, 0, 5)

	f32Src := detWeights(4, 64)
	f32Payload := make([]byte, 0, len(f32Src)*4)
	for _, value := range f32Src {
		var buf [4]byte
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(value))
		f32Payload = append(f32Payload, buf[:]...)
	}
	specs = append(specs, tensorSpec{
		name: "a_f32.weight", dtype: mcf.DTypeF32, shape: []uint64{4, 64}, payload: f32Payload,
	})

	gqShape := []uint64{4, 64}
	gqDType, err := mcf.GQDType(4, 32)
	if err != nil {
		return nil, err
	}
	gqLayout, err := mcf.GQPayloadLayoutFor(gqShape, gqDType)
	if err != nil {
		return nil, err
	}
	gqScales := make([]uint16, 4*int(gqLayout.GroupsPerRow))
	for i := range gqScales {
		gqScales[i] = mcf.BF16FromFloat32(0.01 + 0.001*float32(i))
	}
	gqCodes := make([]int8, 4*64)
	for i := range gqCodes {
		gqCodes[i] = int8(i%16) - 8
	}
	gqPayload, err := mcf.EncodeGQPayload(gqShape, gqDType, gqScales, gqCodes)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "b_gq4.weight", dtype: gqDType, shape: gqShape, payload: gqPayload,
	})

	kPayload, err := mcf.EncodeKTensor(detWeights(rows, cols), rows, cols, 4)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "c_k4.weight", dtype: mcf.DTypeK4, shape: []uint64{rows, cols}, payload: kPayload,
	})

	qPayload, err := mcf.EncodeQTensor(detWeights(rows, cols), rows, cols, 4)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "d_q4.weight", dtype: mcf.DTypeQ4, shape: []uint64{rows, cols}, payload: qPayload,
	})

	uqShape := []uint64{4, 64}
	uqLayout, err := mcf.UQPayloadLayoutFor(uqShape, mcf.DTypeUQ4)
	if err != nil {
		return nil, err
	}
	codebook := make([]float32, uqLayout.SuperCount*16)
	for i := range codebook {
		codebook[i] = float32(i%16)*0.125 - 1
	}
	uqScales := make([]float32, uqLayout.TotalBlocks)
	for i := range uqScales {
		uqScales[i] = 0.01 * float32(i+1)
	}
	indices := make([]uint8, 4*64)
	for i := range indices {
		indices[i] = uint8(i % 16)
	}
	uqPayload, err := mcf.EncodeUQPayload(uqShape, mcf.DTypeUQ4, codebook, uqScales, indices)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "e_uq4.weight", dtype: mcf.DTypeUQ4, shape: uqShape, payload: uqPayload,
	})

	gqtDType, gqtPayload, err := mcf.EncodeGQTensor(detWeights(rows, cols), rows, cols, 4, 64)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "f_gqt.weight", dtype: gqtDType, shape: []uint64{rows, cols}, payload: gqtPayload,
	})

	uqtDType, uqtPayload, err := mcf.EncodeUQTensor(detWeights(rows, cols), rows, cols, 4, nil)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "g_uqt.weight", dtype: uqtDType, shape: []uint64{rows, cols}, payload: uqtPayload,
	})

	q8Payload, err := mcf.EncodeQTensor(detWeights(rows, cols), rows, cols, 8)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "h_q8.weight", dtype: mcf.DTypeQ8, shape: []uint64{rows, cols}, payload: q8Payload,
	})

	k3Payload, err := mcf.EncodeKTensor(detWeights(rows, cols), rows, cols, 3)
	if err != nil {
		return nil, err
	}
	specs = append(specs, tensorSpec{
		name: "i_k3.weight", dtype: mcf.DTypeK3, shape: []uint64{rows, cols}, payload: k3Payload,
	})
	return specs, nil
}

// detWeights is a deterministic weight-shaped matrix with a few outliers.
func detWeights(rows, cols int) []float32 {
	out := make([]float32, rows*cols)
	for r := range rows {
		for c := range cols {
			value := float32(((r*37+c*11)%41)-20) / 10
			if (r+c)%29 == 0 {
				value *= 6
			}
			out[r*cols+c] = value
		}
	}
	return out
}

func sectionName(typ uint32) string {
	switch mcf.SectionType(typ) {
	case mcf.SectionModelInfo:
		return "ModelInfo"
	case mcf.SectionQuantInfo:
		return "QuantInfo"
	case mcf.SectionTensorIndex:
		return "TensorIndex"
	case mcf.SectionTensorData:
		return "TensorData"
	case mcf.SectionHFConfigJSON:
		return "HFConfigJSON"
	case mcf.SectionHFGenerationConfigJSON:
		return "HFGenerationConfigJSON"
	case mcf.SectionTokenizerJSON:
		return "TokenizerJSON"
	case mcf.SectionTokenizerConfigJSON:
		return "TokenizerConfigJSON"
	case mcf.SectionVocabJSON:
		return "VocabJSON"
	case mcf.SectionMergesTXT:
		return "MergesTXT"
	case mcf.SectionProcessorConfigJSON:
		return "ProcessorConfigJSON"
	case mcf.SectionAudioTokenizer:
		return "AudioTokenizer"
	default:
		return fmt.Sprintf("0x%04X", typ)
	}
}
