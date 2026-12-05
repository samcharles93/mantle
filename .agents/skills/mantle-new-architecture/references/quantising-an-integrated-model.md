# After integration: quantising the model

A checkpoint that loads and passes parity is still bf16. The usual next step is a
mixed-precision container that fits the budget, and for a routed model it has one trap
that silently ruins the result: the routers.

The flow below is the one that produced `LFM2.5-8B-A1B.mixed.mcf`, run from the
`placement` worktree's binary on the CUDA backend. Numbers are that run; the commands
are the shape to reuse.

## 1. Probe

```sh
mantle probe -m $M --text-file corpus.txt --tokens 512 --rows 64 \
    --methods k4,k6,q8 --out probe.json
```

One pass over the corpus, recording each matrix's error under each candidate method.
The 8B-A1B run printed `2078/2201 tensors, at most 64 rows each, 512 tokens, 0 skipped`.
The 123 tensors it does not score are the ones it never quantises (norms, embeddings,
the router gates, expert biases). The summary line now also counts the tensors scored on
off-route rows and any the forward pass never reached (see `--rows` below).

`--tokens` above the file length is harmless: probe stops at the end of the text.

`--rows` is the sampling that matters, and it is a trap of its own: probe keeps the
**first** `--rows` activations for each matrix, so on a chat-templated corpus the dense
tensors only ever see the system prompt, and a longer corpus does nothing for them.
Routed experts are the other case and are covered: an expert the router never picks on
the sample is scored on *off-route* rows (the inputs it would have seen had it been
picked) and listed under `off_route`, rather than falling out of the table and taking
`allocate --default` unmeasured. Raising `--rows` costs about 80 MB per row across
4000+ experts (roughly 5 GB at 64 rows, 10 GB at 128 on a 15B model, on top of the
loaded model). If the numbers look suspiciously uniform across methods, look at the row
coverage before trusting the allocation.

## 2. Size the options

Read `probe.json` directly before spending a DP pass. For each method, the total, plus
the mix you actually intend:

```python
exp = lambda n: ".feed_forward.experts." in n
size = lambda pick: sum(x["candidates"][pick(x)]["bytes"] for x in t)
print("all k4", size(lambda x: "k4"))
print("experts k4, rest q8", size(lambda x: "k4" if exp(x["name"]) else "q8"))
```

On 8B-A1B: all k4 4.32 GB, all k6 6.33 GB, all q8 8.52 GB, experts-k4-rest-q8 4.70 GB.
The experts are 90%+ of the file (1989 of 2078 scored tensors), so the interesting
budget decisions are all expert decisions.

For a routed model, also compute the bytes a *token* touches, because that is what caps
decode speed when the experts live in host memory:

```
layers x top_k x 3 matrices x bytes per expert matrix
22 x 4 x 3 x 1978368 = 522 MB per token
```

At 24 tok/s that is ~12.5 GB/s of expert traffic, which tells you whether the placement
or the quantisation is the thing to optimise next.

## 3. Allocate

```sh
mantle allocate --probe probe.json --budget-bytes 4696330240 \
    --allow k4,k6,q8 --default q8 --out alloc.json
```

It picks the least-error method per matrix under the budget:
`4695953408 bytes of 4696330240, summed abs_mse 3.7033e-1, 519481298 DP cells`, and the
result was k4 3.51 GB, k6 1.18 GB, q8 1.5 MB. Note what it did **not** do: it does not
know a router from a projection.

## 4. Pin the routers, and anything else that decides structure

`allocate` has no keep list, so patch the assignments before quantising. On this model
that is the gates only:

```python
import json
a = json.load(open("alloc.json"))
for i in range(2, 24):
    a["tensors"][f"model.layers.{i}.feed_forward.gate.weight"] = "keep"
json.dump(a, open("alloc.json", "w"), indent=1)
```

Why: the router's output is a **selection**, not a number that drifts. A k4 gate changes
the top-k expert set for some tokens, and a wrong expert is an entirely different weight
matrix, not a slightly worse multiply. The same argument applies to any tensor the
forward uses to choose a path or a shape: selection biases, norm weights that gate
(removed by a softcap or a threshold), layer scales. `quantize` accepts `"keep"` per
tensor, so this is a data edit, not a flag.

`--default q8` in the allocate step already leaves anything unscored alone.

## 5. Quantise, verify, compare

```sh
mantle quantize --input $M --output $OUT --assignments alloc.json

mantle verify $OUT        # integrity: sections, TensorData chunk census
mantle compare --ref $M --text-file corpus.txt --max-tokens 512 --model $OUT
```

`compare` prints mean/median/p99/max KL, top-1 agreement and both perplexities. The
8B-A1B mixed container, 511 positions:

| measure | value |
| --- | --- |
| mean KL | 0.59762 |
| median KL | 0.33509 |
| p99 KL | 3.35895 |
| max KL | 6.12041 |
| top-1 agreement | 73.19% |
| reference PPL | 44.0407 |
| mixed PPL | 39.4159 |

Two readings of that table matter. Top-1 agreement of 73% is normal for a routed model
compressed this far, and it is the number to watch across allocations: KL is dominated
by a few positions, so it moves around, while top-1 agreement tracks what the model
will actually say. And a *lower* PPL than the reference is not a win: quantisation
noise that happens to smooth the distribution can lower PPL while raising KL. Rank
allocations by top-1 agreement and KL, and check the generations.

## 6. Run it and read the plan

```sh
mantle run -m $OUT --show-plan --stats json -n 128 --temp 0 --no-thinking "Explain in two sentences why the sky is blue."
```

The plan line is the honest capacity report:

```
plan: cuda - weights 369.9MiB (152 tensors) - experts 4.46GiB in host memory
      - KV cache 1.46GiB for 128.0k tokens - scratch 1.2MiB - device 3.61GiB free of 3.7GiB
```

A quantised routed model is not a small model: the device holds 370 MB while 4.46 GB of
experts stay resident in host memory, which is `DeviceOptions::host_routed_experts` doing
its job rather than a bug in the plan. That is also why the first prompt after a load is
slower than the second, and why a benchmark taken immediately after `quantize` is not
the model's speed.

## Traps

1. **A quantised router.** Explained above; it selects different experts and no amount
   of KL measurement will tell you why the model got worse.
2. **`probe --rows` and the system prompt.** The first N activations are one region of
   one document. Dense tensors never see the rest, whatever `--tokens` says.
3. **A positional in the wrong slot.** A flag and its positional used to collide by
   index (`compare --ref R --text-file T M.mcf` once read `M.mcf` as the reference).
   Since the `Positionals` helper landed, a positional goes to the first slot no flag
   filled and anything left over is refused by name, so the mixed form works and a
   mistake names the slot it landed in.
4. **Comparing PPL across allocations.** PPL is not monotone in quantisation error. Use
   top-1 agreement and KL, and never quote a PPL improvement as quality.
5. **Trusting the size in `ls`.** With host-offloaded experts the file size and the
   device footprint differ by an order of magnitude; read `--show-plan`.
6. **A first-run speed measurement.** Page cache and CUDA context warm-up both land in
   the first generation. Measure the second.
