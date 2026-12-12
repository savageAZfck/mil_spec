# Reading and Writing the Neural Engine: Haruspex Dissection and the mil_spec Toolchain for Sovereign ANE Compilation

**Author:** Adam Clark
**Date:** December 2026
**Repositories:** `savageAZfck/mil_spec` (MIT OR Apache-2.0), `savageAZfck/haruspex` (MIT OR Apache-2.0)

---

## Abstract

The Apple Neural Engine (ANE) is a programmable accelerator with no public programming model: its compiler (`ANECCompile`), runtime (`Espresso`, `e5rt`), and instruction encoding (HWX) are private frameworks, shipped only inside the dyld shared cache, and the sanctioned path to the chip — Python `coremltools` graphs scheduled opaquely by CoreML — neither exposes placement decisions nor permits the program shapes (mutable weights, streaming state machines, exact integer kernels) that sovereign workloads need. This paper documents two tools that remove the black box from opposite ends. **Haruspex** reads the entrails of macOS binaries in pure Rust — Mach-O parsing with per-item file-offset evidence, dyld-shared-cache carving that rebuilds private framework images (including `ANECompiler`) from raw bytes, and AArch64 code analysis (ADRP/LDR cross-references, function tables, export tries) that ties error strings to the exact emitting instructions. **mil_spec** writes the other direction: a complete Rust-native toolchain that hand-encodes CoreML `.mlpackage` protobufs, compiles `.mil` graphs to native HWX Mach-O binaries byte-identical to Apple's own compiler on a 69-graph corpus (0 ULP across 10 op families), executes them directly on the ANE via e5rt with resident `IOSurface` weights and mutable device memory, and trains transformer loops entirely on-chip with weights updated in place — the workflow prior work declared impractical because CoreML weights are constants. Measured results include a 28-layer Qwen3-0.6B resident at 31 ms/token token-identical to CPU, the ANE plan-builder's op-count ceiling bisected to between 3,164 and 3,284 ops (error −14) and routed around by sharding, and a 2-layer on-chip backprop verified with 0 mismatches against a CPU reference. The methodology — dissect, probe minimally, spec empirically, emit natively, differential-verify — is documented precisely enough to repeat.

**Keywords:** Apple Neural Engine, reverse engineering, Mach-O, dyld shared cache, CoreML, MIL, HWX, e5rt, Espresso, sovereign compilation

---

## 1. The problem: an accelerator you cannot program

### 1.1 What the ANE is

The Apple Neural Engine is a fixed-function neural accelerator present in every Apple-silicon SoC since A11 (2017), with per-generation target architectures (`h11` through `h19` and their `g`/`c`/`s` variants) documented nowhere. It exposes orders of magnitude more throughput per watt than the CPU or GPU for dense linear algebra, and it is the only compute device on the machine that Apple markets for on-device inference. It is also, by design, unreachable as a programming target:

- There is **no public ISA, ABI, or programming model**. The compiler entry points (`ANECValidate`, `ANECCompile`, `ANECCompileOnline/Offline/JIT`) are undocumented C functions taking CF dictionaries and ObjC blocks, living in private frameworks inside the dyld shared cache. The runtime stack (`Espresso`'s `_ANEClient`, `IOSurface` buffer management, the `e5rt` execution runtime) is similarly private.
- The **sanctioned path is Python**: `coremltools` builds a protobuf graph, `coremlc` compiles it, and CoreML's scheduler decides — invisibly — which ops run on the ANE, the GPU, or the CPU. A single unsupported op silently drags dependent work off the accelerator; there is no API to ask where an op will run, why, or to insist.
- **Weights are constants.** MLProgram weights are baked at compile time; the updatable-model machinery is frozen. Training, adaptation, or any workload whose parameters change at runtime must recompile per step — for a 28-layer transformer that is not a training loop, it is a build system.
- **State is second-class.** Stateful graphs (KV caches) exist but are shaped for LLM decoding; a streaming DFA, an anomaly scorer, or an exact integer kernel has no sanctioned expression.

None of this is incidental. The ANE stack is a product surface, not an interface: Apple sells *outcomes* (inference) through CoreML and keeps the machine itself closed. For sovereign workloads — on-device training, exact arithmetic, streaming automata, encrypted evaluation — the closure is the problem.

### 1.2 What this paper claims

We claim the ANE is, in fact, a programmable device, and that the path to programming it is empirical rather than documentary:

1. **The machine can be read.** Private frameworks ship inside the dyld shared cache; a sufficiently careful static dissector can carve them back into binaries, disassemble them, and answer questions like *which check fires this error* with an address and an instruction listing, not a guess (§2).
2. **The frontend can be probed.** `ANECCompile` accepts minimal MIL programs and reports structured diagnostics; a disciplined minimal-program probe matrix yields an empirical spec — grammar rules, op legality per architecture, state contracts, error taxonomy — that is precise enough to emit against (§3).
3. **The backend can be written.** HWX Mach-O binaries can be emitted natively in Rust with zero Apple codegen, byte-identical to `ANECCompile` on a tested corpus, and executed via e5rt with explicitly managed `IOSurface` residency — including mutable weight surfaces that make on-chip training possible (§5).
4. **Placement can be predicted and then bypassed.** A static linter encodes the scheduler's observed rules with stated reasons; where the scheduler's answer is "CPU" for everything (measured repeatedly, §9.3), the direct HWX path removes the scheduler from the loop entirely.

The two halves are one toolchain: **haruspex** (dissection, evidence-carrying reads) and **mil_spec** (emission, execution, verification), glued by `milc`, an eleven-crate Rust workspace with no Python and no `protoc` anywhere in the build.

## 2. Haruspex: reading the entrails

Haruspex — named for the Roman haruspices who read innards for omens — is a pure-Rust Mach-O inspection library built as the reverse-engineering organ of the Bad Apple organism. Its design rule is *evidence*: every reported item carries a file offset a third party can re-check against the bytes. It never executes the target, never spawns a process, never loads a dyld target, and never touches the network.

### 2.1 Static Mach-O inspection

For thin and fat 64-bit Mach-O (arm64/x86_64), haruspex parses segments/sections with file offsets, `LC_LOAD_*DYLIB` dependencies and install names, `LC_RPATH`/`LC_ID_DYLIB`, `LC_SYMTAB` imports and exports, `LC_CODE_SIGNATURE` presence plus the embedded entitlements plist walked out of the superblob, `LC_ENCRYPTION_INFO_64` cryptid (FairPlay detection), `LC_UUID`, `LC_MAIN` entry, build-version/min-OS platform info, the `__objc_classname` inventory, and ASCII/UTF-16LE strings with offsets. `audit_file` folds all of it into a `Report` whose flags carry evidence — unsigned slices, executable stacks, sensitive-API imports (keychain, camera/mic, screen capture, `task_for_pid`, privileged helpers), embedded URLs, attacker-writable rpaths. `diff(a, b)` answers what an OS update actually changed, as a symmetric set-delta over dylibs, imports, entitlements, URLs, and flag kinds plus hash/size change. Big-endian and 32-bit inputs report `BadMagic`/`Malformed` rather than guessing; wide-string scanning starts only where the preceding byte is not printable ASCII, so ASCII tails cannot masquerade as UTF-16.

### 2.2 Dyld shared cache carving

The ANE compiler does not ship as a file you can `otool`. It lives in the split dyld shared cache (`/System/Cryptexes/OS/System/Library/dyld/dyld_shared_cache_arm64e` on current Darwin), whose image index format Apple relocates between releases. Haruspex therefore does not trust the index: `SharedCache::open` reads sibling files by `dyld_v1` magic with positioned reads (never whole-file slurps), `enumerate_images` scans executable mappings for page-aligned Mach-O headers and names each image from its own `LC_ID_DYLIB`, and `extract` rebuilds any image — private frameworks included — into a self-consistent file by repacking segments contiguously in vmaddr order, rewriting every segment `fileoff` and `section.offset`, dropping the cache-global `__LINKEDIT`, and zeroing symtab pointers that referenced it. Known limits are documented in the spec: cached images carry no per-image symtab or signature (both live in cache-local tables), and ObjC metadata is hoisted into the cache's shared region, so per-image class inventory is empty on carved binaries — while strings, sections, and load commands are complete. This is the capability that turns `ANECompiler`, `MIL`, and the rest of the private stack from rumored frameworks into inspectable artifacts.

### 2.3 Code analysis: from strings to emitting instructions

Static parsing answers *what is linked*; code analysis answers *what does it do*. `code.rs` decodes the AArch64 encoding directly — no FFI on this path — extracting `ADRP`+`ADD` pointer pairs, `ADRP`+`LDR`/`STR` memory references, `LDR` literals, and `B`/`BL` edges; over a million cross-references inside `ANECompiler` alone. `LC_FUNCTION_STARTS` decodes (ULEB128 delta table) into function boundaries; `LC_DYLD_EXPORTS_TRIE` walks into named symbols, with unnamed functions labelled `sub_<addr>`; `index_code` ties the three together per slice, resolving linkedit offsets into `.dyldlinkedit` automatically. `disasm_listing` renders through a vendored `bad64` decoder, and the `hunt` command scans raw encodings so a question like *"which check fires `InvalidMILProgram`?"* returns a function, an address, and a listing — the difference between reading entrails and guessing from them.

### 2.4 Why this order matters

Every downstream artifact in this toolchain began as a haruspex answer: the `ANEC*` entry-point signatures and result-dictionary keys (§3.1) were read out of the carved `ANECompiler` image and its embedded strings; the architecture table `h11…h19` was recovered from the binary's own validator exports; the compiler flag vocabulary (`--bss-limit=-1`, `--memcache-size=4194304`, `--fdram-allocator=ffreuse`, `--fl2-cache-mode=resident`, …) was found verbatim in produced Mach-O. Reverse engineering here is not an anecdote attached to the toolchain — it is its first stage, and its outputs are cited by file offset like any other evidence.

## 3. The empirical frontend spec

`mil_spec/ANE_FRONTEND_SPEC.md` is the measured contract for the private frontend, probed with minimal programs (one feature at a time) against `ANECValidate`/`ANECCompile` shims. Highlights a writer must know:

**Entry points and dictionaries.** `ANECValidate`/`ANECCompile` (and Online/Offline/JIT variants) take `(input: CFDictionary, params: CFDictionary, cb: Block)` and report through a real ObjC block `(status, result)`. Inputs name networks (`NetworkName`, `NetworkMILPath` with trailing slash, `NetworkMILName`; legacy `NetworkSourcePath`/`NetworkSourceFileName` pairs are still read), extern/file constants, and output path/name joined by literal concatenation. Params carry `TargetArchitecture` (string or array; the full recovered table `h11 h12 h13 h13g h14 h14g h14c h15 h15g h15c h16 h16g h16c h16s h17 h17a h17c h17d h17g h17s h18 h18g h19`, all creating validators) and an options plist path whose per-target flag sections use the vocabulary embedded in produced Mach-O. Results carry `ModelMaxDramUsage` and per-network live input/output lists with full strides/interleave; errors arrive as `ErrorList` of `InvalidMILProgram` / `InvalidNetwork` / `InvalidNetworkSyntax` / `InvalidCompilationParam` / `InvalidMachOFileName` / `InvalidJITShapesFileName` / `CompilationFailure`, plus per-network `NetworkErrorList` (e.g. `InvalidUnit`).

**MIL text rules (empirical).** Dialect scoping is strict: `program(1.0)`/`func main<ios17>` and `program(1.3)`/`ios18`–`ios19` both parse, but `name =` attributes are dialect-scoped (`string("n")` under 1.3, `tensor<string, []>("n")` under 1.0; mixing is a parse error). `const()` accepts inline tensors or `BLOBFILE(path, offset)` resolved against the MIL file's containing directory — `weights/weight.bin` must physically exist or the program is rejected. Rank-0 outputs may be spelled `fp16 x` or `tensor<fp16, []> x`. Function outputs must be fp16/fp32 tensors from compute ops: returning int32/bool/string tensors, constants, or multi-output tuples containing non-float is `InvalidMILProgram`; returning an input param is legal, and dead compute ops are tolerated (semantic stage, not parse).

**State contract (verified).** `state<T>` params with `read_state`/`write_state` work on ios18+. Per state there is exactly one `read_state`; every `slice_update` on state-derived data must be followed by a `write_state` to that state; chained `slice_update`s (update on update output) are rejected — multi-layer KV caches therefore need per-layer states, each with its own read → slice_update → write triple; `write_state` requires a prior `read_state`. `slice_update`/`slice_by_index` on state require the full mask/stride argument list. These rules are what make resident multi-layer decode expressible at all.

**Op matrix and fuzzing.** Legality was probed per architecture (`h16g` matrix at minimum), including which ops the frontend accepts constructively versus merely parses; a differential fuzzer (`milc ane fuzz`, `mil_infer::fuzz`) continuously generates candidate programs and records acceptance, so the spec ages by measurement rather than assumption. Perf-stats ABI (the runtime counters exposed after execution) was likewise reverse-engineered and is documented as a runtime contract in the frontend spec.

The methodological point generalizes: a private frontend is not a wall, it is a measurement surface. Minimal programs are cheap, diagnostics are structured, and the delta between "accepted" and "rejected" is information — provided the probing is systematic enough to publish as a spec others can emit against.

## 4. `mil_spec`: writing CoreML programs by hand

CoreML packages are protobuf bundles an industry writes exclusively with `coremltools` (Python) because Apple's schema documentation ships as `.proto` files (BSD-3, public) with no Rust writer. `mil_spec` is the other writer: pure Rust, no `protoc`, no generated code.

**The writer (`src/`).** Hand-rolled protobuf wire encoding (`f_u32/f_u64/f_i32/f_i64/f_str/f_bytes/f_msg/f_packed_*`; varints, length-delimited fields, packed scalars as inner buffers, no ZigZag where the schema expects sint). A package is `Manifest.json` + `Data/com.apple.CoreML/model.mlmodel` + `weights/weight.bin`; `xcrun coremlc compile` accepting the output is the verifier of last resort, and encoding is deterministic — same graph, byte-identical package.

**The builder (`Block`, ~157 public functions).** Name-based SSA over MIL ops with validated helpers: elementwise `mul/add/sub`, activations (`sigmoid`, `relu`, `relu6`, `leaky_relu`, `elu`, `gelu`, `softplus`, `prelu`, `softmax`, …), reductions (`reduce_sum/mean/max/min/prod`, `reduce_l1/l2_norm`, `sum_square`, `cumsum`), indexing (`gather`, `gather_nd`, `scatter`, `scatter_nd`, `topk`, `argsort`, `one_hot`), layout (`reshape`, `transpose`, `expand_dims`, `slice`, `concat`, `split`, `tile`, `pad`, `broadcast_to`, `flatten2d`, `stack`, `reverse`, `cast`), normalization (`rms_norm` with an fp16-safe prescaling peephole, `layer_norm`, `batch_norm`, `instance_norm`, `group_norm`, `local_response_norm`), pooling/upsampling, space transforms, and conv/linear (`conv` N-D, `conv1x1`, `linear`, `matmul`). Raw escape hatches (`Block::op`, `bind`, `bind_many`, `bind_const`) cover anything unimplemented. Constants come in four forms: typed immediates (fp16/fp32/int32/bool/string scalars and tensors), file-backed `weight.bin` v2 blobs (`BlobWriter`/`WeightBin`, offset/length per tensor), and weight-only int8 (`constexpr_blockwise_shift_scale`, emitted by `konst_q8`). Stateful graphs use `Feature { is_state }` plus `read_state`/`write_state` per the §3 contract; `ModelMeta::new(spec_version, "CoreML9")` records declared converter identity in the spec.

**The IR frontend (`ir::compile`, text → checked graph → `Block`).** Name-based SSA text (the format in §6.2) validated *before* bytes exist: unknown names, shape mismatches, bad permutations, and undeclared states are `Err`, never silently encoded. Elementwise ops are fp16-gated in v1 of the frontend — a deliberate narrowness that keeps emitted graphs inside the frontend's accepted dialect.

## 5. `mil_infer`: the sovereign backend

Compiling a spec is the easy half; *computing* with it on owned terms is the other. `mil_infer` (~21,800 lines across its modules) has three layers.

### 5.1 The HWX emitter (`hwx.rs`, 8,959 lines)

A native emitter for precompiled ANE Mach-O binaries — the HWX format — in pure Rust with **zero Apple codegen**: it does not invoke `ANECCompile`, it produces the same artifact class directly, and is **verified byte-identical to `ANECCompile` output on a corpus of 69 mixed-shape convolution chains**, with **0 ULP** divergence across 10 core op families on hardware. Coverage spans the skeleton table real transformer graphs need: matmul N ∈ {16, 32, 64, 128, 256}, conv C ∈ {16, 32, 64, 128}, `attn_v` at (64|256|1024 × 32|64|128), parametric `avw` matvec, elementwise chains, softmax. The emitter ships with its own decompiler (`milc ane decode`): HWX Mach-O → MIL text + weights, so binaries round-trip through the IR. Template regimes matter and are measured, not guessed: the conv1x1 dynamic template rejects Cin < 32 (`"conv1x1 dyn: (Cin=20,Cout=87) below the C>=32 template regimes"` — the exact diagnostic that forced K-padding in a consumer project, §9.3).

### 5.2 The graph compiler (`graph.rs`, `shard.rs`, `espresso.rs`, `e5rt.rs`)

`compile_graph` parses `.mil`, resolves shapes, and lowers a multi-op DAG to executable ANE programs: currency-aware layout adaptation (Contig ↔ Strided adapters inserted where producer/consumer layouts disagree), compile-time dequant folding (`Q8_0`, `Q4_0`, `palette4` encodings folded into the graph rather than executed as ops), op fusion, and residency management through `SharedSurface` + MRU paging over persistent `IOSurface` buffers. A serialized plan cache keyed by MIL fingerprint skips re-emit (per-node Mach-O is deterministic). Execution paths: direct Espresso (`_ANEClient`/`IOSurface`), e5rt, and in-process `CoreML.framework` inference — selected per program, invocable from Rust with explicit inputs and raw fp16 outputs, no subprocess.

Tensor buffers follow the HWX surface layout: channel-planar (`TensorDesc` with 64-byte planes), addressed through `desc.offset(batch, depth, channel, height, width)`. Getting this layout wrong is silent corruption; getting it right is verified by numeric comparison against host references in the conformance battery — a mistake class the project has hit, diagnosed, and now tests for permanently (§9.3).

### 5.3 On-chip training — the part Apple says is impossible

CoreML's updatable machinery is frozen and MLProgram weights are constants, so training on the ANE is supposed to mean recompiling per step. On the sovereign path weights live in persistent `SharedSurface` `IOSurface` buffers, and `compile_graph` lowers the *entire training loop* to HWX kernels:

| Step | Kernel | Emission |
|---|---|---|
| Forward | `y = matmul(x, Wᵀ)` | `emit_avw` |
| Backward | `dx = matmul(dy, W)` | `emit_attn_v` (bidirectional layout adapt) |
| Weight grad | `dW = matmul(dyᵀ, x)` | `emit_outer_t` |
| Update | `W += −lr·dW` in place | additive kernel aliased onto `W`'s surface |

Verified on hardware (`graph::tests::ane_onchip_backprop_training_exec`): a 2-layer MLP forward + backprop + in-place SGD executes 100% on the ANE, MSE 0.076198 → 0.000096 in 16 steps, **0 mismatches** vs a CPU backprop reference — because the weight surface is mutable and the update is an aliased kernel, the documented read-only-weights limitation does not exist here. At scale: a 29,673-node 2-layer `train_step` compiles in 32.5 s; d_model=128 and d_model=256 transformers train on-device; epoch-0 predictions are bit-identical to CPU, with fp16 divergence thereafter exactly as expected. The remaining walls are economic (emit cost superlinearity — answered by per-layer objectives) and latency (~4 min/step on the 7.3k-node d=64 graph — a compute-budget problem, not a correctness one).

## 6. The toolchain: `milc` and its crates

`milc` is the CLI surface of an eleven-crate workspace. Each crate is independently usable; together they close the loop from foreign checkpoint or hand-written IR to verified silicon execution.

### 6.1 Front ends (get graphs in)

- **`mil_convert`** — safetensors → `.mlpackage` in pure Rust: the `coremltools.convert` replacement. `config.json` → `ModelConfig` (Qwen2/Qwen3/Llama-class decoders), safetensors shards → indexed tensors, `builder::build` emits the whole decoder as one fat single-graph MIL program. Sharding (`--shard N`) splits stateful layers + vocab-sliced heads into the bundle layout the ANE plan builder accepts (monolithic >~3.2k ops fails −14, §7.2).
- **`mil_onnx`** — ONNX → MIL in pure Rust: a hand-rolled proto2 wire decoder (no `prost`, no generated code), static shape inference, large initializers streamed through `weight.bin` v2, plus sklearn-style classical-ML JSON conversion (tree ensembles) — the `coremltools.convert(onnx)` and sklearn-converter replacements.
- **Text IR** (`mil_spec::ir`) — the §3 dialect, validated before emission; used directly by the HWX graphs in §9.3.

### 6.2 Back ends (get graphs onto silicon)

- **`mil_compile`** — `.mlpackage` → `.mlmodelc` two ways: in-process `MLModel compileModelAtURL` via the ObjC runtime (no `xcrun`, no subprocess, macOS-only), or `xcrun coremlc` subprocess anywhere Xcode CLT exists.
- **`mil_infer` graph/HWX path** — `milc compile model.mil --target ane` (ANECCompile → Mach-O) or `--emit-hwx` (native Rust HWX emission, no ANECompiler at all); `milc ane run` compiles and executes via e5rt; `milc ane validate` gets a direct ANEC verdict without CoreML; `milc ane lower` stripe-splits states and bakes indices for the ANE dialect.
- **`mil_ane_bridge`** — `libBadAppleANEBridge`, the `bad_apple_ane_*` ABI Bad Apple's `ane_core.rs` resolves via dlopen, implemented on mil_infer's direct e5rt path. Load order puts it first, so pointing `BADAPPLE_ANE_BRIDGE` at this dylib swaps the whole ANE brain onto the sovereign path with the CoreML bridge kept as untouched fallback.

### 6.3 Analysis, optimization, verification

- **`mil_lint`** — static ANE-placement analysis: per-op verdicts *before* compile, each with a stated reason, encoding measured CoreML/ANE behavior (fp16 4D conv is the ANE's native habitat; dynamic shapes, strings, and control flow fall back). It also flags the class of fault that costs real time: a str const sitting between ANE ops forcing two off-ANE transfers per call (surfaced as an `error` while its sibling warnings — fp32 elementwise, dispatch boundaries — stay advisory).
- **`mil_passes`** — deterministic optimization passes (const deduplication, shape-vector sharing): typed builders emit correct-but-verbose graphs (every conv1x1 writes five fresh const ops), and dispatch count is the metric that decides ANE residency, so passes report exactly what they changed and never alter semantics.
- **`mil_verify`** — decode `.mlmodel` back to a protobuf tree with no schema dependency beyond the writer's field numbers, preserving unknown fields so coremltools-written specs inspect identically; field-by-field diff with paths (`/description/output[0]`) turns "coremlc rejects this" into a diffable question.
- **`milc plan`** — the measured compute plan (`MLComputePlan`): per-op device, supported units, and cost, under requested unit sets. This is the instrument that produced §9.3's placement data.
- **`milc attest`** — provenance verification over embedded source maps.

### 6.4 Machines: non-neural programs on the Neural Engine

`mil_machines` compiles stateful programs whose "compute" is not a matmul at all, exploiting `MLState` as mutable accelerator memory that steps one symbol at a time: an Aho-Corasick DFA (`read_state → gather(table, cur·256+byte) → gather(verdict) → write_state`) streaming substring match on a matmul engine; an EWMA sentinel anomaly scorer (`|x − ema| / √(evar+ε) > θ` on pre-update stats, so a spike cannot inflate its own baseline); and an fp16 `[slots, dim]` memory bank with gather reads. In production these are Bad Apple's organs: the output-firewall automaton whose verdict path runs on the ANE, the second-brain resident shards, mesh-brain pipeline parallelism across ANE ranks, and speculative decoding (ANE draft + GPU verifier in one verified stream). `badapple-aneconvert` has carried a Qwen3-4B (36 layers, hidden 2560, seq 2048, int8/fp16, vocab-split head, ~1.5 GiB) onto the same stack. CLI verbs: `milc machine dfa|sentinel|memory`, `milc shardize`, `milc meshnode|pccnode|peernode` (execution sites), `milc ranknode` (weight-carrying ANE rank).

## 7. Measured results

### 7.1 Resident transformer inference

A Qwen3-0.6B (28 layers, GQA, RoPE, SwiGLU, 64-token resident context) compiled through this stack and measured on a fanless MacBook Air:

| Backend | ms/token | tok/s | Structure |
|---|---|---|---|
| CPU evaluator | ~4,300 | 0.23 | f32 reference |
| GPU (Metal) | ~140 | ~7 | one Metal program per layer |
| ANE, per-op dispatch | ~48,000 | 0.02 | ~19k kernel dispatches/token |
| **ANE, resident** | **31** | **32** | **one `execute_sync` per token** |

The resident decode is **token-identical to the CPU reference** (verified by `coyote-apple oracle --resident`). The lesson is structural, not silicon-specific: the entire 28-layer model, KV cache, and head live on the engine, and nothing crosses the dispatch boundary mid-decode. Residency, not raw throughput, is the result.

### 7.2 The hardware limit, measured

The ANE plan-builder has a hard ceiling, established by bisection: monolithic programs fail `Model::load` (CoreML error **−14**) between **3,164 and 3,284 ops** (~51 MB fp16 at d=576). It is op count, not weight bytes — an int8 variant at 29 MB fails identically. Anything past ~26 SmolLM2-sized layers will not load under `cpuAndNeuralEngine` or `all`, though it runs on CPU and GPU. The fix is `--shard N` (layer shards + vocab-sliced heads threaded by `mil_infer::ShardedModel`): measured on SmolLM2-135M fp16 (`--shard 8 --head-shards 4`), all members load on every unit set, the plan places **84% of ops on the ANE** (535/634; 65% of estimated cost per `milc plan`), and top-1 agrees with the reference at all positions on all units.

### 7.3 The bug worth reading: fp16 sigmoid

The first resident decode produced garbage while the same source ran clean on CPU. A differential probe bisected it to one op: `silu` on 3072-wide tensors. The shared lowerer emits `sigmoid`/`silu` on >1024-element tensors as a clamped degree-13 Horner polynomial whose last two coefficients (~10⁻⁸, ~10⁻¹⁰) exist only to cancel lower terms at the clamp boundary; in fp16 they quantize differently, the cancellation breaks, and σ(6) evaluates to **−8.83** instead of 0.994 — `silu(9.94)` returns **−87.8** where CPU gives 9.94. The fix is instructive: `shardize` now detects the polynomial chain and collapses it to a real `sigmoid` op, which the e5 compiler accepts at these widths (verified max|Δ| 0.017 on a 3072-wide layer). This is the class of bug that exists only at the hardware boundary — invisible to the IR, invisible to CPU, fatal on the engine — and the methodology (differential probe → single-op bisection → hardware-accepted substitute) is the reusable asset.

## 8. Bad Apple: the organism that consumes the stack

The toolchain's largest consumer is Bad Apple, a sovereign personal-AGI organism for Apple Silicon built around a dual-brain design: a main brain (Qwen3-8B, 4-bit, MLX) on the GPU and a second brain on the Neural Engine, with senses (screen narration, ASR), memory (embeddings/RAG), and a hash-chained ledger verifiable without trusting the organism's own claims. Its ANE surface is extensive — roughly ten thousand lines across the Rust bridge core, four Swift organs, and three generations of the converter — and it exercises every claim this paper makes, in production shape rather than benchmark shape.

**The substrate.** The second brain is a Qwen3-4B converted to **36 independently compiled stateful FP16 layer shards**: each layer keeps its KV cache as opaque `MLState` so no host/ANE KV data moves per token, layer outputs pass zero-copy from shard to shard, the embedding table is a single memory-mapped FP16 tensor, and the vocabulary head is split across four contiguous INT8 LM-head shards. Every artifact is recorded in `conversion_manifest.json`; the Swift runtime selects the sharded path automatically when the manifest is passed as `BADAPPLE_ANE_MODEL`. Measured on the 36-shard substrate: **5.7 tokens/second** for the FP16 4B (the int8 configuration runs ~7–10 tok/s at under 1% CPU with 100% of runtime ops preferring the ANE) — deliberately not chasing the main brain's 15–20+ tok/s on GPU, because the ANE brain's job is not speed but *presence*: background cognition on silicon the GPU workload cannot starve.

**The bridge ABI.** `ane_core.rs` (1,529 lines) is the organism-side contract: it resolves the `bad_apple_ane_*` C exports by `dlopen` — create/destroy/predict/reset/prewarm, ANE-ratio and compute-units queries, selection-latency and artifact-ratio probes, shard probing, forward-hidden (single and multi), rewind, and position — so the implementation behind the ABI is interchangeable. Load order puts the environment override `BADAPPLE_ANE_BRIDGE` first: pointing it at `libBadAppleANEBridge` (`mil_ane_bridge`, §6.2) swaps the whole ANE brain onto the sovereign mil_infer/e5rt path with the CoreML bridge kept as an untouched fallback. The same binary thus runs on Apple's stack or this one, selected by a path — the practical meaning of "sovereign backend."

**Four organs, one chip.** The Swift layer (`BadAppleANE*.swift`, ~1,700 lines) instantiates four independent ANE residents, each with its own bridge handle and artifact:

- **Brain** — the second brain above: slow (~4–5 tok/s FP16), nearly free in power and CPU, taking background work while the GPU brain stays on the conversation.
- **Sentinel** — a watchdog model that vets proposed tool calls on dedicated silicon. The property that matters is structural: it cannot be starved, because a watchdog sharing the GPU can be DoS'd by the very workload it watches.
- **Drafter** — cross-silicon speculative decoding: the Qwen3-0.6B artifact on the ANE proposes draft tokens; the GPU model verifies *k* proposals in a single forward pass and commits only the longest matching prefix. Draft residency in the ANE driver's own region is the point.
- **Council** — a panel of persona judges, each an actual model pass on the Neural Engine, deliberating above a deterministic fourteen-seat feature pre-filter.

**Conversion pipeline.** `badapple-aneconvert` (3,286 lines current generation; 1,841-line v0.6.0 and 2,238-line legacy variants retained) turns HuggingFace checkpoints into the 36-shard substrate — GGUF/safetensors in, stateful shards + vocab-split INT8 heads + manifest out (~1.5 GiB for the Qwen3-4B configuration). `badapple-ane-rank` (78 lines) runs weight-carrying ANE ranks for mesh-brain pipeline parallelism across machines.

**Probing and perf discipline.** The organism ships its own measurement culture: `ane_probe`, `ane_gen`, `ane_route_probe`, `ane_vstep_probe`, and `ane_audit` examples; Swift `ane_layer_probe`/`ane_conform` tools; and a 452-line `ane_brain_perf` harness that benchmarks the substrate in-process. The honesty record is part of the suite: `docs/ANE_OFFLOAD_ATTEMPT.md` documents a *failed* offload (a bge-small embedding model whose `coremltools` torch frontend cannot lower `transformers`' dynamic-shape masking ops — `new_ones`, data-dependent shapes under both `sdpa` and `eager`), and the explicit decision *not* to chase main-brain-on-ANE because 4-bit/palettized LLMs frequently fail ANE operator specialization and fall back anyway. Negative results are committed alongside positive ones; that is what makes the positive numbers believable.

## 9. Case study: ANASTASIS on this stack

The ANASTASIS molecular-dynamics system (companion whitepaper) consumes `mil_infer`'s graph/HWX path directly for its silicon execution, and the integration surfaced — and now permanently tests — three platform facts:

### 9.1 HWX template regimes are shape laws

`compile_graph` lowering of a vector×matrix matmul to the conv1x1 dynamic template rejects contraction dims below 32 (`Cin=20` fails; Cin=32 succeeds). The MD graphs pad contraction dims to the next multiple of 32 (atoms 20→32, terms 87→96) with zeros — semantics-free, template-satisfying.

### 9.2 Surface layout is channel-planar

HWX tensor surfaces are channel-planar (64-byte planes); element addressing must go through `TensorDesc::offset` with the channel in the plane slot. An early consumer bug (reading outputs along the width axis) produced plausible-looking zeros — caught only by numeric comparison against the host reference, now a permanent harness check (bit-exact trajectory comparison).

### 9.3 Placement: schedulers decline, construction decides

Measured with `milc plan` across the MD graph family: CoreML places **100% of ops on CPU** for the fp32 gather/scatter formulation at batch 1 and batch 256, for the dense fp32 incidence-matmul formulation at batch 1 and 256, and for a standalone 84M-MAC skinny fp16 matmul ([87×20]@[20×49152]); a balanced 512³ fp16 matmul places 100% on ANE. Placement is shape-gated, and MD shapes (K=20) never qualify. The shipped path therefore contains no scheduler at all: `compile_graph` emits HWX Mach-O and e5rt executes it on the Neural Engine by construction — 16 steps × 256 batch lanes bit-identical to the Coyote reference in 9.6 s, exactness preserved by split-chunk operand decomposition (fp16 chunks below the 2048 exact-integer ceiling, recombined in i64). The durable lesson: when a scheduler's answer is consistently "no," emitting the binary yourself is not a workaround — it is the programming model.

## 10. Limitations

- **Private API surface.** `ANEC*`, Espresso, and e5rt are undocumented; this toolchain is measured against macOS on M4/h16g-class hardware, and OS updates can break ABI assumptions. The probes, fuzzers, and conformance batteries (315 `#[test]` annotations across the mil_spec and haruspex workspaces) exist to detect that quickly.
- **Op coverage is a subset.** The HWX emitter covers the transformer-LLM skeleton and the MD incidence forms, not arbitrary MIL; `Block::op` raw emission remains the escape hatch, and unsupported shapes fail at compile time with the template reason stated.
- **The ANE is approximate where it is fp16.** Token parity, not bit-faithful logits, for float models (cosine ~0.99 divergence compounds through stateful decode); exactness claims in this toolchain are reserved for integer-valued graphs whose bounds are proven and asserted (§9.3).
- **Sharded bundles are fixed-`--seq`.** EnumeratedShapes reaches the ANE but fails `cpu+gpu`/`all` planning; ShapeRange plans on CPU only (measured ~19% slower than fixed on `all`). Apple’s own guidance warns range-flexible models may not use the Neural Engine.
- **Training economics.** On-chip training is verified correct; large-curriculum parity is a compute-budget problem (layer-wise objectives are the designed path), not a correctness one.
- **Self-verified.** All numbers are measured on the author’s hardware by the author. The conformance batteries, differential probes, and `oracle --resident` harnesses ship precisely so others can check.

## 11. Methodology, distilled

1. **Dissect first.** If a framework ships only inside a shared cache, carve it, index it, and read it — with offsets as evidence (haruspex).
2. **Probe minimally.** One feature per program; structured diagnostics are information. Publish the resulting empirical spec (§3) so the next writer starts from measurements, not folklore.
3. **Emit natively.** Hand-encode the wire format (protobuf, HWX Mach-O, surface layouts); let the platform toolchain (`coremlc`, `ANECCompile` output comparison) act as verifier, never as generator.
4. **Manage residency explicitly.** Persistent surfaces and one-dispatch execution beat per-op dispatch by three orders of magnitude (§7.1); mutable surfaces turn inference-only hardware into a training substrate (§5.3).
5. **Differential-verify everything.** Every layer ships with a host reference and bit-exact (or stated-tolerance) comparison; every placement claim is a plan dump, every layout claim a numeric check, every compiler claim a byte comparison against the vendor's own output where available.
6. **Record the negatives.** Template regimes, op ceilings, scheduler refusals, and fp16 cancellation bugs are documented with the exact diagnostics that revealed them — they are the spec, too.

## 12. Availability

- **`mil_spec` workspace** (11 crates: `mil_spec`, `mil_compile`, `mil_convert`, `mil_infer`, `mil_lint`, `mil_machines`, `mil_onnx`, `mil_passes`, `mil_verify`, `mil_ane_bridge`, `milc`): `github.com/savageAZfck/mil_spec`, **MIT OR Apache-2.0**. Reproduce with `cargo build --release -p milc`, then `milc convert <model> -o out.mlpackage`, `milc lint`, `milc compile`, `milc ane run --emit-hwx`, `milc verify`. Empirical spec: `mil_spec/ANE_FRONTEND_SPEC.md`. Companion results paper: `mil_spec/ANE_WHITEPAPER.md`.
- **`haruspex`**: `github.com/savageAZfck/haruspex`, **MIT OR Apache-2.0**. Mach-O inspection (`parse`/`strings`/`audit_file`/`diff`), dyld-cache carving (`SharedCache`), AArch64 analysis (`scan_xrefs`, `function_starts`, `export_trie`, `disasm_listing`); examples: `cache_probe`, `carve`, `hunt`, `xref`.
- **Consumers:** `coyote-apple` (public, source-available proprietary) for the language-side passes (`rev_emit`, `enc_rev`, `certify`, `revscale`); ANASTASIS (public, source-available proprietary) for the direct-ANE MD execution of §9.3.

## References

1. Clark, A. "Programming the Apple Neural Engine in Pure Rust." `mil_spec/ANE_WHITEPAPER.md`, 2026. (Resident inference, hardware ceiling, on-chip training, fp16 sigmoid case study.)
2. Clark, A. "ANEC MIL Frontend — Empirical Spec." `mil_spec/ANE_FRONTEND_SPEC.md`, 2026. (ABI, result dictionaries, op matrix, fuzzer findings.)
3. Clark, A. "haruspex SPEC." `haruspex/SPEC.md`, 2026. (Mach-O guarantees, dyld-cache v0.2 contract, code-analysis v0.3.)
4. Apple. *MLModel format* (protobuf schema, BSD-3) — `github.com/apple/coremltools`, `mlmodel/format`. The public schema this toolchain hand-encodes.
5. Yao, A. C. "How to Generate and Exchange Secrets." *Proc. 27th IEEE FOCS*, 1986. (Garbled circuits; context for Bad Apple's encrypted organs.)
6. Clark, A. "ANASTASIS: Bit-Exact Reversible Molecular Dynamics." Companion whitepaper, 2026. (§9.3's consumer system; scalar/tensor/encrypted strata.)

---

*mil_spec + haruspex — read the entrails, write the binary, prove the placement.*
