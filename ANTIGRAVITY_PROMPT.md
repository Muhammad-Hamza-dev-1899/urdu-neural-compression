/goal /plan /teamwork

# MISSION
Build the project described in my proposal: "Learned Lossless Compression for Urdu Text"
(CS-272 AI, Fall 2026). A model trained FROM SCRATCH predicts each next character of Urdu text,
and an arithmetic coder written from scratch turns those predictions into bits. Decompression must
reproduce the EXACT original bytes (SHA-256 identical).
If you can reach it, read the proposal first:
/mnt/LEXAR_EXTRA/3rd_semester_Lectures_Notes_Labs/AI/Project/Urdu_Compression_Project_Proposal.pdf

Work in the current workspace. Keep going until EVERY gate in the Evaluation Matrix is PASS and the
score meets the DONE rule. Do not stop early. Only ask me something if you are truly blocked (for
example, no GPU or a dataset you cannot download). When blocked, write it in PROGRESS.md and carry on
with work that does not depend on it.

# HARD CONSTRAINTS (from the proposal: never break these)
1. NO pretrained models, NO transfer learning, NO pretrained tokenizers. Every learned part is trained
   from scratch on public Urdu text.
2. The arithmetic coder and the n-gram model are written by us in plain Python/NumPy. No compression
   or entropy-coding libraries (no constriction, no arithmetic-coding packages) inside the codec.
   gzip/bzip2/xz are used ONLY as baselines to compare against.
3. Lossless means byte-for-byte. Unicode normalisation may be used ONLY if it is fully reversible
   (store whatever is needed to undo it), or ONLY on the training copy of the corpus. Never change the
   user's input permanently.
4. Decoding must be deterministic: probabilities are quantised to integer frequencies before coding,
   and transformer inference runs on the CPU with fixed settings (torch.set_num_threads(1),
   torch.use_deterministic_algorithms(True), fixed dtype float32, eval mode, no dropout).
5. The held-out TEST split is never used for training, tuning or model selection.
6. Hardware: one RTX 4050 laptop GPU (6 GB VRAM). Transformer: about 1–3M parameters, context 128–256
   characters. Training should take a few hours at most.
7. Never invent numbers. Every number in a table, plot or report must come from a script whose
   output is saved under results/.

# TEAM (teamwork roles)
- Lead / Architect: owns PLAN.md, splits the work, runs every checkpoint evaluation, has final say.
- Data Engineer: corpus download, cleaning, splits, edge-case files.
- Coding Engineer: arithmetic coder, container format, CLI.
- Statistical-Model Engineer: adaptive order-k character model with Witten-Bell smoothing (PPM-style).
- ML Engineer: character-level transformer: training, quantised inference, coder integration.
- QA / Benchmark Engineer: tests, SHA-256 round-trips, fuzzing, baselines, ablations, timing.
- Docs Writer: README, plots, final report, demo script.
Rule: nobody grades their own work. QA or the Lead checks each milestone independently.

# REPO LAYOUT
urducomp/        package: coder.py, ngram.py, transformer.py, vocab.py, container.py, cli.py
scripts/         data prep, training, benchmarking, ablation, plotting
tests/           pytest + hypothesis
data/            raw/, processed/{train,val,test}/, edge_cases/  (large files git-ignored)
models/          trained weights + config + vocab
results/         JSON/CSV outputs and plots
docs/            REPORT.md, figures
PLAN.md, PROGRESS.md, EVAL.md, README.md, pyproject.toml, requirements.txt

# MILESTONES (follow the proposal's 14-day timeline in order)

## M0: Setup (Lead)
- git init, .gitignore, venv, pyproject.toml, requirements (torch with CUDA, numpy, pytest,
  hypothesis, matplotlib, tqdm). Check that `torch.cuda.is_available()` works and log the GPU name.
- Create PLAN.md (tasks per milestone), PROGRESS.md (running log), EVAL.md (the matrix below).

## M1: Corpus and baselines (proposal days 1–2)
- Download public Urdu text: the "Urdu News Dataset 1M" (GitHub) and an Urdu Wikipedia dump/extract.
  Record the URL, license and size of each source in data/SOURCES.md.
- Clean it: strip markup and empty lines, fix encoding, keep the Urdu script. Any normalisation must be
  reversible or apply to the training copy only.
- Split by document (not by line) into train / val / test. Make the test set several files of
  1–5 MB plus one combined test file. Write the SHA-256 of every split to data/SPLITS.sha256.
- Edge-case files: empty file, 1 byte, pure English, mixed Urdu/English, Urdu + Western digits,
  diacritics (araab), ZWNJ/ZWJ, emoji, characters never seen in training, invalid UTF-8 bytes,
  a single repeated character.
- Baselines: scripts/baselines.py runs gzip -9, bzip2 -9, xz -9e on val and test. Record size, ratio,
  bits per character (bpc = 8 * compressed_bytes / num_chars) and time. Save results/baselines.json.

## M2: Arithmetic coder (proposal days 1–2)
- A 32-bit integer arithmetic encoder/decoder (range-coder style with carry/underflow handling) that
  codes a symbol from an integer frequency table (cumulative totals ≤ 2^16, every symbol freq ≥ 1).
- A Model interface: `get_freqs(context) -> int array`, `update(symbol)`. The coder works with ANY model.
- Vocabulary: characters seen in train, plus ESCAPE and EOF symbols. An unseen character is coded as
  ESCAPE followed by its raw UTF-8 bytes under a fixed uniform byte model. Invalid UTF-8 must also
  round-trip (use byte-level escape / surrogateescape handling).
- Container header: magic bytes, format version, model id + model hash, original byte length,
  SHA-256 of the original. The decoder checks the hash and refuses a mismatched model.
- Unit test: an order-0 model on random symbol streams must round-trip exactly, and its code length
  must be within 0.1% (+ a few bytes) of the ideal −log2 p sum.

## M3: Adaptive n-gram model (proposal days 3–5)
- An order-k character model, k = 1..6, with Witten-Bell smoothing / PPM-style backoff to lower
  orders, ending at an order −1 uniform model. Adaptive: it starts empty and learns while it codes,
  so no training is needed. Add an optional "primed" variant that first trains on the train split
  (report it separately, and count its model size).
- Integer-quantise the probabilities in exactly the same way in encoder and decoder.
- Check that the real compressed size matches the ideal code length within 0.5%.
- Sanity check against the proposal's pilot numbers: order 5 on about 2 MB of Urdu news should give
  roughly 1.9 bpc and beat bzip2 -9. If it is much worse, debug before going on.
- CLI works end to end: `urducomp compress --model ngram --order 5 in.txt out.uc` and
  `urducomp decompress out.uc back.txt`, with SHA-256 identical.

## M4: Character transformer (proposal days 6–9)
- A decoder-only transformer trained from scratch in PyTorch: about 1–3M parameters (for example
  4 layers, d_model 192–256, 4 heads), learned or sinusoidal positions, context 128–256, vocab from M2.
- Train on the GPU with AdamW, cosine LR with warmup, dropout, gradient clipping, mixed precision for
  training only. Pick checkpoints by VALIDATION bpc. Log train/val loss curves to results/.
  Remember: validation cross-entropy in bits per char IS the ideal compressed size.
- Train two context lengths for the ablation: 64 and 256 (same everything else).
- Compression inference (CPU, deterministic, float32): for each position, run the model on the
  previous ≤ ctx characters (use a sliding window, plus a KV cache if it helps), take softmax, then
  quantise to integer freqs with total 2^16 and every freq ≥ 1 using a deterministic rounding rule.
  The decoder runs the identical code path.
- Determinism test: compress → decompress in a SEPARATE process, 5 times, on several files. The
  SHA-256 must match every time. Also run a test that compares the quantised frequency tables
  produced on the encode and decode sides for the first 10k positions.
- Optional (only if all gates already pass): an n-gram + transformer mixture (logistic mixing),
  reported as an extra row.

## M5: Evaluation and ablation (proposal days 10–12)
- On the held-out TEST split, for gzip, bzip2, xz, n-gram (orders 1–6) and the transformer (ctx 64 and 256), record:
  compressed size, compression ratio, bpc, compress and decompress speed (KB/s), and peak RAM.
- Fair-comparison table: transformer size WITH and WITHOUT the model weights (fp32 and int8/fp16 size)
  added, and how large the input must be before the model pays for itself.
- Ablations: bpc vs n-gram order (1–6); bpc for transformer context 64 vs 256.
- If the transformer is slow (KB/s), use test files of a few MB and report the speed honestly.
- Save everything to results/*.json and *.csv. Plot ratio/bpc bars, the order curve, loss curves
  and speed vs bpc to docs/figures/*.png.

## M6: Demo, docs and report (proposal days 13–14)
- Demo: scripts/demo.py (or a simple Gradio app) that takes Urdu text or a file, compresses it with
  each method, shows sizes and bpc side by side, decompresses, and shows "SHA-256 match ✔".
- README: setup, how to download the data, train, compress, decompress, reproduce every table.
- docs/REPORT.md following the proposal's structure: problem, AI techniques (transformer, n-gram /
  Witten-Bell, information theory / arithmetic coding, NN training), data and ethics (including:
  compression is not encryption), method, results tables and plots, ablation, cost, determinism,
  limitations, future work.
- `make reproduce` (or one script) re-runs evaluation from saved models and rebuilds all tables.

## M7: Final verification (Lead + QA)
- Clean clone → fresh venv → install → `pytest` → `make reproduce` → check that the report numbers
  equal the results JSON. Score the full matrix. Anything failing goes back to the milestone that owns
  it, then re-verify.

# EVALUATION MATRIX (score at the end of EVERY milestone; append a dated section to EVAL.md)
| #  | Criterion                     | PASS condition                                                              | Weight |
|----|-------------------------------|-----------------------------------------------------------------------------|--------|
| G1 | Losslessness                  | SHA-256 match on all test + edge-case files and ≥ 5,000 hypothesis fuzz cases, for every model | GATE |
| G2 | From-scratch rule             | No pretrained weights/tokenizers; coder + n-gram use no compression libs (grep imports to prove it) | GATE |
| G3 | Determinism                   | Transformer decode in a separate process matches 5/5 times               | GATE   |
| G4 | No test leakage               | Test split hashes unchanged; no training/tuning script reads data/processed/test | GATE |
| 1  | Coder efficiency              | Real size within 0.5% of ideal −log2 p code length                        | 10     |
| 2  | n-gram beats classical        | Best n-gram bpc < bzip2 -9 and xz -9e on test                             | 15     |
| 3  | Transformer quality           | Transformer test bpc < best adaptive n-gram bpc (stretch: ≥ 10% lower)    | 20     |
| 4  | Full evaluation table         | All methods × {size, ratio, bpc, speeds, model size} on held-out test     | 10     |
| 5  | Ablations                     | n-gram orders 1–6 and transformer ctx 64 vs 256, with plots               | 10     |
| 6  | Tests and code quality        | pytest green, ≥ 80% coverage on urducomp/, ruff clean, type hints         | 10     |
| 7  | CLI and demo                  | CLI compress/decompress works for each model; the demo runs end to end    | 10     |
| 8  | Reproducibility               | Clean clone + one command rebuilds every table; seeds fixed               | 5      |
| 9  | Report and docs               | README + REPORT complete; every number matches results/                   | 10     |

DONE = all four GATES PASS **and** weighted score ≥ 90/100 **and** no criterion below half its weight.
If criterion 3 cannot pass after honest effort (≥ 3 documented training attempts with different
hyperparameters), the n-gram compressor is the fallback deliverable, as the proposal says. In that
case, document the transformer result honestly instead of hiding it.

# CHECKPOINT PROTOCOL (after every milestone; no skipping)
1. Run pytest, the round-trip/SHA-256 suite, lint, coverage, and the relevant benchmarks.
2. In EVAL.md, fill every row: score, PASS/FAIL, evidence (the command run + path to its output file).
3. In PROGRESS.md: what got done, what failed, the current blocker, the next 3 actions.
4. Regression rule: if bpc or a gate gets worse than at the last checkpoint, fix or revert before moving on.
5. git commit: "M<x>: <summary> | gates <n>/4 | score <NN>/100".
6. The Lead re-reads this prompt's HARD CONSTRAINTS and confirms that none was broken.

# GENERAL RULES
- Get a simple, correct version working first, then optimise. Correctness beats compression ratio.
- Keep PLAN.md / PROGRESS.md current so work can resume after any interruption.
- Do not touch files outside this workspace (reading the proposal PDF is fine). Do not commit
  datasets or checkpoints over 50 MB; add them to .gitignore and give a download/training script instead.
- At the end, print a final summary: the matrix scores, the main results table (bpc for every
  method), how to run the CLI and the demo, and the known limitations.

Start now with M0.
