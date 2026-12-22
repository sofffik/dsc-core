# Where DSC Core helps

An editor already processed a long document. You replace one sentence in the middle. Which calculations can the editor keep?

The included model predicts a byte from the 16 bytes just before it. A one-byte substitution can therefore affect a score at the changed byte and the next 16 positions. Farther away, the model sees exactly the same input again. DSC also looks for passages that moved after an insertion or deletion. It accepts a reusable score only when all 16 input bytes and the actual next byte match. It recomputes anything it cannot match.

## Four uses and what exists today

| Where | What you can run | What still needs to be demonstrated |
| --- | --- | --- |
| Coding assistant | Compare two source files or keep a scorer open after each save. Check how many predictions were reused. | A code assistant must use this particular score to benefit. There is no code generation or bug detector here. |
| GitHub pull request | Compare local Git commits. Try the optional read-only workflow in a test repository. | The template was tested locally. Its end-to-end time on hosted Actions has yet to be measured. |
| Document editor | Send successive drafts through the local stream. A VS Code example displays reused and computed counts on save. | The extension was tested against a simulated editor API and a real Python process. Desktop usability and save latency need a live editor trial. |
| Local neural network | Train the NumPy predictor or the optional [three-layer PyTorch model](PYTORCH.md). Compare reused predictions with a full pass. | A [T4 trial](PYTORCH.md#tesla-t4-results-for-021) found training savings for large batches of related versions. Each architecture needs its own check of what an edit can affect. |

## Fine-tuning on file histories

Suppose you maintain a program and have several revisions of its source files. Before renting a GPU, try the [CPU preview](GPT2.md#preview-batch-order-on-cpu). It counts exact input matches between nearby training examples. A batch can share the work of reading an identical passage while learning each version’s next token.

Pass related versions together. Check `extra_rows_avoided` to see how many more inputs could be shared by rearranging batches. A zero means the current order already does as well as the planner on those files. Keep the default order in that case. If you try automatic grouping, compare validation loss on a different file because changing the order can affect the trained model. Repeated files still carry their full weight in training.

## Different endings to the same prompt

Suppose eight training files contain the same instructions followed by different code examples. Their complete inputs can all be different. With [`--method prefix`](GPT2.md#shared-prefixes-on-cpu), GPT-2 can process the instructions once within a batch and then follow each ending independently. Every copy of the instructions and every ending still count in the training loss. This works when the shared text starts at the same token boundary in each chunk. It does not train on answers alone or rank one answer above another.

Start with `--method prefix --plan-only`. If `ordered_positions` is close to `adaptive_ordered_positions`, keep the default method. If it is substantially lower, time both on your own CPU. Version histories may already benefit from grouping identical chunks, leaving only a small additional opportunity. See the [full-file counts and optimizer timings](../benchmarks/COMPETITION.md).

## Fine-tuning when every passage is different

Suppose you have one copy of each help article or source file. There may be little for the batch planner to share. With [GPT-2 on CPU](GPT2.md#choose-an-update-and-optimizer), try `--update auto`. When the temporary inputs and gradients are small, the trainer can use them to update large weight matrices directly. It avoids making a separate full-size table of changes for each matrix. When the temporary data would be large, it can instead update one parameter at a time.

Read `update` in the output to see what ran and `update_reason` to learn why. If your training already relies on AdamW, use `--optimizer adamw` to keep that choice. Automatic update selection keeps AdamW on the standard PyTorch path. Each new run starts with fresh optimizer state.

For a short job, the first change to weights loaded from disk can take much of the time. Try `--private-weights` if you have room in RAM for a temporary copy. Compare `train_s` and `peak_rss_bytes` with and without the flag, starting from the same checkpoint. Compare the resulting models on files held out of training. These options affect fine-tuning speed. They do not speed up text generation.

## A code edit

Run `dsc-core demo` after installation. Then compare two real versions of a file.

```sh
dsc-core train dsc_core/model.py dsc_core/scoring.py -o local.npz
dsc-core compare old.py new.py --model local.npz
```

The comparison runs five strategies on the revised file. `full` recalculates every position. `prefix` uses results up to the first edit. `ends` keeps a matching suffix too. `local` also searches for matching passages in the middle. `auto` samples up to eight interior windows to decide whether to search. A missed match just costs extra computation. The command runs all five to verify correctness. For regular use, call `Scorer.score` once per version.

The returned arrays map index zero to byte offset 16. An input of 16 bytes or fewer has no complete prediction and returns a null mean loss. Lower mean loss means the model found the observed bytes more predictable. A low score provides no guarantee of correct syntax, factual accuracy or security.

## A document that changes throughout the day

Start `dsc-core stream --model local.npz` once. Send one JSON object per line, using UTF-8. Each line holds a complete revision. Finish with a reset when switching documents.

```jsonl
{"text":"The first draft will be ready on Monday."}
{"text":"The first draft will be ready on Thursday."}
{"reset":true}
```

Each revision returns the selected strategy, the number of reused and computed positions, and the mean loss. The process holds the previous text and scores in memory. A reset discards them. Keep separate sessions for separate documents. After replacing a model, start a new session. A running scorer takes its own frozen copy of the model.

The [VS Code example](../examples/vscode/README.md) automates this exchange on save. It handles one selected local text file. The [plain Python example](../examples/document.py) needs no editor. It reuses 105 predictions and computes 21 after one word changes.

## A pull request

```sh
dsc-core review --repo /path/to/checkout --base HEAD~1 --head HEAD --model local.npz
```

The adapter reads committed Git objects. It leaves uncommitted changes untouched and never imports submitted source code. The report lists paths, skipped files and per-file counts. The default limit is 1,000,000 bytes per blob. Regular UTF-8 source and document formats are selected by an explicit allowlist. Added files have no earlier results. Deleted files have no new targets.

In a [recorded version 0.1 comparison](../benchmarks/git-example.json) between two MLCodec commits, the English DSC document reused **18,395** positions and computed **3,009**. The newly added Python benchmark needed all **8,534** positions. File history makes the difference.

The [GitHub workflow template](../examples/GITHUB.md) prints aggregate statistics in the job summary. Every job trains the example and scores originals again. A high reuse rate alone cannot justify adding this job to CI.

### Keep results between Git commands

```sh
dsc-core review --model local.npz --cache-dir "$HOME/.cache/dsc-core" --base HEAD~2 --head HEAD~1
dsc-core review --model local.npz --cache-dir "$HOME/.cache/dsc-core" --base HEAD~1 --head HEAD
```

A `base` hit restores the previous file’s scores and evaluates changes. A `head` hit returns an already scored version without a neural pass. Only unchanged model weights, byte contents and cache format qualify. Remove the cache directory to clear it or omit `--cache-dir` to disable it. Keep the same checkpoint between invocations.

The default 64 MiB storage budget applies to the entry files, excluding temporary writes and filesystem overhead. Set `--max-cache-mib` to adjust it. Old entries are evicted. Records contain predicted bytes and losses and can reveal information about a file. Keep this directory private and separate it from untrusted code. Checksums can detect corruption. They do not authenticate a cache from another person. The sample hosted workflow leaves disk caching disabled.

## A practical decision

1. Start with a real feature that already uses this model's predictions. Measure a full pass, then measure successive saves in one warm session.
2. Check both prediction equality and time. Compare against prefix caching. Include the first pass, file transfer, process startup and memory when measuring the whole application.
3. Use full scoring for a single unseen file. Appends usually suit prefix caching. Test DSC on repeated edits near the beginning or middle with long unchanged sections.
4. For [training](TRAINING.md), separately measure ordinary random samples, repeated contexts in the same batch and repeated passes over a frozen encoder. They save different work.

The local matcher checks a bounded set of candidate positions. It can miss reusable passages, which increases work. Reusing full-attention outputs, dropout states, absolute positions or results across weight changes requires a different correctness argument.

## Ideas not yet tested

The byte model needs only NumPy, runs on a CPU in little memory, and after an edit recomputes only the scores
the edit can change, including text that moved. These uses follow from that. None has been measured yet; each
line names the existing tools it would have to beat and the test that would decide it.

| Idea | Why the byte model might fit | Bar to beat | Deciding test |
| --- | --- | --- | --- |
| Secret and leak scanning in an editor or pre-commit hook | A key, token or password is a run of bytes the model finds very surprising inside otherwise predictable code; only edited text is rescored | `detect-secrets` (entropy plugins), `gitleaks`, `trufflehog` rules | SecretBench: recall at equal false positives, time per MB ([issue #1](https://github.com/sofffik/dsc-core/issues/1)) |
| Novelty and near-duplicate filtering for scraped data | The share of reused scores says how much of a document repeats known text, even when passages moved | MinHash/LSH, exact substring deduplication with suffix arrays | Precision/recall of duplicate pairs on a web crawl sample, documents per second |
| Anomalies in logs and sensor telemetry on small devices | Logs repeat templates; a rare byte sequence stands out by its loss; NumPy fits a router or single-board computer | Drain template parsing, DeepLog / LogBERT | Labelled log benchmarks (e.g. HDFS, BGL from Loghub): F1 and CPU time per line |
| How text was written (typing and pasting patterns) | The edit stream itself (small fixes vs. large pastes) can be scored incrementally | Keystroke-dynamics and AI-text detectors | A labelled set of recorded writing sessions, collected with the writers' consent |
| Private personalisation on the user's device | The CPU fine-tuning path already runs under a RAM limit | On-device LoRA fine-tuning | Next-token accuracy on held-out personal text after nightly updates, energy per night |
| Other byte sequences: DNA and proteins, MIDI, packet captures | The model reads raw bytes, so repeated motifs with shifts are handled like moved text | Domain models (k-mer models, sequence aligners) | Reuse share and loss against a domain baseline on one public dataset per type |

The most promising first test is secret scanning: the data is public, the bar is clear and the run needs only a
CPU.
