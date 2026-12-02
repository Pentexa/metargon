# Lora's local neural brain

METARGON Lora uses its own GPT-style language model, initialized from scratch and
run on the local machine. The launcher does not start a separate pretrained
foundation model or remote chat provider. Conversation text stays on the
machine.

## Current model

Run `python lora.py` with PyTorch installed to use Lora's trainable
model directly. This mode uses an explicit `METARGON_LOCAL_BRAIN_PATH`
if set. Otherwise it prefers the checkpoint that fits available RAM: micro
below 4 GiB or when RAM cannot be measured, standard at 4 GiB or more. If that
profile is absent, it falls back to the other checkpoint. An empty profile
creates `lora-brain-micro.pt` with random weights and a byte vocabulary
(124,800 parameters). You can start teaching through chat immediately.

- Decoder-only Transformer with a 128-wide, four-layer configuration. With
  the default 512-token target vocabulary, it has up to **891,648 trainable
  parameters**; the byte-only base is 859,136.
- The micro checkpoint can reuse its learned blocks for recurrent depth. The
  current checkpoint has two distinct blocks and applies them twice per forward
  pass (`recurrent_steps=2`): effective depth four with 141,056 parameters and
  a 512-entry BPE vocabulary. Recurrent passes reuse weights while using more
  computation and attention-cache memory. Set `--recurrent-steps` during local
  training to select the number of passes; older checkpoints default to one.
- A small byte-pair vocabulary is learned from up to 100,000 bytes of local
  text. It reserves up to 50,000 bytes for the latest structured
  question-answer examples, then uses the remaining budget for the supplied
  corpus. UTF-8 bytes remain available as fallback, so unseen Turkish words
  and code can still be represented. Encoding applies saved merge ranks in
  training order, so a learned token sequence stays consistent at inference.
- Once saved, the tokenizer vocabulary stays fixed so existing weight IDs
  remain stable; later words use the byte fallback unless the model is
  rebuilt from a larger corpus. A byte-only checkpoint can be expanded with
  `--rebuild-tokenizer`; old weight rows are copied and new BPE rows start from
  the embeddings of their constituent byte tokens.
- Maximum context: 256 tokens for the standard profile and 128 for the current
  micro profile. Learned merges let frequent text occupy fewer context slots
  than byte-only encoding; the context remains short compared with large
  language models.
- Generation caches per-layer attention keys and values, so each new token
  does not require recomputing the whole prompt. Cache storage is allocated
  once per context window, avoiding a growing key/value copy at every token.
  The output token buffer is also allocated once and filled in place, avoiding
  a full sequence copy after every generated token. When the chat window fills,
  generation rebuilds the cache with a suffix of the current question and
  recent answer tokens, matching the continuation layout used during training.
  This leaves space for more cached steps before the next rebuild.
- The scratch-model chat adapter condenses the agent instructions and live state into
  the model's short prompt window. It can include Lora's taught name, relevant
  user notes, and current Academy state; when space is tight it drops older
  dialogue first and preserves the latest user turn. If the instructions do
  not fit, the adapter keeps the `user:` and `assistant:` markers used in
  teaching. If the user turn alone is too long, it keeps an excerpt from both
  its beginning and end around an omission marker, so a trailing question or
  error message can remain in view.
- Training is from text the user supplies. A fresh model has random weights;
  it cannot hold a conversation until it has been trained. This is a first
  local learning core, not a ChatGPT-level model.
- METARGON Lora uses its own checkpoint: an explicit `METARGON_LOCAL_BRAIN_PATH`
  if configured, then the local micro/standard profile selected for available
  RAM. The default Lora data directory is `%LOCALAPPDATA%/Metargon/nest` on Windows and
  `$XDG_DATA_HOME/metargon/nest` or `~/.local/share/metargon/nest` on Linux.
  Set `METARGON_NEST_HOME` to use another data directory. On first startup,
  root-level files from the old repository `.nest/` home are copied there and
  left in place; its research subdirectories are not copied. A migration
  marker prevents stale forgotten notes from being imported after a later
  profile reset.
- Taught notes, Q/A lessons, and local checkpoints are flushed before their
  atomic replacement. POSIX directory entries are also synced where supported,
  strengthening persistence across an abrupt shutdown.
- AdamW optimizer state is stored beside the model in
  `lora-brain.pt.optimizer.pt` and loaded only for training or online teaching.
  Normal inference keeps it out of memory. Older checkpoints with embedded
  optimizer state remain readable and are rewritten in the split format when
  saved again.
- Checkpoint loading uses PyTorch's meta-device assignment path when available,
  avoiding a random-weight allocation and a second copy of model weights.

## Lora-only runtime

The normal `python lora.py` entry point loads only Lora's own trainable local checkpoint. It does not start a separate language model, model server, or remote chat provider. Saved user facts and question-answer lessons remain in Lora's local memory and can be replayed during weight updates.

A profile can also opt into generated conversation with a `dialogue.json` file. Set `runtime` to the llama.cpp server executable, `weights` to a local GGUF file, and optionally `name` to the model name. Relative paths are resolved from the profile directory. The launcher starts the generator on loopback and the existing checkpoint continues to drive Academy tasks and local teaching. Conversation replies use the generator, including replies informed by saved lessons or task results.

The current checkpoint also has a separate, project-curated Turkish seed corpus
at `training_data/lora_turkish_seed_v1.jsonl`. Its 28 examples teach basic
conversation and carefully worded facts about METARGON and Lora. The
`project-curated` source tag distinguishes these examples from personal lessons
that the user taught in chat. The latest update resumed the micro checkpoint
for 400 steps, replayed five saved user lessons and one saved user note, and
reduced loss on one held-out project document from 3.6161 to 3.6057 nats per
byte. This is a narrow training diagnostic, not evidence of reliable open-domain
language ability. No external teacher API was used for this update.

Repeat the update with the local trainer:

```powershell
python -m nest.train_local_brain `
  --data training_data/lora_turkish_seed_v1.jsonl `
  --validation-data docs/METARGON_LORA.md `
  --resume --profile micro --recurrent-steps 2 `
  --steps 400 --learning-rate 0.00001
```

## Install and train

The current Windows machine can use the CPU build of PyTorch. The repository
requirements file selects PyTorch's official CPU wheel index.

```powershell
python -m pip install -r nest/requirements-local-brain.txt
```

Create a local directory of training files. Supported formats are `.txt`,
`.md`, and `.jsonl`. JSONL accepts a `text` field, `user` and `assistant`
fields, or a `messages` array with `role` and `content` fields. A dialogue
record can look like:

```json
{"messages":[{"role":"user","content":"Merhaba"},{"role":"assistant","content":"Merhaba, ben Lora."}]}
```

Question/answer records can also supply their source passage in `context`.

```json
{"context":"Not: Kuzey Kutusu raf 27. Güney Kutusu raf 18.","prompt":"Kuzey Kutusu hangi rafta?","answer":"27"}
```

The trainer puts the passage before the question during tokenization and
answer training. Identical questions can appear with different passages,
including different answers when the passage changes. Keep each passage
short enough to fit the model's token window along with the question and answer.

You can teach the same format directly in chat. Use Shift+Enter or paste the
whole example as one message.

```text
Not: Kuzey Kutusu raf 27.
Soru: Kutu hangi rafta?
Cevap: 27
```

Ask again with the `Not:` and `Soru:` lines. In English, use `Context:`,
`Question:`, and `Answer:`. The source text stays tied to the question, so
another source can have its own answer. Corrections and explicitly taught
question alternatives apply to that source. To forget one source-specific
lesson, put `Unut: ders:` before its `Not:` and `Soru:` lines. If the question has only
source-specific lessons and no matching source is in personal memory, Lora asks
for it; a strong wording match to a saved source-specific question also triggers
that request. If the exact saved passage is already in personal memory, Lora
can reuse the answer learned or corrected for that passage and question.

For a new source, Lora can follow the supported location and classification
statements directly.

```text
Notlar: Kapsül bir Numune. Kapsül, Mavi Kutu içinde.
Mavi Kutu, Soğuk Depo içinde.
Bir şey Numune ve Soğuk Depo içindeyse, Soğuk Numune sayılır.
Soru: Kapsül bir Soğuk Numune mi?
```

The facts come from the supplied source. Classification can combine its
rules with the rules of the open lesson, or with unscoped rules when no
lesson is open. The reply cites the notes and rules behind the inference.
The source and inferred answer apply to this question only.

For item counts, give a whole number and the item type for each named object.

```text
Notlar: Mavi Kutuda 12 vida var. Kırmızı Kutu 7 vida içerir.
Soru: Mavi Kutu ve Kırmızı Kutu toplam kaç vida içerir?
```

Lora answers `19 vida` and quotes both counts. You can also ask `Toplam kaç
vida var?` for the total across the supplied notes, ask for one box's count,
or ask for the difference or the box with more. A calculation can use up to
eight objects. Missing or conflicting counts are shown in the reply.

To use the same counts later, teach each statement separately with `Hatırla:`
or `Remember:`. In English, for example, teach `Remember: Blue Box contains
12 screws.` and ask `How many screws does Blue Box contain?`. For saved
totals, name the objects in the question. Teach related counts in the same
lesson. `Düzeltme: Mavi Kutu 14 vida içerir.` replaces the saved screw count
for that box in its lesson.

Add `rejected_context` to compare the supporting passage with one similar
passage that cannot answer the question.

```json
{"context":"Not: Kuzey Kutusu raf 27.","rejected_context":"Not: Kuzey Kutusu kod 27.","prompt":"Kuzey Kutusu hangi rafta?","answer":"27"}
```

The learner compares the same answer under both passages and trains it to
score higher with the supporting passage. The comparison shares the ordinary
training step and uses the first window for long answers. Existing answer
corrections can supply a separate comparison in the same example.

Train and save the weights locally:

```powershell
python -m nest.train_local_brain --data training_text --steps 2000
```

By default, the trainer writes the checkpoint and reads saved lessons from
the same NEST home used by the server. It honors both `METARGON_NEST_HOME` and
`METARGON_LOCAL_BRAIN_PATH`; explicit `--output` and `--lessons` arguments
override those defaults. When present, the saved lessons file is included in
answer-focused training, including during `--resume`. Identical questions,
answers, and source passages found in both sources are counted once. The
trainer preserves confirmation counts and correction tags across copies. Use
`--lessons path/to/lessons.jsonl` to select another lesson file or
`--no-lessons` to leave saved lessons out of a training run.
Text files are read in 64K-character chunks and JSONL records one line at a time.
Each training document or text chunk receives its own BOS and EOS markers, so
the model sees a clear beginning and end for every supplied example.
Encoded tokens are spooled to a temporary fixed-width file and memory-mapped
for training, avoiding a Python object and a resident RAM slot for every token.
The temporary token file is removed after completion or `Ctrl+C`.
Answer-focused replay selects at most 256 structured Q/A examples by default:
the newest half, plus older examples spread across the history. Up to a quarter
of the older slots can favor user-confirmed or corrected lessons; the rest keep
uniform temporal coverage. This affects replay selection, while confirmation
and correction loss weights remain separately bounded. Set
`--qa-example-limit 32` (or another positive count) to lower replay memory use
on a small device. The trainer scans JSONL files incrementally and records the
selected, available, and configured-limit counts in checkpoint metadata. Saved
lessons remain in their separate persistent JSONL file; the replay cap only
limits a training run.

Then start NEST. The UI reports **Yerel model** when it loads that checkpoint.
Continue training with new local examples using `--resume` and the same
`--output` path.
If the output checkpoint already exists, a fresh run stops before training;
use `--resume` to keep learning from it or `--overwrite` to intentionally
start a new model. A resume carries forward cumulative step and online-teaching
counters in the checkpoint metadata. Training saves an atomic recovery
checkpoint every 250 optimizer steps by default; set `--checkpoint-every 0`
to disable periodic saves. A `Ctrl+C` after at least one completed optimizer
step also saves the latest state. After an interrupted run,
`run_steps_completed` records progress in the checkpoint metadata, and
`--resume --steps N` adds N more steps. The output path cannot replace a
training file or the saved lesson file.

New training runs default to `--profile auto`: the trainer uses the micro
shape when available RAM is below 4 GiB or cannot be measured, and the standard
shape otherwise. It prints the selected profile. `--profile standard` or
`--profile micro` overrides the choice. A resume uses the checkpoint's saved
shape; without `--output`, it resumes the only existing default profile, and
asks for an explicit path if both profile checkpoints exist.

For tighter CPU and RAM limits, create a separate smaller checkpoint with
`--profile micro`:

```powershell
$env:METARGON_LOCAL_BRAIN_THREADS = "2"
python -m nest.train_local_brain --data training_text `
  --profile micro --steps 2000
```

The profile uses width 64, two layers, two attention heads, a 128-token context,
batch size 4, and 64-token training sequences. With a 512-token vocabulary it
has up to **141,056 trainable parameters**, compared with 891,648 in the
standard profile. It uses less model and training memory but has less capacity;
this is a device-size option, not evidence of language-quality parity. Explicit
dimension options override profile defaults. Resuming always uses the shape
saved in the checkpoint, so use a new output path to create a micro model. The
profile's default output is `<NEST home>/lora-brain-micro.pt`. If that is the
only checkpoint and no managed or external server is active, NEST discovers it
automatically. To select a different checkpoint, set
`METARGON_LOCAL_BRAIN_PATH` to its full path.

```powershell
$env:METARGON_LOCAL_BRAIN_THREADS = "2"
python lora.py --scratch
```

The explicit scratch mode uses Lora's own trainable checkpoint and takes
precedence over the managed foundation server.

`METARGON_LOCAL_BRAIN_THREADS` optionally limits PyTorch CPU worker threads for
initial training, local inference, and online teaching. Leave it unset for PyTorch's default, or
try a small value such as `1` or `2` on a low-core device; the best setting
depends on its CPU and may trade throughput for lower contention.

### Validating a Turkish micro checkpoint

Pass `--validation-data` a separate local text file or directory. The trainer
scores it before and after the run and saves both scores in the checkpoint.
It reports next-token log loss per UTF-8 byte, which keeps the unit of measure
consistent across tokenizer sizes. Lower values indicate better prediction on
that text. Use the same held-out text across runs and keep duplicate sentences
out of the training split.

The Turkish pilot uses the `# text` sentences from the published train and
test splits by the Boğaziçi University TABILAB contributors, under CC BY-SA 4.0.
Each sentence is a JSON string on its own line. The preparation removes
duplicates within each split and removes training sentences from the test split.
The resulting sets contain 7,747 training and 973 test sentences.
[UD Turkish BOUN r2.19](https://github.com/UniversalDependencies/UD_Turkish-BOUN/tree/0def94a229dcbc28d32192b0138b560c075c6d87)

```powershell
$env:METARGON_LOCAL_BRAIN_THREADS = "2"
python -m nest.train_local_brain --profile micro `
  --data .nest/studies/boun-r2.19/train.jsonl `
  --validation-data .nest/studies/boun-r2.19/test.jsonl `
  --output .nest/studies/boun-r2.19/lora-brain.pt --no-lessons --no-notes `
  --steps 2400 --batch-size 8 --sequence-length 96 --learning-rate 0.0015 --seed 17
```

On CPU the 141,056-parameter model improved from 3.2391 to 1.7353 nats per
byte on the test split. In a separate teaching check, all six saved answers
were recalled after reopening the checkpoint. At the default online learning
rate of 0.00002, weights alone generated 0/6 exact answers to unseen forms and
the text score was 1.7368. At an experimental rate of 0.0005, weights alone
generated 5/6 exact answers on the taught forms and 2/6 on unseen forms, while
the text score rose to 1.9713. This check used one pretrained checkpoint and
54 updates per copy.

To open the pilot as a separate profile, point NEST at its checkpoint.

```powershell
$env:METARGON_NEST_HOME = ".nest/studies/boun-r2.19"
$env:METARGON_LOCAL_BRAIN_PATH = ".nest/studies/boun-r2.19/lora-brain.pt"
python lora.py --scratch
```

### Replaying corpus text during chat teaching

Add `--retain-corpus-replay` to the training command to keep up to 192 small
token windows from `--data` inside the checkpoint. The saved windows can be
decoded back into excerpts of the training text. Each supervised Q/A update in
chat rehearses up to two windows in the same optimizer step as the lesson.
The checkpoint tracks the next windows to use across restarts and enables a
0.0005 learning rate for standard Q/A updates in this mode. On `--resume`,
the existing windows are reused unless the replay flag is set explicitly.
Use `--no-retain-corpus-replay` to remove the windows from the new checkpoint.

The ready-to-use Turkish replay profile contains the BOUN pilot weights and
192 replay windows from its training split. Open it in its own NEST profile.

```powershell
$env:METARGON_NEST_HOME = ".nest/studies/boun-r2.19-replay"
$env:METARGON_LOCAL_BRAIN_PATH = ".nest/studies/boun-r2.19-replay/lora-brain.pt"
python lora.py --scratch
```

In two twelve-lesson CPU runs, each setting took 108 optimizer steps per
profile. The profiles were reopened after six and twelve lessons. All settings
recalled 24/24 answers from durable memory. All settings scored 0/24 on
weights-only generation when the questions were worded differently.

| Teaching method | Weights-only exact answers on taught wording | Mean held-out text loss, nats per byte |
| --- | ---: | ---: |
| 0.00002 | 0/24 | 1.743 |
| 0.0005 | 15/24 | 2.070 |
| 0.0005 with corpus replay | 13/24 | 1.844 |

### Reading answers from supplied notes

The source-reader profile uses a small bidirectional recurrent head to
select the beginning and end of an answer in the note. It uses the local
model's embeddings together with word overlap and Turkish inflection
signals. The source-reader training command updates the recurrent head
only. Chat uses the reader after checking taught answers and structured
reasoning. The selected text comes from the supplied passage and applies
to that question. Explicitly teach an answer to store it as a lesson.
For a short, directly matched personal note, the same trained reader may
extract an answer span from that saved note, including code only after its
complete teaching message has been reconstructed. Explicit requests for the
whole code message keep the full-message recall path. A selected code span is
shown as an excerpt and may not be a complete or runnable example. The reader
may also try one strong, unambiguous related note (minimum retrieval relevance
0.58) when the question overlaps the note text itself, not merely its topic
label; that result is explicitly labeled as a possible inference from a
non-direct note match. For a grouped note, the complete message must be
available and fit the reader's 1,200-character input limit; incomplete or
longer groups remain context. In either case the answer remains attributed to
the user's unverified teaching; if the reader abstains, Lora follows the
existing saved-note recall path or leaves the note as context.

```powershell
python -m nest.tools.train_source_reader `
  --base .nest/studies/boun-r2.19-replay/lora-brain.pt `
  --output .nest/studies/boun-r2.19-reader-distilled/lora-brain.pt `
  --validation-data .nest/studies/boun-r2.19/test.jsonl --steps 1200
```

The resulting model has 149,378 parameters. The evaluation uses names and
values held out from the reader's synthetic code, shelf, and label notes.
The production confidence margin is 2.0.

| Evaluation set | Correct extractions | Abstentions on unsupported questions |
| --- | ---: | ---: |
| Familiar question forms | 64/64 | 64/64 |
| Held-out question forms | 64/64 | 64/64 |
| Held-out question forms and multiword names | 61/64 | 64/64 |

The BOUN text score was 1.7353 nats per byte both before and after training
the reader. In a separate chat run with fresh synthetic cases, it extracted
128/128 supported answers and abstained on 128/128 unsupported questions.
Replacing only the answer in the source gave the correct result on both
versions of 24/24 pairs. After six chat lessons and a restart, it recalled
all six taught answers from durable memory and repeated the chat reading scores.
A passage and question must fit together in the model's 128-token context.

```text
Notlar: Mavi kutunun kodu K62. Kırmızı kutunun kodu R75.
Soru: Mavi kutunun kodunu söyler misin?
```

```powershell
$env:METARGON_NEST_HOME = ".nest/studies/boun-r2.19-reader-distilled"
$env:METARGON_LOCAL_BRAIN_PATH = ".nest/studies/boun-r2.19-reader-distilled/lora-brain.pt"
python lora.py --scratch
```

#### Teaching the reader from chat

Send the note, question, and answer as one message.

```text
Notlar: Ardıç kutusunun malzemesi kırmızı bakır. Çam kutusunun malzemesi çelik sac.
Soru: Ardıç kutusunun malzemesi nedir?
Cevap: kırmızı bakır
```

Lora saves the complete lesson. An answer that appears once in the note and
fits within a supported token span also trains the source reader. The
decoder and reader train in separate steps with frozen shared embeddings.
The reader rehearses earlier examples and shorter passages with the answer
removed, which teach it to abstain. The checkpoint includes 64 synthetic
replay examples and compact half-precision scores captured from the base
reader. Replay trains both with the labels and with the base reader's scores
for alternative endpoints and abstention. Notes without an answer receive
extra weight during this replay. Corrections and forget operations can
rebuild both models from the startup base and the remaining active lessons.

With labeled-only replay, two 12-lesson chat runs reached 23/24 answers on
the taught wording, up from 0/24. On untrained question forms it selected
5/24, up from 0/24. Those checks used the reader and fresh chat queries after
reopening each profile. Durable memory recalled 24/24 taught answers. On
separate cases from the original reader study, correct extractions moved
from 128/128 to 117/128, with 11 additional abstentions. The reader also
abstained on all 128 unsupported cases after the chat updates.

Teach a second question form for the same note with `Aynı soru`.

```text
Aynı soru: Notlar: Ardıç kutusunun malzemesi kırmızı bakır. Çam kutusunun malzemesi çelik sac.
Soru: Ardıç kutusunun malzemesi nedir? => Ardıç kutusu için hangi malzeme yazılmış?
```

In one 12-lesson run, explicitly teaching the second form raised correct
reader outputs on those forms from 3/12 to 10/12. When only the answer in each
note changed, correct extractions from the edited notes rose from 4/12 to
8/12. Both checks ran through the reader after the final restart.

#### Retaining earlier reading skills during teaching

The ready-to-use checkpoint stores 24,576 bytes of base reader scores.
Three independent profiles each learned 12 short synthetic Turkish lessons
through chat. Each profile was reopened after six and twelve lessons. Both
replay methods used the same lessons, seed, and 144 reader steps per profile.
Each method recalled all 36 taught answers from durable memory.

| After teaching and reopening | Replay with answer labels | Replay with labels and base scores |
| --- | ---: | ---: |
| Correct extractions from earlier reading tasks | 174/192 | 190/192 |
| Abstentions on earlier questions without answers | 192/192 | 191/192 |
| Reader answers to newly taught question forms | 35/36 | 34/36 |
| Reader answers to new phrasings | 13/36 | 15/36 |
| Reader answers when both the wording and source value changed | 13/36 | 11/36 |

#### Applying a taught relation to a new note

Teach a short statement with its question and answer.

```text
Notlar: Ardıç kutusunun malzemesi kırmızı bakır. Çam kutusunun malzemesi çelik sac.
Soru: Ardıç kutusunun malzemesi nedir?
Cevap: kırmızı bakır
```

Then ask for the same relation using a different named subject and its current note.

```text
Notlar: Meşe kutusunun malzemesi dökme demir. Çam kutusunun malzemesi kırmızı bakır.
Soru: Meşe kutusu için hangi malzeme not edilmiş?
```

The reply gives `dökme demir` and cites the Meşe statement. Lora derives the
relation from the active lesson and takes the value from the current note.
It checks that the question names the subject and refers to the relation.
`Aynı soru` can teach another way to refer to the relation. This transfer
works with notes beyond the reader's 128-token window, within the chat's
source length limit. Competing or qualified statements can lead to an
unclear-answer reply that shows the evidence. Removing the taught lesson
removes its relation from the lookup.

Across three short synthetic Turkish lesson sets, changing the object,
answer, and wording together yielded 12/36 correct answers with the reader
alone and 30/36 with transfer. Neither run returned an old answer in those
tests. Teaching approved alternate wording for the six remaining cases in a
separate run brought transfer to 36/36 after a restart. This measures short
source statements with a recognizable relation and a current value.

In a profile with 20,001 lessons, the warmed relation lookup took a median
0.38 ms over 20 distinct queries on the test workstation. The transfer path
also answered a source-and-question pair encoding to 1,189 tokens with the
128-token reader profile, and quoted the matching prose outside a code block.

#### Connecting several taught relations in one question

Teach each relation with an example.

```text
Notlar: Bakır dosyanın sorumlusu Ilgın Demir.
Soru: Bakır dosyanın sorumlusu kim?
Cevap: Ilgın Demir
```

```text
Notlar: Ilgın Demir'in şehri Samsun.
Soru: Ilgın Demir'in şehri nedir?
Cevap: Samsun
```

Ask about a new file with both steps in its current notes.

```text
Notlar: Neva Kara'nın şehri Eskiova. Mavi dosyanın sorumlusu Neva Kara.
Soru: Mavi dosyanın sorumlusunun şehri nedir?
```

Lora answers `Eskiova`, shows `Mavi dosyanın → Neva Kara → Eskiova`, and
quotes both statements in the order it used them. This works for two or
three explicitly ordered relations. In English, a question can use an `of`
chain such as `What is the city of the owner of the Blue Folder?` or a
possessive chain such as `What is Blue Folder's owner's city?`. Each step
uses a relation from active lessons and a statement from the supplied note.
A missing or conflicting step identifies the intermediate entity and the
relation where the answer stopped.

In an isolated CPU profile, Lora learned nine examples through chat and then
reopened the checkpoint. On 36 synthetic Turkish and English questions with two
or three steps, it returned 36/36 final values and quoted every step. With
relation chaining disabled, the same profile returned 0/36 final values and
gave an intermediate value on 32 questions. It identified the stopping point
in all 36 variants with a missing last statement and all 36 variants with a
conflicting last value. The test used the 149,378-parameter checkpoint.

#### Connecting saved relations after a restart

Once Lora has seen an example of each relation, save the facts as separate chat
messages.

```text
Hatırla: Mavi dosyanın sorumlusu Neva Kara.
Hatırla: Neva Kara'nın şehri Eskiova.
```

After reopening Lora, ask `Mavi dosyanın sorumlusunun şehri nedir?` directly.
The answer includes the steps that connect the file to the city and the saved
statement for each step. A contextual question-and-answer lesson also supplies
its annotated statement to general memory. Other sentences in the example
passage are available as evidence when that passage is supplied with a question.

An open teaching session restricts fact lookup to that topic. With no session
open, the first match fixes the topic for the rest of the chain. If the first
relation appears in multiple topics, open the relevant lesson and ask again.
Within a topic, a conflict exposes the saved statements that disagree. Forgetting
a note or lesson removes its statement from subsequent answers. The small disk
index can be rebuilt from the active notes and uses a scan when the index is
unavailable.

In a temporary CPU profile using the 149,378-parameter checkpoint, Lora
answered all 24 synthetic Turkish and English questions after reopening the
profile. It identified the stopping point in all 24 variations with the
final note forgotten and showed the conflict in all 24 variations with two
different final values. In a separate 20,002-note archive, a warm two-step
lookup decoded three records per query and took a median of 2.01 ms over
30 queries on the test workstation. Building the index on the first query
took about 1.24 seconds.

#### Asking about one saved relation

The same saved facts answer direct questions such as `Mavi dosyanın sorumlusu
kim?` and `Who is the owner of the Blue Folder?`. The reply gives the value
and its source statement.

A straightforward fact note can also supply its own relation wording, without
a separate question-and-answer lesson. For example, save `Mira Vale's city is
Verona`, `The owner of the Blue Folder is Mira Vale`, or `Neva Kara'nın şehri
Eskiova`, then ask `What is the city of Mira Vale?`, `Who owns the Blue Folder?`,
`Who is the owner of the Blue Folder?`, or `Neva Kara'nın şehri neresi?`. Lora
matches the named subject and
relation against the saved note. For multi-step questions, each completed
relation must still have matching evidence; a missing later step can be taught
in the next reply. A parsed relation question with no saved value can also open
that teaching turn instead of receiving a guessed fact. Short leading articles
such as `the` or `bir` do not hide the subject from the relation reader. The
owner relation also matches notes phrased as `Mira Vale owns the Blue Folder`
or `The Blue Folder is owned by Mira Vale`. In Turkish, `Mavi dosya kime ait?`
matches notes such as `Mavi dosyanın sahibi Neva Kara` or
`Mavi dosya Neva Kara'ya ait`.

After asking a taught question with its source, you can give Lora another
wording, such as `You can also ask it this way: Who looks after Red Folder?`.
Lora can then use that wording for `Who looks after Blue Folder?` and match
the new subject against saved facts. The wording has to identify a single
taught relation. When the subject has no saved fact for that relation, the
reply identifies the gap.

An isolated 149,378-parameter CPU profile answered 24 synthetic Turkish and
English direct questions after reopening, including eight uses of taught
alternative wordings. Two later owner corrections also updated the direct
owner answers and the two-step city answers after a second restart. In a
separate 20,001-note archive, a warm direct question decoded one record and
took a median of 2.02 ms over 30 requests through the chat handler.

#### Following up on a saved answer

Ask `Mavi dosyanın sorumlusu kim?`, then `Peki onun şehri neresi?` or
`Peki şehri?`. When the prior answer names a person from saved evidence,
Lora uses that person and the same lesson topic to check the city. A reply
with a saved city can in turn support `Peki oranın bölgesi nedir?`. English
questions such as `And her city?` and `What is the zone of that city?` work
with the same lookup.

The reference comes from the immediately preceding answer in the current
conversation. An ambiguous or unsupported answer does not establish a
reference. After reopening the app, name the subject once to start a new
conversation about it. The lessons and notes are still available after
reopening.

An isolated 149,378-parameter CPU profile answered 24 follow-up questions
across 12 synthetic Turkish and English conversations after reopening. In a
separate archive of 20,003 notes, a warm follow-up through the chat handler
decoded one note in the selected topic and took a median of 1.61 ms over 30
requests.

#### Teaching a missing relation from the next reply

When Lora reaches a missing step, it names the person and relation it needs.
You can answer with a value such as `Eskiova`, a role-labelled value such as
`Şehri Eskiova`, label it with `Cevap:`, or write a matching statement such as
`Neva Kara'nın şehri Eskiova`. Lora checks a label against the missing relation
and checks a full statement against both the person and relation before saving
a statement in the same teaching topic. It then replies to the original chain.

If you say `Bilmiyorum`, Lora leaves the request open. The request remains
available after reopening the app. Before saving a later answer, Lora checks
whether the source has changed. If a new note filled the gap while Lora was
waiting, it reports that the old request no longer applies.

In an isolated CPU profile using the 149,378-parameter checkpoint, the
missing relation remained available across a restart and a later answer
completed the chain after another restart.

#### Correcting a saved relation in chat

After Lora has seen the relation in a lesson, update its current value with a
statement such as `Mavi dosyanın sorumlusu artık İpek Arı.` or
`Blue Folder's owner is now Ipek Ari.`. You can also write
`Düzeltme: Mavi dosyanın sorumlusu İpek Arı.` after asking a chain question.
A subsequent chain uses the new owner and looks up that person's city.

The revision applies to that subject and relation in the active teaching topic.
With no open topic it applies to general memory. Older standalone notes for
the relation are retired. An active revision also takes precedence over older
matching statements in source passages and annotated examples. Those passages
remain available as historical sources and can also supply their other
statements. A later conflicting statement without a correction marker still
produces a conflict. Forgetting an active revision can expose older source
passages again if they remain saved.

A newer relation correction takes precedence over an older answer taught
directly for an affected question. If the correction changes an intermediate
person and their city is missing, Lora reports that gap. A direct answer
recorded after the correction can be recalled normally.

In an isolated 149,378-parameter CPU profile, six Turkish and English
revisions applied through chat rebuilt the local checkpoint from active
memory. After reopening, all six chain questions returned the new value
with the revised source. In a separate archive of 20,003 active notes, a
warm two-step question that used a revision decoded five records per query
and took a median of 3.82 ms over 30 queries on the test workstation.

## Teach an answer and update weights

In chat, give Lora a supervised example:

```text
Öğret: Rust'ta Vec nedir? => Vec, boyutu dinamik büyüyebilen bir dizidir.
```

Identity can also be taught with direct conversational wording, such as
`Adın Lora`, `Yeni adın bundan sonra Lora olsun`, `Adını Lora koyuyorum`,
`Bundan sonra sana Lora diyeceğim`, `Your name will be Lora`, or
`I'll call you Lora`.
These statements update the same persistent identity record, so the name is
available after restarting NEST. Lora keeps the current name and at most the
32 most recent name changes in identity history. You can ask `Sana ne diyeyim?`
or `What should I call you?` to retrieve it.

You can also start a topic lesson in natural language, for example:

```text
Sana Rust ile kodlamayı öğreteceğim.
```

Until `Dersi bitir` (or `End lesson`), ordinary statements are saved as
persistent, unverified notes tagged with that topic. The active lesson survives
restarts, and related notes can be retrieved into local chat context. When a
local checkpoint is active, each new note also receives a small text-prediction
and topic-question answer update. Without a loaded local checkpoint, it remains
saved for later retrieval and training. During an active lesson, a natural pair such as
`Rust'ta Vec nedir? Vec, boyutu dinamik büyüyebilen bir dizidir.` is also saved
as a supervised example and updates weights when a local checkpoint is active.
Code-like pairs are kept as notes instead of being parsed as Q/A. The explicit
`Öğret: question => answer` form remains available outside a lesson too.

Teach another way to phrase a saved prompt with `Aynı soru: Rust'ta Vec nedir?
=> Rust'ta boyutu değişebilen dizi hangisi`. In English, use
`Same question: saved prompt => alternative wording`. A question mark is
optional; requests such as “Rust'ta Vec nasıl çalışıyor anlat” are also valid.
After Lora recalls a saved lesson, you can add a form with
`Aynı soru şöyle de sorulabilir: …` or `You can also ask it this way: …`.

Each lesson can have up to four alternatives, all tied to one answer.
Correcting or forgetting the lesson applies to all its forms. A question
already tied to a different lesson keeps its existing answer. The local
trainer rotates through the forms when rehearsing the lesson, and an
online update after adding a form starts with that form. Fresh scratch
profiles take smaller steps when adding a new form to an existing answer.

NEST stores the example in `<NEST home>/lora-brain-lessons.jsonl`. If a local
checkpoint is active, it performs a small gradient update and samples from a
replay set of up to 256 active teaching examples to reduce forgetting. Teaching a different
answer to the same question supersedes the old example as an active positive
lesson. The old answer may still influence already-trained weights; the
replacement is tagged as a correction and receives at least 1.5× answer-loss
weight in later training, but this does not guarantee perfect unlearning.
When a compatible startup checkpoint is available, a correction stages a replay
from that base. The running weights and optimizer remain available until a
completed checkpoint replaces them. The next teaching turn starts a fresh
optimizer after a successful rebuild. A rebuild gives each of up to 256 selected
active Q/A lessons a training row, and skips superseded answers as positive
targets. Large selections can take up to 85 answer steps, so a correction can
take longer than a regular teaching turn. Bases that predate the latest corpus
training run cannot be used for this replay. The corrected record retains up to two replaced
answers as small, explicit counterexamples; answer training adds a bounded
pairwise preference term so the new answer should score above the rejected one
for that question. If no startup base exists or rebuilding fails, Lora uses the
same preference signal during incremental correction training. This can reduce
the old answer's influence, but it does not guarantee complete unlearning or
correct behavior on every paraphrase.
Each online update batch includes the newest lesson. The remaining rows
sample distinct older lessons when enough are available. Once the older pool exceeds
two batches of replay slots, NEST visits the candidates in a shuffled cycle.
If the update can measure all of them, subsequent batches reserve one slot for
the lesson with the highest last measured answer loss and continue cycling
the other slots. The scores come from the existing training rows. Replay
tokenization is cached in compact form for
up to 256 Q/A examples and 64 topic notes, avoiding repeated encoding of the
same active text while keeping cache size bounded. Confirmation and correction
weights are read from the active records on each update. Saving, confirming,
correcting, disputing, or forgetting a lesson or personal note clears the
training encodings and related text-matching caches.
Each Q/A update also samples up to four texts for one next-token training step.
The pool includes up to 16 recent taught dialogues and the selected notes.
The batch includes the newest dialogue and one note when available. The
remaining rows sample other records without replacement.
Replay token IDs are kept in a bounded compact cache, and the training step
samples a context window from anywhere in each selected record instead of
permanently removing its middle. A single update still sees only the sampled
windows, not every token in each long record.
Adding a lesson or replacing an answer streams the JSONL file through an atomic
temporary file, keeping only the current record in working memory.
These updates change the local neural weights; personal memory remains
available for identity and explicitly taught facts. If online training fails
after changing in-memory weights, the next local generation or training update
reloads the last atomically saved checkpoint first.
When a checkpoint has completed at least one text or Q/A decoder-training run
and has more than one decoder block, personal updates keep token and position embeddings
and the lower half of the decoder fixed; the upper half and final normalization
and any optional source-reader head can adapt. An untrained scratch model
remains fully trainable. Rebuilding from the startup base applies the same
rule. On the first partial update, the old full-model optimizer state is
discarded; later online optimizer state is accumulated only for parameters
that receive gradients. A cumulative decoder-step counter distinguishes text
and Q/A training from source-reader-only runs, including older interrupted
checkpoints. The checkpoint records how many parameters were trainable for the
latest online update. This limits which weights move; it does not reduce
inference parameter count or prove that old skills are retained better.
Explicit personal facts can be taught in natural imperative forms such as
`Aklında tut: Rust ownership kuralları ...`, `Şunu unutma: ...`, or
`Please keep in mind: ...`. Lora stores these as user-taught notes and labels
them unverified when recalling them. A general “What do you remember?” /
“Ne hatırlıyorsun?” reply
shows up to five latest active notes and three latest taught question-answer
examples; topic recall can search older notes and lessons too. Taught examples
are labelled as unverified.
Strongly matching personal notes are returned directly in every mode and are
labelled as unverified user-taught information, so recall does not depend on
the small language model reproducing the note correctly. A code note split
across chunks is returned directly only when all chunks can be reconstructed.
If a chunk is missing, Lora labels the result as an incomplete fragment and
does not present it as a complete code sample. Confirming or disputing a
reconstructed code message updates the whole saved message.
Fuzzy fact and lesson recall also checks explicit English and Turkish negation
markers; a positive memory is not used to answer or ground a clearly negated
question, and vice versa. This small lexical guard favors abstaining on polarity
mismatches; it is not a full understanding of negation or sentence logic.
Questions like `Rust hakkında sana ne öğretmiştim?`, `Rust'ta ne
öğretmiştim?`, `Rust'ta öğrettiklerimi hatırlat`, or `What do you remember
about Rust?` return a bounded set of saved notes and question/answer lessons
whose text matches the topic. This direct topic recall works without a language
model.
To retrieve the latest saved code example, ask `Rust hakkında sana öğrettiğim
son kodun tamamını getir`. The code filter recognizes syntax patterns including
Markdown code fences. To include prose, ask `Show me the full message I taught
you about Rust`. During a lesson you can omit its name and say `Son öğrettiğim
kodun tamamını getir`. These requests read the saved lesson. Overlapping
messages keep their own chunks so that each version can be retrieved. Complete
groups preserve the saved text and its order. Incomplete or older groups with
uncertain coverage are labeled as fragments.

### Combining location notes

Teach Lora two separate statements in the same lesson, or save them with
`Aklında tut` outside a lesson. For example:

```text
Aklında tut: Pusula, Mavi Kutu içinde.
Aklında tut: Mavi Kutu, Atölye içinde.
Pusula, Atölye içinde mi?
```

Lora can derive `Pusula → Mavi Kutu → Atölye` and show the notes it used.
Ask `Pusula nerede?` to see the known chain. English forms include
`Compass is inside Blue Box.` and `Is Compass inside Workshop?`.
Use the same names consistently and include the commas in Turkish
statements and yes/no questions.

The chain uses up to six links from one lesson and skips retracted notes.
For example, `Düzeltme: Mavi Kutu, Kütüphane içinde.` revises the box's
placement in the current lesson or unscoped memory. Cycles, conflicting
claims, and a subject shared by several lessons cause Lora to pause the inference.
A missing link leaves the requested placement unknown. The reply shows
which user notes support the result and labels them unverified.

The first question about a saved location, classification, or count builds
`lora-location-index.sqlite3` in the profile. It holds digests of names and
lesson scopes with byte offsets into `lora_memory_facts.jsonl`. Queries read
matching notes from the JSONL file. The first such question after an edit
rebuilds the index. If the index cannot be used or recreated, Lora scans
the facts file directly.

### Applying taught rules to new examples

Teach a rule as a separate note, then teach which classes an example belongs
to. For example:

```text
Aklında tut: Bir şey Vec ise, Büyüyebilir Koleksiyon sayılır.
Aklında tut: Bir şey Büyüyebilir Koleksiyon ve Sahipli Değer ise, Değiştirilebilir Koleksiyon sayılır.
Aklında tut: Tampon bir Vec.
Aklında tut: Tampon bir Sahipli Değer.
Tampon bir Değiştirilebilir Koleksiyon mu?
```

English uses forms such as `If something is a vector, then it is a growable
collection.`, `Buffer is a vector.`, and `Is Buffer a growable collection?`.
For a two-condition rule in English, join the premises with `and it is a`.
Both conditions are required. One rule's conclusion can supply another rule's
condition.

A condition can require a known negative classification. For example,
`Bir şey Numune ve Mühürlü Kutu değilse, İncelemeye Açık sayılır.` applies
when an object is a `Numune` and a note or rule establishes that it is not a
`Mühürlü Kutu`. An unknown seal status leaves the condition open. In English,
use `If something is a sample and is not a sealed box, then it is an open case.`
If the seal status is the only remaining condition, Lora asks whether the
object is a sealed box. `Hayır` or `No` supplies the required negative fact.

A rule can also require a class and a location from the same lesson.

```text
Aklında tut: Kapsül bir Numune.
Aklında tut: Kapsül, Mavi Kutu içinde.
Aklında tut: Mavi Kutu, Soğuk Depo içinde.
Aklında tut: Bir şey Numune ve Soğuk Depo içindeyse, Soğuk Numune sayılır.
Kapsül bir Soğuk Numune mi?
```

English supports `If something is a sample and is inside Cold Storage,
then it is a cold sample.` Location conditions also accept `içinde değilse`
and `is not inside` when a note establishes the negative placement. The
answer cites the location chain and the classification rule. The rule
engine checks up to 16 relevant containers within the lesson. If an
existing chain stops short of the required container, teach its missing
link as a location note.

If you skip the ownership note in this example, Lora can show `Sahipli Değer`
as a missing condition and list the rule path it would complete. It shows
up to two options. Each option lists the conditions required for its `Yes`
or `No` outcome. Suggestions use up to six rule levels and three unknown
conditions per option.

Lora asks one missing condition at a time. It prefers a question shared
by multiple options, then a question from the shortest option. Reply
`Evet` or `Hayır` (or `Yes` or `No`), or state the condition in full. Lora
saves the answer in the original lesson, rechecks the first question, and
can ask the next condition. `Bilmiyorum` or `I don't know` leaves that
condition open and lets Lora ask about another one in the same exchange.
The original and pending questions appear together when you reopen the
chat. An unrelated message dismisses the pending question. If the lesson
has changed, Lora rechecks which question the short answer belongs to.

The reply lists the saved evidence and marks it as user-taught. Negative
conclusions use `sayılmaz` or `then it is not a`. Lora withholds a conclusion
if its evidence conflicts and no independent proof is available. Each query
uses one lesson scope. Lora follows dependencies backward from the requested
class and includes both positive and negative rules. The limits of 128 rules
and 64 classifications apply to this set of dependencies.
A correction such as `Düzeltme: Tampon bir Vec değil.` revises that
classification in the current scope.

For a one-condition scenario, ask `Tampon bir Vec olsaydı, Büyüyebilir
Koleksiyon sayılır mıydı?` or `If Buffer were a vector, would it be a growable
collection?`. Use `olmasaydı` or `were not` for a negative assumption. A
question such as `Kapsül, Sepet içinde olsaydı, Soğuk Numune sayılır mıydı?`
temporarily places the object in a different container and follows its
chain. A negative placement assumes the object is outside that container
and leaves its other placements unknown. Lora labels the assumption and
calculates the outcome for that question. Both the assumption and outcome
stay out of lesson memory and weight updates. For a new subject in a named
lesson, open that lesson before asking.

### Using saved lessons in conversation

For local knowledge questions without a strong direct match, the same lookup
can provide up to two top related notes as prompt context. Notes below the
direct-answer threshold are marked as possible matches and remain unverified;
the model is instructed not to treat one weak note as an answer. Up to two
close matches that are chunks of one teaching message remain together as
related context instead of being discarded as a conflict; they are never
promoted to direct answers by that relationship alone. Up to two
related Q/A examples can also be supplied as unverified context. If two
distinct, relevant lessons support the same pattern, the model may offer a
tentative inference and invite correction; it must label the inference as
unverified and may not present either example as a direct answer. If a query
matches the answer text more closely than the saved question, Lora may use that
as an association clue only; it is never a direct answer match. A user-confirmed
example keeps that provenance in prompt context but is still labeled as not
independently verified. Confirmed or corrected Q/A lessons receive the same
small tie-break bonus among close fuzzy matches; the raw match score still
decides whether a lesson qualifies as a direct answer. Long retrieved
notes and examples are excerpted at both ends for prompt context; the complete
user records remain unchanged in durable memory. The live dialogue is sent once
as chat turns, not copied a second time into the grounding JSON. Local prompts
use a compact instruction set and at most the last four prior messages, each
excerpted to a bounded size, to leave more of the short context window for the
current question and relevant memories.
Lesson-question and fact retrieval normalize common Turkish inflectional
suffixes with a small rule list; this improves word-form matching but is not a
full Turkish morphological analyzer.
In the same conversation, you can also correct Lora naturally with a message
such as `Doğrusu: ...`, `Correction: ...`, or a declarative follow-up beginning
with `Aslında ...` or `Actually, ...`. Question-shaped follow-ups and common
polite refusals are not treated as corrections. If the immediately preceding user
turn was a clear question or a taught Q/A pair, the correction replaces that
question's answer. If the answer came from a saved personal note, the correction
is also saved as a new unverified note so it remains available for other
wordings of the question. For a correction to a directly recalled fact, Lora
retires that exact saved note by its record id even when the new wording shares
few terms with it. During an active topic lesson it is also saved as an
unverified topic note. If there
was no immediately preceding question, a recognized correction is saved as a
standalone fact (and updates local weights when it belongs to an active topic)
instead of being attached to an older question. A standalone correction retires
an older note only when at least two content terms overlap strongly and any
explicit topics agree; a vague match keeps both notes so Lora does not silently
discard a possibly unrelated fact.
After a clear answer, feedback such as `Yanlış`, `Bu cevap yanlış`, `That's
wrong`, or `That is not right` retires its saved Q/A or note from active recall
and asks for the replacement. The rejected answer is also retained as an
inactive, disputed lesson even when no replacement is supplied immediately.
If the same question returns before a correction is taught, Lora recalls the
rejection and asks for the right answer instead of repeating its old response.
The next `Doğrusu: ...` or `The correct answer is: ...` is linked to that
question and resolves the disputed record; a normal declarative answer is also
accepted while Lora is explicitly waiting for a correction. If the user asks
the same question again first, Lora re-arms the correction link. The answer
marked wrong is carried into the replacement as a bounded counterexample, even
when it was generated in chat and never saved as a lesson. Local correction
training then compares the replacement with that rejected answer; previously
trained weights may still retain traces, so this does not guarantee full
unlearning.
The pending question and rejected answer are also saved in Lora's identity
memory while the correction is outstanding, so restarting NEST between the
two messages does not lose the link. When Lora explicitly asks for a correction,
a normal declarative answer is accepted. A new question or control request
expires the pending link; saving the correction consumes it.
The question and answer awaiting positive feedback are also saved across
restarts; unrelated next input expires that pending confirmation.
After a teachable answer, explicit feedback such as `Evet, doğru`,
`Evet, bu doğru`, `Aynen`, `That's right`, `Yes, that is correct`, or
`Exactly` saves that immediate question/answer as a human-confirmed example.
It remains marked as user-provided rather than
independently verified; an active scratch brain replays it with older lessons.
Confirmed examples receive a modest answer-loss weight increase per
confirmation, capped at 2×, so repeated feedback matters without allowing one
lesson to dominate replay.
When a local source reader extracts an answer span from a taught note, the
pending confirmation keeps that short source passage with the question. On
confirmation, Lora also saves a context-scoped Q/A lesson so an enabled source
reader can train on the confirmed span after restart. The reader update only
applies when the answer occurs exactly once in the passage and fits its input
and span limits. A span confirmation marks only that contextual Q/A lesson;
it does not mark the entire source note as confirmed. Confirmation remains
user feedback, not independent verification. Rejecting a span retires its
contextual lesson; the next correction is saved against the question and its
source passage.
Lora searches active examples locally and returns a stored answer when a new
question closely matches the taught prompt. This works before neural training,
using lightweight word, Turkish suffix, and spelling matching. For a weaker
but unambiguous match in local mode, it passes one labeled Q/A example into
the prompt so the model can use it as context; this does not guarantee correct
generalization to unseen paraphrases. Confirming an answer to a close wording
match can add that wording as an alternative on the original lesson when its
ownership is unambiguous. Direct stored answers are attributed to
their taught or human-confirmed source and are labelled as not independently
verified. For direct memories and generated knowledge answers, Lora invites the
user to confirm or correct the response. It keeps the raw answer separately
from that invitation, so feedback is attached to the original question and does
not train on the prompt text. When the response explicitly says it does not
know or is unsure, Lora asks only for a correction and does not treat a
confirmation as a lesson. If saving that pending link fails, the current chat
history still keeps the correction attached to the question for the rest of the
session; it cannot survive a restart unless the durable write succeeded.
To bound RAM, lesson recall scans the JSONL file incrementally and keeps only
the strongest two fuzzy candidates plus any exact match under review. It
retokenizes prompts during that scan, so lookup work grows with lesson count
while its working memory does not. Fuzzy matching compares at most 64 meaningful
tokens per prompt (the first and last 32); full-text exact matches use the
complete question.
Personal-fact lookup streams `lora_memory_facts.jsonl` twice per uncached
query: once to count the query's terms and once to rank notes. It keeps no
per-fact token index; tokenization is reused through a bounded 512-entry cache,
while only the query terms, their small trigram index, and highest-ranked
results remain in the scoring working set. Local chat reuses the result for
both direct recall and prompt context, so it does not scan the facts file a
second time in the same turn.
Identity stays in `lora_memory.json`; durable facts live in the JSONL file and
are streamed for updates and summaries too. On first startup with the
older combined JSON file, NEST imports its facts and keeps the original as
`lora_memory.json.legacy.bak` before compacting the identity file. That one-time
import reads the old JSON structure before writing the streamed format.

If no model checkpoint exists yet, examples queue in that JSONL file. Use the
same NEST home for training input and output. On Windows, for example:

```powershell
$nestDataHome = if ($env:METARGON_NEST_HOME) { $env:METARGON_NEST_HOME } else { Join-Path $env:LOCALAPPDATA "Metargon\nest" }
python -m nest.train_local_brain --data (Join-Path $nestDataHome "lora-brain-lessons.jsonl") --steps 2000
```

Unless disabled with `--no-notes`, the initial trainer also reads topic-tagged
personal notes from `<NEST home>/lora_memory_facts.jsonl`. Use `--notes PATH` to
select another note file. Active note text enters next-token training, and
topic-tagged notes also become answer-focused examples; superseded notes are
excluded. This lets lessons saved before a local checkpoint exists participate
in its first training run.

For structured JSONL Q/A records, the initial trainer reserves about a quarter
of `--steps` for answer-focused updates. It uses the question as context and
applies loss to the selected answer tokens. Only a window that contains the
actual end of the answer has an end-of-answer target.
Online teaching uses the same objective and replays up to 256 active examples.
When there are more, replay keeps the newest half; up to a quarter of the older
slots prioritize confirmed or corrected lessons, and the remaining slots stay
spread across older examples. Plain `.txt` and `.md` corpora continue to use
next-token training. Bounded online replay scans the lesson JSONL line by line
and keeps only a bounded selection buffer in RAM.
The focused row in each online Q/A step works through the newest answer.
When it spans more windows than there are steps, the trainer distributes the
available steps across it. Other long answers start at a random window and
advance on each selection within the training call. Each continuation uses a
question suffix and recent answer tokens as context. For a long correction,
the trainer compares the two versions from their first differing token using
the same preceding text. Durable lesson memory keeps the complete answer.
Online Q/A updates also replay up to 16 topic-note answers; topic-note updates
replay up to 16 active Q/A examples. Each cross-memory replay adds at most two
small optimizer steps, so teaching one memory type can rehearse the other
without copying either full store into working memory. When an explicit fact
correction retires a sufficiently similar note, the replacement retains up to
two short retired texts as counterexamples. Topic-answer replay applies the
same bounded preference signal used for corrected Q/A pairs; an ordinary new
note is never treated as a negative example.

During an explicitly opened topic session, freeform notes also update a local
checkpoint. Half of the small update steps use next-token prediction on the
note text. The other half use answer-focused training on a deterministic
topic question such as “What did I teach you about Rust?” / “Bu derste Rust
hakkında sana ne öğrettim?” Each update includes the newest note and a bounded
replay of up to 15 active topic notes, balancing recent distinct topics with
notes sampled across the saved history. This helps a frequently taught topic
from crowding other subjects out of the replay set.
When multiple text steps focus on one long newest note, their context windows
are spread across that note instead of choosing each position independently.
For the bounded note set, newer distinct topics remain represented first; up
to a quarter of the remaining older slots can favor user-confirmed or corrected
notes, with the other slots spread across the history.
Training holds at most 1,024 characters per note; the full original remains in
personal memory for retrieval. These updates change model weights, but a few
updates do not establish that Lora has mastered or verified the material.
Code-marked notes still enter next-token training, but they do not become
automatic topic or relation Q/A targets; exact code recall uses the complete
saved teaching message instead of learning a selected fragment as the answer.
For supported short possessive statements, an update can also derive up to
eight direct question/answer rows from the same note. Examples:

- `Mira'nın şehri Verona` → `Mira'nın şehri nedir?`
- `Mira's city is Verona` → `What is Mira's city?`
- `Mira's doctor is Alex` → `Who is Mira's doctor?`
- `Mira's parents are Alex and Jo` → `Who are Mira's parents?`
- `Mavi dosyanın sorumlusu Neva Kara` → `Mavi dosyanın sorumlusu kim?`
- `Mira owns the Blue Folder` → `Who owns Blue Folder?`
- `The Blue Folder is owned by Mira` → `Who owns Blue Folder?`
- `Mavi dosya Neva Kara'ya ait` → `Mavi dosya kime ait?`

Each row can also carry up to four alternate wordings, such as `Mira'nın şehri
neresi?` or `Who is the doctor of Mira?`, only when they parse to the same
subject and relation. The parser checks that an answer is present in the note
and skips ambiguous parses or conflicting answers; generated answers retain
their user-taught, unverified status. This covers a narrow statement shape,
not arbitrary natural language. Explicitly taught question/answer pairs remain
the more precise way to teach a specific question.

## Measuring learning over successive lessons

Run `python -m nest.tools.measure_teaching` from the repository root with
PyTorch installed. By default each run creates a temporary profile, teaches
two Turkish question/answer pairs through NEST and reopens the saved
checkpoint. The JSON output records memory recall, greedy generation from
the weights alone, and the likelihood of each answer under each question
before and after teaching.

Fresh models initialize the token and position embeddings with standard
deviation `1 / sqrt(width)`. In the two six-lesson CPU sets below, with 54
updates per profile, this raised weights-only exact answers on the taught
wording from 20/36 to 31/36. Exact answers on unseen rewordings were 3/36
with either initialization. Existing checkpoints load their saved weights.
Run `--extended --scratch` and `--second-set --scratch` for the current scores.

Run `python -m nest.tools.measure_teaching --archive --scratch` to teach both
sets in succession. The report includes the exact-match count for the first
eight lessons after reload and how many answers became exact, lost an exact
match at a later step, or returned to an exact match by reload. In this
12-lesson CPU run with 108 updates per profile, loss-prioritized replay raised
weights-only exact matches on the first eight lessons from 17/24 to 19/24 and
total matches from 21/36 to 25/36. The count that lost an exact match at least
once fell from 14 to 12. Unseen rewordings scored 0/36 with either schedule.

Run `python -m nest.tools.measure_grounding --seeds 107 109 113` to reproduce
the contextual note-selection study. Each question has four candidate notes.
The model scores each note with the learned `Evet` and `Hayır` answers. Names
and values in both evaluation sets are absent from training. One set also
uses unseen question forms. The 133,632-parameter CPU model trained for 750
updates per seed. After reload, correct selections rose from 33/144 to
67/144 on familiar forms and from 29/144 to 69/144 on unseen forms. This
measures ranking among supplied notes in a synthetic task.

Add `--contrast-context` to compare the supporting note with a different
attribute of the same item during training. At the same 750 optimizer steps
per seed, correct first choices changed from 69/144 to 77/144 on unseen forms
and from 67/144 to 63/144 on familiar forms. The report also counts accepted
choices at the threshold where `Evet` beats `Hayır`. On unseen forms with a
supporting note, this changed correct acceptances from 50 to 41 and incorrect
acceptances from 42 to 23. On 144 cases with no supporting note, abstentions
rose from 61 to 80. This threshold is part of the study.

The schedule comparisons below used the earlier embedding initialization.

With the default seeds (17, 23 and 41), the 124,800-parameter byte model on
PyTorch 2.15.0 CPU took 18 optimizer steps per profile. After reload, durable
memory returned both taught answers in all three profiles (6/6). Greedy
generation reproduced 0/6. The model ranked the taught answer above the other
answer in 2/6 cases both before learning and after reload. Mean taught-answer
loss fell from 46.52 to 45.51 nats per token. These measurements cover the
same two questions across three initializations.

To compare six successive lessons, run both commands with PyTorch on CPU.

```powershell
python -m nest.tools.measure_teaching --extended
python -m nest.tools.measure_teaching --extended --scratch
```

New profiles created with `--scratch` begin question/answer updates at a
learning rate of 0.002. It falls as the saved training step count grows.
The faster schedule applies while the profile learns from chat after
starting from random weights, before any corpus training runs.

In the six-lesson comparison, both runs used three initializations and 54
updates per profile. After reload, memory recall returned 18 of 18 answers in
both runs. On the taught wording, greedy generation from the weights alone
reproduced 11 of 18 answers with the scratch schedule and 0 of 18 with the
standard rate. Both runs scored 0 of 18 on alternate phrasings. The scratch
schedule reproduced 1 of 18 correct answers immediately after its teaching
turn, and that answer was still correct after reload.

Replace `--extended` with `--second-set` to repeat the comparison with six
different lessons and new seeds. With the faster schedule, generation
reproduced 9 of 18 answers on the taught wording and 3 of 18 on alternate
phrasings after reload. The standard rate scored 0 of 18 on each. Durable
memory returned 18 of 18 taught answers in both runs.

Run `python -m nest.tools.measure_teaching --alternative-study` to compare
teaching alternate questions with rehearsing only the original questions.
The result includes which previously correct answers remain correct immediately
after each replay.
In this two-lesson pilot, both approaches used 36 steps per profile over
three initializations. Teaching an alternate question raised weights-only
exact matches on those forms from 1/6 to 3/6. Exact matches on the
original wording fell from 6/6 to 4/6. Both approaches scored 1/6 on
a third wording that neither received during training.

## Current limits

This version does batch next-token training and small online updates from
explicit teacher examples and topic notes. The Turkish pilot measures text
prediction on a held-out split. The small model and short context limit its
general conversation and reasoning. The saved-lesson checks measure a different
capability and remain part of the evaluation.

PyTorch installation follows the [official local installation guidance](https://docs.pytorch.org/get-started/locally/).
