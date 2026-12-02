# METARGON Lora: compact cognition research plan

## Research hypothesis

METARGON Lora explores whether a small on-device neural core can gain useful
task ability through user teaching, durable associative memory, selective
retrieval, and repeated correction while keeping storage, working memory, and
compute low. The design inspiration is corvid cognition and the broader
principle that similar cognitive functions can emerge from different neural
organizations.

“Equivalent to a 15–20 billion parameter model” is a future task-level target,
not a claim that biological neurons map one-to-one to artificial parameters.
The project will support that target only with measured performance on named
tasks, alongside the resources each result requires.

## Biological inspiration and scientific wording

Research reports high neuron densities in songbird and parrot forebrains, with
some corvid and parrot neuron counts comparable to or above those in larger
primate brains. Comparative experiments have also found corvid performance
comparable to monkeys on particular concept-learning tasks. These findings
motivate studying compact, differently organized systems; they do not establish
that every crow and monkey has the same general intelligence.

- Olkowicz et al., [Birds have primate-like numbers of neurons in the
  forebrain](https://pubmed.ncbi.nlm.nih.gov/27298365/), PNAS (2016).
- Goto et al., [Corvids Outperform Pigeons and Primates in Learning a Basic
  Concept](https://pubmed.ncbi.nlm.nih.gov/28151701/), Scientific Reports (2017).
- Emery & Clayton, [The mentality of crows: convergent evolution of
  intelligence in corvids and apes](https://pubmed.ncbi.nlm.nih.gov/15591194/),
  Science (2004).

## Current implementation

The active runtime uses one local Lora checkpoint. Its current micro model has
141,056 trainable parameters, a 512-entry byte-pair vocabulary, and persistent
user-taught facts and question-answer lessons. It has two distinct Transformer
blocks and applies that same pair twice per forward pass (`recurrent_steps=2`),
giving an effective depth of four without storing another pair of weights.
The BPE expansion preserved all old weight rows and initialized new token rows
from their byte embeddings. The extra passes increase computation and
attention-cache use.

The memory layer can retrieve an exact taught fact even when the small
generator cannot compose a reliable open-domain answer. Those are separate
capabilities and should be reported separately.

At the current checkpoint, 1,094 offline and online training steps are recorded.
The latest update added 400 steps on 28 explicitly `project-curated` Turkish
dialogue examples, alongside five active user lessons and one general user
note. On one held-out project document, loss moved from 3.6161 to 3.6057 nats
per byte. This small change on a single document is a training diagnostic; it
does not establish broad intelligence or reliable free-form Turkish.

## Evaluation measures

Each release should report these measures separately:

1. **Task success:** accuracy on a fixed set of named language, recall,
   composition, and procedural tasks.
2. **Retention:** correct recall immediately, after distractor turns, and after
   restarting the application.
3. **Transfer:** performance on paraphrases and new examples that were not in
   the teaching set.
4. **Correction:** whether Lora incorporates a correction without reviving the
   rejected answer.
5. **Resource use:** parameter count, checkpoint bytes, peak RAM, response
   latency, and energy when the measurement equipment is available.

Compare task score against peak RAM and checkpoint size. Parameter count is a
useful description of the neural core, but it cannot substitute for these
measurements because Lora also uses persistent memory and task-specific
reasoning.

The recurrent-depth utility loads the same checkpoint and changes only its
in-memory pass count. Run it sequentially at depths one and two to compare
latency and process RSS without saving a second model:

```powershell
python -m nest.tools.measure_recurrent_efficiency --recurrent-steps 1
python -m nest.tools.measure_recurrent_efficiency --recurrent-steps 2
```

It reports checkpoint bytes, parameter count, effective depth, median and
90th-percentile latency, and sampled peak RSS. These are CPU measurements for
one short prompt; they are not a general task-quality benchmark.

On the current Windows machine, five measured generations of the same prompt
with a 24-token output cap took a median 39.8 ms (p90 43.3) at depth two and
57.4 ms (p90 65.8) at depth four, a 44% median increase. The sampled process
peaks were 283.0 MiB and 283.5 MiB; the checkpoint is 581,419 bytes at both
settings. Three short Turkish strings encoded in 1.39–1.61 times fewer tokens
with the new vocabulary. Both settings still generated unintelligible text for
the general question, so the vocabulary and recurrent changes have not yet
established better language ability.

## Development sequence

1. Freeze a small Turkish evaluation set covering direct teaching, paraphrase
   recall, corrections, and two-step composition.
2. Record baseline results and resource use for the current single Lora
   checkpoint.
3. Improve selective memory retrieval and continual learning while preserving
   previously taught facts.
4. Refine compact-model techniques such as shared recurrent blocks and
   quantization one at a time, and compare each against the frozen baseline.
5. Report gains and regressions per task. Do not describe a compact model as
   matching a large language model unless a defined evaluation demonstrates
   that result.

The EVREN API may be used as an offline data teacher when available and
explicitly authorized. It is not part of Lora's live conversation runtime;
generated teaching data must be stored locally, identified by source, and
validated before training.
