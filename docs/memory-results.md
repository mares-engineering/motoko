# How Motoko remembers and what we measured

A good answer to “Which bookings need to change?” might depend on a train
time from January, a correction in March, and a cancellation rule in a file.
The words *train* and *cancellation* might never appear in the question.

Motoko keeps the original messages in SQLite when the active conversation
outgrows the model’s context. Working notes can keep an open decision in
view. A search can go back to exact wording, the turns around a match, and
the order in which the user and assistant said things. That distinction
matters when an assistant suggested an idea that the user never agreed to.

The planner can ask follow-up questions of the archive and approved documents
within a time and size budget. A search hit points to a source. Motoko checks
the current version and permissions before using it. You can inspect a
one-pass search with `/recall preview QUESTION` and the context selected for
a real reply with `/sources`. A live search can take more steps than a preview.

## Long conversations

In September 2026 we tested five versions of **Motoko’s own memory code**.
Each run used a synthetic collection of 6,656 chat turns and 136 documents.
We asked 22 questions under three seeds and two answer limits (768 and 1,536
tokens). That gives 132 attempts per version and 660 overall. The model was
Qwen3.8 27B UD-Q5-K-XL with an 89,600-token context.

| Motoko configuration | Answers completed | Grounded fact recall | Complete, supported answers |
| --- | ---: | ---: | ---: |
| General, keyword history search | 129/132 | **87.5%** | **108/132 (81.8%)** |
| General, with semantic history search | 131/132 | 87.0% | **108/132 (81.8%)** |
| Earlier adaptive search | 131/132 | 79.9% | 96/132 (72.7%) |
| Earlier conversation planner | 122/132 | 63.3% | 69/132 (52.3%) |
| Earlier document-first baseline | 130/132 | 19.3% | 14/132 (10.6%) |

**Grounded fact recall** is the average fraction of required facts recovered
per question with support from the expected original sources. A **complete,
supported answer** earned credit for every required fact and had no additional
unsupported claim flagged. All 17 generation failures scored zero. The same
model graded the answers against the expected facts and available evidence.
It passed 84 calibration checks. Automated grading can still miss mistakes.

Here is the breakdown for the keyword configuration used in the README.

| Questions about | Attempts | Grounded fact recall | Complete, supported answers |
| --- | ---: | ---: | ---: |
| Chat history | 90 | **91.7%** | 79/90 |
| Documents | 24 | 66.7% | 16/24 |
| Both | 18 | 94.4% | 13/18 |

The 90 chat attempts represent 15 questions repeated under the six conditions.
Document-only questions were harder. Adding semantic history search helped on
some mixed questions but missed some event ordering and did not improve
paraphrased questions overall. We kept it opt-in. The keyword configuration
can still use embeddings for documents.

## What happened with other chat systems?

In October 2026 we tried Motoko, Hermes Agent with Hindsight, Oh My Pi with
Hindsight, and Letta Code with MemFS using a local Qwen3.8 Flash Next IQ3_S
model. In a short test spanning multiple sessions, **all four recovered an
older detail and a later correction**.

Early runs used uneven tool access and memory settings. A later review found
reasoning had been disabled for a set of runs, and a server error interrupted
a Motoko trial.
The checks used accelerated replay. We have no reliable overall ranking or
evidence of equal performance across workloads.

## Finding a source and answering correctly

A separate October test gave Motoko 38 questions about 12 fictional scenarios
from six families. Each question was tried three ways with the same local
Flash Next IQ3_S model. The history included about 32,000 tokens of
distractors per scenario.

| Automated check | Motoko recall | Memory withheld | Labeled passages supplied |
| --- | ---: | ---: | ---: |
| All required evidence reached the model | 36/38 | 0/38 | 38/38 |
| Required factual assertions met | 16/18 | 0/18 | 13/18 |
| Time and sequence assertions met | 8/8 | 0/8 | 8/8 |
| Speaker attribution assertions met | 12/12 | 0/12 | 12/12 |

The last column uses a different diagnostic prompt. Giving the model every
passage did not guarantee a correct answer. The rows measure different
things and should not be added together. These checks do not grade the
quality of advice.

## Where sharing still falls short

In a December 2026 pilot with Qwen3.8 Flash Next Q8_0, the model used a
relevant fact from another project in three of three repetitions of a
development question. On a new question without an explicit reminder,
both completed trials with background memory missed the relevant fact and
a third failed during preparation. The fact had been indexed but ranked
below the threshold for automatic inclusion. This is one reason sharing is
opt-in. We’re testing how to surface the right detail without displacing
evidence from the active chat or project.

## Research behind the design

- [Lost in the Middle](https://arxiv.org/abs/2307.03172) shows why a fact
  that fits in a long prompt can still be missed. Motoko retrieves a small
  set of relevant passages and can reopen the surrounding conversation.
- [Recuris](https://arxiv.org/abs/2608.24876) inspired the separation of
  working state from longer-lived knowledge. Motoko tracks open questions
  in temporary notes. You review proposed lasting memories.
- [LongMemEval](https://arxiv.org/abs/2410.10813) informed tests of updates,
  timing, reasoning across sessions, and knowing when there is too little
  evidence to answer.
- [LOCOMO-CONV](https://arxiv.org/abs/2609.03467) and
  [UTILMEM](https://arxiv.org/abs/2608.30508) ask what happens when nobody
  explicitly asks for recall and several pieces of evidence must be used
  together. We measure evidence reaching the model separately from the facts
  that make it into the answer.

The numbers above come from our own synthetic tests of earlier builds. We did
not measure the current Strata setup or run those papers’ benchmark suites for
these results. The historical comparison runners and raw outputs are outside
this repository. For checks you can run here, see
[the evaluation guide](memory-evaluation.md) and
[the conversation controls](personal-conversation.md#controls).
