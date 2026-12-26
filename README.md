# Agent orchestration system

[![ci](https://github.com/h425h/agent-orchestration-system/actions/workflows/ci.yml/badge.svg)](https://github.com/h425h/agent-orchestration-system/actions/workflows/ci.yml)

A customer support agent for a bank, and everything needed to change it without breaking it: rules in code, tests made from real failures, a
release gate and a review screen. It runs on [tau-bench](https://github.com/sierra-research/tau2-bench), Sierra's public benchmark for support
agents. The same repository holds a team of research agents that must prove every claim with a quote.

![Reading a failed conversation, marking where it went wrong, and saving a test that catches it](docs/images/review.gif)

*The review screen. The customer says there are no pending disputes, and the agent closes the account without checking. A reviewer marks the mistake and turns it into a test.*

## Results

| | |
|---|---|
| Correct actions the safety rules allow | 853 of 853 |
| Planted mistakes they stop | 2,628 of 2,639 |
| of which: opening another customer's records, or posing as them | 309 of 310 |
| Finding all the evidence in one search, 140 questions on fictional company documents | **69%**, against 36% for basic vector RAG |
| Changed figures and false quotes caught | 1,383 of 1,383, with 0 false alarms in 320 |
| **Whole support tasks solved** | **No better than tau-bench's own agent so far:** 1 of 7 each on Haiku 4.5, 1 of 9 each on Sonnet 4.6 |

The last row is the hard one. These samples are too small to separate the two agents, and the release gate in this repository blocks our agent
from going live. [Method, failures and full numbers](docs/TAU_BENCH.md).

## The support agent

```mermaid
flowchart LR
    C[Customer] <--> A[Agent]
    A -- "which is best?" --> S[Comparison<br>specialist]
    A -- search --> K[Policy<br>documents]
    A -- wants to act --> G{Rules<br>in code}
    G -- "blocked, with the reason" --> A
    G -- allowed --> B[Bank tools]
```

The prompt asks; the code enforces. Nothing opens until the customer has proved who they are, and then only their own records. Tool names must
come from a document that was read, and account numbers from a bank lookup.

## How a change reaches customers

```mermaid
flowchart LR
    F[Failed<br>conversation] --> R[Person marks<br>the mistake]
    R --> T["Test that must fail<br>on the recording"]
    T --> N[New release]
    N --> G{Gate}
    G -- "solves less, breaks a test<br>or costs too much" --> X[Blocked]
    G -- passes --> L[Live]
    L -- one command --> P[Previous release]
```

A release is a snapshot of instructions, model, code and documents, and cannot be edited afterwards. The gate keeps "safe to ship" apart from
"proven better". [More on this](docs/LIFECYCLE.md), including the ideas that were tried and dropped.

## Try it without keys

Python 3.11 or newer. The review screen also needs Node 22.

```bash
git clone https://github.com/h425h/agent-orchestration-system.git
cd agent-orchestration-system
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q

# the review screen, with 85 recorded conversations
(cd review && npm ci && npm run build) && python -m lifecycle review

python -m evals.retrieval --split test    # the retrieval results
python -m evals.checks                    # the evidence checks
python cli.py search examples/dataroom "notice period to end a customer contract"
```

## The research agents

They answer questions from your documents and show the proof.

- **One agent by default.** A team runs only when the work splits into parts that can run side by side.
- **Evidence or nothing.** Claims that fail the check are fixed or left out. "The documents don't say" is a valid answer.
- **Hard spending limits**, per run and for the whole project, applied before each call is sent.
- **Pauses that survive a restart.** Risky plans and doubtful results wait for a person, and each approval covers one decision.
- **Private text cannot leave through a search**, even if a document takes control of the agent.

```mermaid
flowchart LR
    T[Task] --> S[Supervisor<br>writes a plan]
    S --> G{Plan gate}
    G -- risky or unsure --> H1[Person]
    H1 --> G
    G --> D[Dispatch]
    D --> W1[Worker]
    D --> W2[Worker]
    D --> W3[Worker]
    W1 & W2 & W3 --> C[Collect]
    C -- doubtful result --> H2[Person]
    H2 --> D
    C -- more to do --> D
    C --> F[Answer with evidence]
```

Each worker runs a specialist, then a review, and retries with the feedback up to three times:

| Specialist | Does | Checked by code |
|---|---|---|
| analyst | Searches your documents, calculates, cites | Quotes, figures, and where calculation inputs came from |
| researcher | Searches the web | Failed searches are never written up; the outbound rule |
| coder | Writes and runs Python | Isolated process, no files, network or keys |
| writer | Combines findings | No new figures, no invented citations |

[docs/DESIGN.md](docs/DESIGN.md) gives the reasons for each choice and the research behind it.

### Run them on Bedrock

1. `cp .env.example .env`, then put your keys in `.env`. Git ignores that file.
2. The IAM user needs only `bedrock:InvokeModel` and `bedrock:InvokeModelWithResponseStream`.
3. `python cli.py check` makes one tiny call to confirm that it works.

```bash
python cli.py run "Which customers could leave if the company is sold?" --docs examples/dataroom
python cli.py run "Compare the exit terms in every customer contract" --docs examples/dataroom --max-usd 0.05
```

`--docs` takes any folder of `.md`, `.txt`, `.csv`, `.rst` or `.pdf` files. Other commands: `tickets`, `decide`, `continue`, `history`, `ui`.

The default model is Claude Haiku 4.5. Set `MODEL_FAST` or `MODEL_STRONG` in `.env` to change it; Haiku 5.5 is about ten times cheaper if your AWS account can use it.

### What has been measured

These run offline, cost nothing, and can be reproduced.

**Finding the evidence.** Share of questions where one search returns everything needed, at equal context size. Settings were chosen on separate questions. The test questions were used once.

| | Basic vector RAG | This project | Paired test |
|---|---|---|---|
| Python language reference, 30 questions | 30% | **73%** | 14 gained, 1 lost, p = 0.001 |
| Fictional data rooms, 140 questions | 36% | **69%** | 49 gained, 3 lost, p < 0.001 |

**Catching errors.** True claims were broken in known ways.

| | Flagged |
|---|---|
| Changed, rescaled or added figures; invented or misattributed quotes; no citation | 1,383 of 1,383 |
| True claims, exact or rounded (false alarms) | 0 of 320 |
| True quote, wrong subject | 0 of 200 |
| True quote, meaning reversed | 0 of 200 |

Code cannot see the last two, so a reviewer model is asked to look for them. How well it does that has not been measured.

**Not measured yet: whether the agents answer correctly.** `python -m evals.agents --live` compares one agent, a team and simpler baselines on Bedrock with the same model, and code grades the answers. It needs keys and stops at `--max-usd` (default $1).

## Known limits

- Questions that share no words with the document are the weak spot: 46% on the Python test set, against 88% to 100% for the other kinds. The analyst is told to search with several phrasings, which should help, and this is not measured yet.
- The data rooms are written from templates, and all the questions and answer keys were written by one author. Real documents are messier.
- A false statement planted in a document can still be quoted faithfully. The quote and its source are shown so that a reader can judge.
- The code sandbox stops careless and opportunistic code. For untrusted users, run it in a container as well.
- Scanned PDFs need OCR first. Vectors are compared exactly, which suits up to about 100,000 passages.

## Layout

```
support/   the customer support agent: rules, document search, comparison specialist
lifecycle/ releases, regression tests, gate, review server
review/    the review screen (React, TypeScript)
agents/    the research agents: graph, specialists, reviewer, approvals, the Bedrock client
rag/       chunking, search, citations and figure checks
runtime/   budgets, prices, spending cap, setup check
tools/     sandbox, calculator, outbound rule, tool registry
memory/    checkpoints, and plans that worked before
eval/      tracing (OpenTelemetry), cost per agent, replay
evals/     benchmarks, the tau-bench bridge, answer keys and saved results
```
