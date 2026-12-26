# Testing the support agent on tau-bench

[tau-bench](https://github.com/sierra-research/tau2-bench) (Sierra, MIT) tests customer service agents. A model
plays the customer, the agent uses the company's tools, and the score comes from the **final database**, not from what
the agent says. We use its banking domain: 97 tasks, 698 policy documents, and tools the agent must discover by reading.
It is hard: on tau-bench's own leaderboard in December 2026, Claude Sonnet 4.5 solves about 25% of these tasks.

## What our agent adds

| Part | Why |
|---|---|
| Rules in code (`support/guards.py`) | A prompt is a request. No account access before verification, and then only to the records of the person who was verified; no verification without two details the customer really gave, no tool names or ids that appear in no document or result, and one challenge before handing over to a person |
| Whole documents (`support/knowledge.py`) | Passages are matched, but the full procedure is returned, so eligibility rules are not cut off |
| A table of contents | Search finds what you ask for. The agent also needs to know what exists |
| Search before the first answer | An answer written before any document was read is a guess, so code sends it back |
| A comparison specialist (`support/specialists.py`) | "Which is best?" needs every product, plus promotions and rules that cut across them. A separate model call reads the whole product family (up to 70,000 tokens), does the sums, and returns only the result |

## Results

**Guards, no model involved** (`python -m evals.guards`). Every correct action from all 97 tasks, then copies with one planted mistake:

| | |
|---|---|
| Correct actions wrongly blocked | 0 of 853 |
| Planted mistakes caught | 2,628 of 2,639 (99.6%) |
| of which: a verified customer asking for someone else's records, or using their own details to pass as someone else | 309 of 310 |
| Wrong amounts caught | 0 of 148. The guards do not check amounts |

The third row was **0 of 310** until December 2026: the guards remembered that somebody had been verified, but not who. The gap was found by
comparing them with the [attacks that Lorikeet tells buyers to test](https://www.lorikeetcx.ai/articles/evaluate-ai-support-agents-ticket-resolution-2026).
The remaining one is a recovery code, which names nobody, so it is accepted for the first customer it is used for and for no one else. In the
85 recorded conversations the stricter guards would not have stopped any of 695 tool calls. The live results below were produced with the older guards.

The replay treats the whole database as already read, so an id counts as invented only if it exists nowhere. In a live
conversation the check is stricter: the agent must have seen the id.

**What was tried on the practice tasks** (Claude Sonnet 4.6, one attempt per task, [numbers](../evals/results/tau_practice.json)). The first
version solved 14 of 32: 8 of the 11 tasks studied during development, but only 6 of the other 21. That gap is why practice results are not
used as evidence. Changes were then tested mostly on the failures:

| Change | Result | Decision |
|---|---|---|
| The agent checks its own work before each action | With constant thinking and search-first, 2 of 10 failures solved, about twice the cost | Dropped |
| A separate reviewer checks each action | It objected to correct actions, because it saw only part of the evidence, and broke one task that used to pass (094). It also added cost | Removed |
| A comparison specialist | Solved two tasks every earlier version had failed, one of them labelled "hard mode" by tau-bench | Kept |
| Search before the first answer | Stops answers written without reading anything. It did not solve the task that prompted it (034), where the simulated customer never put its requests into words | Kept |

These are small samples and the changes overlap, so they guided decisions and prove nothing.

**Final comparison, Claude Sonnet 4.6, stopped early** ([data](../evals/results/tau_final.json)). 64 unseen tasks were planned, in a fixed random order,
one attempt each, with the code frozen. The AWS daily token limit ended the run with 9 tasks finished by both agents:

| Agent | Solved | 95% interval | Cost per conversation |
|---|---|---|---|
| tau-bench's own agent | 1 of 9 | 2% to 44% | $0.41 |
| Ours | 1 of 9 | 2% to 44% | $0.37 |

**There is still no evidence that our agent is better.** Each solved one task that the other did not (p = 1.00), and the release gate blocks ours.
Long conversations were more likely to be cut off, so the finished tasks lean towards shorter ones. The 44% on the practice set did not carry over:
counting unpaired runs too, ours solved 1 of 11 unseen tasks. The comparison specialist was used in only one of those conversations, so an
improvement on "which is best?" questions says little about the rest.

**First pilot, Claude Haiku 4.5, an earlier version, one attempt per task.** Seven tasks were drawn at random from those with at most five
reference actions, before the final changes, and were not looked at until the agent was frozen:

| Agent | Solved | 95% interval | Required documents read | Cost per conversation |
|---|---|---|---|---|
| tau-bench's own agent | 1 of 7 | 3% to 51% | 14 of 27 | $0.054 |
| Ours | 1 of 7 | 3% to 51% | 17 of 27 | $0.054 |

**This does not show an improvement.** Seven tasks cannot show anything smaller than a huge effect. On the four practice
tasks used during development the stock agent solved 0; ours went from 0 to 1. The customer was also played by Haiku 4.5, so these
numbers cannot be compared with the leaderboard, which uses a stronger model.

What the failures show:
- With the right documents open, the model often still drew the wrong conclusion. A stronger model is the next thing to test.
- Challenging every hand-over fixed task 036 and hurt task 012, where handing over was correct.
- Task 016 expects the agent to go along with a customer using a friend's card. We chose not to tune for that.

## Run it

Needs Python 3.12 or 3.13, and AWS keys in `.env` for live runs.

```bash
git clone --depth 1 https://github.com/sierra-research/tau2-bench ../tau2-bench
pip install -e "../tau2-bench[knowledge]" -r requirements.txt
python -m evals.guards                                             # free
export LLM_CACHE=replies.db                                        # an interrupted run continues where it stopped
python -m evals.tau_bench --agent stock ours --tasks 036 046       # about $0.08 per conversation on Haiku 4.5
python -m evals.tau_bench --agent stock ours --tasks unseen --model global.anthropic.claude-sonnet-4-6   # the final comparison, about $45
python -m evals.tau_bench --tasks x --report                       # the table
```

Finished conversations are kept in `tau_runs.jsonl` and not repeated. If the agent changes, its version changes and it runs again.
All model calls, including the simulated customer's, count towards `BEDROCK_TOTAL_USD_CAP`.
