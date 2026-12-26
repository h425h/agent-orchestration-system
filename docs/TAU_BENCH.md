# Testing the support agent on tau-bench

[tau-bench](https://github.com/sierra-research/tau2-bench) (Sierra, MIT) tests customer service agents. A model
plays the customer, the agent uses the company's tools, and the score comes from the **final database**, not from what
the agent says. We use its banking domain: 97 tasks, 698 policy documents, and tools the agent must discover by reading.
It is hard: on tau-bench's own leaderboard in December 2026, Claude Sonnet 4.5 solves about 25% of these tasks.

## What our agent adds

| Part | Why |
|---|---|
| Rules in code (`support/guards.py`) | A prompt is a request. No account access before verification, no verification without two details the customer really gave, no tool names or ids that appear in no document or result, and one challenge before handing over to a person |
| Whole documents (`support/knowledge.py`) | Passages are matched, but the full procedure is returned, so eligibility rules are not cut off |
| A table of contents and topic reading | Search finds what you ask for. "Which card is best?" also needs the cards nobody mentioned |

## Results

**Guards, no model involved** (`python -m evals.guards`). Every correct action from all 97 tasks, then copies with one planted mistake:

| | |
|---|---|
| Correct actions wrongly blocked | 0 of 853 |
| Planted mistakes caught | 2,310 of 2,329 (99%) |
| Wrong amounts caught | 0 of 148. The guards do not check amounts |

The replay treats the whole database as already read, so an id counts as invented only if it exists nowhere. In a live
conversation the check is stricter: the agent must have seen the id.

**Live pilot, Claude Haiku 4.5, one attempt per task.** Seven tasks were drawn at random from those with at most five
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
python -m evals.tau_bench --agent stock ours --tasks 036 046       # about $0.08 per conversation on Haiku 4.5
python -m evals.tau_bench --tasks x --report                       # the table
```

Finished conversations are kept in `tau_runs.jsonl` and not repeated. If the agent changes, its version changes and it runs again.
All model calls, including the simulated customer's, count towards `BEDROCK_TOTAL_USD_CAP`.
