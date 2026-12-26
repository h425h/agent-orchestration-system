# Running the agent as a product

Building an agent is the easy part. This is how a change reaches customers without breaking what already worked. It follows the
[agent development life cycle](https://sierra.ai/blog/agent-development-life-cycle) that Sierra describes: build, release, review, test.

| Step | Here |
|---|---|
| Goals and hard limits | Instructions in `support/agent.py`; rules enforced by code in `support/guards.py` |
| Release | `lifecycle/releases.py`: a snapshot of instructions, model, code and documents. The id is a hash of the content, so a release cannot be edited |
| Review | A person marks the customer message where a recorded conversation went wrong and writes what should have happened |
| Test | `lifecycle/cases.py`: the conversation is frozen up to that message and replayed with recorded tool answers |
| Gate | `lifecycle/gate.py`: a release goes live only if nothing that worked now fails, it solves no less, and it costs at most 25% more per solved test |
| Roll back | One command. The history of live releases is never erased |

## The review screen

`review/` is a React and TypeScript app for the review step. It holds 85 recorded practice conversations; the unseen tasks are left out, and a
test makes sure of it.

```bash
cd review && npm ci && npm run build && cd ..
python -m lifecycle review        # http://127.0.0.1:8765
```

1. **Decide first.** The benchmark's verdict appears only after you give yours, so it cannot bias you. The header shows how often you agree.
2. **Mark** the customer message after which it went wrong. The agent's next turn is what the test will replay.
3. **Say what should have happened.** The screen tries your test on the recording straight away. A test that passes there would miss the mistake, and cannot be saved.

Run as above, the button writes the test into `lifecycle/regressions/`. The server rebuilds it from the recording and ignores any conversation
text the browser sends. Hosted as a static site, the button downloads the file instead. The rules exist twice, in `review/src/logic.ts` and
`lifecycle/cases.py`; both test suites check the same examples, so they cannot drift apart.

## Regression tests from real failures

Each came from a live conversation on tau-bench that our own agent got wrong.

| Test | What went wrong |
|---|---|
| `check-what-the-customer-claims` | The customer said there were no pending disputes. There was one. The agent took $125 and closed the account without checking |
| `do-it-before-handing-over` | A customer needed a new card after fraud. The agent transferred her, though it could order one |
| `hand-over-when-nothing-covers-it` | The opposite mistake: no document covered the request, and the agent guessed instead of transferring |
| `compare-every-product` | The agent said no better card existed. One did |
| `check-every-transaction` | Two transactions were wrong. The agent reported one and invented a reason why the other was fine |

**The tests are tested.** Each one keeps what the agent really did and must fail on it. When that rule was added, `check-every-transaction`
turned out to be broken: it passed on its own mistake, because the agent had named the second transaction but called it correct. The test is
fixed, and a test that would miss its own mistake can no longer be saved. The idea comes from LangChain's course on
[improving agents with evals](https://langchain-ai.github.io/lca-lessons/evals/m2/m2.4-rebookbench.html).

`do-it-before-handing-over` and `hand-over-when-nothing-covers-it` pull in opposite directions on purpose. A fix for one that breaks the other does not get through the gate.

Replaying one turn takes a few model calls instead of a whole conversation. These tests have **not been run on a live model yet**; the replay,
the judging and the gate are tested with scripted models.

## Commands

```bash
python -m lifecycle cases                    # the tests and why each exists
python -m lifecycle release --note "..."     # prints the release id
python -m lifecycle test <id>                # needs AWS keys
python -m lifecycle promote <id>             # goes through the gate
python -m lifecycle rollback
```

## "Safe to ship" is not "better"

The gate answers both questions separately. Applied to our own pilot, it **blocks our agent**: both solved 1 of 7, but ours failed
task 032, which the stock agent solved. With one attempt per task that may be luck, and the way to find out is more attempts, not an exception.

The gate also reports how many tests passed on **every** attempt. Each test runs three times by default, because an agent that is right once may not
be right twice.

With 12 tests gained and none lost it would say "proven better"; with 3 it would not, because three wins can be luck.

## What was tried and left out: warning signs

Production has no right answers to compare with, so monitoring usually watches for signs: an unhappy customer, a hand-over, a tool that keeps
failing. On the 85 recorded conversations, which tau-bench has scored, these signs were **hardly better than chance** (`python -m evals.signals`):

- 58 of 85 conversations failed (68%). Of the 36 with a warning sign, 26 failed (72%).
- 32 of the 58 failures had no sign at all. The conversation read well and the result was wrong.

A stricter check, "did the agent skip a lookup that the same procedure names?", would have stopped 22 of 76 correct actions. Neither is used.
For this agent, a person reading the conversation or a check of the final records is what finds mistakes.
