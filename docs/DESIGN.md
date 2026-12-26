# Design notes

Why the system is built this way, what the research says, and what was tried and dropped.

## One agent first, a team when the work is parallel

Splitting work across agents has a cost: every handoff loses context, and every extra agent spends tokens.

- [Tran and Kiela (2026)](https://arxiv.org/abs/2604.02460) compared single and multi-agent systems on multi-hop questions with equal reasoning-token budgets. The single agent matched or beat the teams, except when its context was badly degraded.
- [Kim et al. (2025)](https://arxiv.org/abs/2512.08296) tested 180 configurations. Coordination helped tasks that can run in parallel. On sequential planning, every multi-agent variant did 39% to 70% worse. Agents working without a coordinator amplified errors 17.2 times, against 4.4 times with one.
- [The Illusion of Multi-Agent Advantage (2026)](https://arxiv.org/abs/2606.13003) found automatically designed teams worse than a simple single-agent baseline at up to ten times the cost, while expert-designed teams beat the automatic ones on a synthetic diagnostic set.

So `simplify()` in `agents/state.py` replaces a plan with one analyst unless at least two document questions can run at the same time. `evals/agents.py` includes both options, so the rule can be tested here rather than assumed.

## Retrieval

| Choice | Reason |
|---|---|
| Chunks follow headings, and carry their title and section | A passage that says "this requirement" can still be found. [Anthropic's contextual retrieval](https://www.anthropic.com/research/contextual-retrieval) goes further and has a model write the context; that costs a call per chunk and is not done here |
| Keywords and vectors together | Keywords find codes and exact figures. Vectors find paraphrases |
| Identifiers and figures stay whole | `co_flags`, `CPS-230` and `$21,000` match exactly |
| Scores blended, not ranks | Rank fusion is the common default. It pushed the only passage holding a figure from first to tenth when the vectors disagreed |
| Filters before ranking | Text from another workspace can never reach a prompt |

**Tried and dropped:** a late-interaction reranker built on static word vectors. It gave no gain on the dev questions. A trained cross-encoder would probably do better and needs a model download or another paid call.

**A mistake worth recording.** The first blend weight was chosen partly on data-room results and lost ground on the Python test questions. Picking again with those questions in view would have made them useless as a test. They were moved into the dev set, and new questions and rooms were written and used once.

## Evidence

The analyst submits claims, not prose. For each one, code checks that the quote is in a passage the agent was shown, and that each figure is in a cited quote or came from a recorded calculation. The calculator refuses numbers that appear in no passage the agent has read.

Rounding is allowed up to 1%: "$4.2m" restates 4,213,000, but "$5m" does not restate 4.6m.

The reviewer model sees only claims that passed, and is asked about what code cannot judge: whether the quote supports the claim.

## Prompt injection

Filters that try to spot injected text can be bypassed, so the design assumes that any text from outside may take control of the agent that reads it. What matters is what that agent can still do.

- Results carry labels, `private` and `untrusted`, and the labels follow the data into later agents.
- Once both are present, a tool that sends text out is not run. A person sees the exact query and can allow that one query. This follows Meta's Agents Rule of Two.
- The planner runs before anything untrusted is read, and is told only that documents exist.
- Long-term memory stores the request and the plan, never what a run read or wrote.
- Generated code runs in a process with no environment, files or network.

The test for this uses a model that fully obeys the planted text.

## Pausing for a person

Gates use LangGraph's `interrupt()`, which saves the run and waits. Two details matter:

- LangGraph runs a paused node again from its first line when it resumes. Ticket ids are therefore derived from the question, so the same question never creates a second ticket.
- A decision is passed to the one interrupt it answers. There is no "approved" flag in the state for a later gate to find.

## Spending

A call reserves its worst-case cost before it is sent and settles the real cost afterwards, so agents running in parallel cannot jointly pass the limit. A second cap covers the whole project and is kept in SQLite. Models without a known price are refused.

Prices are in `runtime/pricing.py` with the date they were checked.

## Evals

- Answer keys come from the facts that generated the documents, so code can grade the answers.
- Systems answer the same questions, so comparisons are paired (exact McNemar test) and intervals come from resampling questions.
- Outages are recorded apart from wrong answers and asked again.
- The graders are themselves tested with a perfect reader and with careless ones.
