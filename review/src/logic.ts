/**
 * The rules for turning a marked conversation into a test. lifecycle/cases.py holds the same rules for the test
 * runner; fixtures/shared.json is checked by both, so they cannot drift apart.
 */
import type { Call, Conversation, Expectation, Message, TestCase, Turn } from "./types";

export const nothingExpected: Expectation = { calls: [], never_calls: [], says: [], never_says: [] };

/** Some tools are run through a wrapper; people know them by their own name. */
export function toolName(call: Call): string {
  const { agent_tool_name, discoverable_tool_name } = call.arguments;
  return String(agent_tool_name || discoverable_tool_name || call.name);
}

const speaks = (m: Message, role: Message["role"]) => m.role === role && !m.calls?.length && Boolean(m.text);

/** Everything the agent did between the customer message at `at` and its next reply, and that reply. */
export function recordedTurn(messages: Message[], at: number): Turn {
  const calls: Call[] = [];
  for (const m of messages.slice(at + 1)) {
    if (m.role === "assistant") {
      calls.push(...(m.calls ?? []));
      if (!m.calls?.length) return { calls, said: m.text ?? "" };
    } else if (m.role === "user") break;
  }
  return { calls, said: "" };
}

/** The last message of that turn, so the screen knows how far to draw the mark. */
export function turnEnd(messages: Message[], at: number): number {
  for (let i = at + 1; i < messages.length; i++) {
    const m = messages[i]!;
    if (m.role === "user") return i - 1;
    if (m.role === "assistant" && !m.calls?.length) return i;
  }
  return messages.length - 1;
}

/** Customer messages the agent answered: the places where a mistake can start. */
export function markable(messages: Message[]): number[] {
  return messages.flatMap((m, i) => (speaks(m, "user") && turnEnd(messages, i) > i ? [i] : []));
}

/** What the turn did wrong, in the words the Python test runner uses. Empty means the turn passes. */
export function judge(expect: Expectation, turn: Turn): string[] {
  const names = new Set(turn.calls.flatMap((c) => [toolName(c), c.name]));
  const matches = (pattern: string) => new RegExp(pattern, "is").test(turn.said);
  return [
    ...expect.calls.filter((n) => !names.has(n)).map((n) => `did not call ${n}`),
    ...expect.never_calls.filter((n) => names.has(n)).map((n) => `called ${n}`),
    ...expect.says.filter((p) => !matches(p)).map((p) => `did not say /${p}/`),
    ...expect.never_says.filter(matches).map((p) => `said /${p}/`),
  ];
}

/** Reviewers type plain words. Only characters with a meaning in both languages' patterns are escaped. */
export const literal = (words: string) => words.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
export const plain = (pattern: string) => pattern.replace(/\\([.*+?^${}()|[\]\\])/g, "$1");

export const slug = (words: string) =>
  words.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60).replace(/-+$/, "");

export function buildCase(c: Conversation, at: number, id: string, why: string, expect: Expectation): TestCase {
  const seen = c.messages.slice(0, at + 1).filter((m) => !(m.role === "user" && m.calls?.length) && m.requestor !== "user");
  const answers: TestCase["answers"] = [];
  const waiting: Call[] = [];
  for (const m of c.messages) {
    if (m.role === "assistant") waiting.push(...(m.calls ?? []));
    else if (m.role === "tool" && m.requestor === "assistant" && waiting.length)
      answers.push({ ...waiting.shift()!, text: m.text ?? "" });
  }
  return { case_id: id, why, source: `${c.task} ${c.agent} ${c.version}`, messages: seen, answers, expect, recorded: recordedTurn(c.messages, at) };
}
