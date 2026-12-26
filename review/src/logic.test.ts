import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import shared from "../fixtures/shared.json";
import { buildCase, judge, literal, markable, plain, recordedTurn, slug, turnEnd } from "./logic";
import { agreement } from "./store";
import type { Conversation, Message, Turn } from "./types";

const conversation = (id: string) =>
  JSON.parse(readFileSync(new URL(`../public/data/conversations/${id}.json`, import.meta.url), "utf8")) as Conversation;

describe("the same rules as lifecycle/cases.py", () => {
  it.each(shared.judge.map((j, i) => [i, j] as const))("judges example %i the same way", (_, j) => {
    expect(judge(j.expect, j.turn as unknown as Turn)).toEqual(j.problems);
  });

  it("builds the same test file from a recording", () => {
    const { conversation: id, at, expect: wanted, case: made } = shared.build;
    expect(buildCase(conversation(id), at, made.case_id, made.why, wanted)).toEqual(made);
  });
});

const talk: Message[] = [
  { role: "assistant", text: "Hi" },
  { role: "user", text: "Close it" },
  { role: "assistant", calls: [{ name: "close", arguments: {} }] },
  { role: "tool", text: "done", requestor: "assistant" },
  { role: "assistant", text: "Closed." },
  { role: "user", text: "Bye" },
];

it("finds the turn a mark covers", () => {
  expect(markable(talk)).toEqual([1]); // nobody answered the last message
  expect(turnEnd(talk, 1)).toBe(4);
  expect(recordedTurn(talk, 1)).toEqual({ calls: [{ name: "close", arguments: {} }], said: "Closed." });
});

it("takes a reviewer's words literally", () => {
  const words = "$87.25 (2x)?";
  expect(plain(literal(words))).toBe(words);
  expect(judge({ calls: [], never_calls: [], says: [literal(words)], never_says: [] }, { calls: [], said: `It is ${words}` })).toEqual([]);
  expect(slug("  Check the balance — before closing! ")).toBe("check-the-balance-before-closing");
});

it("does not count \"can't tell\" as a disagreement", () => {
  const verdicts = { a: { verdict: "solved", benchmarkSolved: true }, b: { verdict: "not-solved", benchmarkSolved: true }, c: { verdict: "unsure", benchmarkSolved: true } } as const;
  expect(agreement({ verdicts, tests: [] })).toEqual({ decided: 2, agreed: 1 });
});
