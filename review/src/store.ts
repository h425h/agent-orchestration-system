/** What the reviewer has decided, kept in this browser. Losing it must never break the screen. */
import { useEffect, useState } from "react";
import type { TestCase, Verdict } from "./types";

export interface Work {
  verdicts: Record<string, { verdict: Verdict; benchmarkSolved: boolean }>;
  tests: TestCase[];
}

const KEY = "call-review/1";
const empty: Work = { verdicts: {}, tests: [] };

function read(): Work {
  try {
    const saved: unknown = JSON.parse(localStorage.getItem(KEY) ?? "null");
    if (saved && typeof saved === "object" && "verdicts" in saved && "tests" in saved) return saved as Work;
  } catch {
    // Storage is blocked or damaged: start fresh.
  }
  return empty;
}

export function useWork() {
  const [work, setWork] = useState<Work>(read);
  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify(work));
    } catch {
      // Nothing to do: the work stays available until the page closes.
    }
  }, [work]);
  return [work, setWork] as const;
}

/** "Can't tell" is an honest answer, not a disagreement. */
export function agreement(work: Work): { decided: number; agreed: number } {
  const decided = Object.values(work.verdicts).filter((v) => v.verdict !== "unsure");
  return { decided: decided.length, agreed: decided.filter((v) => (v.verdict === "solved") === v.benchmarkSolved).length };
}
