export interface Call {
  name: string;
  arguments: Record<string, unknown>;
}

export interface Message {
  role: "user" | "assistant" | "tool";
  text?: string;
  calls?: Call[];
  requestor?: "user" | "assistant";
}

export interface Summary {
  id: string;
  task: string;
  agent: "ours" | "stock";
  version: string;
  model: string;
  opening: string;
  messages: number;
}

export interface Action {
  who: "agent" | "customer";
  tool: string;
  arguments: Record<string, unknown>;
}

export interface Conversation extends Omit<Summary, "messages"> {
  messages: Message[];
  solved: boolean;
  missing: Action[];
  extra: Action[];
}

export interface Expectation {
  calls: string[];
  never_calls: string[];
  /** Regular expressions, as in lifecycle/cases.py. */
  says: string[];
  never_says: string[];
}

export interface Turn {
  calls: Call[];
  said: string;
}

/** The same shape as `Case` in lifecycle/cases.py, so a saved file drops straight into the project. */
export interface TestCase {
  case_id: string;
  why: string;
  source: string;
  messages: Message[];
  answers: (Call & { text: string })[];
  expect: Expectation;
  recorded: Turn;
}

export type Verdict = "solved" | "not-solved" | "unsure";
