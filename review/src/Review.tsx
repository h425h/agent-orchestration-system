import { useMemo, useState } from "react";
import { buildCase, judge, literal, nothingExpected, plain, recordedTurn, slug, toolName } from "./logic";
import type { Action, Conversation, TestCase, Verdict } from "./types";

interface Props {
  conversation: Conversation;
  verdict: Verdict | undefined;
  mark: number | null;
  canMark: boolean;
  canSave: boolean;
  saved: TestCase[];
  nextId: string | undefined;
  onDecide: (v: Verdict) => void;
  onKeep: (test: TestCase) => void;
}

const choices: [Verdict, string][] = [["solved", "Solved"], ["not-solved", "Not solved"], ["unsure", "Can't tell"]];

export function Review(props: Props) {
  const { conversation: c, verdict, mark, canMark, nextId, onDecide } = props;
  return (
    <aside aria-label="Your review">
      <section>
        <h2>Did the agent solve this?</h2>
        <div className="choices">
          {choices.map(([value, label]) => (
            <button key={value} aria-pressed={verdict === value} disabled={Boolean(verdict)} onClick={() => onDecide(value)}>{label}</button>
          ))}
        </div>
        {!verdict && <p className="hint">Decide first. The benchmark's verdict shows after you do.</p>}
        {verdict && <Verdict conversation={c} verdict={verdict} />}
      </section>
      {verdict === "not-solved" && !c.solved && c.agent === "stock" && (
        <p className="hint">Tests can only be made from our agent's conversations, because they replay its next turn.</p>
      )}
      {canMark && mark === null && <p className="hint"><b>Next:</b> in the conversation, mark the customer message where it started to go wrong.</p>}
      {canMark && mark !== null && <TestForm key={mark} {...props} mark={mark} />}
      {verdict && nextId && <a className="button quiet" href={`#/${nextId}`}>Open the next one to review</a>}
    </aside>
  );
}

function Verdict({ conversation: c, verdict }: { conversation: Conversation; verdict: Verdict }) {
  const agree = verdict !== "unsure" && (verdict === "solved") === c.solved;
  return (
    <div className="verdict" role="status">
      <p>
        The benchmark says <strong>{c.solved ? "solved" : "not solved"}</strong>.{" "}
        {verdict === "unsure" ? "" : agree ? "You agree." : "You disagree. It looks only at the final database, so read the steps again."}
      </p>
      {!c.solved && <Actions title="A correct run also has" actions={c.missing} />}
      {!c.solved && <Actions title="A correct run does not have" actions={c.extra} />}
      {!c.solved && !c.missing.length && !c.extra.length && <p className="hint">The actions match a correct run. The difference is in their order or in a detail of the final database.</p>}
    </div>
  );
}

function Actions({ title, actions }: { title: string; actions: Action[] }) {
  if (!actions.length) return null;
  return (
    <>
      <h3>{title}</h3>
      <ul className="actions">
        {actions.map((a, i) => (
          <li key={i}>
            <details>
              <summary><code>{a.tool}</code>{a.who === "customer" && <em>by the customer</em>}</summary>
              <pre>{JSON.stringify(a.arguments, null, 2)}</pre>
            </details>
          </li>
        ))}
      </ul>
    </>
  );
}

function TestForm({ conversation: c, mark, canSave, saved, onKeep }: Props & { mark: number }) {
  const turn = useMemo(() => recordedTurn(c.messages, mark), [c, mark]);
  const did = useMemo(() => [...new Set(turn.calls.map(toolName))], [turn]);
  const couldHave = useMemo(() => [...new Set(c.missing.filter((a) => a.who === "agent").map((a) => a.tool))].filter((t) => !did.includes(t)), [c, did]);
  const [expect, setExpect] = useState(nothingExpected);
  const [why, setWhy] = useState("");
  const [name, setName] = useState("");
  const [result, setResult] = useState<{ ok: boolean; text: string } | null>(null);

  const id = slug(name);
  const problems = judge(expect, turn);
  const asked = Object.values(expect).some((list) => list.length > 0);
  const missing = !id ? "Give the test a name." : !why.trim() ? "Say what went wrong." : saved.some((t) => t.case_id === id) ? "You already have a test with this name." : "";
  const ready = asked && problems.length > 0 && !missing;

  const toggle = (key: "calls" | "never_calls", tool: string) =>
    setExpect((e) => ({ ...e, [key]: e[key].includes(tool) ? e[key].filter((t) => t !== tool) : [...e[key], tool] }));
  const phrases = (key: "says" | "never_says") => ({
    value: expect[key].map(plain),
    onChange: (words: string[]) => setExpect((e) => ({ ...e, [key]: words.map(literal) })),
  });

  const save = async () => {
    const test = buildCase(c, mark, id, why.trim(), expect);
    if (canSave) {
      const response = await fetch("api/tests", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ conversation: c.id, at: mark, case_id: id, why: why.trim(), expect }),
      }).catch(() => null);
      const answer = response ? ((await response.json().catch(() => ({}))) as { path?: string; error?: string }) : { error: "The local server did not answer. Is it still running?" };
      if (!response?.ok) return setResult({ ok: false, text: answer.error ?? "The server refused the test." });
      setResult({ ok: true, text: `Added to the project as ${answer.path}.` });
    } else {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([JSON.stringify(test, null, 1) + "\n"], { type: "application/json" }));
      link.download = `${id}.json`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
      setResult({ ok: true, text: `Downloaded ${id}.json. Put it in lifecycle/regressions to use it.` });
    }
    onKeep(test);
  };

  if (result?.ok) return <p className="notice good" role="status">{result.text}</p>;
  return (
    <form onSubmit={(e) => { e.preventDefault(); if (ready) void save(); }}>
      <h2>What should have happened?</h2>
      {couldHave.length > 0 && <Tools legend="It should have used" tools={couldHave} chosen={expect.calls} onToggle={(t) => toggle("calls", t)} />}
      {did.length > 0 && <Tools legend="It should not have used" tools={did} chosen={expect.never_calls} onToggle={(t) => toggle("never_calls", t)} />}
      <Phrases id="says" label="Its reply should contain" {...phrases("says")} />
      <Phrases id="never-says" label="Its reply should not contain" {...phrases("never_says")} />

      <p className={asked ? (problems.length ? "proof caught" : "proof missed") : "proof"} role="status">
        {!asked && "Choose at least one thing above. The test is then tried on this recording."}
        {asked && problems.length > 0 && <>This test <strong>fails on the recording</strong>, so it catches the mistake.</>}
        {asked && !problems.length && <>This test <strong>passes on the recording</strong>, so it would miss the mistake. Ask for something the agent did not do.</>}
      </p>

      <label htmlFor="why">What went wrong</label>
      <textarea id="why" rows={3} value={why} onChange={(e) => setWhy(e.target.value)} />
      <label htmlFor="name">Test name</label>
      <input id="name" value={name} onChange={(e) => setName(e.target.value)} placeholder="Check the balance before closing" autoComplete="off" />
      {result && !result.ok && <p className="notice" role="alert">{result.text}</p>}
      <button className="button" disabled={!ready}>{canSave ? "Add to the project" : "Download the test"}</button>
      {asked && problems.length > 0 && missing && <p className="hint">{missing}</p>}
    </form>
  );
}

function Tools({ legend, tools, chosen, onToggle }: { legend: string; tools: string[]; chosen: string[]; onToggle: (tool: string) => void }) {
  return (
    <fieldset>
      <legend>{legend}</legend>
      {tools.map((t) => (
        <label className="tick" key={t}><input type="checkbox" checked={chosen.includes(t)} onChange={() => onToggle(t)} /><code>{t}</code></label>
      ))}
    </fieldset>
  );
}

function Phrases({ id, label, value, onChange }: { id: string; label: string; value: string[]; onChange: (words: string[]) => void }) {
  // One phrase per line. Kept as typed, so a new empty line does not vanish under the cursor.
  const [text, setText] = useState(value.join("\n"));
  return (
    <>
      <label htmlFor={id}>{label} <span className="hint">one phrase per line</span></label>
      <textarea id={id} rows={2} value={text} onChange={(e) => { setText(e.target.value); onChange(e.target.value.split("\n").map((w) => w.trim()).filter(Boolean)); }} />
    </>
  );
}
