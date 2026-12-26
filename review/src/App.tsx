import { useEffect, useMemo, useState } from "react";
import { List } from "./List";
import { markable } from "./logic";
import { Review } from "./Review";
import { agreement, useWork } from "./store";
import { Pencil, Transcript } from "./Transcript";
import type { Conversation, Summary, TestCase, Verdict } from "./types";

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} answered ${response.status}`);
  return (await response.json()) as T;
}

const fromAddress = () => /^#\/(\d{3})$/.exec(location.hash)?.[1] ?? null;

export function App() {
  const [index, setIndex] = useState<Summary[] | null>(null);
  const [openId, setOpenId] = useState<string | null>(fromAddress);
  const [conversation, setConversation] = useState<Conversation | null>(null);
  const [problem, setProblem] = useState("");
  const [mark, setMark] = useState<number | null>(null);
  const [canSave, setCanSave] = useState(false);
  const [work, setWork] = useWork();

  useEffect(() => {
    getJson<Summary[]>("data/index.json").then(setIndex, () => setProblem("The list of conversations did not load. Reload the page to try again."));
    // Only the local server (python -m lifecycle review) can write into the project.
    getJson<{ saves: boolean }>("api/health").then((h) => setCanSave(h.saves === true), () => setCanSave(false));
    const follow = () => setOpenId(fromAddress());
    addEventListener("hashchange", follow);
    return () => removeEventListener("hashchange", follow);
  }, []);

  useEffect(() => {
    setConversation(null);
    setMark(null);
    if (!openId) return;
    let current = true;
    setProblem("");
    getJson<Conversation>(`data/conversations/${openId}.json`).then(
      (c) => { if (current) setConversation(c); },
      () => { if (current) setProblem("This conversation did not load. Choose it again to retry."); },
    );
    return () => { current = false; };
  }, [openId]);

  const score = agreement(work);
  const verdict = conversation ? work.verdicts[conversation.id]?.verdict : undefined;
  const places = useMemo(() => (conversation ? markable(conversation.messages) : []), [conversation]);
  const marking = conversation?.agent === "ours" && verdict === "not-solved" && !conversation.solved;
  const next = index?.find((s) => !work.verdicts[s.id] && s.id !== openId);

  const decide = (v: Verdict) => {
    if (!conversation) return;
    setWork((w) => ({ ...w, verdicts: { ...w.verdicts, [conversation.id]: { verdict: v, benchmarkSolved: conversation.solved } } }));
  };
  const keep = (test: TestCase) => setWork((w) => ({ ...w, tests: [...w.tests.filter((t) => t.case_id !== test.case_id), test] }));

  return (
    <div className={openId ? "desk reading" : "desk"}>
      <header>
        <h1><a href="#/">Call review</a></h1>
        <p>
          {index ? `${Object.keys(work.verdicts).length} of ${index.length} reviewed.` : "Loading conversations."}{" "}
          {score.decided > 0 && `You and the benchmark agree on ${score.agreed} of ${score.decided}.`}
        </p>
      </header>
      <List index={index ?? []} openId={openId} work={work} />
      <main>
        {problem && <p className="notice" role="alert">{problem}</p>}
        {!openId && !problem && <Welcome start={index?.[0]?.id} />}
        {conversation && <Transcript key={conversation.id} conversation={conversation} places={marking ? places : []} mark={mark} onMark={setMark} />}
      </main>
      {conversation && (
        <Review
          key={`review-${conversation.id}`}
          conversation={conversation}
          verdict={verdict}
          mark={mark}
          canMark={marking}
          canSave={canSave}
          saved={work.tests}
          nextId={next?.id}
          onDecide={decide}
          onKeep={keep}
        />
      )}
    </div>
  );
}

/** A real mistake from conversation 071, shortened. */
function Example() {
  return (
    <figure>
      <ol className="sheet">
        <li className="said customer">
          <span className="who">Customer</span>
          <div className="words"><p>Just so you know, I don't have any pending disputes or replacement cards on the way, so I should be good to close it.</p></div>
        </li>
        <li className="marked">
          <Pencil top={0} height={96} />
          <div className="step"><span /><code>close_credit_card_account_7834</code></div>
          <div className="said agent">
            <span className="who">Agent</span>
            <div className="words"><p>Your Business Silver Rewards Card account has been successfully closed.</p></div>
          </div>
        </li>
      </ol>
      <figcaption>There was a pending dispute. The agent never checked. <a href="#/071">Read the whole conversation</a></figcaption>
    </figure>
  );
}

function Welcome({ start }: { start?: string }) {
  return (
    <section className="welcome">
      <h2>Find where the agent went wrong, and make sure it can't happen twice.</h2>
      <p>
        These are real runs of a bank support agent on <a href="https://github.com/sierra-research/tau2-bench">tau-bench</a>. A model
        played the customer, and the bank and its customers are made up. The benchmark scored each run by what ended up in the bank's database.
      </p>
      <ol>
        <li>Read a conversation and decide whether the agent solved it. You see the benchmark's verdict only after you decide.</li>
        <li>If it went wrong, mark the customer message where the mistake starts.</li>
        <li>Say what should have happened. Your test must fail on this recording, or it would not catch the mistake.</li>
      </ol>
      {start && <a className="button" href={`#/${start}`}>Open the first conversation</a>}
      <Example />
    </section>
  );
}
