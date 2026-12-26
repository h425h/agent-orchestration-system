import { useLayoutEffect, useRef, useState } from "react";
import { toolName, turnEnd } from "./logic";
import { Rich } from "./Rich";
import type { Call, Conversation, Message } from "./types";

interface Props {
  conversation: Conversation;
  places: number[];
  mark: number | null;
  onMark: (at: number | null) => void;
}

export function Transcript({ conversation, places, mark, onMark }: Props) {
  const { messages } = conversation;
  const end = mark === null ? -1 : turnEnd(messages, mark);
  const sheet = useRef<HTMLOListElement>(null);
  const [span, setSpan] = useState<{ top: number; height: number } | null>(null);

  // The pencil mark runs from the end of the marked message to the end of the agent's turn.
  useLayoutEffect(() => {
    const list = sheet.current;
    if (!list || mark === null) return setSpan(null);
    const measure = () => {
      const from = list.querySelector<HTMLElement>(`[data-at="${mark}"]`);
      const inside = [...list.querySelectorAll<HTMLElement>("[data-at]")].filter((e) => Number(e.dataset.at) > mark && Number(e.dataset.at) <= end);
      const last = inside.at(-1);
      if (from && last) setSpan({ top: from.offsetTop + from.offsetHeight, height: last.offsetTop + last.offsetHeight - from.offsetTop - from.offsetHeight });
    };
    measure();
    const watch = new ResizeObserver(measure);
    watch.observe(list);
    return () => watch.disconnect();
  }, [mark, end]);

  return (
    <article>
      <h2>{conversation.opening.length > 110 ? `${conversation.opening.slice(0, 110).replace(/\s+\S*$/, "")}…` : conversation.opening}</h2>
      <p className="about">
        {conversation.agent === "ours" ? "Our agent" : "tau-bench's own agent"} on Claude {conversation.model}, {conversation.task.replace("_", " ")}
      </p>
      <ol className="sheet" ref={sheet}>
        {span && <Pencil {...span} />}
        {messages.map((m, i) => {
          if (m.role === "tool") return null;
          if (m.calls?.length) return m.calls.map((c, k) => <Step key={`${i}-${k}`} at={i} who={m.role} call={c} result={resultOf(messages, i, k)} />);
          if (!m.text) return null;
          return (
            <li key={i} data-at={i} className={m.role === "user" ? "said customer" : "said agent"}>
              <span className="who">{m.role === "user" ? "Customer" : "Agent"}</span>
              <div className="words"><Rich text={m.text.replace(/###\w+###/g, "").trim() || "(ended the conversation)"} /></div>
              {places.includes(i) && (
                <button className="mark" aria-pressed={mark === i} onClick={() => onMark(mark === i ? null : i)}>
                  {mark === i ? "Remove the mark" : "It went wrong after this"}
                </button>
              )}
            </li>
          );
        })}
      </ol>
    </article>
  );
}

/** Results follow their calls in order. */
const resultOf = (messages: Message[], at: number, k: number) => {
  const m = messages[at + 1 + k];
  return m?.role === "tool" ? (m.text ?? "") : "";
};

function Step({ at, who, call, result }: { at: number; who: Message["role"]; call: Call; result: string }) {
  const failed = /^(Error|Failed)/.test(result);
  const inner = call.arguments["arguments"];
  let given: unknown = call.arguments;
  if (typeof inner === "string") {
    try { given = JSON.parse(inner); } catch { given = inner; }
  }
  const unlocking = call.name.startsWith("unlock_") ? "Unlocked " : call.name.startsWith("give_") ? "Gave the customer " : "";
  return (
    <li data-at={at} className="step">
      <details>
        <summary>
          <span className="sr">{who === "user" ? "The customer used " : "The agent used "}</span>
          {unlocking}<code>{toolName(call)}</code>
          {who === "user" && <em>by the customer</em>}
          {failed && <em>failed</em>}
        </summary>
        <pre>{JSON.stringify(given, null, 2)}</pre>
        {result && <pre>{result}</pre>}
      </details>
    </li>
  );
}

export function Pencil({ top, height }: { top: number; height: number }) {
  const h = Math.max(height, 40);
  const d = `M20 4 C9 6 12 22 11 ${h * 0.3} S15 ${h / 2 - 8} 3 ${h / 2} C14 ${h / 2 + 7} 9 ${h * 0.68} 11 ${h * 0.8} S9 ${h - 6} 21 ${h - 4}`;
  return (
    <svg className="pencil" style={{ top, height: h }} width="24" height={h} viewBox={`0 0 24 ${h}`} aria-hidden="true">
      <path d={d} pathLength={1} />
    </svg>
  );
}
