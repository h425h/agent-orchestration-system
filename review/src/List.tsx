import { useState } from "react";
import type { Work } from "./store";
import type { Summary } from "./types";

type Filter = "all" | "to-review" | "reviewed";
const filters: [Filter, string][] = [["all", "All"], ["to-review", "To review"], ["reviewed", "Reviewed"]];

const status = (work: Work, id: string) => {
  const v = work.verdicts[id];
  if (!v) return "";
  if (v.verdict === "unsure") return "Can't tell";
  return v.verdict === "solved" ? "Solved" : "Not solved";
};

export function List({ index, openId, work }: { index: Summary[]; openId: string | null; work: Work }) {
  const [filter, setFilter] = useState<Filter>("all");
  const shown = index.filter((s) => filter === "all" || (filter === "reviewed") === Boolean(work.verdicts[s.id]));
  return (
    <nav aria-label="Conversations">
      <div className="filters" role="group" aria-label="Show">
        {filters.map(([value, label]) => (
          <button key={value} aria-pressed={filter === value} onClick={() => setFilter(value)}>{label}</button>
        ))}
      </div>
      <ul>
        {shown.map((s) => (
          <li key={s.id}>
            <a href={`#/${s.id}`} aria-current={s.id === openId ? "page" : undefined}>
              <span className="opening">{s.opening}</span>
              <span className="about">
                <span>Task {Number(s.task.slice(5))}, {s.agent === "ours" ? "our agent" : "stock agent"}, {s.model}</span>
                {status(work, s.id) && <b>{status(work, s.id)}</b>}
              </span>
            </a>
          </li>
        ))}
      </ul>
      {index.length > 0 && shown.length === 0 && (
        <p className="empty">{filter === "reviewed" ? "Nothing reviewed yet. Open a conversation and decide." : "Every conversation is reviewed."}</p>
      )}
    </nav>
  );
}
