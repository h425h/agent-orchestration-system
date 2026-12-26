/** The small part of Markdown that support agents use: bold, code, lists, headings and tables. Never raw HTML. */
import type { ReactNode } from "react";

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).map((part, i) => {
    if (part.startsWith("**") && part.length > 4) return <strong key={i}>{part.slice(2, -2)}</strong>;
    if (part.startsWith("`") && part.length > 2) return <code key={i}>{part.slice(1, -1)}</code>;
    return part;
  });
}

const cells = (row: string) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());

export function Rich({ text }: { text: string }) {
  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i]!.trim();
    if (!line || /^-{3,}$/.test(line)) continue;
    if (line.startsWith("|") && /^\|?[\s:|-]+$/.test(lines[i + 1]?.trim() ?? "x")) {
      const rows: string[] = [];
      let j = i + 2;
      for (; lines[j]?.trim().startsWith("|"); j++) rows.push(lines[j]!);
      blocks.push(
        <div className="table" key={i} tabIndex={0} role="region" aria-label="Table in the message">
          <table>
            <thead><tr>{cells(line).map((c, k) => <th key={k}>{inline(c)}</th>)}</tr></thead>
            <tbody>{rows.map((r, k) => <tr key={k}>{cells(r).map((c, n) => <td key={n}>{inline(c)}</td>)}</tr>)}</tbody>
          </table>
        </div>,
      );
      i = j - 1;
      continue;
    }
    const item = /^(?:[-*•]|(\d+)\.)\s+(.*)/.exec(line);
    if (item) {
      blocks.push(<p className="item" key={i}><span aria-hidden="true">{item[1] ? `${item[1]}.` : "•"}</span><span>{inline(item[2]!)}</span></p>);
      continue;
    }
    const heading = /^#{1,4}\s+(.*)/.exec(line);
    blocks.push(<p key={i}>{heading ? <strong>{inline(heading[1]!.replace(/\*\*/g, ""))}</strong> : inline(line)}</p>);
  }
  return <>{blocks}</>;
}
