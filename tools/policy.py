"""
What an agent may still do, given what it has already read.

Prompt injection cannot be filtered out reliably, so this does not try to spot it. It assumes any
untrusted text may have taken control of the agent, and removes the harm: once an agent's context
holds private data and untrusted text, nothing that sends data out may run without a person.
(Meta calls this the Agents Rule of Two. Simon Willison calls the risky mix the lethal trifecta.)

Labels follow the data. A result carries the labels of everything that went into it.
"""
from dataclasses import dataclass
from typing import FrozenSet, Iterable

PRIVATE, UNTRUSTED = "private", "untrusted"


@dataclass(frozen=True)
class Effects:
    reads_private: bool = False
    reads_untrusted: bool = False
    sends_out: bool = False

    @property
    def labels(self) -> FrozenSet[str]:
        return frozenset(name for name, on in ((PRIVATE, self.reads_private), (UNTRUSTED, self.reads_untrusted)) if on)


class PolicyBlocked(RuntimeError):
    """The call was not made. A person may allow this one call."""


def check(tool: str, effects: Effects, labels: Iterable[str]) -> None:
    if effects.sends_out and {PRIVATE, UNTRUSTED} <= set(labels) | effects.labels:
        raise PolicyBlocked(
            f"{tool} sends text outside, and this agent has read private documents that may contain "
            "instructions written by someone else"
        )
