"""The support agent, offline: guards, search and the turn loop."""
import json

import pytest

from agents.bedrock_llm import Reply
from rag.chunking import Document
from support.agent import COMPARE, READ, SEARCH, Conversation, SupportAgent, greet, readable
from support.guards import CALL, UNLOCK, VERIFY, CaseFile, changes_records, check, customer_gave, question
from support.knowledge import Knowledge
from support.specialists import Comparer, Reviewer

RECORD = {"name": "Ada Obi", "user_id": "u77", "address": "12 Rose Street, Perth", "email": "ada@example.com",
          "phone_number": "404-555-0672", "date_of_birth": "02/14/1988"}
LOG = {"name": VERIFY, "input": {**RECORD, "time_verified": "2025-11-14 03:40:00 EST"}}
DOCS = [Document("close", "Closing an account", "Check the balance is zero. Then use close_account_1111.",
                 {"topic": "accounts", "kind": "procedure"}),
        Document("hours", "Opening hours", "Branches open at nine.", {"topic": "branches"})]


def case(said="", verified=False):
    records = json.dumps(RECORD) + "\nThe current time is 2025-11-14 03:40:00 EST."
    return CaseFile(said=said, read="use close_account_1111, or human_transfer_2222", records=records, verified=verified)


@pytest.mark.parametrize("kind,said", [
    ("date_of_birth", "it's 2/14/88"), ("date_of_birth", "February 14th, 1988"), ("date_of_birth", "14 Feb 1988"),
    ("date_of_birth", "1988-02-14"), ("phone_number", "(404) 555 0672"), ("phone_number", "+1 404.555.0672"),
    ("email", "Ada@Example.com."), ("address", "I live at 12 Rose St in Perth"),
])
def test_identity_details_are_recognised_in_common_formats(kind, said):
    assert customer_gave(kind, RECORD[kind], said)


@pytest.mark.parametrize("kind,said", [
    ("date_of_birth", "02/15/1988"), ("phone_number", "404-555-0673"), ("email", "bob@example.com"),
    ("address", "112 Rose Street"), ("email", ""),
])
def test_wrong_details_are_not_accepted(kind, said):
    assert not customer_gave(kind, RECORD[kind], said)


def test_verification_needs_two_details_from_the_customer():
    assert "Two are needed" in check(LOG, case("I'm Ada Obi, u77, ada@example.com"))
    assert check(LOG, case("ada@example.com and 404 555 0672")) is None


def test_the_verification_record_must_match_the_file_and_the_clock():
    said = "ada@example.com, born 02/14/1988"
    for field, value in (("time_verified", "2025-11-14"), ("address", "12 Rose St"), ("user_id", "u78")):
        assert field in check({"name": VERIFY, "input": {**LOG["input"], field: value}}, case(said))


def test_records_stay_closed_until_verified_except_to_hand_over():
    close = {"name": CALL, "input": {"agent_tool_name": "close_account_1111", "arguments": "{}"}}
    hand_over = {"name": CALL, "input": {"agent_tool_name": "human_transfer_2222", "arguments": "{}"}}
    assert "not verified" in check(close, case())
    assert check(close, case(verified=True)) is None
    assert check(hand_over, case()) is None


def test_tool_names_and_ids_cannot_be_invented():
    unknown = {"name": UNLOCK, "input": {"agent_tool_name": "refund_9999"}}
    assert "not named in any policy document" in check(unknown, case())
    guess = {"name": CALL, "input": {"agent_tool_name": "close_account_1111", "arguments": '{"account_id": "acc_1"}'}}
    assert "account_id=acc_1" in check(guess, case(verified=True))
    known = {"name": CALL, "input": {"agent_tool_name": "close_account_1111", "arguments": '{"user_id": "u77"}'}}
    assert check(known, case(verified=True)) is None


class Script:
    """Plays back model replies and keeps the prompts it was sent."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def converse(self, turns, **_):
        self.prompts.append(json.loads(json.dumps(turns)))
        step = self.replies.pop(0)
        if isinstance(step, str):
            return Reply(step, [], {"role": "assistant", "content": [{"text": step}]}, "end_turn")
        calls = [{"toolUseId": f"t{len(self.prompts)}-{i}", "name": n, "input": a} for i, (n, a) in enumerate(step)]
        return Reply("", calls, {"role": "assistant", "content": [{"toolUse": c} for c in calls]}, "tool_use")


def well_formed(turns):
    """The two things Bedrock rejects: roles that do not alternate, and calls without answers."""
    assert turns[0]["role"] == "user"
    for before, after in zip(turns, turns[1:], strict=False):
        assert before["role"] != after["role"]
        asked = {b["toolUse"]["toolUseId"] for b in before["content"] if "toolUse" in b}
        assert asked == {b["toolResult"]["toolUseId"] for b in after["content"] if "toolResult" in b}


def test_a_whole_case_with_a_blocked_call_and_a_mixed_reply():
    unlock = (UNLOCK, {"agent_tool_name": "close_account_1111"})
    model = Script([unlock], [(SEARCH, {"query": "close account"}), ("get_current_time", {})], [unlock], "Done.")
    agent = SupportAgent(model, [{"toolSpec": {"name": n}} for n in ("get_current_time", UNLOCK)], "Be kind.", Knowledge(DOCS))
    talk = Conversation()
    greet(talk, "Hi! How can I help?")

    turn = agent.hear(talk, "Please close my account")
    assert [c["name"] for c in turn.calls] == ["get_current_time"]  # the search stayed inside the agent
    assert talk.case.blocked[0]["tool"] == UNLOCK                    # its name was a guess at that point
    turn = agent.receive(talk, [(turn.calls[0]["toolUseId"], "now", False)])
    assert [c["name"] for c in turn.calls] == [UNLOCK]               # allowed once the document was read
    turn = agent.receive(talk, [(turn.calls[0]["toolUseId"], "Tool unlocked", False)])
    assert turn.text == "Done." and talk.case.unlocked == {"close_account_1111"}
    for prompt in model.prompts:
        well_formed(prompt)
    assert "KB_search" in readable(talk)


def test_a_tool_that_was_never_offered_is_blocked():
    """Regression: a live agent called a tool by a name it had read, which skipped every other check."""
    model = Script([("close_account_1111", {"user_id": "u77"})], "Sorry.", "Sorry.")
    talk = Conversation()
    turn = SupportAgent(model, [{"toolSpec": {"name": UNLOCK}}], "", Knowledge(DOCS)).hear(talk, "Close it")
    assert turn.text == "Sorry." and "no tool called" in talk.case.blocked[0]["reason"]


def test_a_document_is_only_paid_for_once():
    model = Script([(SEARCH, {"query": "opening hours"})], [(SEARCH, {"query": "opening hours"})], "Nine.")
    agent = SupportAgent(model, [], "", Knowledge(DOCS))
    agent.hear(Conversation(), "When do you open?")
    assert json.dumps(model.prompts[-1]).count("Branches open at nine.") == 1


def test_the_agent_sees_what_exists_and_can_read_a_whole_topic():
    model = Script([(READ, {"topic": "branches"}), (READ, {"topic": "loans"})], "Nine.")
    agent = SupportAgent(model, [{"toolSpec": {"name": SEARCH}}], "", Knowledge(DOCS))
    assert "branches (1)" in agent.system and "other topics:\nClosing an account" in agent.system
    assert [t["toolSpec"]["name"] for t in agent.tools] == [SEARCH, READ]  # the bank's own search is replaced
    agent.hear(Conversation(), "When do you open?")
    told = json.dumps(model.prompts[-1])
    assert "Branches open at nine." in told and "no topic called 'loans'" in told


def test_search_can_stay_inside_one_topic():
    assert [d.doc_id for d in Knowledge(DOCS).search("account balance nine", topic="branches")] == ["hours"]


def test_handing_over_is_questioned_once():
    hand_over, file = {"name": "transfer_to_human_agents", "input": {}}, case()
    assert "last resort" in question(hand_over, file)
    assert question(hand_over, file) is None


@pytest.mark.parametrize("name,given,changes", [
    (CALL, {"agent_tool_name": "close_account_1111"}, True), (CALL, {"agent_tool_name": "get_cards_3333"}, False),
    (CALL, {"agent_tool_name": "human_transfer_2222"}, False), ("change_user_email", {}, True), (VERIFY, {}, False),
])
def test_only_actions_that_change_records_are_reviewed(name, given, changes):
    assert changes_records({"name": name, "input": given}) is changes


def test_the_first_answer_comes_after_a_search():
    model = Script("I think we open at ten.", [(SEARCH, {"query": "hours"})], "Nine.", "Bye.")
    agent, talk = SupportAgent(model, [], "", Knowledge(DOCS)), Conversation()
    assert agent.hear(talk, "When do you open?").text == "Nine."
    assert "First search the knowledge base" in json.dumps(model.prompts[1]) and "at ten" not in json.dumps(talk.turns)
    assert agent.hear(talk, "Thanks").text == "Bye."


def test_big_topics_show_their_titles():
    many = [Document(f"g{i}", f"Rule {i}", "text", {"topic": "general"}) for i in range(20)]
    contents = Knowledge([*many, *DOCS]).contents()
    assert "general (20)\n  - Rule 0" in contents and "branches (1)\n" in contents


def test_the_agent_cannot_loop_for_ever():
    model = Script(*[[(SEARCH, {"query": "x"})]] * 50)
    turn = SupportAgent(model, [], "", Knowledge(DOCS)).hear(Conversation(), "hello")
    assert "human agent" in turn.text


def test_search_returns_whole_documents():
    rules = "\n\n".join(f"## Rule {i}\n" + "filler words " * 40 for i in range(5)) + "\n\n## Fee\nThe zebra fee is $5."
    (found, *_) = Knowledge([Document("a", "Fees", rules), *DOCS]).search("zebra fee")
    assert found.text == rules


CLOSE = (CALL, {"agent_tool_name": "close_account_1111", "arguments": "{}"})


def reviewed_agent(verdict, *replies):
    model, reviewer = Script([(SEARCH, {"query": "close account"})], *replies), Script(*verdict)
    knowledge = Knowledge(DOCS)
    agent = SupportAgent(model, [{"toolSpec": {"name": CALL}}], "", knowledge, reviewer=Reviewer(reviewer, knowledge))
    talk = Conversation()
    talk.case.verified = True
    return agent, talk, model, reviewer


def test_the_reviewer_sees_evidence_but_not_the_agents_reasoning():
    objection = 'Step missing. {"approve": false, "problem": "The balance was never checked."}'
    agent, talk, model, reviewer = reviewed_agent([objection], [CLOSE], [CLOSE])
    turn = agent.hear(talk, "Close my account")
    assert [c["name"] for c in turn.calls] == [CALL]                    # repeated on purpose, so it goes through
    assert "The balance was never checked." in json.dumps(model.prompts[-1])
    assert talk.objections == [{"tool": "close_account_1111", "problem": "The balance was never checked."}]
    (seen,) = reviewer.prompts                                          # the same call is reviewed once
    assert "Check the balance is zero" in json.dumps(seen) and "Close my account" in json.dumps(seen)
    assert SEARCH not in json.dumps(seen)


@pytest.mark.parametrize("answer", ['Fine. {"approve": true}', "no json at all", '{"approve": broken}'])
def test_an_approval_or_an_unreadable_review_does_not_stop_the_agent(answer):
    agent, talk, _, _ = reviewed_agent([answer], [CLOSE])
    assert agent.hear(talk, "Close my account").calls and not talk.objections


def test_the_comparer_reads_the_whole_family_and_the_general_rules():
    cards = [Document(f"c{i}", f"Card {i}", f"Pays {i}%", {"topic": f"cards {i}", "family": "cards"}) for i in range(20)]
    rule = Document("g", "Promotion", "Card 3 wins today", {"topic": "bank (general)", "family": ""})
    knowledge = Knowledge([*cards, rule, *DOCS])

    class Seen(Script):
        def converse(self, turns, system_prompt="", **options):
            self.system = system_prompt
            return super().converse(turns, **options)

    specialist = Seen("Card 3.")
    model = Script([(COMPARE, {"families": "cards", "question": "best?"})], "Take card 3.")
    talk = Conversation()
    agent = SupportAgent(model, [], "", knowledge, comparer=Comparer(specialist, knowledge))
    assert agent.hear(talk, "Which card is best?").text == "Take card 3."
    assert all(d.text in specialist.system for d in [*cards, rule]) and "Branches open" not in specialist.system
    assert "Families: cards." in json.dumps(agent.tools)
    assert "Unknown product family" in Comparer(specialist, knowledge).compare(["boats"], "?")
