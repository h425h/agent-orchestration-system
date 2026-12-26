# ui/trace_explorer.py
import json
import uuid

import streamlit as st

from eval.cost_tracker import cost_tracker
from eval.replay import get_replay_debugger
from eval.tracer import tracer


def render_trace_explorer():
    st.title("Observability, Cost & Replay Debugger")
    st.caption("Inspect trace spans, model token costs, and branch historical checkpoints.")

    tab_traces, tab_cost, tab_replay = st.tabs([
        "Trace Explorer",
        "Cost & Token Attribution",
        "Replay & Branch Debugger"
    ])

    # -------------------------------------------------------------
    # TAB 1: Trace Explorer (Subtask 14)
    # -------------------------------------------------------------
    with tab_traces:
        trace_ids = list(tracer._spans.keys())
        if not trace_ids:
            st.info("No traces in this session yet. Traces are recorded by runs that this process started.")
        else:
            selected_trace_id = st.selectbox("Select Execution Trace ID", trace_ids, index=len(trace_ids) - 1)
            spans = tracer.get_trace_tree(selected_trace_id)

            col1, col2, col3 = st.columns(3)
            total_latency = sum(s.get("latency_ms", 0.0) or 0.0 for s in spans)
            col1.metric("Total Spans", len(spans))
            col2.metric("Accumulated Span Latency", f"{total_latency:.1f} ms")
            col3.metric("Trace Health", "Clean" if not any(s.get("status") == "error" for s in spans) else "Errors Detected")

            st.divider()
            tree_col, detail_col = st.columns([1.2, 1.8])

            with tree_col:
                st.subheader("Span Hierarchy")
                span_options = {}
                for s in spans:
                    indent = "    " if s.get("parent_span_id") else ""
                    span_options[s["span_id"]] = f"{indent}{s['name']} ({s.get('latency_ms', 0)}ms)"

                selected_span_id = st.radio("Select Span", list(span_options.keys()), format_func=lambda x: span_options[x])

            with detail_col:
                st.subheader("Span Attributes & Payload")
                selected_span = next((s for s in spans if s["span_id"] == selected_span_id), None)
                if selected_span:
                    st.json(selected_span)

    # -------------------------------------------------------------
    # TAB 2: Cost & Token Attribution (Subtask 15)
    # -------------------------------------------------------------
    with tab_cost:
        st.subheader("Bedrock Token & Cost Ledger")
        tracked_runs = list(cost_tracker._runs.keys())
        if not tracked_runs:
            st.info("No token cost records tracked yet.")
        else:
            selected_run = st.selectbox("Select Task Run ID", tracked_runs, key="cost_run_sel")
            summary = cost_tracker.get_run_summary(selected_run)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Run Cost", f"${summary['total_cost_usd']:.5f}")
            c2.metric("Total Tokens", f"{summary['total_tokens']:,}")
            c3.metric("Input Tokens", f"{summary['total_input_tokens']:,}")
            c4.metric("Output Tokens", f"{summary['total_output_tokens']:,}")

            st.write("#### Agent Role Breakdown")
            agent_data = []
            for role, stats in summary["by_agent"].items():
                agent_data.append({
                    "Agent Role": role,
                    "Invocations": stats["invocations"],
                    "Input Tokens": stats["input_tokens"],
                    "Output Tokens": stats["output_tokens"],
                    "Total Tokens": stats["input_tokens"] + stats["output_tokens"],
                    "Cost (USD)": f"${stats['cost_usd']:.5f}",
                })
            st.dataframe(agent_data, width="stretch")

    # -------------------------------------------------------------
    # TAB 3: Replay & Branch Debugger (Subtask 16)
    # -------------------------------------------------------------
    with tab_replay:
        st.subheader("Historical Checkpoint Stepping & Branching")
        thread_input = st.text_input("Enter Thread ID to Inspect", value="orchestrator_session")

        if st.button("Load Checkpoint History"):
            history = get_replay_debugger().get_execution_history(thread_input)
            st.session_state["replay_history"] = history
            st.session_state["active_replay_thread"] = thread_input

        history = st.session_state.get("replay_history", [])
        if history:
            st.write(f"Found **{len(history)}** checkpoint states for `{st.session_state.get('active_replay_thread')}`:")
            step_labels = [f"Step {h['step_index']}: Next Node -> {h['next_node']}" for h in history]
            selected_step_idx = st.selectbox("Select Step to Inspect", range(len(history)), format_func=lambda i: step_labels[i])

            step_data = history[selected_step_idx]
            st.json({
                "step_index": step_data["step_index"],
                "checkpoint_id": step_data["checkpoint_id"],
                "next_node": step_data["next_node"],
                "values": step_data["values"],
            })

            st.divider()
            st.subheader("Branch Execution from This Step")
            mutation_key = st.selectbox("State to change", ["task", "plan"])
            mutation_val = st.text_area("New value (JSON for a plan)", key=f"value_{mutation_key}_{selected_step_idx}",
                                        value=step_data["values"]["task"] if mutation_key == "task"
                                        else json.dumps(step_data["values"].get("plan"), indent=2))

            if st.button("Replay Branch with Mutation"):
                new_branch_id = f"branch_{uuid.uuid4().hex[:6]}"
                result = get_replay_debugger().replay_and_branch(
                    base_thread_id=st.session_state.get("active_replay_thread"),
                    fork_step_index=selected_step_idx,
                    mutated_state_updates={mutation_key: mutation_val if mutation_key == "task"
                                           else json.loads(mutation_val)},
                    new_thread_id=new_branch_id
                )
                st.success(f"Execution branched to `{new_branch_id}` successfully!")
                st.json(result)