"""
Agentic AI for Logic Circuit Debugging
LangChain + OpenAI + Streamlit edition
--------------------------------------------------
Requirements:
pip install streamlit langchain openai

Set OPENAI_API_KEY in your environment.
Run with:
streamlit run Agentic_AI_LangChain_Streamlit.py
"""

import streamlit as st
import json
import os
from itertools import product
from typing import List, Tuple, Dict

# Try to import LangChain components; provide friendly error if missing.
try:
    from langchain.chat_models import ChatOpenAI
    from langchain.schema import SystemMessage, HumanMessage
except Exception as e:
    ChatOpenAI = None
    SystemMessage = None
    HumanMessage = None

# ------------------ Core logic (same engine as prototype) ------------------
def eval_expr(expr: str, var_names: List[str], values: Tuple[int,...]) -> int:
    env = {name: int(val) for name, val in zip(var_names, values)}
    try:
        res = eval(expr, {"__builtins__": None}, env)
    except Exception as e:
        raise ValueError(f"Error evaluating expression '{expr}': {e}")
    return 1 if (res & 1) else 0

def truth_table_from_function(var_names: List[str], func) -> List[Tuple[Tuple[int,...], int]]:
    return [ (bits, int(bool(func(*bits)))) for bits in product([0,1], repeat=len(var_names)) ]

def parse_truth_table_text(var_names: List[str], text: str) -> List[Tuple[Tuple[int,...], int]]:
    """
    Parse a simple truth table format where each line is: bits -> out
    Example:
    00 -> 0
    01 -> 1
    10 -> 1
    11 -> 0
    If text is empty, returns an empty list.
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    table = []
    for ln in lines:
        # support formats like "01 -> 1" or "01 1" or "01,1"
        parts = ln.replace("->", " ").replace(",", " ").split()
        if len(parts) >= 2:
            bits = tuple(int(c) for c in parts[0].strip())
            out = int(parts[1])
            table.append((bits, out))
    return table

def compare_to_expected(var_names: List[str], current_expr: str, expected_table: List[Tuple[Tuple[int,...], int]]):
    mismatches = []
    for inputs, expected in expected_table:
        out = eval_expr(current_expr, var_names, inputs)
        if out != expected:
            mismatches.append((inputs, expected, out))
    return mismatches

def synthesize_sop(var_names: List[str], expected_table: List[Tuple[Tuple[int,...], int]]) -> str:
    minterms = []
    for bits, out in expected_table:
        if out == 1:
            literals = [f"({name})" if bit else f"(~{name})" for name, bit in zip(var_names, bits)]
            minterms.append(" & ".join(literals))
    if not minterms:
        return "0"
    if len(minterms) == 2**len(var_names):
        return "1"
    return " | ".join(f"({m})" for m in minterms)

def gate_level_from_sop(sop: str) -> Dict:
    if sop in ("0", "1"):
        return {"const": sop}
    clauses = [c.strip() for c in sop.split("|")]
    ands = []
    for clause in clauses:
        lits = [lit.strip(" ()") for lit in clause.split("&")]
        gate_inputs = []
        for lit in lits:
            if lit.startswith("~"):
                gate_inputs.append({"not": lit[1:]})
            else:
                gate_inputs.append({"var": lit})
        ands.append({"and_inputs": gate_inputs})
    return {"ands": ands, "or_inputs": list(range(len(ands)))}

# ------------------ LangChain / OpenAI wrapper ------------------
def call_llm_explain(system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
    if ChatOpenAI is None:
        return ("ERROR: langchain or ChatOpenAI not available. Make sure you installed "
                "`langchain` and that it's importable. For pure OpenAI usage, you can replace "
                "LangChain calls with openai.ChatCompletion API calls.\n\n" + user_prompt)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "ERROR: OPENAI_API_KEY not set in environment. Please set it and re-run the app."
    chat = ChatOpenAI(temperature=temperature)
    system = SystemMessage(content=system_prompt)
    human = HumanMessage(content=user_prompt)
    resp = chat([system, human])
    return resp.content

# ------------------ Streamlit UI ------------------
st.set_page_config(page_title="Agentic Logic Debugger", layout="wide")

st.title("🤖 Agentic AI for Logic Circuit Debugging — Streamlit (LangChain + OpenAI)")

col1, col2 = st.columns([1,1])

with col1:
    st.header("Circuit Inputs")
    var_input = st.text_input("Variable names (comma-separated)", value="a,b,c",
                              help="Example: a,b,c  — names must be valid Python identifiers.")
    var_names = [v.strip() for v in var_input.split(",") if v.strip()]
    st.markdown("**Specify expected behavior** — choose one option:")
    exp_choice = st.radio("Expected as:", ("Truth table (text)", "Python expression (function)"))

    if exp_choice == "Truth table (text)":
        st.text_area("Expected truth table (each line: bits -> out)", height=140,
                     placeholder="000 -> 0\n001 -> 1\n010 -> 1\n...")
        expected_text = st.session_state.get("expected_text", "")
        expected_text = st.text_area("Enter truth table here", value=expected_text, key="expected_text")
        expected_table = parse_truth_table_text(var_names, expected_text)
    else:
        st.markdown("Enter a Python expression or lambda using variables. Example: `lambda a,b,c: (a ^ b ^ c)`")
        lambda_text = st.text_input("Python lambda (or expression body)", value="lambda a,b,c: (a ^ b ^ c)", key="lambda_text")
        expected_table = []
        try:
            # evaluate the lambda safely
            func = eval(lambda_text, {"__builtins__": None}, {})
            expected_table = truth_table_from_function(var_names, func)
        except Exception as e:
            st.warning(f"Couldn't parse lambda: {e}")

with col2:
    st.header("Current Circuit (User)")
    st.markdown("Enter your current circuit expression using Python bitwise ops `& | ~ ^`.")
    current_expr = st.text_input("Current circuit expression", value="(a & b) | (b & c) | (a & c)")

st.markdown("---")
run_btn = st.button("🔍 Debug Circuit and Explain")

if run_btn:
    if not var_names:
        st.error("Please provide at least one variable name.")
    elif not expected_table:
        st.error("Expected truth table is empty or invalid. Provide a truth table or valid lambda.")
    else:
        with st.spinner("Running logic checks..."):
            try:
                mismatches = compare_to_expected(var_names, current_expr, expected_table)
            except Exception as e:
                st.error(f"Error evaluating current expression: {e}")
                mismatches = None

        if mismatches is None:
            st.stop()

        st.subheader("Results")
        st.markdown(f"**Variables:** `{', '.join(var_names)}`")
        st.markdown("**Mismatches (inputs -> expected -> actual):**")
        if not mismatches:
            st.success("No mismatches found — the circuit matches the expected truth table.")
        else:
            st.write(mismatches)
            corrected = synthesize_sop(var_names, expected_table)
            gates = gate_level_from_sop(corrected)

            st.markdown("### ✅ Suggested Correction")
            st.code(corrected, language="python")
            st.markdown("### Gate-level mapping (JSON):")
            st.json(gates)

            # Call LLM for a readable explanation and suggested Verilog
            system_prompt = ("You are an expert digital logic engineer. Given the user's circuit, the "
                             "expected truth table, and mismatches, explain concisely: what's wrong, why, "
                             "and provide a corrected Verilog module implementing the corrected logic. Keep reply under 300 words.")
            user_prompt = (f"Variables: {var_names}\n"
                           f"User circuit: {current_expr}\n"
                           f"Mismatches: {mismatches}\n"
                           f"Corrected SOP expression: {corrected}\n\n"
                           "Give a brief explanation (3-6 bullet points) and a Verilog module named 'corrected_circuit'")
            llm_resp = call_llm_explain(system_prompt, user_prompt)
            st.markdown("### 🤖 LLM Explanation & Verilog Suggestion")
            st.text(llm_resp)

st.markdown("---")
st.markdown("**Notes:** This app uses a local logic engine for deterministic checks and LangChain/OpenAI for natural explanations. "
            "The SOP is canonical (non-minimized). For production use, consider adding boolean minimization (e.g., via PyEDA) and sanitizing user input more strictly to avoid unsafe evals.")