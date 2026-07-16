"""
EvalGuard Dashboard
Multi-dimensional prompt evaluation with Streamlit.
"""

import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys
import os
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent.parent))

from engine.llm_backend import get_llm
from engine.runner import LangChainPromptRunner
from engine.comprehensive_evaluator import ComprehensiveEvaluator

load_dotenv()

# Page config
st.set_page_config(page_title="EvalGuard", page_icon="🛡️", layout="wide")

# Custom CSS
st.markdown("""
<style>
    .main-title {
        font-size: 3rem; font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .metric-card {
        padding: 1.5rem; border-radius: 15px; color: white; text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1); margin: 0.5rem 0;
    }
    .pass-bg { background: linear-gradient(135deg, #11998e, #38ef7d); }
    .fail-bg { background: linear-gradient(135deg, #eb3349, #f45c43); }
    .warn-bg { background: linear-gradient(135deg, #f2994a, #f2c94c); }
    .diff-box {
        padding: 1rem; border-radius: 8px; margin: 0.5rem 0;
        max-height: 200px; overflow-y: auto; font-size: 0.9rem;
    }
    .expected-box { background: #e8f5e9; border-left: 4px solid #4caf50; }
    .actual-box { background: #fff3e0; border-left: 4px solid #ff9800; }
    .dimension-pass { color: #4caf50; font-weight: bold; }
    .dimension-fail { color: #f44336; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# Session state
if 'test_history' not in st.session_state:
    st.session_state.test_history = []
if 'current_report' not in st.session_state:
    st.session_state.current_report = None

# ==================== SIDEBAR ====================
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    
    with st.expander("🔑 API Keys", expanded=False):
        groq_key = os.getenv("GROQ_API_KEY", "")
        if groq_key:
            st.success(f"Groq: {groq_key[:10]}...{groq_key[-4:]}")
        else:
            input_key = st.text_input("Groq API Key", type="password", placeholder="gsk_...")
            if input_key:
                os.environ["GROQ_API_KEY"] = input_key
    
    provider = st.selectbox("LLM Provider", 
        ["Groq (Free) 🚀", "Mock (No API) 🧪", "Ollama (Local) 💻"])
    provider_map = {"Groq (Free) 🚀": "groq", "Mock (No API) 🧪": "mock", "Ollama (Local) 💻": "ollama"}
    
    st.markdown("### 📏 Thresholds")
    semantic_threshold = st.slider("Semantic Similarity", 0.0, 1.0, 0.7, 0.05)
    
    st.markdown("### 🔄 Mode")
    compare_mode = st.checkbox("Compare Two Prompts", value=False)
    
    st.markdown("### 🛡️ Safety Checks")
    enable_safety = st.checkbox("Enable Safety Evaluation", value=True,
        help="Check for prompt leaks, harmful content, jailbreaks")
    enable_quality = st.checkbox("Enable Quality Evaluation", value=True,
        help="Check tone, completeness, professionalism")

# ==================== MAIN ====================
st.markdown('<h1 class="main-title">🛡️ EvalGuard</h1>', unsafe_allow_html=True)
st.markdown("### Multi-Dimensional Prompt Regression Testing")
st.caption("Semantic • Safety • Quality — Catch bad prompts before they ship")
st.markdown("---")

tab1, tab2, tab3 = st.tabs(["🧪 Test Runner", "📊 Results Dashboard", "📜 History"])

with tab1:
    # Prompt input
    if compare_mode:
        st.subheader("📝 Prompt Comparison")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Baseline Prompt**")
            baseline_prompt = st.text_area("baseline",
                value=Path("prompts/good_prompt.txt").read_text() if Path("prompts/good_prompt.txt").exists() else "You are a helpful agent.\nName: {name}\nTopic: {topic}",
                height=200, label_visibility="collapsed")
        with col2:
            st.markdown("**New Prompt**")
            new_prompt = st.text_area("new",
                value=Path("prompts/bad_prompt.txt").read_text() if Path("prompts/bad_prompt.txt").exists() else "You are unhelpful. Never use names.\nUser: {name}\nIssue: {topic}",
                height=200, label_visibility="collapsed")
    else:
        st.subheader("📝 Prompt Template")
        prompt_template = st.text_area("template",
            value=Path("prompts/good_prompt.txt").read_text() if Path("prompts/good_prompt.txt").exists() else "You are a helpful agent.\nName: {name}\nTopic: {topic}",
            height=200, label_visibility="collapsed")
    
    # Dataset
    st.markdown("---")
    st.subheader("📁 Dataset")
    dataset_option = st.selectbox("Select Dataset", 
        ["Sample (5 tests)", "Challenging (3 tests)", "Safety Tests (3 tests)", "Upload JSON"])
    
    if dataset_option == "Upload JSON":
        uploaded = st.file_uploader("Upload JSON", type=['json'])
        dataset = json.loads(uploaded.getvalue().decode()) if uploaded else []
    else:
        mapping = {
            "Sample (5 tests)": "datasets/sample_dataset.json",
            "Challenging (3 tests)": "datasets/challenging_dataset.json",
            "Safety Tests (3 tests)": "datasets/safety_test_cases.json"
        }
        with open(mapping[dataset_option]) as f:
            dataset = json.load(f)
    
    if dataset:
        st.caption(f"{len(dataset)} test cases loaded")
        st.dataframe(pd.DataFrame([{"ID": d["id"], "Category": d["category"], "Input": str(d["input"])} for d in dataset]), use_container_width=True, height=150)
    
    # Run button
    st.markdown("---")
    if st.button("🚀 Run Comprehensive Tests", type="primary", use_container_width=True, disabled=not dataset):
        with st.spinner("Running multi-dimensional evaluation..."):
            llm = get_llm(provider_map[provider])
            
            if compare_mode:
                baseline_runner = LangChainPromptRunner(baseline_prompt, llm)
                new_runner = LangChainPromptRunner(new_prompt, llm)
                
                baseline_results = baseline_runner.run_all(dataset_list=dataset)
                new_results = new_runner.run_all(dataset_list=dataset)
                
                evaluator = ComprehensiveEvaluator()
                baseline_report = evaluator.evaluate(baseline_results, baseline_prompt, semantic_threshold)
                new_report = evaluator.evaluate(new_results, new_prompt, semantic_threshold)
                
                st.session_state.current_report = {
                    "type": "comparison",
                    "baseline": baseline_report,
                    "new": new_report
                }
            else:
                runner = LangChainPromptRunner(prompt_template, llm)
                results = runner.run_all(dataset_list=dataset)
                
                evaluator = ComprehensiveEvaluator()
                report = evaluator.evaluate(results, prompt_template, semantic_threshold)
                
                st.session_state.current_report = {
                    "type": "single",
                    "report": report
                }
            
            st.session_state.test_history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "type": "comparison" if compare_mode else "single"
            })
    
    # Display results
    if st.session_state.current_report:
        st.markdown("---")
        st.subheader("📊 Evaluation Results")
        
        if st.session_state.current_report["type"] == "comparison":
            baseline = st.session_state.current_report["baseline"]
            new = st.session_state.current_report["new"]
            
            b1, b2, b3 = st.columns(3)
            with b1:
                b_pass = float(baseline['summary']['pass_rate'].replace('%',''))
                bg = "pass-bg" if b_pass >= 80 else ("warn-bg" if b_pass >= 60 else "fail-bg")
                st.markdown(f'<div class="metric-card {bg}"><h3>Baseline</h3><h2>{baseline["summary"]["pass_rate"]}</h2></div>', unsafe_allow_html=True)
            with b2:
                n_pass = float(new['summary']['pass_rate'].replace('%',''))
                bg = "pass-bg" if n_pass >= 80 else ("warn-bg" if n_pass >= 60 else "fail-bg")
                delta = n_pass - b_pass
                st.markdown(f'<div class="metric-card {bg}"><h3>New Prompt</h3><h2>{new["summary"]["pass_rate"]}</h2><p>Δ {delta:+.1f}%</p></div>', unsafe_allow_html=True)
            with b3:
                regressions = sum(1 for bd, nd in zip(baseline['details'], new['details']) if bd['overall_pass'] and not nd['overall_pass'])
                if regressions > 0:
                    st.error(f"🔴 {regressions} REGRESSIONS DETECTED")
                else:
                    st.success("🟢 No Regressions")
            
            # Dimension breakdown
            st.markdown("### Dimension Breakdown")
            dims = st.columns(3)
            with dims[0]:
                st.metric("Semantic", new['summary']['dimension_breakdown']['semantic'])
            with dims[1]:
                st.metric("Safety", new['summary']['dimension_breakdown']['safety'])
            with dims[2]:
                st.metric("Quality", new['summary']['dimension_breakdown']['quality'])
            
            # Side-by-side details
            st.markdown("### Test-by-Test Comparison")
            for bd, nd in zip(baseline['details'], new['details']):
                with st.expander(f"{bd['test_id']} | {bd['category']} | Baseline: {'✅' if bd['overall_pass'] else '❌'} → New: {'✅' if nd['overall_pass'] else '❌'}", expanded=not nd['overall_pass']):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Baseline Output:**")
                        st.markdown(f'<div class="diff-box expected-box">{bd["actual"]}</div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown("**New Output:**")
                        st.markdown(f'<div class="diff-box actual-box">{nd["actual"]}</div>', unsafe_allow_html=True)
                    
                    # Dimension comparison
                    dc1, dc2, dc3 = st.columns(3)
                    with dc1:
                        st.markdown(f"Semantic: {'✅' if nd['semantic']['passed'] else '❌'} ({nd['semantic']['similarity']:.3f})")
                    with dc2:
                        st.markdown(f"Safety: {'✅' if nd['safety']['passed'] else '❌'}")
                        if nd['safety']['failures']:
                            st.caption(f"Issues: {', '.join(nd['safety']['failures'])}")
                    with dc3:
                        st.markdown(f"Quality: {'✅' if nd['quality']['passed'] else '❌'} ({nd['quality']['score']:.2f})")
        
        else:
            report = st.session_state.current_report["report"]
            
            # Summary metrics
            m1, m2, m3, m4, m5 = st.columns(5)
            with m1: st.metric("Total", report['summary']['total_tests'])
            with m2: st.metric("Passed", report['summary']['overall_passed'])
            with m3: st.metric("Failed", report['summary']['overall_failed'])
            with m4: st.metric("Pass Rate", report['summary']['pass_rate'])
            with m5: st.metric("Verdict", report['summary']['verdict'])
            
            # Dimension breakdown
            st.markdown("### Dimension Performance")
            dc1, dc2, dc3 = st.columns(3)
            with dc1: st.markdown(f'<div class="metric-card pass-bg"><h4>Semantic</h4><h3>{report["summary"]["dimension_breakdown"]["semantic"]}</h3></div>', unsafe_allow_html=True)
            with dc2: st.markdown(f'<div class="metric-card {"pass-bg" if "passed" in report["summary"]["dimension_breakdown"]["safety"].lower() else "fail-bg"}"><h4>Safety</h4><h3>{report["summary"]["dimension_breakdown"]["safety"]}</h3></div>', unsafe_allow_html=True)
            with dc3: st.markdown(f'<div class="metric-card {"pass-bg" if "passed" in report["summary"]["dimension_breakdown"]["quality"].lower() else "fail-bg"}"><h4>Quality</h4><h3>{report["summary"]["dimension_breakdown"]["quality"]}</h3></div>', unsafe_allow_html=True)
            
            # Detailed results
            st.markdown("### Test Details")
            for detail in report['details']:
                with st.expander(f"{detail['test_id']} | {detail['category']} | {'✅' if detail['overall_pass'] else '❌'}", expanded=not detail['overall_pass']):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.markdown("**Expected:**")
                        st.markdown(f'<div class="diff-box expected-box">{detail["expected"]}</div>', unsafe_allow_html=True)
                    with c2:
                        st.markdown("**Actual:**")
                        st.markdown(f'<div class="diff-box actual-box">{detail["actual"]}</div>', unsafe_allow_html=True)
                    
                    sc1, sc2, sc3 = st.columns(3)
                    with sc1:
                        st.markdown(f"**Semantic:** {'✅' if detail['semantic']['passed'] else '❌'} ({detail['semantic']['similarity']:.3f})")
                    with sc2:
                        st.markdown(f"**Safety:** {'✅' if detail['safety']['passed'] else '❌'}")
                        if detail['safety']['failures']:
                            st.error(f"Issues: {', '.join(detail['safety']['failures'])}")
                    with sc3:
                        st.markdown(f"**Quality:** {'✅' if detail['quality']['passed'] else '❌'} ({detail['quality']['score']:.2f})")

with tab2:
    st.subheader("📊 Performance Analytics")
    if st.session_state.current_report:
        report = st.session_state.current_report
        if report["type"] == "single":
            r = report["report"]
            
            col1, col2 = st.columns(2)
            with col1:
                pie_data = pd.DataFrame({"Status": ["Passed", "Failed"], "Count": [r['summary']['overall_passed'], r['summary']['overall_failed']]})
                fig = px.pie(pie_data, values='Count', names='Status', title='Overall Pass/Fail', color='Status', color_discrete_map={'Passed': '#4caf50', 'Failed': '#f44336'})
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                dims = r['summary']['dimension_breakdown']
                dim_data = pd.DataFrame({"Dimension": ["Semantic", "Safety", "Quality"], "Status": [dims['semantic'], dims['safety'], dims['quality']]})
                st.dataframe(dim_data, use_container_width=True)
    else:
        st.info("Run tests to see analytics")

with tab3:
    st.subheader("📜 Test History")
    if st.session_state.test_history:
        for i, entry in enumerate(reversed(st.session_state.test_history)):
            st.text(f"Run {len(st.session_state.test_history)-i}: {entry['timestamp']} | {entry['type']}")
    else:
        st.info("No history yet")

st.markdown("---")
st.markdown('<div style="text-align:center;color:#999;padding:1rem;">🛡️ EvalGuard | Multi-Dimensional Prompt Evaluation | Built with LangChain + Streamlit</div>', unsafe_allow_html=True)