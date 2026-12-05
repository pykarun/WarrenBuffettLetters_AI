import chromadb
import streamlit as st
from dotenv import load_dotenv

from evaluation_lab import EVALUATION_SCENARIOS, METRIC_GUIDE, evaluate_result
from rag import (
    DB_DIR,
    ROOT,
    api_key_configured,
    ask,
    collection_name,
    download_letters,
    ingest,
    source_files,
)

load_dotenv(ROOT / ".env")

st.set_page_config(page_title="Warren Buffett AI", page_icon="WB", layout="wide")


def get_status():
    source_names = [path.name for path in sorted([*(ROOT / "data").glob("*.html"), *(ROOT / "data").glob("*.pdf")])]
    try:
        files = source_files()
        collection = chromadb.PersistentClient(path=str(DB_DIR)).get_collection(
            name=collection_name(files), embedding_function=None
        )
        ready = collection.count() > 0
        return {"sources": source_names, "ready": ready, "chunks": collection.count()}
    except (ValueError, chromadb.errors.NotFoundError):
        return {"sources": source_names, "ready": False, "chunks": 0}


status = get_status()
key_ready = api_key_configured()

with st.sidebar:
    st.title("Project Console")
    st.write("**OpenAI API key**")
    if key_ready:
        st.success("Configured")
    else:
        st.error("Not configured")
        st.caption("Copy `.env.example` to `.env` and add your key there.")

    st.write("**Source letters**")
    if status["sources"]:
        st.write(f"{len(status['sources'])} source files available")
        st.caption(f"{status['sources'][0]} through {status['sources'][-1]}")
    else:
        st.write("Not downloaded")
    st.write("**Vector index**")
    st.write(f"Ready: {status['chunks']} chunks" if status["ready"] else "Build required")

    st.divider()
    if st.button("Download official letters", use_container_width=True):
        try:
            with st.spinner("Downloading letters..."):
                download_letters()
            st.success("Letters downloaded.")
            st.rerun()
        except Exception as error:
            st.error(str(error))

    if st.button("Build or refresh index", use_container_width=True):
        try:
            with st.spinner("Embedding and indexing letters. This can take a few minutes..."):
                ingest()
            st.success("Index ready.")
            st.rerun()
        except Exception as error:
            st.error(str(error))

    st.caption("Letter files and Chroma data stay local. OpenAI API calls may incur charges.")

st.title("Warren Buffett AI")
st.caption("RESPONSIBLE AI · GROUNDED IN BERKSHIRE HATHAWAY SHAREHOLDER LETTERS")
st.write("Ask a question, read the answer, and inspect the exact passages used to support it.")

ask_tab, evidence_tab, evaluation_tab, about_tab = st.tabs(
    ["Ask Buffett", "Evidence Explorer", "DeepEval Lab", "Project Notes"]
)

with ask_tab:
    examples = [
        "What is Buffett's view on risk?",
        "What does Buffett say about management quality?",
        "How does Berkshire evaluate businesses it owns?",
    ]
    columns = st.columns(3)
    for column, example in zip(columns, examples):
        if column.button(example, use_container_width=True):
            st.session_state["question"] = example

    with st.form("ask_form"):
        question = st.text_area("Your question", key="question", height=100)
        top_k = st.slider("Passages to retrieve", 2, 8, 4)
        submitted = st.form_submit_button("Ask the letters", use_container_width=True)

    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        elif not key_ready:
            st.error("Add OPENAI_API_KEY to your ignored `.env` file.")
        elif not status["ready"]:
            st.error("Download the letters and build the index from the Project Console.")
        else:
            try:
                with st.spinner("Retrieving source passages and writing a grounded answer..."):
                    answer, passages = ask(question.strip(), top_k=top_k)
                st.session_state["result"] = {
                    "question": question.strip(),
                    "answer": answer,
                    "passages": passages,
                }
                st.session_state.pop("evaluation", None)
            except Exception as error:
                st.error(f"Unable to answer: {error}")

    if "result" in st.session_state:
        result = st.session_state["result"]
        st.subheader("Grounded answer")
        st.markdown(result["answer"])
        st.caption("Verify citations against the original letters. This is not financial advice.")
        st.subheader("Supporting sources")
        for index, passage in enumerate(result["passages"], start=1):
            with st.expander(f"Source {index}: {passage['label']}"):
                st.write(passage["text"])
                st.caption(f"Cosine distance: {passage['distance']:.3f}")

with evidence_tab:
    if "result" not in st.session_state:
        st.info("Ask a question first to explore its retrieved evidence.")
    else:
        result = st.session_state["result"]
        for passage in result["passages"]:
            st.markdown(f"**{passage['label']}**")
            st.write(passage["text"])
            st.divider()

        if st.button("Run quick DeepEval check", type="primary"):
            try:
                with st.spinner("Scoring faithfulness and answer relevancy..."):
                    st.session_state["evaluation"] = evaluate_result(result, full=False)
            except Exception as error:
                st.error(f"Evaluation failed: {error}")

        for measurement in st.session_state.get("evaluation", []):
            st.metric(
                measurement["name"],
                f"{measurement['score']:.0%}",
                "PASS" if measurement["passed"] else "REVIEW",
            )
            st.progress(max(0.0, min(measurement["score"], 1.0)))
            st.caption(measurement["reason"])

with evaluation_tab:
    st.subheader("DeepEval Lab")
    st.write(
        "Use curated test questions to examine answer quality and retrieval quality separately. "
        "A high generation score can still hide a weak retriever, so the lab reports both layers."
    )

    st.markdown("### What each metric measures")
    guide_columns = st.columns(2)
    for index, metric in enumerate(METRIC_GUIDE):
        with guide_columns[index % 2]:
            with st.expander(metric["name"], expanded=index < 2):
                st.markdown(f"**Test question:** {metric['question']}")
                st.success(f"High score: {metric['high']}")
                st.warning(f"Low score: {metric['low']}")

    st.caption("For every metric, scores range from 0 to 1 and the configured pass threshold is 0.70.")
    st.markdown("### Curated evaluation scenarios")
    scenario_names = [scenario["name"] for scenario in EVALUATION_SCENARIOS]
    selected_name = st.selectbox("Choose a scenario", scenario_names)
    scenario = next(item for item in EVALUATION_SCENARIOS if item["name"] == selected_name)

    st.markdown(f"**Question:** {scenario['question']}")
    st.markdown(f"**Why this is useful:** {scenario['checks']}")
    with st.expander("Reference outcome used by contextual precision and recall"):
        st.write(scenario["expected_output"])

    st.warning(
        "A full run makes one answer call, one question-embedding call, and five DeepEval judge calls. "
        "This costs more than a normal question, so use it for selected tests rather than every interaction."
    )
    top_k = st.slider("Passages retrieved for this test", 4, 10, 6, key="lab_top_k")

    if st.button("Run full five-metric evaluation", type="primary", use_container_width=True):
        if not key_ready:
            st.error("Replace the placeholder OPENAI_API_KEY in `.env` before running DeepEval.")
        elif not status["ready"]:
            st.error("Build the vector index before running the evaluation lab.")
        else:
            try:
                with st.spinner("Generating a grounded answer and evaluating retrieval plus response quality..."):
                    answer, passages = ask(scenario["question"], top_k=top_k)
                    lab_result = {
                        "scenario": scenario["name"],
                        "question": scenario["question"],
                        "expected_output": scenario["expected_output"],
                        "answer": answer,
                        "passages": passages,
                    }
                    lab_result["measurements"] = evaluate_result(lab_result, full=True)
                    st.session_state["lab_result"] = lab_result
            except Exception as error:
                st.error(f"Evaluation failed: {error}")

    if "lab_result" in st.session_state:
        lab_result = st.session_state["lab_result"]
        st.markdown("### Scenario result")
        st.caption(f"Scenario: {lab_result['scenario']}")
        st.markdown(f"**Question:** {lab_result['question']}")
        st.markdown("#### Grounded answer")
        st.markdown(lab_result["answer"])

        st.markdown("#### Metric scorecard")
        score_columns = st.columns(5)
        for column, measurement in zip(score_columns, lab_result["measurements"]):
            column.metric(
                measurement["name"].replace("Metric", ""),
                f"{measurement['score']:.0%}",
                "PASS" if measurement["passed"] else "REVIEW",
            )
        for measurement in lab_result["measurements"]:
            icon = "✅" if measurement["passed"] else "⚠️"
            st.markdown(f"**{icon} {measurement['name']}: {measurement['score']:.0%}**")
            st.progress(max(0.0, min(measurement["score"], 1.0)))
            st.caption(measurement["reason"])

        st.markdown("#### Retrieved evidence used by the test")
        for index, passage in enumerate(lab_result["passages"], start=1):
            with st.expander(f"Source {index}: {passage['label']}"):
                st.write(passage["text"])
                st.caption(f"Cosine distance: {passage['distance']:.3f}")

        with st.expander("How to interpret failures"):
            st.markdown("- Low **Contextual Precision**: improve reranking, metadata filters, or chunk boundaries.")
            st.markdown("- Low **Contextual Recall**: retrieve more passages or improve chunking/query expansion.")
            st.markdown("- Low **Faithfulness** or **Hallucination**: tighten the answer prompt or require evidence for each claim.")
            st.markdown("- Low **Answer Relevancy**: improve refusal behavior or make the response more directly answer the question.")

with about_tab:
    st.subheader("Responsible AI learning project")
    st.markdown("- Answers use only retrieved shareholder-letter passages.")
    st.markdown("- Every answer exposes source text, filename, and page or document reference.")
    st.markdown("- DeepEval measures faithfulness and answer relevancy.")
    st.markdown("- No agent, MCP, news, live stock data, or web search is used in this POC.")
    st.warning("AI output is educational and may be incomplete or inaccurate. It is not investment advice.")
