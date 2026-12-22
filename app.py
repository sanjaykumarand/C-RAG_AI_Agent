import streamlit as st, pandas as pd, json
from rag import app, naive

st.title("Self-Correcting Agentic RAG")
st.markdown("C-RAG Trained & built by [SanjayKumaran](https://sanjaykumaran.vercel.app/)")
chat, dash = st.tabs(["Ask", "Evaluation"])

with chat:
    with st.form("ask"):
        q = st.text_input("Your question")
        go = st.form_submit_button("Ask")
    if go and q.lower().strip(" !.") in ["hi", "hello", "hey"]:
        st.write("Hello! Ask me a question about your notes.")
    elif go and q:
        with st.spinner("Thinking..."):
            a, n = app.invoke({"question": q}), naive(q)
        for col, title, r in zip(st.columns(2), ["Agentic RAG", "Naive RAG"], [a, n]):
            col.subheader(title)
            col.write(r["answer"])
            with col.expander("Sources used"):
                st.write(r["context"])

with dash:
    try:
        scores = pd.read_csv("scores.csv").set_index("pipeline")
        st.dataframe(scores)
        st.bar_chart(scores.T, stack=False)
        st.dataframe(pd.DataFrame(json.load(open("results.json")))[["pipeline", "type", "user_input", "response"]])
    except FileNotFoundError:
        st.info("Run evaluate.py first.")