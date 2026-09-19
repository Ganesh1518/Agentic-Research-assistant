import streamlit as st

from config.settings import get_settings
from src.llm import describe_gemini_error
from src.observability import logger
from src.orchestrator import ResearchOrchestrator
from src.security import SecurityGateway

st.set_page_config(
    page_title="Agentic Research Assistant",
    layout="wide",
)


@st.cache_resource
def get_security():
    settings = get_settings()
    return SecurityGateway(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )


@st.cache_resource
def get_orchestrator():
    return ResearchOrchestrator()


st.title("🔬 Agentic Research Assistant")

if not get_settings().gemini_api_key:
    st.error(
        "GEMINI_API_KEY is not set. Copy .env.example "
        "to .env and add your key."
    )
    st.stop()

security = get_security()

with st.spinner("Loading models and indexing local papers..."):
    orchestrator = get_orchestrator()


question = st.chat_input(
    "Ask a research question..."
)


if question:

    decision = security.check_prompt_injection(
        question
    )

    if not decision.allowed:
        st.error(
            "Request blocked by security policy: "
            f"{decision.reason}"
        )
        st.stop()

    clean_question = security.scrub_pii(
        question
    )

    try:
        with st.spinner(
            "Planning and researching..."
        ):
            result = orchestrator.run(
                clean_question
            )
    except Exception as exc:
        logger.exception("Research pipeline failed")
        st.error(
            "The research pipeline failed. "
            f"{describe_gemini_error(exc)}"
        )
        st.stop()

    st.markdown(result["answer"])

    st.caption(
        f"Confidence: {result['confidence']:.2f}"
    )

    if result["limitations"]:

        st.subheader("Limitations")

        for limitation in result["limitations"]:
            st.markdown(f"- {limitation}")

    if result["sources"]:

        st.subheader("Sources")

        for source in result["sources"]:
            st.markdown(
                f"- {source}"
            )

    with st.expander(
        "Research plan"
    ):
        st.json(
            result["research_plan"]
        )
