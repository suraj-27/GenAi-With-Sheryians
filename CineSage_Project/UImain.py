import streamlit as st
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel
from typing import List, Optional
from langchain_core.output_parsers import PydanticOutputParser
from langchain_mistralai import ChatMistralAI

# ----------------------------
# Configuration
# ----------------------------
load_dotenv()

st.set_page_config(
    page_title="CineSage",
    page_icon="🎬",
    layout="wide"
)

# ----------------------------
# Custom CSS
# ----------------------------
st.markdown("""
<style>
.main-header{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#E50914;
}
.sub-header{
    text-align:center;
    color:gray;
    margin-bottom:25px;
}
.result-card{
    padding:20px;
    border-radius:12px;
    border:1px solid #ddd;
    margin-top:20px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------
# Header
# ----------------------------
st.markdown(
    '<div class="main-header">🎬 CineSage</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-header">AI-Powered Movie Information Extraction Assistant</div>',
    unsafe_allow_html=True
)

# ----------------------------
# LLM Setup
# ----------------------------
model = ChatMistralAI(model="mistral-small-2506")

class Movie(BaseModel):
    title: str
    release_year: Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str

parser = PydanticOutputParser(pydantic_object=Movie)

prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
Extract movie information from the paragraph.

{format_instructions}
"""
    ),
    (
        "human",
        "{paragraph}"
    )
])

# ----------------------------
# Input Section
# ----------------------------
paragraph = st.text_area(
    "Enter Movie Description",
    height=250,
    placeholder="Paste movie description here..."
)

# ----------------------------
# Extract Button
# ----------------------------
if st.button("Extract Movie Details", use_container_width=True):

    if not paragraph.strip():
        st.warning("Please enter a movie description.")
    else:
        with st.spinner("Analyzing movie information..."):

            final_prompt = prompt.invoke(
                {
                    "paragraph": paragraph,
                    "format_instructions": parser.get_format_instructions()
                }
            )

            response = model.invoke(final_prompt)

            movie_data = parser.parse(response.content)

        st.success("Movie information extracted successfully!")

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.subheader("Movie Details")

        st.write("**Title:**", movie_data.title)
        st.write("**Release Year:**", movie_data.release_year)
        st.write("**Genre:**", ", ".join(movie_data.genre))
        st.write("**Director:**", movie_data.director)
        st.write("**Rating:**", movie_data.rating)

        st.write("**Cast:**")
        for actor in movie_data.cast:
            st.write(f"• {actor}")

        st.write("**Summary:**")
        st.write(movie_data.summary)

        st.markdown('</div>', unsafe_allow_html=True)