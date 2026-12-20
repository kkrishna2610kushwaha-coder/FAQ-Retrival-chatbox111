import streamlit as st
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="FAQ Retrieval Chatbot",
    page_icon="🤖",
    layout="wide"
)


# -----------------------------------
# ORIGINAL FAQ DATASET (20 FAQs)
# -----------------------------------

faq_data = [
    {
        "question": "What is artificial intelligence?",
        "answer": "Artificial Intelligence is a technology that enables machines to perform tasks that normally require human intelligence."
    },
    {
        "question": "What is machine learning?",
        "answer": "Machine Learning is a branch of AI that allows computers to learn patterns from data and make predictions."
    },
    {
        "question": "How do computers learn from examples?",
        "answer": "Computers learn from examples using machine learning algorithms that identify patterns in training data."
    },
    {
        "question": "What is deep learning?",
        "answer": "Deep Learning is a subset of machine learning that uses multi-layered neural networks."
    },
    {
        "question": "What is natural language processing?",
        "answer": "Natural Language Processing enables computers to understand and process human language."
    },
    {
        "question": "What is Python programming?",
        "answer": "Python is a high-level programming language known for its simple syntax and versatility."
    },
    {
        "question": "What is a programming language?",
        "answer": "A programming language is used to provide instructions that computers can execute."
    },
    {
        "question": "What is a database?",
        "answer": "A database is an organized collection of information that can be stored and accessed electronically."
    },
    {
        "question": "What is cloud computing?",
        "answer": "Cloud computing provides computing resources such as storage and servers over the internet."
    },
    {
        "question": "What is data science?",
        "answer": "Data Science combines statistics, programming, and domain knowledge to extract useful insights from data."
    },
    {
        "question": "What is a neural network?",
        "answer": "A neural network is a computing model inspired by the structure of the human brain."
    },
    {
        "question": "What is supervised learning?",
        "answer": "Supervised learning trains a model using labelled data containing inputs and correct outputs."
    },
    {
        "question": "What is unsupervised learning?",
        "answer": "Unsupervised learning identifies hidden patterns in data without predefined labels."
    },
    {
        "question": "What is a chatbot?",
        "answer": "A chatbot is a software application that communicates with users through text or voice."
    },
    {
        "question": "What is computer vision?",
        "answer": "Computer vision enables computers to interpret and understand images and videos."
    },
    {
        "question": "What is an algorithm?",
        "answer": "An algorithm is a sequence of instructions used to solve a particular problem."
    },
    {
        "question": "What is big data?",
        "answer": "Big Data refers to extremely large and complex datasets that require specialized processing."
    },
    {
        "question": "What is cybersecurity?",
        "answer": "Cybersecurity protects computers, networks, and information from digital threats."
    },
    {
        "question": "What is the internet?",
        "answer": "The internet is a global network connecting computers and devices."
    },
    {
        "question": "What is a search engine?",
        "answer": "A search engine helps users find information on the internet."
    }
]


# -----------------------------------
# TEXT PREPROCESSING
# -----------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# -----------------------------------
# BUILD CHATBOT MODEL
# -----------------------------------

@st.cache_resource
def build_model():

    questions = [
        clean_text(item["question"])
        for item in faq_data
    ]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    question_vectors = vectorizer.fit_transform(questions)

    return vectorizer, question_vectors


vectorizer, question_vectors = build_model()


# -----------------------------------
# FIND ANSWER
# -----------------------------------

THRESHOLD = 0.25


def get_answer(user_question):

    cleaned_question = clean_text(user_question)

    user_vector = vectorizer.transform(
        [cleaned_question]
    )

    similarities = cosine_similarity(
        user_vector,
        question_vectors
    )[0]

    best_match_index = similarities.argmax()

    best_score = similarities[best_match_index]

    top_indices = similarities.argsort()[::-1][:5]

    if best_score < THRESHOLD:

        return (
            "Sorry, I could not find a suitable answer. "
            "Please try asking another question."
        ), best_score, top_indices, similarities

    answer = faq_data[best_match_index]["answer"]

    return answer, best_score, top_indices, similarities


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("🤖 FAQ Chatbot")

    st.write(
        "An NLP-based FAQ Retrieval Chatbot "
        "using TF-IDF and Cosine Similarity."
    )

    st.divider()

    st.subheader("Project Information")

    st.write("**Technology:** Python")

    st.write("**NLP:** TF-IDF")

    st.write("**Similarity:** Cosine Similarity")

    st.write("**Interface:** Streamlit")

    st.write(f"**Total FAQs:** {len(faq_data)}")

    if st.button("🗑️ Clear Chat", use_container_width=True):

        st.session_state.messages = []

        st.rerun()


# -----------------------------------
# MAIN INTERFACE
# -----------------------------------

st.title("🤖 FAQ Retrieval Chatbot")

st.caption(
    "Ask your questions and get answers using "
    "Natural Language Processing."
)

st.divider()


# -----------------------------------
# CHAT HISTORY
# -----------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# -----------------------------------
# CHAT INPUT
# -----------------------------------

user_question = st.chat_input(
    "Type your question here..."
)


if user_question:

    with st.chat_message("user"):

        st.markdown(user_question)

    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    answer, score, top_indices, similarities = get_answer(
        user_question
    )

    with st.chat_message("assistant"):

        st.markdown(answer)

        st.caption(
            f"Matching confidence: {score:.2%}"
        )

        with st.expander("View Top 5 Matching FAQs"):

            results = []

            for index in top_indices:

                results.append({
                    "Question": faq_data[index]["question"],
                    "Similarity Score": round(
                        float(similarities[index]), 3
                    )
                })

            results_df = pd.DataFrame(results)

            st.dataframe(
                results_df,
                use_container_width=True,
                hide_index=True
            )

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })


# -----------------------------------
# FOOTER
# -----------------------------------

st.divider()

st.caption(
    "FAQ Retrieval Chatbot | Powered by Python, "
    "NLP, TF-IDF and Streamlit"
)