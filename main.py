from __future__ import annotations

import streamlit as st

from utils.insert_resume_sql import get_user_record
from utils.resume_uploader import upload_resume_and_save_url
from utils.pinecone_retrieval import search_candidates

st.set_page_config(page_title="HireFlow", page_icon="📄", layout="wide")


def render_login_section() -> None:
    st.subheader("Login")
    user_type = st.radio(
        "Select role:",
        options=["Candidate", "Recruiter"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if user_type == "Candidate":
        user_email_input = st.text_input(
            "Candidate Email", value=st.session_state.get("user_email", "")
        )
        if st.button("Continue as Candidate", use_container_width=True):
            if user_email_input.strip():
                st.session_state["user_email"] = user_email_input.strip()
                st.session_state["user_type"] = "candidate"
                st.success(f"Logged in as candidate: {st.session_state['user_email']}")
                st.rerun()
            else:
                st.error("Enter a valid email.")
    else:
        recruiter_email = st.text_input(
            "Recruiter Email", value=st.session_state.get("recruiter_email", "")
        )
        if st.button("Continue as Recruiter", use_container_width=True):
            if recruiter_email.strip():
                st.session_state["recruiter_email"] = recruiter_email.strip()
                st.session_state["user_type"] = "recruiter"
                st.success(
                    f"Logged in as recruiter: {st.session_state['recruiter_email']}"
                )
                st.rerun()
            else:
                st.error("Enter a valid email.")


def render_upload_section() -> None:
    user_email = st.session_state.get("user_email")
    if not user_email:
        st.info("Log in first to upload a resume.")
        return

    st.subheader("Upload Resume")
    st.write(f"Current candidate: `{user_email}`")

    existing_record = get_user_record(user_email)
    if existing_record:
        st.caption(f"Existing resume URL: {existing_record[1]}")

    uploaded_file = st.file_uploader(
        "Choose a resume",
        type=["pdf", "doc", "docx"],
    )

    if st.button("Upload Resume", use_container_width=True):
        if uploaded_file is None:
            st.error("Choose a file before uploading.")
            return

        with st.spinner("Processing resume (uploading, extracting, and indexing)..."):
            try:
                public_url = upload_resume_and_save_url(
                    user_id=user_email,
                    resume_file=uploaded_file,
                    file_name=uploaded_file.name,
                )
                st.success("Resume uploaded and indexed successfully!")
                st.write(f"**Resume URL:** {public_url}")
            except Exception as e:
                st.error(f"Error uploading resume: {str(e)}")


def render_recruiter_search() -> None:
    recruiter_email = st.session_state.get("recruiter_email")
    if not recruiter_email:
        st.info("Log in first to search candidates.")
        return

    st.subheader("Candidate Search")
    st.write(f"Logged in as: `{recruiter_email}`")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.write("**Search Query**")
        search_query = st.text_area(
            "Enter search query or job description",
            placeholder="e.g., Python backend developer with FastAPI and AWS experience",
            height=150,
            label_visibility="collapsed",
        )

    with col2:
        st.write("**Job Description (Optional)**")
        job_description = st.text_area(
            "Paste full job description for better matching",
            placeholder="Paste the complete job description here...",
            height=150,
            label_visibility="collapsed",
        )

    if st.button("Search Candidates", use_container_width=True):
        if not search_query.strip():
            st.error("Enter a search query.")
            return

        with st.spinner("Searching for matching candidates..."):
            try:
                candidates = search_candidates(
                    query=search_query,
                    job_description=(
                        job_description if job_description.strip() else None
                    ),
                    top_k=5,
                )

                if not candidates:
                    st.info(
                        "No matching candidates found. Try adjusting your search criteria."
                    )
                    return

                st.success(f"Found {len(candidates)} matching candidate(s)")
                st.divider()

                for idx, candidate in enumerate(candidates, 1):
                    with st.container(border=True):
                        col1, col2, col3 = st.columns([2, 1, 1])

                        with col1:
                            st.markdown(f"### {idx}. {candidate.name}")
                            st.write(f"📧 **Email:** {candidate.email}")
                            if candidate.phone:
                                st.write(f"📱 **Phone:** {candidate.phone}")

                        with col2:
                            st.metric(
                                "Relevance Score", f"{candidate.similarity_score:.2%}"
                            )

                        with col3:
                            if candidate.resume_url:
                                st.markdown(
                                    f"[📄 View Resume]({candidate.resume_url})",
                                    unsafe_allow_html=False,
                                )

                        if candidate.summary:
                            st.write("**Summary:**")
                            st.write(candidate.summary)

            except Exception as e:
                st.error(f"Error searching candidates: {str(e)}")


def render_logout() -> None:
    if st.button("Logout", use_container_width=True):
        st.session_state.clear()
        st.success("Logged out successfully!")
        st.rerun()


def main() -> None:
    user_type = st.session_state.get("user_type")

    if not user_type:
        st.title("🎯 HireFlow")
        st.divider()
        render_login_section()
    elif user_type == "candidate":
        st.title("🎯 HireFlow - Candidate Portal")

        col1, col2 = st.columns([5, 1])
        with col1:
            st.write("")
        with col2:
            render_logout()

        st.divider()
        render_upload_section()
    elif user_type == "recruiter":
        st.title("🎯 HireFlow - Recruiter Portal")

        col1, col2 = st.columns([5, 1])
        with col1:
            st.write("")
        with col2:
            render_logout()

        st.divider()
        render_recruiter_search()


if __name__ == "__main__":
    main()
