"""
Hiring Assistant Multi-Agent Mini Project
=========================================
Agent 1  SCREENING   -> reads a resume for a chosen role, returns a structured evaluation
                        (match score, skills found, gaps, recommendation, tone)
Agent 2  NEXT-STEP   -> uses tools (job requirements, interview slots, feedback guidelines)
                        to decide the concrete next step for the candidate
Human    REVIEW      -> the recruiter edits the decision / next step / tone before sending
Agent 3  EMAIL       -> writes the email and sends it with send_email
                        (this is YOUR original email agent code, unchanged)

Run:  python -m streamlit run app.py
"""
import os
import re
import smtplib
from dataclasses import dataclass
from datetime import date, timedelta
from email.message import EmailMessage
from typing import List, Literal

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

load_dotenv()

EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

# =====================================================================
# SHARED LLM  (the email agent below uses exactly this `llm`)
# =====================================================================
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

# =====================================================================
# AGENT 3 : EMAIL AGENT  (your original code, kept as-is)
# =====================================================================
@dataclass
class Context:
    """Passed in from the frontend on each click. The model never sees or controls it."""
    recipient_email: str


@tool
def send_email(subject: str, body: str, runtime: ToolRuntime[Context]) -> str:
    """Send the email to the customer at the address entered in the app. Provide a short subject and the full plain-text body."""
    to = runtime.context.recipient_email                    
       # comes from the text box, NOT from the model
    if not EMAIL_RE.fullmatch(to or ""):
        return "Email NOT sent: the customer email address is not valid."
    try:
        host, port = os.getenv("SMTP_HOST", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", "587"))
        user, password = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
        if not user or not password:
            raise RuntimeError("SMTP_USER / SMTP_PASSWORD are missing in the .env file.")
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = os.getenv("EMAIL_FROM", user), to, subject
        msg.set_content(body)
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=20) as s:
                s.login(user, password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as s:
                s.starttls() #this method helps us to start titles
                s.login(user, password)
                s.send_message(msg)
    except Exception as e:                                     # report what really happened
        return f"Email NOT sent: {type(e).__name__}: {e}"
    return f"Email sent to {to}."


agent = create_agent(
    model=llm,
    tools=[send_email],
    system_prompt=(
        "You are a recruitment coordinator for abc.pvtltd. You will receive instructions for a reply to a job candidate. "
        "Write the email exactly as instructed, then send it ONCE by calling send_email with a short subject and the "
        "full plain-text body. The candidate's address is supplied by the app; never ask for it. "
        "After the tool returns, say in one sentence whether the email was sent."
    ),
    context_schema=Context,
)

template = (
    "Write a recruitment email with these details.\n"
    "Candidate name: {candidate_name}\n"
    "Role applied for: {role}\n"
    "Application status: {status}\n"
    "Next step to communicate: {next_step}\n"
    "Tone: {tone}\n"
    "Open with a greeting by name, thank them for applying, clearly explain the status and next step, "
    "and sign off as 'abc.pvtltd Recruitment Team'."
)

# =====================================================================
# MOCK JOB DATA (replace with your ATS / database later)
# =====================================================================
JOBS = {
    "Python Developer": {
        "required": ["python", "sql", "git", "rest api"],
        "nice_to_have": ["docker", "aws", "fastapi", "langchain"],
        "min_experience_years": 2,
        "interviewers": "Manogna (Tech Lead)",
    },
    "Data Analyst": {
        "required": ["sql", "excel", "python", "data visualization"],
        "nice_to_have": ["power bi", "tableau", "statistics"],
        "min_experience_years": 1,
        "interviewers": "Meena (Analytics Manager)",
    },
    "UI/UX Designer": {
        "required": ["figma", "wireframing", "user research", "prototyping"],
        "nice_to_have": ["design systems", "html/css", "accessibility"],
        "min_experience_years": 2,
        "interviewers": "Karthik (Design Head)",
    },
    
}

# =====================================================================
# AGENT 1 : SCREENING AGENT  (structured output, no tools)
# =====================================================================
class Screening(BaseModel):
    candidate_summary: str = Field(description="One-sentence summary of the candidate")
    years_experience: float = Field(description="Total relevant years of experience, 0 if fresher")
    skills_found: List[str] = Field(description="Skills from the resume relevant to the role")
    gaps: List[str] = Field(description="Required skills or experience the candidate is missing")
    match_score: int = Field(description="Fit for the role from 0 to 100")
    recommendation: Literal["shortlist", "hold", "reject"]
    tone: str = Field(description="Best tone for the email, 1-3 words, e.g. 'warm and encouraging'")


screening_agent = llm.with_structured_output(Screening)

SCREENING_PROMPT = (
    "You are a fair, careful resume screening agent. Evaluate the resume against the role below. "
    "Score only on evidence in the resume. Recommend 'shortlist' for score >= 70, 'hold' for 50-69, "
    "'reject' below 50. Do not consider name, gender, age, or nationality.\n\n"
    "Role: {role}\nRequired skills: {required}\nNice to have: {nice}\nMinimum experience: {exp} years\n\n"
    "Resume:\n{resume}"
)

# =====================================================================
# AGENT 2 : NEXT-STEP AGENT  (tool-using)
# =====================================================================
@tool
def get_job_requirements(role: str) -> str:
    """Get required skills, nice-to-have skills and minimum experience for a role."""
    j = JOBS.get(role)
    return str(j) if j else f"No job found for role '{role}'."


@tool
def get_interview_slots(role: str) -> str:
    """Get the next available interview slots and the interviewer for a role."""
    j = JOBS.get(role)
    if not j:
        return f"No job found for role '{role}'."
    d, slots = date.today(), []
    while len(slots) < 3:
        d += timedelta(days=1)
        if d.weekday() < 5:                                    # weekdays only
            slots.append(d.strftime("%A, %d %B %Y") + " at 11:00 AM IST")
    return f"Interviewer: {j['interviewers']}. Slots: " + "; ".join(slots) + ". Format: 45-minute video call."


@tool
def get_feedback_guidelines(recommendation: str) -> str:
    """Get company guidelines for communicating a decision: shortlist, hold, or reject."""
    return {
        "shortlist": "Congratulate the candidate, offer the interview slots, and say what to prepare.",
        "hold": "Say the profile is under review, give a 7-10 day timeline, and invite them to share extra work samples.",
        "reject": "Be kind and respectful, give 1-2 constructive pointers, never be harsh, "
                  "and say their profile stays in the talent pool for 6 months.",
    }.get(recommendation, "Be respectful and clear.")


next_step_agent = create_agent(
    model=llm,
    tools=[get_job_requirements, get_interview_slots, get_feedback_guidelines],
    system_prompt=(
        "You are a hiring coordinator for abc.pvtltd. Given a screening result, use the tools to fetch the role "
        "requirements, interview slots (only for shortlisted candidates) and the communication guidelines. "
        "Then reply with ONLY the next step to tell the candidate: 2-3 plain sentences with concrete details. "
        "Never invent slots, names or policies, and never mention the numeric score."
    ),
)

# =====================================================================
# FRONTEND
# =====================================================================
st.set_page_config(page_title="Hiring Multi-Agent", page_icon="🧑‍💼")
st.title("Hiring assistant multi-agent responder")
st.caption("Screening agent -> Next-step agent -> (recruiter reviews) -> Email agent")

candidate_name = st.text_input("candidate_name", value="Priya")
candidate_email = st.text_input("candidate_email", value="priya@example.com")
role = st.selectbox("role", list(JOBS.keys()))
resume = st.text_area(
    "resume_text",
    value=(
        "Priya S. - Python developer, 3 years experience at a fintech startup. Built REST APIs with FastAPI, "
        "wrote complex SQL queries on PostgreSQL, used Git daily, deployed services using Docker on AWS. "
        "Recently built an LLM chatbot with LangChain. B.Tech in Computer Science."
    ),
    height=160,
)

# ---------- Step 1: screening + next step ----------
if st.button("1. Analyze with agents"):
    if not resume.strip():
        st.error("Paste the candidate's resume text.")
        st.stop()
    job = JOBS[role]
    with st.spinner("Screening agent is reading the resume..."):
        try:
            screening = screening_agent.invoke(SCREENING_PROMPT.format(
                role=role, required=", ".join(job["required"]), nice=", ".join(job["nice_to_have"]),
                exp=job["min_experience_years"], resume=resume))
        except Exception as e:
            st.error(f"Screening agent failed: {e}")
            st.stop()
    with st.spinner("Next-step agent is checking requirements, slots and guidelines..."):
        try:
            res = next_step_agent.invoke({"messages": [{"role": "user", "content": (
                f"Role: {role}\nRecommendation: {screening.recommendation}\n"
                f"Skills found: {', '.join(screening.skills_found)}\n"
                f"Gaps: {', '.join(screening.gaps) or 'none'}\n"
                f"Summary: {screening.candidate_summary}"
            )}]})
        except Exception as e:
            st.error(f"Next-step agent failed: {e}")
            st.stop()
    st.session_state["screening"] = screening
    st.session_state["next_step"] = res["messages"][-1].content
    st.session_state["tools_used"] = [c["name"] for m in res["messages"] if m.type == "ai" for c in m.tool_calls]

# ---------- Step 2: human review + email agent ----------
if "screening" in st.session_state:
    s = st.session_state["screening"]
    st.subheader("Agent 1: Screening")
    c1, c2, c3 = st.columns(3)
    c1.metric("Match score", f"{s.match_score}/100")
    c2.metric("Experience", f"{s.years_experience:g} yrs")
    c3.metric("Recommendation", s.recommendation)
    st.write(f"**Summary:** {s.candidate_summary}")
    st.write(f"**Skills found:** {', '.join(s.skills_found) or 'none'}")
    st.write(f"**Gaps:** {', '.join(s.gaps) or 'none'}")

    st.subheader("Agent 2: Next step")
    st.caption("Tools used: " + (", ".join(st.session_state["tools_used"]) or "none"))
    st.info("Human review: you make the final call. Change the status, next step or tone below before sending.")
    status = st.selectbox("status", ["shortlisted for interview", "on hold, under review", "not moving forward"],
                          index=["shortlist", "hold", "reject"].index(s.recommendation))
    next_step = st.text_area("next_step (edit if needed)", value=st.session_state["next_step"], height=110)
    tone = st.text_input("tone", value=s.tone)

    if st.button("2. Send Email"):
        if not EMAIL_RE.fullmatch(candidate_email.strip()):
            st.error("Enter a valid candidate email address.")
            st.stop()
        prompt = template.format(candidate_name=candidate_name, role=role,
                                 status=status, next_step=next_step, tone=tone)
        with st.spinner("Writing and sending..."):
            try:
                result = agent.invoke({"messages": [{"role": "user", "content": prompt}]},
                                      context=Context(recipient_email=candidate_email.strip()))
            except Exception as e:                                 # e.g. missing GROQ_API_KEY
                st.error(f"Something went wrong: {e}")
                st.stop()

        # what the agent actually did: the email it wrote + what the tool returned
        sent_calls = [c for m in result["messages"] if m.type == "ai" for c in m.tool_calls if c["name"] == "send_email"]
        tool_results = [m.content for m in result["messages"] if m.type == "tool"]
        st.subheader("Agent 3: Email")
        if not sent_calls:
            st.warning("The agent did not send an email.")
            st.write(result["messages"][-1].content)
        else:
            status_msg = tool_results[-1] if tool_results else "Email NOT sent: no result from the email tool."
            (st.success if status_msg.startswith("Email sent") else st.error)(status_msg)
            st.subheader(sent_calls[-1]["args"].get("subject", ""))
            st.text(sent_calls[-1]["args"].get("body", ""))