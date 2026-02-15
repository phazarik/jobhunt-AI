import streamlit as st
from datetime import datetime
from groq import Groq
from utility import fetch_groq_models, fetch_jobs, extract_text, parse_deadline, groq_process
from prompt import GROQ_PROMPT

# ---------------------------- Page config ----------------------------
st.set_page_config(page_title="INSPIRE Job Hunt", layout="wide")

# ---------------------------- Load CSS ----------------------------
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------------------- Session state ----------------------------
if "groq_ok" not in st.session_state:
    st.session_state.groq_ok = False

# ---------------------------- Layout wrapper ----------------------------
st.markdown('<div class="page-wrapper">', unsafe_allow_html=True)
_, main_col, _ = st.columns([1, 2.5, 1])

with main_col:
    st.markdown('<div class="main-col">', unsafe_allow_html=True)

    # --- Header ---
    st.markdown("## AI powered PostDoc Job Search (INSPIRE-HEP)")
    st.markdown("""
    This app searches open postdoctoral positions on INSPIRE-HEP and uses
    Groq-hosted LLMs to evaluate relevance based on your research interests.
    This is currently designed to look for PostDoc posisions only.
    
    - Before using, get a Groq API key from https://console.groq.com/keys and paste it below.
    - Write down your research interests to filter the open jobs.
    """)

    # --- Inputs ---
    # API key and field dropdown on the same line
    c1, c2, _ = st.columns([3, 1, 2])
    with c1: GROQ_API_KEY      = st.text_input("Groq API Key", type="password")
    with c2: field_of_interest = st.selectbox("Field", ["hep-ex", "hep-th", "hep-ph", "astro-ph", "gr-qc"])

    c11, _ = st.columns([4, 2])
    with c11:
        user_query = st.text_area("Research interests",
                                  value="CMS, LHC data analysis, experimental HEP", height=70)

    # OK / RESET button 
    if st.session_state.groq_ok:
        if st.button("RESET"):
            st.session_state.groq_ok = False
            st.rerun()
    else:
        if st.button("OK"):
            st.session_state.groq_ok = True

    # --- Container for dynamic content ---
    content_box = st.container()
    with content_box:

        if not st.session_state.groq_ok or not GROQ_API_KEY:
            st.markdown("Set your Groq API key.")
            st.markdown("Press OK to continue.")

        else:
            # --- Run button ---
            st.markdown("<div class='pretty'>", unsafe_allow_html=True)
            run = st.button("Fetch & Analyze Jobs")
            st.markdown("</div>", unsafe_allow_html=True)

            backend_box = st.empty()
            
            WORKING_MODEL = None

            if run:
                with st.spinner("Fetching models and analyzing jobs..."):
                    backend_log = []
                    results_box = st.container()

                    def update_backend():
                        backend_box.markdown(
                            "<div class='backend-box'>" + "<br>".join(backend_log) + "</div>",
                            unsafe_allow_html=True
                        )

                    backend_log.append("Starting job processing")
                    update_backend()

                    INSPIRE_API = (
                        "https://inspirehep.net/api/jobs"
                        f"?sort=mostrecent&size=200&page=1&status=open&field_of_interest={field_of_interest}&rank=POSTDOC"
                    )

                    models = fetch_groq_models(GROQ_API_KEY, backend_log)
                    jobs = fetch_jobs(INSPIRE_API, backend_log)
                    update_backend()

                    collected = []
                    for job in jobs:
                        if len(collected) >= 5: break
                        title, institute, desc, url = extract_text(job)
                        if not desc: continue
                        try:
                            r, WORKING_MODEL = groq_process(
                                client=Groq(api_key=GROQ_API_KEY),
                                title=title,
                                institute=institute,
                                description=desc,
                                user_query=user_query,
                                models=models,
                                log=backend_log,
                                working_model=WORKING_MODEL
                            )
                        except Exception:
                            update_backend()
                            continue
                        if r.get("match"):
                            collected.append((r, title, institute, url))
                        update_backend()

                    collected.sort(key=lambda x: parse_deadline(x[0].get("deadline")))

                    # Display results
                    with results_box:
                        for r, title, institute, url in collected:
                            st.markdown("<div class='job-divider'></div>", unsafe_allow_html=True) ## hline
                            st.markdown("`" + ", ".join(r["categories"]) + "`") ## categories
                            st.markdown(f"<div class='big-title'>{title}</div>", unsafe_allow_html=True) ## title
                            st.markdown(f"🏛️ **{institute}**") ## institute
                            if r.get("deadline"): st.markdown(f"📅 {r['deadline']}") ## deadline
                            if r.get("salary"):
                                p = r.get("salary_period")
                                st.markdown(f"💰 {r['salary']}{' per ' + p if p else ''}")
                            if url: st.markdown("🔗 "+url)
                            st.markdown(f"*{r['summary']}*")
                            if "institute_review" in r:
                                ir = r["institute_review"]
                                st.markdown(
                                    f"<div class='opinion'>AI's opinion: {ir['score']} — {ir['opinion']} (Group: {ir['research_group']})</div>",
                                    unsafe_allow_html=True
                                )

                    backend_log.append("Processing complete! ✅")
                    update_backend()

    # --- Footer ---
    st.markdown("""
    <footer class="app-footer">
        © Prachurjya Hazarika, IISER Pune ·
        <a href="https://phazarik.github.io/" target="_blank">phazarik.github.io</a>
    </footer>
    """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)  # close main-col
st.markdown('</div>', unsafe_allow_html=True)  # close page-wrapper
