import streamlit as st
from concurrent.futures import ThreadPoolExecutor, as_completed
from utility import fetch_groq_models, fetch_jobs, extract_text, parse_deadline, process_single_job

# ---------------------------- Page config ----------------------------
st.set_page_config(page_title="INSPIRE Job Hunt", layout="wide")

# ---------------------------- Load CSS ----------------------------
with open("style.css") as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# ---------------------------- Session state ----------------------------
if "groq_ok" not in st.session_state: st.session_state.groq_ok = False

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
    This is currently designed to look for PostDoc positions only.

    - Before using, get a Groq API key from https://console.groq.com/keys and paste it below.
    - Write down your research interests to filter the open jobs.
    """)

    # --- Inputs ---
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

            if run:
                with st.spinner("Fetching models and analyzing jobs..."):
                    backend_log = []
                    results_box = st.container()

                    def update_backend():
                        backend_box.markdown(
                            "<div class='backend-box'>" + "<br>".join(backend_log[-10:]) + "</div>", # Show last 10 logs
                            unsafe_allow_html=True
                        )

                    backend_log.append("Starting job processing...")
                    update_backend()

                    INSPIRE_API = (
                        "https://inspirehep.net/api/jobs"
                        f"?sort=mostrecent&size=200&page=1&status=open&field_of_interest={field_of_interest}&rank=POSTDOC"
                    )

                    # Fetch cached models and manually append to log
                    models = fetch_groq_models(GROQ_API_KEY)
                    backend_log.append(f"Available models: {', '.join(models)}")
                    
                    jobs = fetch_jobs(INSPIRE_API, backend_log)

                    job_payloads = [(idx, *extract_text(j)) for idx, j in enumerate(jobs, 1)]
                    collected = []

                    backend_log.append(f"Analyzing {len(job_payloads)} jobs concurrently...")
                    update_backend()

                    # Concurrent Execution - Optimized with throttling
                    total_jobs = len(job_payloads)
                    progress_bar = st.progress(0)
                    progress_text = st.empty()
                    
                    with ThreadPoolExecutor(max_workers=20) as executor:
                        futures = {
                            executor.submit(process_single_job, GROQ_API_KEY, payload, user_query, models): payload
                            for payload in job_payloads
                        }

                        completed = 0
                        for future in as_completed(futures):
                            completed += 1
                            try:
                                result = future.result()
                                if result:
                                    collected.append(result)
                                    backend_log.append(f"✅ [MATCH] {result['title'][:120]}...")
                            except Exception as e:
                                pass # Silently ignore thread failures

                            # Throttled UI Updates: Only update Streamlit every 5 jobs or at the end
                            if completed % 5 == 0 or completed == total_jobs:
                                progress_bar.progress(completed / total_jobs)
                                progress_text.text(f"Processed {completed} of {total_jobs} jobs...")
                                update_backend() 
                                
                    # Clean up progress UI after completion
                    progress_bar.empty()
                    progress_text.empty()

                    collected.sort(key=lambda x: parse_deadline(x.get("deadline", "")), reverse=True)

                    # Display results
                    with results_box:
                        if not collected:
                            st.warning("No matching jobs found based on your strict criteria.")

                        for r in collected:
                            analysis = r["analysis"]
                            st.markdown("<div class='job-divider'></div>", unsafe_allow_html=True)

                            # Categories
                            raw_cats = analysis.get("categories", ["Uncategorized"])
                            cats = ", ".join(raw_cats) if isinstance(raw_cats, list) else str(raw_cats)
                            st.markdown(f"`{cats}`")

                            # Core Headers
                            st.markdown(f"<div class='big-title'>{r['title']}</div>", unsafe_allow_html=True)
                            st.markdown(f"🏛️ **{r['institute']}**")

                            # Extracted Fields
                            exp = analysis.get("experiment")
                            if exp and str(exp).lower() not in ["null", "none", "n/a"]:
                                st.markdown(f"🔬 **Experiment:** {exp}")

                            if r.get("deadline") and r['deadline'] not in ["--", "null"]:
                                st.markdown(f"📅 **Deadline:** {r['deadline']}")

                            sal = analysis.get("salary")
                            if sal and str(sal).lower() not in ["null", "none", "n/a"]:
                                st.markdown(f"💰 **Salary:** {sal}")

                            dur = analysis.get("duration")
                            if dur and str(dur).lower() not in ["null", "none", "n/a"]:
                                st.markdown(f"⏳ **Duration:** {dur}")

                            # Link & Summary
                            if r.get("url"):
                                st.markdown(f"🔗 [Link to Application]({r['url']})")
                            st.markdown(f"*{analysis.get('summary', '')}*")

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
