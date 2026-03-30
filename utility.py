import json
import requests
from bs4 import BeautifulSoup
from datetime import datetime
from groq import Groq
import streamlit as st
from prompt import GROQ_PROMPT

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_groq_models(api_key):
    """Cached to prevent unnecessary API calls on every rerun."""
    try:
        r = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15
        )
        r.raise_for_status()
        available = {m["id"] for m in r.json()["data"]}
        preferred = [
           "llama-3.3-70b-versatile",
           "qwen/qwen3-32b",
           "qwen/qwen3-14b-instant",
           "llama-3.3-70b-instant",
           "llama-3.1-70b-versatile",
           "llama-3.1-8b-instant",
           "mistral/mistral-7b-instruct",
           "mistral/mistral-7b-v0.1",
           "falcon/falcon-40b-instruct"
        ]
        models = [m for m in preferred if m in available]
        return models
    except Exception as e:
        return ["llama-3.3-70b-versatile"]

def fetch_jobs(api_url, log):
    log.append("Fetching INSPIREHEP jobs...")
    r = requests.get(api_url, timeout=30)
    r.raise_for_status()
    jobs = r.json()["hits"]["hits"]
    log.append(f"Jobs fetched: {len(jobs)}")
    return jobs

def extract_text(job):
    m = job.get("metadata", {})
    title = m.get("position", "--")
    institute = ", ".join(i.get("value", "") for i in m.get("institutions", []))
    desc = m.get("description", "")
    deadline = m.get("deadline_date", "--")
    control_number = m.get("control_number")
    url = f"https://inspirehep.net/jobs/{control_number}" if control_number else None

    return title, institute, desc, url, deadline

def parse_deadline(d):
    if not d or d == "null" or d == "--" or d == "Not specified":
        return datetime.max
    try:
        return datetime.strptime(d, "%Y-%m-%d")
    except Exception:
        return datetime.max

def extract_links_from_html(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        if href.startswith('http') and 'inspirehep.net' not in href:
            links.append(href)
    return list(dict.fromkeys(links))

def scrape_text_from_url(url, timeout=5):
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        }
        with requests.get(url, headers=headers, timeout=timeout, stream=True) as r:
            r.raise_for_status()
            content_type = r.headers.get('Content-Type', '').lower()
            if 'text/html' not in content_type and 'text/plain' not in content_type:
                return ""

            soup = BeautifulSoup(r.content, 'html.parser')
            for element in soup(["script", "style", "nav", "footer", "header"]):
                element.extract()
            return soup.get_text(separator=' ', strip=True)[:3000]
    except Exception:
        return ""

def process_single_job(api_key, job_payload, user_query, models):
    """Worker function for concurrent processing."""
    idx, title, institute, desc, url, deadline = job_payload
    if not desc:
        return None

    # 1. Scrape External Context (Capped to 2 links, timeout reduced to 3s)
    external_links = extract_links_from_html(desc)[:2]
    external_context = ""
    if external_links:
        for link in external_links:
            scraped_text = scrape_text_from_url(link, timeout=3)
            if scraped_text:
                external_context += f"\n[Source: {link}]\n{scraped_text}\n"

    prompt = GROQ_PROMPT.format(
        user_query=user_query,
        title=title,
        institute=institute,
        description=desc,
        external_context=external_context if external_context else "No external content could be fetched."
    )

    client = Groq(api_key=api_key)

    # 2. Query Models
    for model in models:
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            res = json.loads(r.choices[0].message.content.strip())

            if res.get("match"):
                return {
                    "analysis": res,
                    "title": title,
                    "institute": institute,
                    "url": url,
                    "deadline": deadline
                }
            return None # Processed, but not a match
        except Exception:
            continue # Try next model

    return None
