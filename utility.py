import streamlit as st
import json
import requests
from datetime import datetime
from groq import Groq
from prompt import GROQ_PROMPT

def fetch_groq_models(api_key, log):
    log.append("Fetching Groq models")
    r = requests.get(
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=15
    )
    r.raise_for_status()
    available = {m["id"] for m in r.json()["data"]}
    preferred = [
       "llama-3.3-70b-versatile",
       "llama-3.3-70b-instant",
       "llama-3.1-70b-versatile",
       "llama-3.1-8b-instant",
       "qwen/qwen3-32b",
       "qwen/qwen3-14b-instant",
       "mistral/mistral-7b-instruct",
       "mistral/mistral-7b-v0.1",
       "falcon/falcon-40b-instruct"
    ]
    models = [m for m in preferred if m in available]
    log.append("Available models: " + ", ".join(models))
    return models

def fetch_jobs(api_url, log):
    log.append("Fetching INSPIREHEP jobs")
    r = requests.get(api_url, timeout=30)
    r.raise_for_status()
    jobs = r.json()["hits"]["hits"]
    log.append(f"Jobs fetched: {len(jobs)}")
    return jobs

def extract_text(job):
    m = job["metadata"]
    title = m.get("position", "Not specified")
    institute = ", ".join(i.get("value", "") for i in m.get("institutions", []))
    desc = m.get("description", "")
    
    # Convert API self URL to public job URL
    api_url = m.get("self", {}).get("$ref")
    url = None
    if api_url:
        job_id = api_url.rstrip("/").split("/")[-1]
        url = f"https://inspirehep.net/jobs/{job_id}"
    
    return title, institute, desc, url

def parse_deadline(d):
    if not d: return datetime.max
    try:
        return datetime.strptime(d, "%Y-%m-%d")
    except Exception:
        return datetime.max

def groq_process(client, title, institute, description, user_query, models, log, working_model=None):
    prompt = GROQ_PROMPT.format(
        user_query=user_query,
        title=title,
        institute=institute,
        description=description
    )

    if working_model:
        r = client.chat.completions.create(
            model=working_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"}
        )
        return json.loads(r.choices[0].message.content), working_model

    for model in models:
        log.append(f"Trying model: {model}")
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"}
            )
            log.append(f"Using model: {model}")
            return json.loads(r.choices[0].message.content), model
        except Exception:
            log.append(f"Model failed: {model}")

    raise RuntimeError("No working model")
