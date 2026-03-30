import os
import json
import argparse
import requests
import urllib.parse
import textwrap
from datetime import datetime
from bs4 import BeautifulSoup
from groq import Groq
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- ANSI COLORS ---
DIM = "\033[2m"
ITALICS = "\033[3m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
CYAN = "\033[36m"
RESET = "\033[0m"

# --- CONFIGURATION ---
GROQ_PROMPT = """
You are a strict, objective data extraction tool for High Energy Physics jobs.
User requirements: {user_query}

Job title: {title}
Institute: {institute}
Job description: {description}
External link content: {external_context}
---------------------------------------------------------------

Task:
1. Identify the specific experiment.
2. Find the salary. Check BOTH the job description AND the external link content. Look specifically for monetary numbers ($, €, CHF, GBP, etc.). If found, you MUST format it strictly as '[Amount] [Currency]/[Period]'. Format numbers with commas. If no explicit numerical monetary salary is found, you MUST return null. Do NOT output text-only phrases.
3. Find contract timeline (1 year/2 years etc.)
4. Categorize the role as hardware/software/ML based.
5. Provide a brief 1-2 sentence summary of the job description.
6. Evaluate "match": Set to true ONLY IF the job and your extracted data strictly satisfy all conditions in the User requirements. For example, if the user requires salary info and you extracted null for salary, this MUST be false.

Return ONLY valid JSON in this exact structure:
{{
    "experiment": "Name of experiment or null",
    "salary": "Strictly formatted as 'Amount Currency/Period' (e.g., '3,132 USD/month'). Convert all salary to USD. Output null if none.",
    "duration": "xx years or null.",
    "categories": [], // MUST ONLY use a combination of: ["ML", "software", "hardware", "analysis"]
    "summary": "Summary of the role.",
    "match": true if the job AND extracted data meet user requirements, else false
}}
"""

MODELS_PREFERRED = [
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

# ------------------------------------------------------------------------------
#                                     main
# ------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Display detailed logs.")
    parser.add_argument("--query", type=str, required=False, default="Software, or ML based jobs are preferred.", help="Additional query")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        print(f"{YELLOW}ERROR: Set GROQ_API_KEY environment variable.{RESET}")
        return

    print(f'\nUSER QUERY: "{ITALICS}{args.query}{RESET}"\n')
    print("==> Initializing session...")
    client = Groq(api_key=api_key)
    models = fetch_groq_models(api_key)

    params = {
        "sort": "mostrecent",
        "size": 25,
        "status": "open",
        "field_of_interest": "hep-ex",
        "rank": "POSTDOC"
    }
    
    api_url = f"https://inspirehep.net/api/jobs?{urllib.parse.urlencode(params)}"
    print("==> Fetching jobs from INSPIRE-HEP...")
    try:
        r = requests.get(api_url, timeout=20)
        r.raise_for_status()
        raw_jobs = r.json()["hits"]["hits"]
        print(f"Successfully fetched {len(raw_jobs)} raw records.")
        if args.debug:
            raw_dump = json.dumps(raw_jobs, indent=2)
            print(f"{DIM}  -> RAW INSPIRE-HEP JSON DUMP (First 2500 chars):\n{raw_dump[:2500]}\n  ... [TRUNCATED]{RESET}")
            
    except Exception as e:
        print(f"{YELLOW}==> API Fetch failed: {e}{RESET}")
        return

    job_payloads = [(idx, *extract_text(j)) for idx, j in enumerate(raw_jobs, 1)]

    print("\n==> Analyzing jobs ... ")
    final_results = []

    workers = 1 if args.debug else 5

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_single_job, client, p, args.query, models, args.debug): p for p in job_payloads}
        for future in as_completed(futures):
            result = future.result()
            if result: final_results.append(result)

    final_results.sort(key=lambda x: parse_deadline(x.get("deadline")), reverse=True)
    print_simple_results(final_results)


# ------------------------------------------------------------------------------
#                               high-level processing
# ------------------------------------------------------------------------------

def process_single_job(client, job_payload, user_query, models, is_debug):
    idx, title, institute, desc, url, deadline = job_payload
    print(f"Processing job [{idx:02d}]: {title[:100]}...")

    if is_debug:
        clean_desc = desc.replace('\n', ' ').strip()
        print(f"{DIM}     EXTRACTED TEXT PAYLOAD:{RESET}")
        print(f"{DIM}     INSTITUTE: {institute}{RESET}")
        print(f"{DIM}     DEADLINE:  {deadline}{RESET}")
        print(f"{DIM}     URL:       {url}{RESET}")
        print(f"{DIM}     DESC:      {clean_desc[:300]}... [Truncated]{RESET}")

    external_links = extract_links_from_html(desc)
    external_context = ""

    if external_links:
        if is_debug: print(f"{DIM}  -> Found {len(external_links)} external links...{RESET}")
        for link in external_links:
            scraped_text = scrape_text_from_url(link, timeout=5, is_debug=is_debug)
            if scraped_text: external_context += f"\n[Source: {link}]\n{scraped_text}\n"

    prompt = GROQ_PROMPT.format(
        user_query=user_query,
        title=title,
        institute=institute,
        description=desc,
        external_context=external_context if external_context else "No external content could be fetched."
    )

    for model in models:
        try:
            if is_debug: print(f"{DIM}  -> Querying Groq ({model})...{RESET}")
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            
            raw_response = r.choices[0].message.content.strip()
            if is_debug: print(f"{DIM}  -> RAW GROQ OUTPUT:\n{raw_response}\n{RESET}")

            res = json.loads(raw_response)

            if res.get("match"):
                print(f"  {GREEN}[MATCH FOUND] - Job [{idx:02d}]{RESET}")
                return {
                    "analysis": res,
                    "title": title,
                    "institute": institute,
                    "url": url,
                    "deadline": deadline
                }
            return None 

        except Exception as e:
            if is_debug: print(f"{YELLOW}  -> Error with {model}: {e}. Trying next model.{RESET}")
            continue
            
    return None

def print_field(label, value, width=100):
    """Helper to print field with aligned indentation and text wrapping."""
    label_str = f"{label:<12}"
    indent = " " * 14 # length of label (12) + ":" (1) + space (1) = 14
    
    # Normalize empty values uniformly
    val_str = str(value).strip().lower()
    if value is None or val_str in ["null", "none", "n/a", "", "not specified", "--"]:
        value = "--"
    # Fallback: if the LLM hallucinated a non-numerical string for salary
    elif label == "SALARY" and not any(char.isdigit() for char in val_str):
        value = "--"
    
    # Wrap text cleanly, indenting subsequent lines to match the alignment
    wrapped_text = textwrap.fill(str(value), width=width, subsequent_indent=indent)
    print(f"{CYAN}{label_str}:{RESET} {wrapped_text}")


def print_simple_results(results):
    if not results:
        print(f"\n{YELLOW}No matching jobs found based on your strict criteria.{RESET}")
        return

    print("\n" + YELLOW + "="*80)
    print(f"{'RESULTS':^80}")
    print("="*80 + RESET)

    for r in results:
        analysis = r["analysis"]
        exp = analysis.get("experiment", "N/A")
        formatted_date = format_date_string(r['deadline'])
        
        # Safely parse categories just in case the LLM returned a string instead of a list
        raw_cats = analysis.get('categories', ['Uncategorized'])
        cats = ", ".join(raw_cats) if isinstance(raw_cats, list) else str(raw_cats)

        print_field("EXP/PROJ", exp)
        print_field("DEADLINE", formatted_date)
        print_field("TITLE", r['title'])
        print_field("INSTITUTE", r['institute'])
        print_field("CATEGORIES", cats)
        print_field("DURATION", analysis.get('duration'))
        print_field("SALARY", analysis.get('salary'))
        print_field("SUMMARY", analysis.get('summary'))
        print_field("LINK", r['url'])
        print("-" * 80)


# ------------------------------------------------------------------------------
#                               low-level helpers
# ------------------------------------------------------------------------------

def fetch_groq_models(api_key):
    try:
        r = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10
        )
        r.raise_for_status()
        available = {m["id"] for m in r.json()["data"]}
        return [m for m in MODELS_PREFERRED if m in available]
    except Exception as e:
        print(f"{YELLOW}==> Failed to fetch models: {e}{RESET}")
        return ["llama-3.3-70b-versatile"]

def extract_text(job):
    m = job.get("metadata", {})
    title = m.get("position", "--")
    institute = ", ".join(i.get("value", "") for i in m.get("institutions", []))
    desc = m.get("description", "")
    deadline = m.get("deadline_date", "--")
    control_number = m.get("control_number")
    url = f"https://inspirehep.net/jobs/{control_number}" if control_number else "No URL"
    return title, institute, desc, url, deadline

def parse_deadline(d):
    if not d or d == "null" or d == "--" or d == "Not specified": return datetime(1900, 1, 1)
    try:     return datetime.strptime(d, "%Y-%m-%d")
    except:  return datetime(1900, 1, 1)

def format_date_string(d):
    if not d or d == "null" or d == "--" or d == "Not specified": return "--"
    try:
        dt = datetime.strptime(d, "%Y-%m-%d")
        return dt.strftime("%d %B, %Y").lstrip("0").replace(" 0", " ")
    except: return d

def extract_links_from_html(html_content):
    soup = BeautifulSoup(html_content, 'html.parser')
    links = []
    for a in soup.find_all('a', href=True):
        href = a['href']
        if href.startswith('http') and 'inspirehep.net' not in href:
            links.append(href)
    return list(dict.fromkeys(links))

def scrape_text_from_url(url, timeout=5, is_debug=False):
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
        }
        
        with requests.get(url, headers=headers, timeout=timeout, stream=True) as r:
            r.raise_for_status()
            
            content_type = r.headers.get('Content-Type', '').lower()
            if 'text/html' not in content_type and 'text/plain' not in content_type:
                if is_debug: print(f"{DIM}  -> Skipping non-text content at {url} (Type: {content_type}){RESET}")
                return ""

            soup = BeautifulSoup(r.content, 'html.parser')
            
            for element in soup(["script", "style", "nav", "footer", "header"]):
                element.extract()
                
            text = soup.get_text(separator=' ', strip=True)
            return text[:3000]

    except requests.exceptions.Timeout:
        if is_debug: print(f"{YELLOW}  -> Timeout scraping {url}{RESET}")
    except requests.exceptions.HTTPError as e:
        if is_debug: print(f"{YELLOW}  -> HTTP Error ({e.response.status_code}) scraping {url}{RESET}")
    except requests.exceptions.RequestException as e:
        if is_debug: print(f"{YELLOW}  -> Connection error scraping {url}{RESET}")
    except Exception as e:
        if is_debug: print(f"{YELLOW}  -> Unexpected error scraping {url}: {e}{RESET}")   
    return ""

if __name__ == "__main__": main()
