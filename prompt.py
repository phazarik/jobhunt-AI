GROQ_PROMPT = """
User interests:
{user_query}

Job title:
{title}

Institute:
{institute}

Job description:
{description}

Return ONLY valid JSON:
{{
    "match": true or false,
    "deadline": "YYYY-MM-DD" or null,
    "salary": "amount + currency" or null,
    "salary_period": "year" | "month" or null,
    "summary": "small paragraph summary of the job description",
    "categories": [
        "ML",
        "instrumentation",
        "software",
        "data-analysis",
        "theory",
        "phenomenology"
    ],
    "institute_review": {{
        "score": "X/5",
        "research_group": "name of professor or research group",
        "opinion": "1–2 sentence opinion based on reputation, rankings, and research output of the group"
    }}
}}

Choose one or more categories that best describe the job.
Use "theory" for formal/theoretical work and "phenomenology" for pheno-focused research.
Do NOT give the same score to all institutes. Use an integer ratio from 1/5 to 5/5.
Opinion must mention the professor or research group explicitly.
"""
