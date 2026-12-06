"""Skill taxonomy used for NLP-based skill detection and normalisation.

Each line: Category | Canonical name | alias1; alias2; ...
Aliases are matched case-insensitively on word boundaries, except entries that are
ambiguous short tokens (C, R, Go, ML ...) which are matched case-sensitively and only
inside list-like contexts.
"""
from __future__ import annotations

import re
from functools import lru_cache

_RAW = """
Programming|Python|python3; python 3; py
Programming|Java|java; core java; java se
Programming|JavaScript|javascript; js; ecmascript; es6
Programming|TypeScript|typescript
Programming|C++|c++; cpp
Programming|C#|c#; csharp; c sharp
Programming|C|<C>
Programming|R|<R>
Programming|Go|golang; <Go>
Programming|Rust|rust lang; rust programming
Programming|Kotlin|kotlin
Programming|Swift|swift lang; swiftui
Programming|PHP|php
Programming|Ruby|ruby; ruby on rails; rails
Programming|Scala|scala
Programming|MATLAB|matlab
Programming|Bash/Shell|bash; shell scripting; shell script; powershell
Programming|Dart|dart
Web|HTML|html; html5
Web|CSS|css; css3
Web|React|react; reactjs; react.js
Web|Angular|angular; angularjs
Web|Vue.js|vue; vuejs; vue.js
Web|Next.js|nextjs; next.js
Web|Node.js|node; nodejs; node.js
Web|Express.js|express; expressjs; express.js
Web|Django|django
Web|Flask|flask
Web|FastAPI|fastapi
Web|Spring Boot|spring boot; springboot; spring framework; spring
Web|Bootstrap|bootstrap
Web|Tailwind CSS|tailwind; tailwindcss
Web|REST APIs|rest api; rest apis; restful; restful api; restful apis; rest; web services; api development; apis
Web|GraphQL|graphql
Web|Flutter|flutter
Web|Android|android; android development
Database|SQL|sql; structured query language; t-sql; pl/sql
Database|MySQL|mysql
Database|PostgreSQL|postgresql; postgres; postgre sql
Database|MongoDB|mongodb; mongo
Database|SQLite|sqlite
Database|Oracle DB|oracle database; oracle db; oracle
Database|Redis|redis
Database|Firebase|firebase; firestore
Database|NoSQL|nosql
Database|Elasticsearch|elasticsearch
Database|Snowflake|snowflake
Database|BigQuery|bigquery
Data & Analytics|Data Analysis|data analysis; data analytics; analyzing data; analysing data; data analyst
Data & Analytics|Data Cleaning|data cleaning; data cleansing; data wrangling; data preprocessing; data preparation; data munging
Data & Analytics|Data Visualization|data visualization; data visualisation; data viz; dashboards; dashboarding
Data & Analytics|Statistics|statistics; statistical analysis; statistical modeling; statistical modelling; hypothesis testing
Data & Analytics|Excel|excel; ms excel; microsoft excel; advanced excel; spreadsheets
Data & Analytics|Power BI|power bi; powerbi
Data & Analytics|Tableau|tableau
Data & Analytics|Looker|looker; looker studio; data studio
Data & Analytics|Pandas|pandas
Data & Analytics|NumPy|numpy
Data & Analytics|Matplotlib|matplotlib
Data & Analytics|Seaborn|seaborn
Data & Analytics|Plotly|plotly
Data & Analytics|Data Science|data science; data scientist
Data & Analytics|ETL|etl; elt; etl pipelines; etl pipeline; data pipelines; data pipeline
Data & Analytics|Apache Spark|spark; pyspark; apache spark
Data & Analytics|Hadoop|hadoop
Data & Analytics|Apache Airflow|airflow; apache airflow
Data & Analytics|Big Data|big data
Data & Analytics|A/B Testing|a/b testing; ab testing; a/b tests
Data & Analytics|Web Scraping|web scraping; scraping; beautifulsoup; scrapy; selenium scraping
AI/ML|Machine Learning|machine learning; !ML; ml models; predictive modeling; predictive modelling
AI/ML|Deep Learning|deep learning; neural networks; neural network; ann; cnn; rnn; lstm
AI/ML|NLP|nlp; natural language processing; text mining; text analytics
AI/ML|Computer Vision|computer vision; image processing; opencv; object detection
AI/ML|Generative AI|generative ai; gen ai; genai; gen-ai
AI/ML|LLMs|llm; llms; large language models; large language model
AI/ML|Prompt Engineering|prompt engineering; prompt design; prompting
AI/ML|RAG|rag; retrieval augmented generation; retrieval-augmented generation
AI/ML|LangChain|langchain; llamaindex; llama index
AI/ML|TensorFlow|tensorflow; tf.keras
AI/ML|Keras|keras
AI/ML|PyTorch|pytorch; torch
AI/ML|scikit-learn|scikit-learn; sklearn; scikit learn
AI/ML|Hugging Face|hugging face; huggingface; transformers library
AI/ML|Artificial Intelligence|artificial intelligence; !AI; ai-enabled; ai enabled
AI/ML|Reinforcement Learning|reinforcement learning
AI/ML|Feature Engineering|feature engineering
AI/ML|Time Series|time series; time-series; forecasting
AI/ML|Recommendation Systems|recommendation system; recommendation systems; recommender systems; recommender system
AI/ML|Chatbots|chatbot; chatbots; conversational ai
Cloud & DevOps|AWS|aws; amazon web services; ec2; s3 bucket
Cloud & DevOps|Azure|azure; microsoft azure
Cloud & DevOps|Google Cloud|gcp; google cloud; google cloud platform
Cloud & DevOps|Cloud Computing|cloud computing; cloud platforms; cloud platform; cloud services; cloud infrastructure
Cloud & DevOps|Docker|docker; containerization; containers
Cloud & DevOps|Kubernetes|kubernetes; k8s
Cloud & DevOps|CI/CD|ci/cd; cicd; continuous integration; continuous deployment; jenkins; github actions
Cloud & DevOps|Terraform|terraform; infrastructure as code
Cloud & DevOps|Linux|linux; unix; ubuntu
Cloud & DevOps|Microservices|microservices; microservice architecture
Cloud & DevOps|DevOps|devops
Tools|Git|git; version control
Tools|GitHub|github; gitlab; bitbucket
Tools|Jira|jira; confluence
Tools|Postman|postman
Tools|Jupyter|jupyter; jupyter notebook; google colab; colab
Tools|VS Code|vs code; vscode; visual studio code
Tools|Figma|figma
Tools|Shopify|shopify
Tools|Automation|automation; automated; automate; scripting
CS Fundamentals|Data Structures & Algorithms|data structures; algorithms; dsa; data structures and algorithms
CS Fundamentals|Object-Oriented Programming|oop; oops; object oriented; object-oriented; object oriented programming
CS Fundamentals|Operating Systems|operating systems; operating system
CS Fundamentals|Computer Networks|computer networks; computer networking; networking; tcp/ip
CS Fundamentals|DBMS|dbms; database management; database management systems; database design
CS Fundamentals|System Design|system design; software architecture
CS Fundamentals|Testing|unit testing; pytest; junit; test automation; software testing; qa testing; testing
CS Fundamentals|Agile|agile; scrum; kanban
Soft Skills|Communication|communication; communicate; communication skills; written communication; verbal communication
Soft Skills|Problem Solving|problem solving; problem-solving; analytical skills; analytical thinking; critical thinking
Soft Skills|Teamwork|teamwork; team player; collaboration; collaborative; cross-functional
Soft Skills|Leadership|leadership; team lead; mentoring
Soft Skills|Time Management|time management
Soft Skills|Presentation|presentation skills; presenting; stakeholder management
Business|Business Intelligence|business intelligence
Business|Reporting|reporting; mis reporting; kpi; kpis
Business|Project Management|project management; product management
Business|Cybersecurity|cybersecurity; cyber security; information security; network security
Business|Blockchain|blockchain; web3; smart contracts; solidity
Business|IoT|iot; internet of things; embedded systems; arduino; raspberry pi
Business|UI/UX|ui/ux; ux design; ui design; ui development; user interface; user experience
"""

# Skills that are alternatives of one another: partial credit when the JD asks for one
# and the candidate has a sibling.
SIMILAR_GROUPS = [
    {"Tableau", "Power BI", "Looker"},
    {"MySQL", "PostgreSQL", "SQLite", "Oracle DB", "SQL"},
    {"MongoDB", "NoSQL", "Firebase", "Redis"},
    {"AWS", "Azure", "Google Cloud"},
    {"React", "Angular", "Vue.js", "Next.js"},
    {"Django", "Flask", "FastAPI"},
    {"TensorFlow", "PyTorch", "Keras", "scikit-learn"},
    {"Matplotlib", "Seaborn", "Plotly"},
    {"Java", "C#", "C++", "Kotlin"},
    {"Docker", "Kubernetes"},
    {"Jenkins", "CI/CD"},
    {"Git", "GitHub"},
    {"Deep Learning", "Machine Learning", "Artificial Intelligence"},
    {"LLMs", "Generative AI", "Prompt Engineering", "RAG", "LangChain"},
    {"Spark", "Apache Spark", "Hadoop", "Big Data"},
]

# A skill the candidate lists that fully implies another (full credit).
IMPLIES = {
    "PostgreSQL": ["SQL"], "MySQL": ["SQL"], "SQLite": ["SQL"], "Oracle DB": ["SQL"],
    "Snowflake": ["SQL"], "BigQuery": ["SQL"],
    "TensorFlow": ["Machine Learning"], "PyTorch": ["Machine Learning", "Deep Learning"],
    "Keras": ["Deep Learning", "Machine Learning"], "scikit-learn": ["Machine Learning"],
    "Deep Learning": ["Machine Learning"], "Hugging Face": ["NLP", "Machine Learning"],
    "NLP": ["Machine Learning"], "Computer Vision": ["Machine Learning"],
    "LLMs": ["Generative AI"], "Prompt Engineering": ["Generative AI"],
    "GitHub": ["Git"], "Tailwind CSS": ["CSS"], "Bootstrap": ["CSS"],
    "Next.js": ["React"], "Data Science": ["Data Analysis"],
    "Pandas": ["Data Analysis"], "NumPy": ["Data Analysis"],
    "Power BI": ["Data Visualization"], "Tableau": ["Data Visualization"],
    "Matplotlib": ["Data Visualization"], "Seaborn": ["Data Visualization"],
    "Plotly": ["Data Visualization"], "Looker": ["Data Visualization"],
}


class Skill:
    __slots__ = ("category", "name", "patterns")

    def __init__(self, category: str, name: str, aliases: list[str]):
        self.category = category
        self.name = name
        self.patterns = [_compile(a, name) for a in aliases]


_BOUND_L = r"(?<![A-Za-z0-9+#])(?<![A-Za-z]\.)"
_BOUND_R = r"(?![A-Za-z0-9#]|\+(?!\+)|\+\+(?=[A-Za-z0-9]))"


def _compile(alias: str, canonical: str) -> re.Pattern:
    if alias.startswith("<") and alias.endswith(">"):
        tok = re.escape(alias[1:-1])
        # case-sensitive, list-like context only
        return re.compile(r"(?:(?<=[,;/|•·:(•●])|(?<=^)|(?<=\n))[ \t]*" + tok +
                          r"[ \t]*(?=[,;/|)•·•●]|$|\n)", re.M)
    if alias.startswith("!"):  # case-sensitive acronym on word boundaries
        return re.compile(_BOUND_L + re.escape(alias[1:]) + _BOUND_R)
    body = re.escape(alias).replace(r"\ ", r"[\s\-]+")
    return re.compile(_BOUND_L + body + _BOUND_R, re.I)


@lru_cache(maxsize=1)
def load_skills() -> tuple[Skill, ...]:
    skills: list[Skill] = []
    for line in _RAW.strip().splitlines():
        cat, name, aliases = [p.strip() for p in line.split("|", 2)]
        al = [a.strip() for a in aliases.split(";") if a.strip()]
        if not any(a.lower() == name.lower() for a in al) and not any(a[0] in "<!" for a in al):
            al.insert(0, name)
        skills.append(Skill(cat, name, al))
    return tuple(skills)


@lru_cache(maxsize=1)
def category_of() -> dict[str, str]:
    return {s.name: s.category for s in load_skills()}


def detect_skills(text: str) -> list[str]:
    """Return canonical skills found in *text* in order of first appearance."""
    found: list[tuple[int, str]] = []
    for s in load_skills():
        best = None
        for p in s.patterns:
            m = p.search(text)
            if m and (best is None or m.start() < best):
                best = m.start()
        if best is not None:
            found.append((best, s.name))
    found.sort()
    return [n for _, n in found]


@lru_cache(maxsize=1)
def _alias_lookup() -> dict[str, str]:
    d: dict[str, str] = {}
    for line in _RAW.strip().splitlines():
        _, name, aliases = [p.strip() for p in line.split("|", 2)]
        d[name.lower()] = name
        for a in aliases.split(";"):
            a = a.strip().strip("<>").lstrip("!").lower()
            if a:
                d.setdefault(a, name)
    return d


def canonicalize(skill: str) -> str:
    """Map a free-text skill to its canonical taxonomy name (or tidy the original)."""
    s = skill.strip().strip(".,;:-•")
    return _alias_lookup().get(s.lower(), s)


def expand_with_implied(skills: set[str]) -> set[str]:
    out = set(skills)
    for s in list(skills):
        out.update(IMPLIES.get(s, []))
    return out


def similar_to(skill: str) -> set[str]:
    sib: set[str] = set()
    for g in SIMILAR_GROUPS:
        if skill in g:
            sib |= g
    sib.discard(skill)
    return sib


def canonicalize_loose(skill: str) -> str:
    """Like canonicalize, but maps short free-text variants ('problem solving skills') to a taxonomy skill."""
    c = canonicalize(skill)
    if c in category_of() or len(c.split()) > 4:
        return c
    found = detect_skills(c)
    return found[0] if len(found) == 1 else c


def mask_skills(text: str) -> str:
    """Blank out every taxonomy skill mention (used so keyword mining ignores skill phrases)."""
    pats = sorted((p for s in load_skills() for p in s.patterns), key=lambda p: -len(p.pattern))
    for p in pats:  # longest alias first so "ETL pipelines" is removed before "ETL"
        text = p.sub(" ", text)
    return text
