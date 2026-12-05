"""Curated skill vocabulary used to detect skills mentioned in job postings.
Lower-case canonical names; ALIASES maps common variants to a canonical name."""

KNOWN_SKILLS = sorted({
    # languages
    "python", "java", "javascript", "typescript", "golang", "rust", "c++", "c#", "ruby", "php",
    "scala", "kotlin", "swift", "objective-c", "matlab", "sql", "bash", "perl", "dart", "elixir",
    # web / backend
    "react", "angular", "vue", "next.js", "node.js", "express", "django", "flask", "fastapi",
    "spring", "spring boot", ".net", "asp.net", "rails", "graphql", "rest api", "html", "css",
    "tailwind", "redux", "microservices", "grpc",
    # data / ml
    "machine learning", "deep learning", "nlp", "computer vision", "pytorch", "tensorflow",
    "keras", "scikit-learn", "pandas", "numpy", "spark", "hadoop", "airflow", "dbt", "kafka",
    "tableau", "power bi", "looker", "excel", "statistics", "data analysis", "data visualization",
    "etl", "data modeling", "a/b testing", "llm", "generative ai", "rag", "mlops",
    "hugging face", "langchain", "r",
    # databases
    "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "snowflake", "bigquery",
    "redshift", "dynamodb", "cassandra", "oracle", "sql server", "sqlite",
    # cloud / devops
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ansible", "jenkins",
    "github actions", "ci/cd", "linux", "git", "prometheus", "grafana", "helm", "serverless",
    # security / networking
    "cybersecurity", "penetration testing", "siem", "networking", "tcp/ip", "iam",
    # mobile
    "ios", "android", "react native", "flutter",
    # testing / process
    "selenium", "cypress", "jest", "pytest", "unit testing", "agile", "scrum", "jira",
    # design
    "figma", "sketch", "adobe photoshop", "adobe illustrator", "ux design", "ui design",
    "user research",
    # business / general
    "project management", "product management", "salesforce", "sap", "crm", "seo", "sem",
    "google analytics", "digital marketing", "content marketing", "copywriting", "accounting",
    "financial analysis", "financial modeling", "budgeting", "forecasting", "quickbooks",
    "customer service", "sales", "negotiation", "communication",
    "stakeholder management", "supply chain", "logistics", "inventory management",
    "recruiting", "hris", "payroll", "six sigma", "lean", "autocad", "solidworks",
    # healthcare
    "patient care", "emr", "epic", "cpr", "bls", "hipaa", "phlebotomy", "nursing",
})

ALIASES = {
    "js": "javascript", "ts": "typescript", "go": "golang", "py": "python",
    "reactjs": "react", "react.js": "react", "vue.js": "vue", "vuejs": "vue",
    "angularjs": "angular", "nodejs": "node.js", "node": "node.js", "nextjs": "next.js",
    "postgres": "postgresql", "psql": "postgresql", "mongo": "mongodb",
    "k8s": "kubernetes", "amazon web services": "aws", "google cloud": "gcp",
    "google cloud platform": "gcp", "microsoft azure": "azure",
    "ml": "machine learning", "dl": "deep learning", "natural language processing": "nlp",
    "sklearn": "scikit-learn", "torch": "pytorch", "tf": "tensorflow",
    "powerbi": "power bi", "ms excel": "excel", "microsoft excel": "excel",
    "ci cd": "ci/cd", "cicd": "ci/cd", "restful api": "rest api", "rest apis": "rest api",
    "restful apis": "rest api", "large language models": "llm", "llms": "llm",
    "genai": "generative ai", "dotnet": ".net", "c sharp": "c#", "cpp": "c++",
    "ruby on rails": "rails", "mssql": "sql server", "ms sql server": "sql server",
    "unit tests": "unit testing", "photoshop": "adobe photoshop", "illustrator": "adobe illustrator",
}
