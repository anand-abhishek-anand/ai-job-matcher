"""Synthetic labeled resumes for the parser eval (fictional people, example.* emails).

Each entry's text and gold label come from one spec, so labels are exact. Formats vary on
purpose: plain text, DOCX paragraphs, DOCX tables, no section headers, skills only inside
experience bullets, two-column layouts, and several date styles.

  python -m evals.data.synthetic_resumes   # writes evals/data/resumes/<id>.<ext> + <id>.gold.json
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).parent / "resumes"


def exp(title, company):
    return {"title": title, "company": company}


def edu(institution, degree=None, field=None, year=None):
    return {"institution": institution, "degree": degree, "field_of_study": field, "graduation_year": year}


RESUMES = [
    {
        "id": "r04_frontend", "format": "docx",
        "text": """Aisha Khan
Toronto, ON | aisha.khan@example.com | +1 416-555-0142
Frontend developer focused on accessible, fast web apps.
Experience
Frontend Developer, Maplewave Media (Jan 2021 - Dec 2024)
- Rebuilt the publishing dashboard in React and TypeScript, cutting load time by 40%
- Introduced Jest test coverage for shared components
Junior Web Developer, Pixel North (Jun 2019 - Dec 2020)
- Built marketing pages with Next.js and CSS from Figma designs
Education
B.Sc. Computer Science, University of Toronto, 2019
Skills
JavaScript, TypeScript, React, Next.js, CSS, Jest, Figma""",
        "gold": {"name": "Aisha Khan", "email": "aisha.khan@example.com", "phone": "+1 416-555-0142",
                 "location": "Toronto, ON", "total_years_experience": 5.5,
                 "skills": ["JavaScript", "TypeScript", "React", "Next.js", "CSS", "Jest", "Figma"],
                 "experience": [exp("Frontend Developer", "Maplewave Media"), exp("Junior Web Developer", "Pixel North")],
                 "education": [edu("University of Toronto", "B.Sc.", "Computer Science", 2019)],
                 "certifications": []},
    },
    {
        "id": "r05_accountant", "format": "txt",
        "text": """DANIEL OKAFOR
Lagos, Nigeria
daniel.okafor@example.com  /  +234 803 555 0199

PROFESSIONAL EXPERIENCE
Senior Accountant — Greenfield Holdings                         2019 – 2024
  * Led monthly close and IFRS financial reporting for 6 subsidiaries
Accounts Officer — Unity Microfinance Bank                       2016 – 2019
  * Reconciled ledgers in QuickBooks and prepared audit schedules

EDUCATION
B.Sc. Accounting, University of Lagos (2015)

CERTIFICATIONS
ACCA; ICAN (Chartered Accountant)

SKILLS
Financial reporting, IFRS, Excel, QuickBooks, SAP, Budgeting, Auditing""",
        "gold": {"name": "Daniel Okafor", "email": "daniel.okafor@example.com", "phone": "+234 803 555 0199",
                 "location": "Lagos, Nigeria", "total_years_experience": 8.0,
                 "skills": ["Financial reporting", "IFRS", "Excel", "QuickBooks", "SAP", "Budgeting", "Auditing"],
                 "experience": [exp("Senior Accountant", "Greenfield Holdings"), exp("Accounts Officer", "Unity Microfinance Bank")],
                 "education": [edu("University of Lagos", "B.Sc.", "Accounting", 2015)],
                 "certifications": ["ACCA", "ICAN (Chartered Accountant)"]},
    },
    {
        "id": "r06_new_grad", "format": "txt",
        "text": """Mei Lin
Singapore · mei.lin.sg@example.com

Recent data science graduate looking for a Junior Data Analyst role.

Internship
Data Science Intern, Shopnest — May 2024 to Aug 2024
Built a churn model in Python (pandas, scikit-learn) and a Tableau dashboard for the CRM team.

Education
B.Sc. Data Science and Analytics, National University of Singapore, 2024

Certifications
Google Data Analytics Certificate

Skills: Python, pandas, scikit-learn, SQL, Tableau, Statistics""",
        "gold": {"name": "Mei Lin", "email": "mei.lin.sg@example.com", "phone": None, "location": "Singapore",
                 "total_years_experience": 0.0,
                 "skills": ["Python", "pandas", "scikit-learn", "SQL", "Tableau", "Statistics"],
                 "experience": [exp("Data Science Intern", "Shopnest")],
                 "education": [edu("National University of Singapore", "B.Sc.", "Data Science and Analytics", 2024)],
                 "certifications": ["Google Data Analytics Certificate"],
                 "desired_roles": ["Junior Data Analyst"]},
    },
    {
        "id": "r07_product_manager", "format": "docx",
        "text": """| Carlos Mendes | São Paulo, Brazil
| carlos.mendes@example.com | +55 11 95555-0123
| Skills | Product management, Roadmapping, SQL, A/B testing, Jira, User research, Stakeholder management
Experience
Senior Product Manager | Pagaleve | Mar 2021 – Feb 2025
Owned checkout and credit products; grew conversion 18% through A/B testing.
Product Manager | Contaazul | Jan 2018 – Feb 2021
Launched invoicing roadmap; ran user research with 60+ SMB customers.
Business Analyst | Itaú Unibanco | Feb 2016 – Dec 2017
Built SQL reports for the retail credit team.
Education
MBA, Fundação Getulio Vargas, 2019
B.Eng. Production Engineering, University of São Paulo, 2015
Certifications
Certified Scrum Product Owner (CSPO)""",
        "gold": {"name": "Carlos Mendes", "email": "carlos.mendes@example.com", "phone": "+55 11 95555-0123",
                 "location": "São Paulo, Brazil", "total_years_experience": 9.0,
                 "skills": ["Product management", "Roadmapping", "SQL", "A/B testing", "Jira", "User research", "Stakeholder management"],
                 "experience": [exp("Senior Product Manager", "Pagaleve"), exp("Product Manager", "Contaazul"),
                                exp("Business Analyst", "Itaú Unibanco")],
                 "education": [edu("Fundação Getulio Vargas", "MBA", None, 2019),
                               edu("University of São Paulo", "B.Eng.", "Production Engineering", 2015)],
                 "certifications": ["Certified Scrum Product Owner (CSPO)"]},
    },
    {
        "id": "r08_mechanical", "format": "txt",
        "text": """RAJESH KUMAR
PUNE, INDIA | RAJESH.K.MECH@EXAMPLE.COM | 98220 55501

WORK HISTORY
DESIGN ENGINEER, KIRLOSKAR PUMPS                06/2017 - 05/2023
- Designed centrifugal pump casings in SolidWorks; validated with ANSYS FEA
GRADUATE ENGINEER TRAINEE, TATA MOTORS          07/2016 - 05/2017
- Prepared AutoCAD drawings with GD&T for chassis brackets

EDUCATION
B.E. MECHANICAL ENGINEERING - COLLEGE OF ENGINEERING PUNE - 2016

CERTIFICATIONS
SIX SIGMA GREEN BELT
CERTIFIED SOLIDWORKS PROFESSIONAL (CSWP)

SKILLS
SOLIDWORKS, AUTOCAD, ANSYS, GD&T, SIX SIGMA, LEAN MANUFACTURING""",
        "gold": {"name": "Rajesh Kumar", "email": "rajesh.k.mech@example.com", "phone": "98220 55501",
                 "location": "Pune, India", "total_years_experience": 6.8,
                 "skills": ["SolidWorks", "AutoCAD", "ANSYS", "GD&T", "Six Sigma", "Lean manufacturing"],
                 "experience": [exp("Design Engineer", "Kirloskar Pumps"), exp("Graduate Engineer Trainee", "Tata Motors")],
                 "education": [edu("College of Engineering Pune", "B.E.", "Mechanical Engineering", 2016)],
                 "certifications": ["Six Sigma Green Belt", "Certified SolidWorks Professional (CSWP)"]},
    },
    {
        "id": "r09_career_change", "format": "txt",
        "text": """Sarah Thompson
Manchester, UK — sarah.thompson@example.co.uk — 07700 900123

Objective: Former maths teacher moving into an Instructional Designer role.

Learning Content Developer, BrightPath eLearning (Sep 2023 – Aug 2025)
Designed 30+ e-learning modules in Articulate Storyline and published them to Moodle.

Secondary School Teacher (Maths), Oakwood Academy (Sep 2015 – Jul 2023)
Wrote the KS4 curriculum and used Excel data analysis to target interventions.

PGCE Secondary Mathematics, University of Manchester, 2015
BSc Mathematics, University of Leeds, 2014

Skills: Curriculum design, Instructional design, Articulate Storyline, Moodle, Data analysis, Excel""",
        "gold": {"name": "Sarah Thompson", "email": "sarah.thompson@example.co.uk", "phone": "07700 900123",
                 "location": "Manchester, UK", "total_years_experience": 9.9,
                 "skills": ["Curriculum design", "Instructional design", "Articulate Storyline", "Moodle", "Data analysis", "Excel"],
                 "experience": [exp("Learning Content Developer", "BrightPath eLearning"),
                                exp("Secondary School Teacher (Maths)", "Oakwood Academy")],
                 "education": [edu("University of Manchester", "PGCE", "Secondary Mathematics", 2015),
                               edu("University of Leeds", "BSc", "Mathematics", 2014)],
                 "certifications": [], "desired_roles": ["Instructional Designer"]},
    },
    {
        "id": "r10_devops", "format": "docx",
        "text": """Tomasz Nowak
Kraków, Poland
tomasz.nowak@example.pl | +48 600 555 210
EXPERIENCE
DevOps Engineer — Cloudforge (April 2020 – March 2025)
• Migrated 40 services to Kubernetes on AWS with Terraform and GitHub Actions
• Built Prometheus and Grafana alerting
System Administrator — Comarch (July 2017 – March 2020)
• Automated Linux server provisioning with Ansible and Docker
EDUCATION
M.Sc. Computer Science — AGH University of Krakow — 2017
CERTIFICATIONS
AWS Certified Solutions Architect – Associate
Certified Kubernetes Administrator (CKA)
SKILLS
Kubernetes, Terraform, AWS, Docker, Linux, Ansible, Prometheus, Grafana, GitHub Actions""",
        "gold": {"name": "Tomasz Nowak", "email": "tomasz.nowak@example.pl", "phone": "+48 600 555 210",
                 "location": "Kraków, Poland", "total_years_experience": 7.7,
                 "skills": ["Kubernetes", "Terraform", "AWS", "Docker", "Linux", "Ansible", "Prometheus", "Grafana", "GitHub Actions"],
                 "experience": [exp("DevOps Engineer", "Cloudforge"), exp("System Administrator", "Comarch")],
                 "education": [edu("AGH University of Krakow", "M.Sc.", "Computer Science", 2017)],
                 "certifications": ["AWS Certified Solutions Architect – Associate", "Certified Kubernetes Administrator (CKA)"]},
    },
    {
        "id": "r11_sales_no_headers", "format": "txt",
        "text": """Jennifer Alvarez · Miami, FL · jen.alvarez@example.com · (305) 555-0175

I'm a B2B SaaS seller. Since February 2020 I've been an Account Executive at Brightline SaaS, where I closed \
$2.4M in new ARR last year, ran pipeline management in Salesforce, and negotiated multi-year contracts \
(through January 2025). Before that, from August 2018 to January 2020, I was a Sales Development \
Representative at Leadly, booking meetings through cold outreach sequences in HubSpot.

I graduated from Florida International University in 2018 with a B.B.A. in Marketing.

Skills: Salesforce, B2B sales, Negotiation, HubSpot, Cold outreach, Pipeline management""",
        "gold": {"name": "Jennifer Alvarez", "email": "jen.alvarez@example.com", "phone": "(305) 555-0175",
                 "location": "Miami, FL", "total_years_experience": 6.5,
                 "skills": ["Salesforce", "B2B sales", "Negotiation", "HubSpot", "Cold outreach", "Pipeline management"],
                 "experience": [exp("Account Executive", "Brightline SaaS"), exp("Sales Development Representative", "Leadly")],
                 "education": [edu("Florida International University", "B.B.A.", "Marketing", 2018)],
                 "certifications": []},
    },
    {
        "id": "r12_security", "format": "docx",
        "text": """Omar Haddad
Dubai, UAE | omar.haddad@example.ae | +971 50 555 0147
Professional Experience
Security Analyst, Emirates NBD, Jan 2021 – Jun 2025
Tuned Splunk SIEM use cases, led incident response, and ran internal penetration testing.
SOC Analyst, Help AG, Mar 2019 – Dec 2020
Monitored network security alerts; automated triage scripts in Python.
Education
B.Sc. Information Security, Khalifa University, 2018
Certifications
CISSP, CEH, CompTIA Security+
Skills
SIEM, Splunk, Incident response, Penetration testing, Python, Network security, ISO 27001""",
        "gold": {"name": "Omar Haddad", "email": "omar.haddad@example.ae", "phone": "+971 50 555 0147",
                 "location": "Dubai, UAE", "total_years_experience": 6.3,
                 "skills": ["SIEM", "Splunk", "Incident response", "Penetration testing", "Python", "Network security", "ISO 27001"],
                 "experience": [exp("Security Analyst", "Emirates NBD"), exp("SOC Analyst", "Help AG")],
                 "education": [edu("Khalifa University", "B.Sc.", "Information Security", 2018)],
                 "certifications": ["CISSP", "CEH", "CompTIA Security+"]},
    },
    {
        "id": "r13_ux_designer", "format": "txt",
        "text": """Lucía Fernández — UX/UI Designer
Madrid, Spain | lucia.fdz.design@example.es | +34 612 555 019

EXPERIENCE
2021/05 – 2025/04  UX/UI Designer, Cabify
                   Led the rider app redesign; built the design system in Figma.
2018/09 – 2021/04  Graphic Designer, Estudio Norte
                   Brand identities in Adobe Illustrator and Adobe Photoshop.

EDUCATION
2018  Grado en Diseño, Universidad Complutense de Madrid

CERTIFICATIONS
Google UX Design Certificate

SKILLS
Figma, Adobe Illustrator, Adobe Photoshop, User research, Prototyping, Design systems""",
        "gold": {"name": "Lucía Fernández", "email": "lucia.fdz.design@example.es", "phone": "+34 612 555 019",
                 "location": "Madrid, Spain", "total_years_experience": 6.6,
                 "skills": ["Figma", "Adobe Illustrator", "Adobe Photoshop", "User research", "Prototyping", "Design systems"],
                 "experience": [exp("UX/UI Designer", "Cabify"), exp("Graphic Designer", "Estudio Norte")],
                 "education": [edu("Universidad Complutense de Madrid", "Grado en Diseño", "Design", 2018)],
                 "certifications": ["Google UX Design Certificate"]},
    },
    {
        "id": "r14_ml_phd", "format": "docx",
        "text": """Dr. Wei Zhang
Seattle, WA · wei.zhang.ml@example.com · (206) 555-0110
Experience
Machine Learning Engineer, Nimbus AI — July 2021 to June 2025
Shipped LLM-based NLP features in PyTorch; ran MLOps pipelines on Kubernetes.
Applied Scientist Intern, Amazon — June 2019 to September 2019
Prototyped ranking models in TensorFlow.
Education
Ph.D. Computer Science, University of Washington, 2021
B.S. Computer Science, Tsinghua University, 2015
Skills
Python, PyTorch, TensorFlow, NLP, LLM, Kubernetes, MLOps, SQL""",
        "gold": {"name": "Wei Zhang", "email": "wei.zhang.ml@example.com", "phone": "(206) 555-0110",
                 "location": "Seattle, WA", "total_years_experience": 4.0,
                 "skills": ["Python", "PyTorch", "TensorFlow", "NLP", "LLM", "Kubernetes", "MLOps", "SQL"],
                 "experience": [exp("Machine Learning Engineer", "Nimbus AI"), exp("Applied Scientist Intern", "Amazon")],
                 "education": [edu("University of Washington", "Ph.D.", "Computer Science", 2021),
                               edu("Tsinghua University", "B.S.", "Computer Science", 2015)],
                 "certifications": []},
    },
    {
        "id": "r15_hr", "format": "txt",
        "text": """Priyanka Sharma
Gurugram, Haryana
priyanka.sharma.hr@example.in | +91 99999 55512

EXPERIENCE
HR Business Partner | Zomato | Oct 2020 – Sep 2025
Partnered with 3 business units on talent acquisition, performance management and employee relations.
HR Executive | Genpact | Jul 2017 – Sep 2020
Ran payroll inputs and maintained Workday HRIS records.

EDUCATION
MBA (Human Resources), Symbiosis Institute of Business Management, 2017

CERTIFICATIONS
SHRM-CP

SKILLS
Talent acquisition, HRIS, Employee relations, Payroll, Workday, Performance management""",
        "gold": {"name": "Priyanka Sharma", "email": "priyanka.sharma.hr@example.in", "phone": "+91 99999 55512",
                 "location": "Gurugram, Haryana", "total_years_experience": 8.2,
                 "skills": ["Talent acquisition", "HRIS", "Employee relations", "Payroll", "Workday", "Performance management"],
                 "experience": [exp("HR Business Partner", "Zomato"), exp("HR Executive", "Genpact")],
                 "education": [edu("Symbiosis Institute of Business Management", "MBA", "Human Resources", 2017)],
                 "certifications": ["SHRM-CP"]},
    },
    {
        "id": "r16_electrician", "format": "txt",
        "text": """MIKE O'BRIEN — Registered Electrician
Dublin, Ireland   mobrien.electric@example.ie   087 555 1234

Electrician, Kirby Group Engineering, 2014 - 2024
Industrial wiring and PLC programming for pharma plants; fault finding from blueprints and AutoCAD Electrical drawings.

Training
Electrical Apprenticeship (Level 6 Advanced Certificate), SOLAS, 2014

Certifications: Safe Electric Registered Electrician; Safe Pass

Skills: Industrial wiring, PLC programming, Fault finding, AutoCAD Electrical, Blueprint reading""",
        "gold": {"name": "Mike O'Brien", "email": "mobrien.electric@example.ie", "phone": "087 555 1234",
                 "location": "Dublin, Ireland", "total_years_experience": 10.0,
                 "skills": ["Industrial wiring", "PLC programming", "Fault finding", "AutoCAD Electrical", "Blueprint reading"],
                 "experience": [exp("Electrician", "Kirby Group Engineering")],
                 "education": [edu("SOLAS", "Level 6 Advanced Certificate", "Electrical Apprenticeship", 2014)],
                 "certifications": ["Safe Electric Registered Electrician", "Safe Pass"]},
    },
    {
        "id": "r17_support_lead", "format": "docx",
        "text": """Fatima Zahra El Amrani
Casablanca, Morocco | fatima.elamrani@example.ma | +212 661 555 024
Experience
Customer Support Team Lead — Teleperformance — Jan 2022 to Dec 2024
Led a team of 14 agents handling French and English tickets in Zendesk.
Customer Support Agent — Webhelp — Mar 2019 to Dec 2021
Resolved billing and account issues by phone and chat; logged cases in the CRM.
Education
Licence en Langues Étrangères Appliquées, Université Hassan II, 2018
Skills
Zendesk, Customer service, Team leadership, CRM, French, English, Arabic""",
        "gold": {"name": "Fatima Zahra El Amrani", "email": "fatima.elamrani@example.ma", "phone": "+212 661 555 024",
                 "location": "Casablanca, Morocco", "total_years_experience": 5.8,
                 "skills": ["Zendesk", "Customer service", "Team leadership", "CRM", "French", "English", "Arabic"],
                 "experience": [exp("Customer Support Team Lead", "Teleperformance"), exp("Customer Support Agent", "Webhelp")],
                 "education": [edu("Université Hassan II", "Licence", "Langues Étrangères Appliquées", 2018)],
                 "certifications": []},
    },
    {
        "id": "r18_java_skills_in_bullets", "format": "txt",
        "text": """Kenji Watanabe
Tokyo, Japan / kenji.w@example.jp / +81 90-5555-0134

Senior Software Engineer, Rakuten (Apr 2019 – Mar 2025)
Built order-management services in Java and Spring Boot backed by MySQL and Redis, deployed on Kubernetes.

Software Engineer, NTT Data (Apr 2016 – Mar 2019)
Maintained banking batch systems written in Java on Oracle databases.

B.Eng. Information Engineering, Osaka University, 2016
Oracle Certified Professional, Java SE 11 Developer""",
        "gold": {"name": "Kenji Watanabe", "email": "kenji.w@example.jp", "phone": "+81 90-5555-0134",
                 "location": "Tokyo, Japan", "total_years_experience": 9.0,
                 "skills": ["Java", "Spring Boot", "MySQL", "Redis", "Kubernetes", "Oracle"],
                 "experience": [exp("Senior Software Engineer", "Rakuten"), exp("Software Engineer", "NTT Data")],
                 "education": [edu("Osaka University", "B.Eng.", "Information Engineering", 2016)],
                 "certifications": ["Oracle Certified Professional, Java SE 11 Developer"]},
    },
    {
        "id": "r19_marketing", "format": "docx",
        "text": """Hannah Becker
Berlin, Germany
hannah.becker@example.de · +49 151 5555 0198
Work Experience
Performance Marketing Manager, Zalando (06/2021 – 05/2025)
Managed €3M/yr across Google Ads and Meta Ads; A/B testing of landing pages.
Online Marketing Specialist, Delivery Hero (01/2019 – 05/2021)
SEO and SEM campaigns; weekly Google Analytics and Excel reporting.
Education
M.A. Marketing, Humboldt University of Berlin, 2018
Certifications
Google Ads Search Certification
Skills
Google Ads, Meta Ads, SEO, SEM, Google Analytics, A/B testing, Excel""",
        "gold": {"name": "Hannah Becker", "email": "hannah.becker@example.de", "phone": "+49 151 5555 0198",
                 "location": "Berlin, Germany", "total_years_experience": 6.4,
                 "skills": ["Google Ads", "Meta Ads", "SEO", "SEM", "Google Analytics", "A/B testing", "Excel"],
                 "experience": [exp("Performance Marketing Manager", "Zalando"), exp("Online Marketing Specialist", "Delivery Hero")],
                 "education": [edu("Humboldt University of Berlin", "M.A.", "Marketing", 2018)],
                 "certifications": ["Google Ads Search Certification"]},
    },
    {
        "id": "r20_civil_two_column", "format": "txt",
        "text": """AHMED SIDDIQUI                              CIVIL ENGINEER
Karachi, Pakistan                           EXPERIENCE
ahmed.siddiqui.ce@example.pk                Project Engineer, Descon Engineering
+92 300 5550177                             Jan 2023 – Jun 2025
                                            Planned a 12-storey build in Primavera P6.
SKILLS                                      Site Engineer, Habib Construction
AutoCAD                                     Jan 2018 – Dec 2022
Primavera P6                                Structural checks in STAAD Pro; quantity surveying.
STAAD Pro
Quantity surveying                          EDUCATION
Project management                          B.E. Civil Engineering,
                                            NED University of Engineering and Technology, 2017
CERTIFICATIONS
PMP
PEC Registered Engineer""",
        "gold": {"name": "Ahmed Siddiqui", "email": "ahmed.siddiqui.ce@example.pk", "phone": "+92 300 5550177",
                 "location": "Karachi, Pakistan", "total_years_experience": 7.5,
                 "skills": ["AutoCAD", "Primavera P6", "STAAD Pro", "Quantity surveying", "Project management"],
                 "experience": [exp("Project Engineer", "Descon Engineering"), exp("Site Engineer", "Habib Construction")],
                 "education": [edu("NED University of Engineering and Technology", "B.E.", "Civil Engineering", 2017)],
                 "certifications": ["PMP", "PEC Registered Engineer"]},
    },
]


def _write_docx(path: Path, text: str) -> None:
    import docx

    document = docx.Document()
    table_rows = [line for line in text.splitlines() if line.startswith("| ")]
    if table_rows:  # lines starting with "| " become a 2-column table at the top
        table = document.add_table(rows=0, cols=2)
        for line in table_rows:
            cells = [c.strip() for c in line.strip("| ").split(" | ", 1)] + [""]
            row = table.add_row().cells
            row[0].text, row[1].text = cells[0], cells[1]
    for line in text.splitlines():
        if not line.startswith("| "):
            document.add_paragraph(line)
    document.save(path)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for r in RESUMES:
        src = OUT / f"{r['id']}.{r['format']}"
        if r["format"] == "docx":
            _write_docx(src, r["text"])
        else:
            src.write_text(r["text"], encoding="utf-8")
        (OUT / f"{r['id']}.gold.json").write_text(json.dumps(r["gold"], ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(RESUMES)} resumes to {OUT}")


if __name__ == "__main__":
    main()
