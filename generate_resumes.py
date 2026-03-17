from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

def create_resume(filename, content):
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    text_object = c.beginText(50, height - 50)
    text_object.setFont("Helvetica", 12)
    
    for line in content.split('\n'):
        text_object.textLine(line)
        
    c.drawText(text_object)
    c.save()

data_dir = "data/resumes"
os.makedirs(data_dir, exist_ok=True)

resume_1 = """
Alice Python
Senior Software Engineer
Email: alice@example.com

Summary:
Experienced Python Developer with 6+ years of experience in building scalable web applications and microservices.
Proficient in FastAPI, Django, and cloud technologies.

Experience:
Senior Developer at TechCorp (2020-Present)
- Designed and implemented RESTful APIs using FastAPI.
- Optimized database queries in PostgreSQL, reducing latency by 30%.
- Deployed services to AWS using Docker and Kubernetes.
- Mentored junior developers.

Developer at WebSol (2017-2020)
- Developed backend services using Flask.
- Integrated Redis for caching.
- Worked with CI/CD pipelines (Jenkins, GitHub Actions).

Skills:
- Languages: Python, JavaScript, SQL
- Frameworks: FastAPI, Django, Flask
- Databases: PostgreSQL, Redis, MongoDB
- Cloud: AWS (EC2, S3, RDS), Docker, Kubernetes
"""

resume_2 = """
Bob Java
Software Engineer
Email: bob@example.com

Summary:
Java Developer with 4 years of experience in enterprise application development.
Strong background in Spring Boot and Microservices.

Experience:
Software Engineer at EnterpriseSol (2019-Present)
- Developed microservices using Spring Boot.
- Managed Oracle databases.
- Deployed applications to Azure.

Skills:
- Languages: Java, Kotlin, SQL
- Frameworks: Spring Boot, Hibernate
- Databases: Oracle, MySQL
- Cloud: Azure
"""

resume_3 = """
Charlie Junior
Junior Python Developer
Email: charlie@example.com

Summary:
Recent Computer Science graduate with a passion for Python and AI.
Completed several projects using LangChain and OpenAI.

Experience:
Intern at AIStartup (2023)
- Built a chatbot using LangChain and OpenAI API.
- Assisted in data preprocessing for ML models.

Projects:
- Resume Screener: Built a simple resume screener using Python and NLP.
- Weather App: Created a weather app using Flask.

Skills:
- Languages: Python, C++
- Frameworks: Flask, LangChain
- Concepts: NLP, Machine Learning
"""

create_resume(os.path.join(data_dir, "alice_python.pdf"), resume_1)
create_resume(os.path.join(data_dir, "bob_java.pdf"), resume_2)
create_resume(os.path.join(data_dir, "charlie_junior.pdf"), resume_3)

print("Generated 3 sample resumes in data/resumes/")
