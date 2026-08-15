"""
Generates sample PDF and DOCX files in data/samples/ for instant benchmark testing and demo.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import docx
import pypdf

from config.settings import SAMPLES_DIR


def generate_samples():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Generate cloud_computing_notes.docx
    doc = docx.Document()
    doc.add_heading("Cloud Computing Architecture & Service Models", level=1)
    doc.add_paragraph("Cloud computing delivers on-demand computing services—including servers, storage, databases, networking, software, and analytics—over the Internet.")
    doc.add_heading("1. Core Service Models", level=2)
    doc.add_paragraph("Infrastructure as a Service (IaaS): Provides virtualized compute, storage, and networking on demand (e.g. AWS EC2, Google Compute Engine).")
    doc.add_paragraph("Platform as a Service (PaaS): Provides managed runtimes for developing and running apps without managing servers (e.g. AWS Elastic Beanstalk, Heroku).")
    doc.add_paragraph("Software as a Service (SaaS): Delivers complete software apps accessible over web browsers (e.g. Google Workspace, Microsoft 365).")
    doc.add_heading("2. Deployment Models", level=2)
    doc.add_paragraph("Public Cloud: Infrastructure owned by third-party cloud providers.")
    doc.add_paragraph("Private Cloud: Infrastructure dedicated solely to a single enterprise.")
    doc.add_paragraph("Hybrid Cloud: Integrates public and private clouds with shared data management.")
    doc.add_heading("3. Key Cloud Metrics", level=2)
    table = doc.add_table(rows=4, cols=3)
    table.cell(0, 0).text = "Metric"
    table.cell(0, 1).text = "Target"
    table.cell(0, 2).text = "Description"
    table.cell(1, 0).text = "High Availability (HA)"
    table.cell(1, 1).text = "99.99% Uptime"
    table.cell(1, 2).text = "Multi-AZ fault tolerance"
    table.cell(2, 0).text = "Recovery Point Objective (RPO)"
    table.cell(2, 1).text = "< 15 Minutes"
    table.cell(2, 2).text = "Maximum acceptable data loss"
    table.cell(3, 0).text = "Recovery Time Objective (RTO)"
    table.cell(3, 1).text = "< 1 Hour"
    table.cell(3, 2).text = "Maximum acceptable downtime"
    doc.save(SAMPLES_DIR / "cloud_computing_notes.docx")

    # 2. Generate devops_fundamentals.docx
    doc2 = docx.Document()
    doc2.add_heading("DevOps Engineering & CI/CD Pipelines", level=1)
    doc2.add_paragraph("DevOps integrates software development (Dev) and IT operations (Ops) to shorten development lifecycles and provide continuous delivery with high software quality.")
    doc2.add_heading("Core Pillars", level=2)
    doc2.add_paragraph("1. Continuous Integration (CI): Developers frequently merge code into a shared repository with automated unit tests and linting.")
    doc2.add_paragraph("2. Continuous Deployment (CD): Automated release pipelines deploying tested code into staging and production clusters.")
    doc2.add_paragraph("3. Infrastructure as Code (IaC): Provisioning cloud infrastructure using declarative definitions such as Terraform and Ansible.")
    doc2.add_paragraph("4. DORA Metrics: Deployment Frequency, Lead Time for Changes, Change Failure Rate, and Mean Time to Restore (MTTR).")
    doc2.save(SAMPLES_DIR / "devops_fundamentals.docx")

    print(f"Generated sample files in {SAMPLES_DIR}")


if __name__ == "__main__":
    generate_samples()
