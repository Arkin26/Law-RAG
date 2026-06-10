#!/usr/bin/env python3
"""Seed LegalMind with 3 sample cases and 15 legal PDFs."""

import asyncio
import sys
import tempfile
from io import BytesIO
from pathlib import Path

from httpx import ASGITransport, AsyncClient
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app, lifespan  # noqa: E402

CASES = [
    {
        "name": "Acme-TechCorp NDA & Confidentiality Dispute 2024",
        "description": "Mutual NDA dispute between Acme Industries and TechCorp over alleged breach of Section 3.",
        "case_type": "NDA",
        "documents": {
            "acme_techcorp_nda_2024.pdf": [
                "MUTUAL NON-DISCLOSURE AGREEMENT",
                "This Mutual Non-Disclosure Agreement ('Agreement') is entered into as of March 15, 2024, "
                "by and between Acme Industries, Inc. ('Acme'), a Delaware corporation, and TechCorp Solutions LLC "
                "('TechCorp'), a California limited liability company.",
                "Section 1 — Definition of Confidential Information. 'Confidential Information' means all non-public "
                "technical data, trade secrets, know-how, research, product plans, products, services, customers, "
                "customer lists, markets, software, developments, inventions, processes, formulas, technology, designs, "
                "drawings, engineering, hardware configuration information, marketing, finances, or other business "
                "information disclosed by either party.",
                "Section 2 — Obligations. Each party agrees to hold Confidential Information in strict confidence "
                "and not to disclose such information to any third party without prior written consent of the disclosing party.",
                "Section 3 — Confidentiality Period. The receiving party shall maintain confidentiality of all "
                "Confidential Information for a period of five (5) years from the date of disclosure. Section 3.1 "
                "prohibits reverse engineering of any disclosed prototypes. Section 3.2 requires immediate notification "
                "of any unauthorized disclosure within forty-eight (48) hours.",
                "Section 4 — Termination. Either party may terminate this Agreement with thirty (30) days written "
                "notice to the other party. Upon termination, each party shall return or destroy all Confidential Information.",
                "Section 5 — Governing Law. This Agreement shall be governed by the laws of the State of Delaware, "
                "without regard to conflict of law principles.",
                "IN WITNESS WHEREOF, the parties have executed this Agreement as of the date first written above.",
                "Signed: James Whitfield, CEO, Acme Industries, Inc. | Signed: Sarah Chen, CTO, TechCorp Solutions LLC",
            ],
            "acme_breach_notice_2024.pdf": [
                "FORMAL BREACH NOTICE",
                "Date: September 12, 2024",
                "To: TechCorp Solutions LLC, Attn: Legal Department, 4400 Innovation Drive, San Jose, CA 95134",
                "From: Acme Industries, Inc., Legal Counsel, 1200 Commerce Blvd, Wilmington, DE 19801",
                "Re: Breach of Section 3 of Mutual NDA dated March 15, 2024",
                "Dear Counsel:",
                "Acme Industries hereby provides formal written notice that TechCorp Solutions LLC has materially "
                "breached Section 3 of the Mutual Non-Disclosure Agreement executed on March 15, 2024.",
                "Specific Allegation: On August 28, 2024, TechCorp disclosed Acme's proprietary chipset architecture "
                "(Project Falcon specifications) to Nova Semiconductor at a trade demonstration in Austin, Texas, "
                "without Acme's prior written consent, in direct violation of Section 3.1 and Section 3.2.",
                "Acme demands that TechCorp: (1) cease all further disclosure immediately; (2) provide a written "
                "accounting of all persons who received the Confidential Information; and (3) confirm destruction "
                "of all copies within ten (10) business days.",
                "Failure to cure this breach within fifteen (15) days may result in Acme pursuing all available "
                "legal remedies, including injunctive relief and damages exceeding $2,500,000.",
                "Respectfully, /s/ Margaret Holloway, General Counsel, Acme Industries, Inc.",
            ],
            "techcorp_response_letter.pdf": [
                "TECHCORP SOLUTIONS LLC — LEGAL RESPONSE",
                "Date: September 26, 2024",
                "To: Margaret Holloway, General Counsel, Acme Industries, Inc.",
                "Re: Response to Breach Notice dated September 12, 2024",
                "Dear Ms. Holloway:",
                "TechCorp Solutions LLC categorically disputes Acme's allegations of breach under Section 3 "
                "of the Mutual NDA dated March 15, 2024.",
                "TechCorp denies any wrongdoing. The demonstration referenced in your notice displayed only "
                "publicly available benchmark data. No Project Falcon specifications, trade secrets, or proprietary "
                "chipset architecture was disclosed to Nova Semiconductor or any third party.",
                "TechCorp maintains that all Confidential Information received from Acme has been handled in "
                "strict accordance with Section 3 obligations. Internal audit logs (Exhibit A) confirm no unauthorized "
                "transmission of Acme documents occurred on or about August 28, 2024.",
                "TechCorp does not admit to any breach, liability, or obligation to pay damages. TechCorp proposes "
                "good-faith discussions to resolve this misunderstanding without litigation.",
                "Respectfully, /s/ David Park, VP Legal Affairs, TechCorp Solutions LLC",
            ],
            "acme_evidence_memo.pdf": [
                "INTERNAL MEMORANDUM — PRIVILEGED AND CONFIDENTIAL",
                "To: Acme Industries Litigation Team",
                "From: Internal Investigations Unit",
                "Date: October 3, 2024",
                "Subject: Evidence Summary — TechCorp NDA Breach",
                "1. Witness Statement: Maria Gonzalez (Acme sales engineer) observed TechCorp engineer Tom Reeves "
                "displaying a slide titled 'Falcon Die Layout' containing Acme-internal part numbers at the Austin demo.",
                "2. Email Chain: September 2, 2024 email from tom.reeves@techcorp.com to vendor@novasemi.com with "
                "subject 'Demo Materials' and attachment 'falcon_specs_draft.pdf' (metadata confirms Acme watermark).",
                "3. Financial Impact: Preliminary damages estimate of $2,500,000 based on lost competitive advantage "
                "in the Q4 2024 enterprise server market.",
                "4. Recommended Action: Proceed to formal demand letter and consider mediation per Section 6 of NDA.",
                "5. Document Retention: Preserve all communications between Acme and TechCorp from March 2024 to present.",
            ],
            "mediation_agreement.pdf": [
                "MEDIATION AGREEMENT",
                "This Mediation Agreement is entered into on November 1, 2024, between Acme Industries, Inc. "
                "and TechCorp Solutions LLC regarding the dispute arising from the Mutual NDA dated March 15, 2024.",
                "Article 1 — Mediator. The parties agree to mediation before Hon. Patricia Ellis (ret.), "
                "JAMS Mediation, San Francisco, California.",
                "Article 2 — Scope. Mediation shall address all claims related to the alleged Section 3 breach "
                "notice dated September 12, 2024, and TechCorp's response dated September 26, 2024.",
                "Article 3 — Confidentiality of Mediation. All mediation communications are confidential and "
                "inadmissible in any subsequent arbitration or litigation.",
                "Article 4 — Binding Effect. Any settlement reached shall be reduced to writing and signed by both parties.",
                "Article 5 — Costs. Each party shall bear its own legal fees; mediator fees split equally.",
                "Article 6 — Governing Law. Delaware law governs this Mediation Agreement.",
                "Signed: Acme Industries, Inc. | TechCorp Solutions LLC",
            ],
        },
    },
    {
        "name": "GlobalCorp Acquisition of NovaTech Inc. 2023",
        "description": "Acquisition of NovaTech by GlobalCorp including due diligence and closing conditions.",
        "case_type": "Acquisition",
        "documents": {
            "term_sheet_globalcorp_novatech.pdf": [
                "NON-BINDING TERM SHEET",
                "Date: June 10, 2023",
                "Parties: GlobalCorp International plc ('Buyer') and NovaTech Inc. ('Target')",
                "Transaction: Stock purchase of 100% of outstanding shares of NovaTech Inc.",
                "Purchase Price: $47,000,000 in cash at closing, subject to customary adjustments.",
                "Structure: All-cash acquisition; NovaTech shareholders receive $23.50 per share.",
                "Conditions Precedent: Satisfactory completion of due diligence, board approval, regulatory clearance.",
                "Exclusivity: 60-day exclusivity period from signing of this term sheet.",
                "Governing Law: State of New York.",
                "This term sheet is non-binding except for exclusivity, confidentiality, and governing law provisions.",
            ],
            "due_diligence_report.pdf": [
                "CONFIDENTIAL DUE DILIGENCE REPORT",
                "Prepared for: GlobalCorp International plc",
                "Target: NovaTech Inc.",
                "Date: August 15, 2023",
                "Executive Summary: NovaTech holds 14 issued patents in edge-computing AI accelerators. "
                "Headcount: 127 employees (98 engineering, 29 G&A/sales). Annual recurring revenue: $18.2M.",
                "Intellectual Property: Patent portfolio valued at approximately $12M. No pending infringement claims.",
                "Liabilities: Outstanding convertible notes of $3.1M. Pending lease obligations of $890,000 through 2026.",
                "Key Risk: Customer concentration — 42% of revenue from two enterprise clients.",
                "Recommendation: Proceed with acquisition at stated $47M price subject to closing conditions.",
            ],
            "stock_purchase_agreement.pdf": [
                "STOCK PURCHASE AGREEMENT",
                "This Stock Purchase Agreement dated October 1, 2023 is between GlobalCorp International plc "
                "('Purchaser') and the shareholders of NovaTech Inc. ('Sellers').",
                "Section 2.1 — Purchase Price. Total consideration of $47,000,000 payable in cash at Closing.",
                "Section 3 — Representations and Warranties. Sellers represent that financial statements are accurate, "
                "all material contracts have been disclosed, and no undisclosed litigation exists.",
                "Section 4 — Indemnification. Sellers shall indemnify Purchaser for breaches of representations "
                "up to 15% of Purchase Price ($7,050,000) for eighteen (18) months post-Closing.",
                "Section 5 — Governing Law. This Agreement is governed by New York law.",
                "Section 6 — Survival. Fundamental representations survive for three (3) years.",
            ],
            "employee_retention_plan.pdf": [
                "NOVATECH EMPLOYEE RETENTION PLAN",
                "Effective upon Closing of GlobalCorp acquisition, October 1, 2023.",
                "Purpose: Retain key NovaTech engineering talent through transition period.",
                "Retention Bonuses:",
                "— VP Engineering (Dr. Lisa Okonkwo): $250,000 bonus payable 12 months post-Closing.",
                "— Lead Architects (3 positions): $120,000 each, payable 6 months post-Closing.",
                "— Senior Engineers (8 positions): $50,000 each, payable 6 months post-Closing.",
                "Total Retention Pool: $1,110,000.",
                "Conditions: Employee must remain employed and in good standing on payment date.",
                "Acceleration: Bonuses accelerate upon termination without cause within retention period.",
            ],
            "closing_conditions_checklist.pdf": [
                "CLOSING CONDITIONS CHECKLIST — GLOBALCORP / NOVATECH",
                "Target Closing Date: October 1, 2023",
                "Condition 1: HSR Antitrust Clearance — Status: OBTAINED (September 18, 2023)",
                "Condition 2: Third-Party Consents — All material customer consents obtained.",
                "Condition 3: No Material Adverse Change — Confirmed as of September 28, 2023.",
                "Condition 4: Officer Certificates — Delivered by both parties.",
                "Condition 5: Legal Opinions — Delaware and New York counsel opinions received.",
                "Condition 6: Employee Retention Agreements — 14 of 14 key employees signed.",
                "Condition 7: Payoff of Convertible Notes — $3,100,000 wire confirmed.",
                "All conditions satisfied. Closing authorized.",
            ],
        },
    },
    {
        "name": "Sharma vs Pinnacle Tech — Employment Dispute 2024",
        "description": "Wrongful termination and non-compete dispute between Ravi Sharma and Pinnacle Tech.",
        "case_type": "Employment Dispute",
        "documents": {
            "sharma_employment_contract.pdf": [
                "EMPLOYMENT AGREEMENT",
                "This Employment Agreement dated January 8, 2021 is between Pinnacle Tech Corporation "
                "('Company') and Ravi Sharma ('Employee').",
                "Position: Senior Software Architect, reporting to CTO.",
                "Compensation: Base salary $185,000 per annum plus annual performance bonus target of 20%.",
                "Section 7 — Non-Compete. For twelve (12) months following termination, Employee shall not "
                "directly or indirectly engage in competing AI infrastructure products within 50 miles of Company HQ.",
                "Section 8 — IP Assignment. Employee assigns all inventions, code, and work product created "
                "during employment to Company.",
                "Section 9 — Termination. Company may terminate for cause immediately. Without cause requires "
                "thirty (30) days notice or pay in lieu.",
                "Section 10 — Governing Law. California law governs, except non-compete enforceability.",
            ],
            "termination_letter.pdf": [
                "PINNACLE TECH CORPORATION",
                "Date: March 14, 2024",
                "To: Ravi Sharma",
                "Re: Termination of Employment",
                "Dear Mr. Sharma:",
                "This letter confirms that your employment with Pinnacle Tech Corporation is terminated "
                "effective March 14, 2024, for performance-related reasons.",
                "Specifically, you failed to meet Q1 2024 delivery milestones for Project Atlas despite "
                "repeated performance improvement plans initiated on January 22, 2024 and February 19, 2024.",
                "Your final paycheck, including accrued vacation (12 days), will be processed within 14 days.",
                "You are reminded of your ongoing obligations under Sections 7 and 8 of your Employment Agreement.",
                "Sincerely, /s/ Helen Torres, VP Human Resources, Pinnacle Tech Corporation",
            ],
            "sharma_complaint_filing.pdf": [
                "SUPERIOR COURT OF CALIFORNIA — COMPLAINT FOR WRONGFUL TERMINATION",
                "Plaintiff: Ravi Sharma",
                "Defendant: Pinnacle Tech Corporation",
                "Case No. CGC-24-612847 | Filed: April 2, 2024",
                "FIRST CAUSE OF ACTION — Wrongful Termination in Violation of Public Policy.",
                "Plaintiff alleges termination was retaliatory for reporting security vulnerabilities "
                "in Project Atlas to the California Attorney General on March 1, 2024.",
                "SECOND CAUSE OF ACTION — Breach of Implied Covenant of Good Faith.",
                "THIRD CAUSE OF ACTION — Declaratory Relief re Non-Compete Unenforceability.",
                "Plaintiff seeks damages exceeding $500,000, reinstatement or front pay, and declaration "
                "that Section 7 non-compete is void under California Business and Professions Code Section 16600.",
                "Jury trial demanded.",
            ],
            "pinnacle_defense_brief.pdf": [
                "DEFENDANT PINNACLE TECH CORPORATION'S OPPOSITION TO MOTION FOR PRELIMINARY INJUNCTION",
                "Case: Sharma vs Pinnacle Tech, CGC-24-612847",
                "Pinnacle argues Plaintiff's wrongful termination claim fails because termination was for "
                "documented performance deficiencies, not whistleblower retaliation.",
                "Exhibit B: Performance reviews rating Sharma 'Below Expectations' in Q4 2023 and Q1 2024.",
                "Exhibit C: Email from March 10, 2024 showing Sharma missed critical Atlas deployment deadline.",
                "Pinnacle maintains Section 7 non-compete is ancillary to valid IP assignment and enforceable "
                "to the extent permitted by California law.",
                "Pinnacle requests dismissal of retaliatory termination claim with prejudice.",
            ],
            "witness_statements.pdf": [
                "WITNESS STATEMENTS — SHARMA VS PINNACLE TECH",
                "Statement 1 — Anika Desai, Software Engineer:",
                "I worked with Ravi Sharma on Project Atlas. Ravi raised security concerns about unencrypted "
                "API keys in production on February 28, 2024. Manager dismissed concerns in team meeting March 4, 2024.",
                "Statement 2 — Marcus Lee, DevOps Lead:",
                "Ravi completed 94% of his Q1 sprint commitments. The missed deadline on March 10 was caused by "
                "upstream dependency delays from another team, not Ravi's individual performance.",
                "Statement 3 — Priya Nair, Former HR Business Partner:",
                "I was present when VP Torres instructed HR to 'fast-track Sharma's exit' on March 8, 2024, "
                "one week after Ravi's whistleblower report. No prior formal termination documentation existed.",
            ],
        },
    },
]


def build_pdf_bytes(pages_content: list[str]) -> bytes:
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=0.75 * inch, bottomMargin=0.75 * inch)
    styles = getSampleStyleSheet()
    body = ParagraphStyle(
        "LegalBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        spaceAfter=10,
    )
    title_style = ParagraphStyle(
        "LegalTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        spaceAfter=16,
    )

    story = []
    for page_index, page_text in enumerate(pages_content):
        if page_index > 0:
            story.append(PageBreak())
        paragraphs = [p.strip() for p in page_text.split("\n") if p.strip()]
        for para_index, para in enumerate(paragraphs):
            style = title_style if page_index == 0 and para_index == 0 else body
            story.append(Paragraph(para.replace("&", "&amp;"), style))
            story.append(Spacer(1, 6))

    doc.build(story)
    return buffer.getvalue()


async def seed() -> None:
    async with lifespan(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://seed", timeout=300.0) as client:
            existing = await client.get("/cases")
            if existing.status_code == 200 and existing.json().get("total", 0) >= 3:
                print("Cases already seeded — skipping.")
                return

            cases_created = 0
            docs_uploaded = 0

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                for case_def in CASES:
                    case_resp = await client.post(
                        "/cases",
                        json={
                            "name": case_def["name"],
                            "description": case_def["description"],
                            "case_type": case_def["case_type"],
                            "tenant_id": "default",
                        },
                    )
                    case_resp.raise_for_status()
                    case_id = case_resp.json()["id"]
                    cases_created += 1

                    for filename, content in case_def["documents"].items():
                        pdf_bytes = build_pdf_bytes(content)
                        pdf_path = tmp_path / filename
                        pdf_path.write_bytes(pdf_bytes)

                        with pdf_path.open("rb") as pdf_file:
                            upload_resp = await client.post(
                                "/documents/upload",
                                data={"case_id": case_id, "tenant_id": "default"},
                                files={"file": (filename, pdf_file, "application/pdf")},
                            )
                        upload_resp.raise_for_status()
                        docs_uploaded += 1

            print(f"✓ Created {cases_created} cases, uploaded {docs_uploaded} documents")


if __name__ == "__main__":
    asyncio.run(seed())
