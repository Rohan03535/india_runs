"""
labels_gold.py — Independent gold-tier labels for the 95-candidate gold set.

These tiers were assigned by reading each candidate's CAREER NARRATIVE
(title + company + summary + role descriptions) against the JD, and are
METHODOLOGICALLY INDEPENDENT of the production feature pipeline: no feature
value, labeling-function output, or model score was consulted. Self-reported
skills were explicitly discounted (the dataset's keyword-stuffing trap).

Labeling principles applied (organizers' rubric + JD disqualifiers):
  * Coherence over keywords: a profile is only as strong as the consistent story
    told by title+company+summary+descriptions. Recycled/contradictory
    boilerplate descriptions were treated as noise; the title+company+summary
    carry the honest signal.
  * Hard disqualifiers -> tier 0: non-tech career (marketing/sales/HR/accountant/
    designer/PM/BA/ops/mech/civil), services-only career (TCS/Infosys/Wipro/...),
    CV/speech-primary, impossible/honeypot (YOE vs summary/role-duration
    contradictions).
  * Domain core (the JD's must-have): shipped ranking / search / retrieval /
    recsys at a PRODUCT company, with an evaluation framework, pre-LLM ML depth.
  * Availability + location (JD down-weights): outside India + no relocation, or
    not-open + low response + inactivity, cap the tier even for strong skills.

Tier = (0-5). Rationale references the specific signal that set the tier.
Run:  python eval/gold/labels_gold.py   -> writes labels_gold.json (+ fills CSV)
"""

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent

# cid -> (tier, rationale)
GOLD = {
    "CAND_0008425": (4, "Elite ranking/retrieval at Ola/Zomato/Amazon (hybrid BM25+dense, LTR, Pinecone), pre-LLM ML, India, open — but 90-day notice is a real soft gap for a sub-30-day-preferred startup."),
    "CAND_0046526": (2, "Ola recsys is light (collab-filtering) and prior role is pure CV image-moderation; based in Singapore. Adjacent, not the IR/ranking core."),
    "CAND_0054546": (3, "Razorpay product co, available, but single role is NLP sentiment/doc-classification + churn — no ranking/search/recsys or eval-framework must-have."),
    "CAND_0025971": (1, "'Junior ML' with CV + forecasting + churn, no IR/ranking; New York, not open to work, 0.34 response, 120-day notice."),
    "CAND_0033290": (0, "Disqualified: Mechanical Engineer / accounting / sales career; AI degree + skills are planted. Not open, 0.26 response."),
    "CAND_0056881": (3, "Zomato product co with one Adobe ranking role, but current work is churn/MLOps, only 4.5 YOE, and not open to work."),
    "CAND_0020968": (1, "Backend/QA/DevOps career, no ML; 0.13 response, not open, 120-day notice."),
    "CAND_0068811": (5, "Textbook fit: recsys (Freshworks 10M users), ranking/LTR (Meesho), RAG (Yellow.ai), pre-LLM search at Salesforce; 8 YOE, Pune, open, 30-day notice."),
    "CAND_0024620": (3, "Ranking/recsys narrative is real but based in New York (no visa sponsorship), current role only 14mo, 0.41 response."),
    "CAND_0048660": (2, "NLP classification + forecasting, no ranking/search core; Singapore, 0.32 response."),
    "CAND_0075755": (0, "Disqualified: Graphic Designer with content/marketing/mechanical career; services co; AI degree planted."),
    "CAND_0007413": (0, "Disqualified: Business Analyst / marketing / consulting career; not open, 0.25 response."),
    "CAND_0037944": (4, "Vedantu ranking models + offline-online correlation, PolicyBazaar RAG, IISc, India, open, 30-day notice — soft gaps: 4.9 YOE and mid-tier product co."),
    "CAND_0017960": (5, "Strong recsys/ranking at Nykaa, Wysa, Sarvam (XGBoost/LightGBM, offline-online), pre-LLM, IIT Delhi, 7.7 YOE, India, open, responsive."),
    "CAND_0071939": (1, "CV-primary: both roles are image-moderation/ResNet; JD explicitly down-ranks CV-primary without NLP/IR."),
    "CAND_0041075": (1, "QA/DevOps/full-stack at services co (Cognizant/Wipro), no ML; not open, 120-day notice."),
    "CAND_0046004": (0, "Disqualified: Operations Manager / accounting / HR career."),
    "CAND_0042029": (4, "Flipkart ranking models + semantic search, Observe.AI ML, pre-LLM, Delhi, 6.5 YOE — single soft gap: not open to work."),
    "CAND_0096034": (1, "QA/full-stack at services co (Infosys/Capgemini/Tech Mahindra), no ML; not open, 0.30 response."),
    "CAND_0005673": (1, "Cloud/backend/frontend career, AI only self-learner level; no ML in roles."),
    "CAND_0032358": (0, "Disqualified: Content Writer / accounting / PM career; Seattle, not open, 0.32 response."),
    "CAND_0081053": (4, "Salesforce recsys (10M users) + NLP at product cos, IIT Madras, India, open, 0.83 response — current Glance role is churn/MLOps and 90-day notice keep it off 5."),
    "CAND_0071974": (5, "Elite: Netflix ranking pipeline (embeddings→Pinecone→LTR), Meta staff, Mad Street Den recsys; pre-LLM, NIT Warangal, 7.8 YOE, India, open, responsive."),
    "CAND_0071858": (0, "Disqualified: Project Manager / BA / marketing / accountant career; not open."),
    "CAND_0041233": (1, "Junior (3.1 YOE) forecasting/fraud-engineering, no IR; San Francisco."),
    "CAND_0074159": (1, "QA/backend at services co (Wipro/Tech Mahindra), 2.8 YOE, no ML; 0.13 response, not open."),
    "CAND_0098389": (0, "Disqualified: Project Manager / mechanical / ops career; Singapore, not open, 0.09 response."),
    "CAND_0081484": (0, "Disqualified: Graphic Designer with a sales-described role; ML degree+skills planted."),
    "CAND_0087413": (2, "Razorpay product co but pure data-engineering (Airflow/Spark/dbt/Snowflake); self-states wants to move into ML — no ML core yet."),
    "CAND_0037566": (4, "LinkedIn + Paytm product cos, owns eval framework, India, open, 15-day notice — but demonstrated work is narrowly RAG-chatbot, light on classic ranking depth."),
    "CAND_0096142": (4, "upGrad ranking + BYJU'S recsys (10M), IIIT-B, India, open, responsive — 120-day notice and edtech-only depth are the soft gaps."),
    "CAND_0053734": (0, "Disqualified: Sales/marketing/designer career; impossible 151-month role duration (data artifact), not open."),
    "CAND_0032973": (2, "Analytics/data-engineering (Snowflake/dbt) with services history (Cognizant/Tech Mahindra); self-states ML is not core."),
    "CAND_0040887": (3, "Netflix semantic search + Unacademy RAG is real domain, but Toronto (no sponsorship) and only 4.7 YOE cap it."),
    "CAND_0057701": (3, "Verloop recsys/ranking is relevant but single short role, 4.1 YOE, small company, 120-day notice."),
    "CAND_0046689": (0, "Disqualified: Business Analyst / ops / sales career; 2.3 YOE, Toronto."),
    "CAND_0071900": (0, "Disqualified: Accountant / ops / marketing career; CS PhD + ML skills planted; not open."),
    "CAND_0026647": (2, "PharmEasy product co but role is analytics-engineering with only ~30% lightweight ML; data-infra focus."),
    "CAND_0065991": (2, "Haptik/Genpact work is forecasting + fraud-detection engineering; strong edu (BITS/IIT-B) but no ranking/search/recsys core."),
    "CAND_0043860": (3, "Aganitha recsys (collab-filtering) is relevant and 6.1 YOE at product/AI cos, but light depth and a CV role; open, responsive."),
    "CAND_0095213": (2, "Genpact AI (services) forecasting/churn; no ranking/search; not open."),
    "CAND_0088025": (4, "Elite ranking/retrieval at Yellow.ai + Niramai + Genpact (embedding search migration), pre-LLM, India, open — 90-day notice is the soft gap; 'Staff' x3 a mild title-chaser hint."),
    "CAND_0016000": (1, "Full-stack/frontend, 2.0 YOE, no ML; Sydney."),
    "CAND_0038328": (2, "Junior recsys-lite (collab-filtering) + CV history; 4.0 YOE, not open to work."),
    "CAND_0097834": (2, "Data-pipeline engineering, 2.0 YOE, no ML core; not open."),
    "CAND_0078002": (5, "Strong ranking/recsys at Meta + Genpact (10M) + CRED, pre-LLM, NIT Trichy/IIT-G, 6.3 YOE, India, open, 0.86 response, 60-day notice."),
    "CAND_0065350": (1, "Frontend/backend career at services-ish cos, no ML; 0.24 response, not open."),
    "CAND_0054892": (1, "Backend/QA, 3.5 YOE, no ML; not open, 150-day notice."),
    "CAND_0096209": (2, "Glance recsys-lite + CV/fraud history; junior 4.2 YOE, light depth despite open/responsive."),
    "CAND_0056028": (1, "Software/QA/cloud at services co (TCS/Infosys), no ML."),
    "CAND_0062958": (0, "Disqualified: HR Manager / sales / civil career; London, inactive since 2025-10."),
    "CAND_0027013": (0, "Disqualified: Content Writer with a sales-described role; 0.10 response, not open."),
    "CAND_0019382": (0, "Disqualified: Graphic Designer / ops / sales career at services co (Infosys)."),
    "CAND_0096616": (1, "Mobile/frontend/QA at services co (Tech Mahindra), no ML; not open, 120-day notice."),
    "CAND_0081686": (2, "Netflix/Niramai/Zoho search+recsys is genuinely strong domain, but Austin (no sponsorship) AND not open to work — Redrob can't pursue or relocate them."),
    "CAND_0026532": (4, "Zomato semantic search + Mad Street Den recsys (10M), Georgia Tech, India, open — 4.8 YOE and 90-day notice are the soft gaps."),
    "CAND_0010257": (4, "Google ranking + recsys (10M) + PharmEasy search, pre-LLM, India, open, responsive — 120-day notice is the one real gap."),
    "CAND_0006557": (4, "Paytm ranking/LTR e-commerce search + Apple recsys (10M), pre-LLM, 7.9 YOE, India, open — 120-day notice caps it below 5."),
    "CAND_0018613": (2, "Haptik/Flipkart work is forecasting + fraud-engineering, not IR/ranking; 4.8 YOE, 0.39 response, 120-day notice."),
    "CAND_0061339": (3, "Rephrase.ai ranking/recsys is relevant but very short stints (28/13/8mo), 4.2 YOE, tiny company."),
    "CAND_0007052": (2, "All roles are fraud-detection feature-engineering; no ranking/search/recsys despite 6.5 YOE at product cos."),
    "CAND_0058407": (2, "Data-engineering (Airflow/Spark/dbt) with services history (TCS/Accenture); self-states ML not core; not open."),
    "CAND_0068903": (0, "Disqualified: Graphic Designer / mechanical / PM career; ML degree planted; not open."),
    "CAND_0094335": (0, "Disqualified: Accountant / sales / mechanical career across many roles; services history."),
    "CAND_0041611": (2, "Strong search/ranking domain (Locobuzz RAG 50M, Genpact semantic search) wrecked by behavior+location: Austin, not open, 0.07 response, inactive."),
    "CAND_0092565": (0, "Disqualified: Civil Engineer / sales / HR career; not open, 150-day notice."),
    "CAND_0058688": (3, "Apple recsys (10M) is real domain but current Vedantu role is churn/MLOps, CV-heavy skills, and based in Berlin."),
    "CAND_0074225": (3, "Unacademy ranking + Mad Street Den RAG is relevant; India, open, responsive — but junior 4.3 YOE and 120-day notice."),
    "CAND_0054256": (0, "Disqualified: Mechanical Engineer / support / ops career; Singapore, not open, 0.15 response."),
    "CAND_0016163": (4, "Verloop semantic search (FAISS) + Amazon NLP + Dream11, pre-LLM, Jadavpur, India, open — current role is churn and 120-day notice are the gaps."),
    "CAND_0044855": (4, "Flipkart RAG + LinkedIn recsys (10M) + Verloop semantic search, pre-LLM, India, 6.6 YOE — single soft gap: not open to work."),
    "CAND_0066405": (0, "Honeypot-style contradiction: 12.3 YOE header vs '2.6 years' summary and a single 13-month Android role; San Francisco, not open."),
    "CAND_0006850": (2, "Yellow.ai role is CV image-moderation + recsys-lite; junior 3.7 YOE, 120-day notice."),
    "CAND_0067403": (2, "Recsys-lite (collab-filtering) + forecasting; junior 4.6 YOE, not open, 0.26 response."),
    "CAND_0091083": (0, "Disqualified: Graphic Designer / accounting / ops career at services co (Infosys); not open."),
    "CAND_0044262": (2, "Mixed recsys-lite + fraud + NLP-classification + CV, no ranking/search core; services history (HCL)."),
    "CAND_0091416": (0, "Disqualified: Accountant / BA / sales / marketing career at services co; Toronto."),
    "CAND_0065787": (1, "Backend at services co (HCL); 10.9 YOE header contradicts '2.7 years' summary; no ML."),
    "CAND_0091612": (0, "Disqualified: Civil Engineer / marketing / BA career; services history (TCS), not open."),
    "CAND_0050395": (0, "Disqualified: Accountant / marketing / designer career at services co; Seattle, not open."),
    "CAND_0030031": (4, "Microsoft recsys + Google ranking + Amazon ML, pre-LLM, IIT-B, India, 0.94 response — single gap: open_to_work is False."),
    "CAND_0000287": (0, "Disqualified: Sales / support / accounting career at services co (Wipro); Sydney, not open."),
    "CAND_0051134": (0, "Disqualified: HR Manager, 1.0 YOE, marketing-described role."),
    "CAND_0079284": (4, "Google ranking models + Swiggy recsys (10M), IIT Roorkee, India, 4.9 YOE, responsive — single gap: open_to_work is False."),
    "CAND_0029512": (0, "Disqualified: Customer Support / BA / marketing career; 2.6 YOE, 0.07 response."),
    "CAND_0026855": (2, "Niramai/Flipkart work is fraud-engineering + NLP-classification, not IR; junior 'Junior ML' 5.6 YOE, 0.26 response."),
    "CAND_0093270": (1, "Cloud/QA/Android, 2.1 YOE, no ML; Toronto."),
    "CAND_0062413": (2, "upGrad/Verloop work is forecasting + NLP-classification; no ranking/search core despite 6.6 YOE."),
    "CAND_0055676": (1, "Mobile/frontend developer, 2.5 YOE, no ML."),
    "CAND_0093912": (4, "Razorpay ranking/LTR + Flipkart semantic search + Apple ranking, India, open, 30-day notice, responsive — soft gap: entered field ~2021 so light pre-LLM depth, 5.3 YOE."),
    "CAND_0083861": (0, "Disqualified: Civil Engineer / marketing career at services co (Infosys); Sydney, not open."),
    "CAND_0099725": (1, "QA/backend at product co (Swiggy) but 2.2 YOE and no ML."),
    "CAND_0067455": (1, "Software/QA/frontend at services co (Infosys/TCS/Accenture), no ML."),
    "CAND_0064581": (0, "Disqualified: HR Manager, 2.5 YOE, marketing-described role; not open, 150-day notice."),
    "CAND_0018605": (0, "Disqualified: Business Analyst / HR / civil career; CMU degree planted; not open, 0.25 response."),
}


def main():
    labels = {cid: t for cid, (t, _) in GOLD.items()}
    (HERE / 'labels_gold.json').write_text(json.dumps(labels, indent=0), encoding='utf-8')

    # Fill the CSV stub (preserves any rows already present, adds tier+rationale)
    csv_path = HERE / 'gold_labels.csv'
    order = []
    if csv_path.exists():
        for row in csv.DictReader(open(csv_path, encoding='utf-8')):
            order.append(row['candidate_id'])
    for cid in GOLD:
        if cid not in order:
            order.append(cid)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['candidate_id', 'tier', 'rationale'])
        for cid in order:
            t, r = GOLD.get(cid, ('', ''))
            w.writerow([cid, t, r])

    from collections import Counter
    dist = Counter(labels.values())
    print(f"Wrote {len(labels)} gold labels -> labels_gold.json")
    print("Tier distribution:", {t: dist[t] for t in sorted(dist, reverse=True)})


if __name__ == '__main__':
    main()
