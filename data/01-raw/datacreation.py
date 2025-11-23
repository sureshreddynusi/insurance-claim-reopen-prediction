# Generating synthetic insurance claims dataset with 3000 rows for pensions and protection insurance

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# Set seed for reproducibility
random.seed(42)
np.random.seed(42)

# Constants
n = 300
policy_types = ['Term Life', 'Whole Life', 'Pension Annuity', 'Income Protection']
genders = ['Male', 'Female', 'Other']
regions = ['North', 'South', 'East', 'West']
incident_types = ['Death', 'Disability', 'Critical Illness', 'Retirement']
claim_statuses = ['Settled', 'Denied', 'Closed']
root_causes = ['Incomplete Documentation', 'Fraud Suspicion', 'Miscommunication', 'Delayed Medical Report', 'None']
claim_channels = ['Online', 'Agent', 'Phone']
claim_complexities = ['Low', 'Medium', 'High']
payment_methods = ['Bank Transfer', 'Cheque', 'Direct Deposit']
coverage_tiers = ['Full', 'Partial', 'Basic']
documentation_types = ['Death Certificate', 'Medical Report', 'Disability Assessment', 'Retirement Proof']
reopen_reasons = ['New medical evidence', 'Underpayment', 'Clerical error', 'Customer dispute', '']

# Helper functions
def random_date(start_years_ago, end_years_ago):
    start_date = datetime.now() - timedelta(days=365 * start_years_ago)
    end_date = datetime.now() - timedelta(days=365 * end_years_ago)
    return start_date + (end_date - start_date) * random.random()

def generate_short_description(incident):
    templates = {
        'Death': 'Policyholder passed away due to illness.',
        'Disability': 'Permanent disability due to accident.',
        'Critical Illness': 'Diagnosed with a critical illness.',
        'Retirement': 'Policyholder reached retirement age.'
    }
    return templates[incident]

def generate_detailed_description(incident):
    templates = {
        'Death': "The policyholder passed away after a prolonged illness. Family submitted the necessary documents for claim processing.",
        'Disability': "The insured suffered a severe injury resulting in permanent disability. Medical reports were submitted for verification.",
        'Critical Illness': "The policyholder was diagnosed with a critical illness. Treatment details and medical history were provided.",
        'Retirement': "The policyholder has reached the retirement age and is claiming the pension benefits as per the policy terms."
    }
    return templates[incident]

def generate_process(incident):
    templates = {
        'Death': "Received death certificate → Verified beneficiary → Processed payment",
        'Disability': "Collected medical reports → Assessed disability level → Approved claim",
        'Critical Illness': "Reviewed diagnosis → Consulted medical board → Finalized payout",
        'Retirement': "Verified age and documents → Calculated annuity → Disbursed funds"
    }
    return templates[incident]

# Generate data
data = []
for i in range(n):
    claim_id = f"CLM{100001 + i}"
    policy_number = f"POL{200001 + i}"
    policy_type = random.choice(policy_types)
    customer_id = f"CUST{300001 + i}"
    age = random.randint(25, 85)
    gender = random.choice(genders)
    region = random.choice(regions)
    policy_start = random_date(30, 5)
    claim_date = policy_start + timedelta(days=random.randint(365, 365*25))
    if claim_date > datetime.now():
        claim_date = datetime.now() - timedelta(days=random.randint(0, 730))
    incident = random.choice(incident_types)
    short_desc = generate_short_description(incident)
    detailed_desc = generate_detailed_description(incident)
    claim_amount = round(np.random.normal(loc=50000 if incident != 'Death' else 200000, scale=20000), 2)
    claim_amount = max(1000, claim_amount)
    approved_amount = round(claim_amount * np.random.uniform(0.5, 1.0), 2)
    status = random.choice(claim_statuses)
    complexity = random.choices(claim_complexities, weights=[0.5, 0.3, 0.2])[0]
    resolution_time = random.randint(30, 90) if complexity == 'High' else random.randint(5, 60)
    adjuster_id = f"ADJ{random.randint(4001, 4100)}"
    process = generate_process(incident)
    root_cause = random.choices(root_causes, weights=[0.2, 0.1, 0.2, 0.1, 0.4])[0]
    documentation_complete = random.choices(['Yes', 'No'], weights=[0.85, 0.15])[0]
    sla_breached = random.choices(['Yes', 'No'], weights=[0.1, 0.9])[0]
    satisfaction = random.randint(1, 5)
    prev_claims = random.randint(0, 5)
    prev_reopened = random.randint(0, min(prev_claims, 2))
    tenure_months = (datetime.now() - policy_start).days // 30
    channel = random.choice(claim_channels)
    fraud_score = round(np.clip(np.random.beta(2, 5), 0, 1), 2)
    interactions = random.randint(1, 20)
    escalated = random.choices(['Yes', 'No'], weights=[0.1, 0.9])[0]
    agent_exp = random.randint(1, 20)
    review_count = random.randint(1, 5)
    payment_method = random.choice(payment_methods)
    payment_delay = random.randint(0, 30)
    sentiment = round(np.random.normal(loc=0, scale=0.5), 2)
    sentiment = max(-1.0, min(1.0, sentiment))
    resolution_score = random.randint(1, 10)
    coverage_tier = random.choice(coverage_tiers)
    doc_type = {
        'Death': 'Death Certificate',
        'Disability': 'Disability Assessment',
        'Critical Illness': 'Medical Report',
        'Retirement': 'Retirement Proof'
    }[incident]
    reopen_reason = random.choices(['New medical evidence', 'Underpayment', 'Clerical error', 'Customer dispute', ''], weights=[0.05, 0.05, 0.05, 0.05, 0.8])[0]
    
    # Reopened logic
    reopened = 'Yes' if (sla_breached == 'Yes' or satisfaction <= 2 or complexity == 'High' or documentation_complete == 'No') else 'No'
    
    data.append([
        claim_id, policy_number, policy_type, customer_id, age, gender, region,
        policy_start.date(), claim_date.date(), short_desc, detailed_desc, incident,
        claim_amount, approved_amount, status, resolution_time, adjuster_id, process,
        root_cause, documentation_complete, sla_breached, satisfaction, prev_claims,
        prev_reopened, tenure_months, channel, fraud_score, complexity, interactions,
        escalated, agent_exp, review_count, payment_method, payment_delay, sentiment,
        resolution_score, coverage_tier, doc_type, reopen_reason, reopened
    ])

columns = [
    'Claim ID', 'Policy Number', 'Policy Type', 'Customer ID', 'Customer Age', 'Customer Gender',
    'Customer Region', 'Policy Start Date', 'Claim Date', 'Short Description', 'Detailed Description',
    'Incident Type', 'Claim Amount', 'Approved Amount', 'Claim Status', 'Resolution Time (days)',
    'Adjuster ID', 'Process Followed', 'Root Cause', 'Documentation Complete', 'SLA Breached',
    'Customer Satisfaction', 'Number of Previous Claims', 'Previous Reopened Claims',
    'Policy Tenure (months)', 'Claim Channel', 'Fraud Risk Score', 'Claim Complexity',
    'Number of Interactions', 'Escalated', 'Agent Experience Level (years)', 'Claim Review Count',
    'Payment Method', 'Payment Delay (days)', 'Customer Communication Sentiment',
    'Resolution Quality Score', 'Policy Coverage Tier', 'Claim Documentation Type',
    'Claim Reopen Reason', 'Reopened'
]

df_claims = pd.DataFrame(data, columns=columns)

print("Generated synthetic dataset 'df_claims' with 3000 rows for pensions and protection insurance claims.")   

df_claims.to_csv("pensions_protection_claims_new.csv", index=False)
