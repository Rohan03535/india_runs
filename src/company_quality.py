"""
Company quality scoring — not all product companies are equal.

The JD says "4-5 years in applied ML/AI roles at product companies."
But a Swiggy/Zomato/Flipkart is a very different signal than a random
50-person startup. This module gives a quality score to companies
based on known ML/AI excellence.

Returns a score [0, 1] for how ML-relevant a company is.
"""

# Tier 1: India's top ML-heavy product companies
TIER_1_COMPANIES = {
    'swiggy', 'zomato', 'flipkart', 'myntra', 'ola', 'uber',
    'phonepe', 'paytm', 'razorpay', 'cred', 'meesho', 'dream11',
    'licious', 'dunzo', 'blinkit', 'groww', 'zepto', 'nykaa',
    'amazon', 'google', 'microsoft', 'meta', 'apple', 'netflix',
    'linkedin', 'twitter', 'x.com', 'openai', 'anthropic', 'deepmind',
    'databricks', 'snowflake', 'airbnb', 'stripe', 'shopify',
    'salesforce', 'adobe', 'nvidia', 'qualcomm', 'intel',
    'samsung', 'atlassian', 'mongodb', 'elastic', 'confluent',
    'notion', 'figma', 'canva', 'zoom', 'slack', 'twilio',
    # Indian ML/AI companies
    'sharechat', 'moj', 'dailyhunt', 'inmobi', 'hotstar', 'jio',
    'byju', 'byjus', 'unacademy', 'vedantu', 'upgrad',
    'ola electric', 'rapido', 'porter', 'urban company',
    'policy bazaar', 'policybazaar', 'car dekho', 'cardekho',
    'quora', 'reddit', 'medium', 'substack',
    'mad street den', 'mad street', 'niramai', 'sarvam',
    'krutrim', 'haptik', 'observe.ai', 'uniphore',
    'verloop', 'yellow.ai', 'senseforth',
    'fractal', 'fractal analytics', 'mu sigma', 'mu-sigma',
    'absolutdata', 'latentview', 'tiger analytics',
    'thoughtworks',  # product-like, good ML culture
}

# Tier 2: Good product companies, ML present but not core
TIER_2_COMPANIES = {
    'zoho', 'freshworks', 'zendesk', 'hubspot', 'intercom',
    'clevertap', 'moengage', 'webengage', 'apxor', 'netcore',
    'pubmatic', 'moloco', 'inmobi',
    'bank', 'hdfc', 'icici', 'axis', 'kotak', 'sbi',
    'jp morgan', 'jpmorgan', 'goldman sachs', 'morgan stanley',
    'barclays', 'deutsche bank', 'credit suisse', 'ubs',
    'mckinsey', 'bcg', 'bain',  # top consulting but ok for adjacent
    'oracle', 'sap', 'servicenow', 'workday',
    'vmware', 'citrix', 'cisco', 'juniper',
}

# Known IT services — explicit JD disqualifier
SERVICES_FIRMS = {
    'tcs', 'tata consultancy', 'infosys', 'wipro', 'accenture',
    'cognizant', 'capgemini', 'tech mahindra', 'mindtree',
    'ltimindtree', 'mphasis', 'hexaware', 'kpit', 'hcl',
    'persistent', 'niit', 'zensar', 'firstsource', 'mastech',
    'syntel', 'igate', 'patni', 'cyient', 'birlasoft',
}


def score_company(company_name: str) -> float:
    """
    Score a single company on ML relevance/quality [0, 1].

    0.9 = Top ML product company (Swiggy, Google, etc.)
    0.7 = Good product company with ML
    0.5 = Generic product company (unknown)
    0.3 = Known non-ML / marginal
    0.1 = IT services firm (JD disqualifier)
    """
    if not company_name:
        return 0.5

    name_lower = company_name.lower().strip()

    # Check services
    for svc in SERVICES_FIRMS:
        if svc in name_lower or name_lower in svc:
            return 0.1

    # Check tier 1
    for t1 in TIER_1_COMPANIES:
        if t1 in name_lower or name_lower.startswith(t1):
            return 0.9

    # Check tier 2
    for t2 in TIER_2_COMPANIES:
        if t2 in name_lower:
            return 0.6

    # Unknown — give neutral score (product company assumed if not services)
    return 0.5


def score_career_company_quality(career_history: list) -> float:
    """
    Score the overall company quality of a candidate's career.
    Returns weighted average by tenure duration, [0.1, 0.9].
    """
    if not career_history:
        return 0.5

    total_months = 0
    weighted_score = 0.0

    for role in career_history:
        company = role.get('company', '')
        duration = role.get('duration_months', 0)
        if duration > 0:
            q = score_company(company)
            weighted_score += q * duration
            total_months += duration

    if total_months == 0:
        return 0.5

    return weighted_score / total_months
