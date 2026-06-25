"""
Company quality scoring — not all product companies are equal.

v2: Expanded company lists with more Indian ML companies, IR/search specialists,
    and global ML-heavy companies. Better substring matching.
"""

# Tier 1: India's top ML-heavy product companies + global ML leaders
TIER_1_COMPANIES = {
    # Indian consumer tech (high ML usage)
    'swiggy', 'zomato', 'flipkart', 'myntra', 'ola', 'uber india',
    'phonepe', 'paytm', 'razorpay', 'cred', 'meesho', 'dream11',
    'licious', 'dunzo', 'blinkit', 'grofers', 'zepto',
    'groww', 'zerodha', 'angle one', 'upstox', 'nykaa',
    'sharechat', 'moj', 'dailyhunt', 'josh', 'mx player',
    'hotstar', 'disney hotstar', 'jio', 'jio cinema', 'jio saavn',
    'inmobi', 'glance', 'roposo',
    'byju', 'byjus', 'unacademy', 'vedantu', 'upgrad', 'scaler',
    'rapido', 'porter', 'delhivery', 'shiprocket', 'shadowfax',
    'urban company', 'urbanclap',
    'policybazaar', 'policy bazaar', 'car dekho', 'cardekho', 'cars24',
    'bookmyshow', 'makemytrip', 'goibibo', 'ixigo',
    'ola electric', 'ather energy',
    # Indian ML/AI pure-play companies
    'niramai', 'sarvam', 'sarvam ai', 'krutrim',
    'haptik', 'observe.ai', 'uniphore', 'verloop', 'yellow.ai',
    'mad street den', 'mad street', 'senseforth', 'mihup',
    'fractal', 'fractal analytics', 'mu sigma', 'mu-sigma',
    'absolutdata', 'latentview', 'tiger analytics', 'analyttica',
    'thoughtworks',
    # Indian fintech with strong ML
    'walnut', 'jupiter', 'slice', 'fi', 'freo', 'niyo', 'open',
    'cashfree', 'billdesk', 'instamojo',
    # Global tech giants
    'amazon', 'google', 'microsoft', 'meta', 'apple', 'netflix',
    'linkedin', 'twitter', 'x.com', 'openai', 'anthropic', 'deepmind',
    'databricks', 'snowflake', 'airbnb', 'stripe', 'shopify',
    'salesforce', 'adobe', 'nvidia', 'qualcomm', 'intel',
    'samsung research', 'atlassian', 'mongodb', 'elastic', 'confluent',
    'notion', 'figma', 'canva', 'zoom', 'slack', 'twilio',
    # Search/IR specialists
    'elasticsearch', 'vespa', 'coveo', 'algolia', 'typesense',
    'jina ai', 'cohere', 'pinecone', 'weaviate',
    # Data/ML platforms
    'weights & biases', 'wandb', 'mlflow', 'hugging face', 'huggingface',
    'scale ai', 'appen', 'labelbox',
    # Quora and Reddit (recommendation heavy)
    'quora', 'reddit', 'medium', 'substack',
    # Indian unicorns/soonicorns with ML
    'zetwerk', 'ofbusiness', 'moglix', 'infra.market',
    'pristyn care', 'medibuddy', 'mfine', 'healthians',
    'milkbasket', 'country delight', 'licious',
    'khatabook', 'okr', 'mswipe', 'pagarbook',
    'spyne', 'hypotenuse', 'voiceover',
}

# Tier 2: Good product companies, ML present but not core
TIER_2_COMPANIES = {
    'zoho', 'freshworks', 'zendesk', 'hubspot', 'intercom',
    'clevertap', 'moengage', 'webengage', 'apxor', 'netcore',
    'pubmatic', 'moloco', 'mMedia',
    # Financial services with ML
    'hdfc bank', 'icici bank', 'axis bank', 'kotak', 'sbi',
    'jp morgan', 'jpmorgan', 'goldman sachs', 'morgan stanley',
    'barclays', 'deutsche bank', 'credit suisse', 'ubs',
    'american express', 'visa', 'mastercard',
    # Consulting that does real ML work
    'mckinsey', 'bcg', 'bain', 'deloitte',
    # Software companies
    'oracle', 'sap', 'servicenow', 'workday', 'salesforce',
    'vmware', 'citrix', 'cisco', 'juniper', 'arista',
    # Media/entertainment
    'spotify', 'soundcloud', 'pandora', 'deezer',
    'hbo', 'disney', 'paramount', 'peacock',
    # Cloud/infrastructure
    'cloudflare', 'fastly', 'akamai', 'cdn77',
    'digitalocean', 'linode', 'vultr',
    # Gaming
    'games', 'gaming', 'supercell', 'riot', 'epic games',
    'zynga', 'glu mobile',
}

# Known IT services — explicit JD disqualifier
SERVICES_FIRMS = {
    'tcs', 'tata consultancy', 'infosys', 'wipro', 'accenture',
    'cognizant', 'capgemini', 'tech mahindra', 'mindtree',
    'ltimindtree', 'mphasis', 'hexaware', 'kpit', 'hcl',
    'persistent', 'niit', 'zensar', 'firstsource', 'mastech',
    'syntel', 'igate', 'patni', 'cyient', 'birlasoft',
    'unisys', 'dxc technology', 'ntt data',
    'stefanini', 'epam', 'globant',  # global services
}


def score_company(company_name: str) -> float:
    """
    Score a single company on ML relevance/quality [0.1, 0.9].

    0.9 = Top ML product company (Swiggy, Google, Niramai, etc.)
    0.65 = Good product company with ML
    0.5 = Unknown product company
    0.3 = Non-ML / marginal
    0.1 = IT services firm (JD disqualifier)
    """
    if not company_name:
        return 0.5

    name_lower = company_name.lower().strip()
    # Remove common suffixes
    for suffix in [' ltd', ' limited', ' pvt', ' private', ' inc', ' llc', ' corp',
                   ' technologies', ' technology', ' solutions', ' services', ' labs']:
        name_lower = name_lower.replace(suffix, '')
    name_lower = name_lower.strip()

    # Check services first (disqualifier)
    for svc in SERVICES_FIRMS:
        if svc in name_lower or name_lower in svc:
            return 0.1

    # Check tier 1
    for t1 in TIER_1_COMPANIES:
        if t1 in name_lower or name_lower.startswith(t1) or name_lower == t1:
            return 0.9

    # Check tier 2
    for t2 in TIER_2_COMPANIES:
        if t2 in name_lower:
            return 0.65

    # Unknown — neutral (product assumed if not services)
    return 0.5


def score_career_company_quality(career_history: list) -> float:
    """
    Score overall company quality of a candidate's career.
    Returns weighted average by tenure duration, [0.1, 0.9].
    Recent companies get 20% more weight (recency bias).
    """
    if not career_history:
        return 0.5

    total_weight = 0.0
    weighted_score = 0.0

    n = len(career_history)
    for role_idx, role in enumerate(career_history):
        company = role.get('company', '')
        duration = role.get('duration_months', 0)
        if duration <= 0:
            duration = 1  # give at least 1 month weight

        # Recency weighting: recent roles count more
        recency_mult = 1.2 if role_idx >= n - 2 else 1.0

        q = score_company(company)
        weighted_score += q * duration * recency_mult
        total_weight += duration * recency_mult

    if total_weight == 0:
        return 0.5

    return max(0.1, min(0.9, weighted_score / total_weight))
