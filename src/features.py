"""
Evidence feature extraction from candidate profiles.

Reads from CAREER PROSE (descriptions, headline, summary) — never from the raw
skills array, which is the keyword-stuffing trap. The skills array is only used
for the trust-weighted skill check in honeypot detection.
"""

import re
from datetime import date

# ---------------------------------------------------------------------------
# Company lists
# ---------------------------------------------------------------------------

SERVICES_COMPANIES = {
    'tcs', 'tata consultancy services', 'tata consultancy',
    'infosys', 'infosys bpo', 'infosys ltd',
    'wipro', 'wipro limited', 'wipro technologies',
    'accenture', 'accenture india',
    'cognizant', 'cognizant technology solutions', 'cts',
    'capgemini', 'capgemini india',
    'tech mahindra', 'techmahindra', 'tech mahindra ltd',
    'mindtree', 'ltimindtree', 'lti mindtree', 'larsen & toubro infotech',
    'l&t infotech', 'lti',
    'mphasis', 'hexaware', 'hexaware technologies',
    'kpit', 'kpit technologies',
    'hcl technologies', 'hcltech', 'hcl tech', 'hcl',
    'persistent systems', 'persistent',
    'niit technologies', 'niit',
    'zensar', 'zensar technologies',
    'firstsource', 'mastech', 'syntel', 'igate', 'patni',
    'cyient', 'mako', 'birlasoft',
}

TARGET_LOCATIONS = {
    'pune', 'pimpri', 'chinchwad',
    'noida', 'greater noida',
    'hyderabad', 'secunderabad', 'cyberabad',
    'mumbai', 'navi mumbai', 'thane', 'powai',
    'delhi', 'new delhi', 'gurgaon', 'gurugram',
    'faridabad', 'ghaziabad', 'ncr', 'delhi ncr',
    'bengaluru', 'bangalore',
}

# Non-ML technical roles that still qualify (adjacent, need domain skills)
ADJACENT_TECH_ROLES = {
    'backend engineer', 'software engineer', 'sde', 'swe',
    'data engineer', 'platform engineer', 'full stack',
    'software development engineer', 'senior engineer',
}

# Clearly ML/AI/IR roles
ML_ROLES = {
    'machine learning', 'ml engineer', 'ai engineer', 'ai researcher',
    'data scientist', 'nlp engineer', 'research scientist', 'applied scientist',
    'recommendation', 'search engineer', 'ranking engineer', 'recsys',
    'deep learning engineer', 'computer vision engineer', 'applied ml',
    'senior machine learning', 'principal engineer',
    'junior ml', 'ml architect', 'ml lead',
}

# Clearly non-technical roles
NON_TECH_KEYWORDS = {
    'hr manager', 'human resources', 'recruitment manager', 'talent acquisition',
    'marketing manager', 'digital marketing', 'growth manager', 'brand manager',
    'accountant', 'senior accountant', 'financial analyst', 'finance manager',
    'content writer', 'copywriter', 'technical writer',
    'graphic designer', 'ui designer', 'ux designer', 'visual designer',
    'sales executive', 'sales manager', 'business development', 'account manager',
    'customer support', 'customer success', 'support engineer',
    'operations manager', 'operations executive',
    'civil engineer', 'mechanical engineer', 'electrical engineer',
    'supply chain', 'procurement', 'logistics',
}


# ---------------------------------------------------------------------------
# Compiled regex patterns  (search career prose, NOT skills array)
# ---------------------------------------------------------------------------

def _c(pattern):
    return re.compile(pattern, re.IGNORECASE)


RETRIEVAL_PATS = [_c(p) for p in [
    r'\b(information retrieval|search engine|search system|search platform|search relevance|search quality|search infra)\b',
    r'\b(elasticsearch|opensearch|solr|lucene|bm25|inverted index)\b',
    r'\b(retrieval.{0,20}system|retrieval.{0,20}pipeline|retrieval.{0,20}model)\b',
    r'\b(hybrid search|sparse retrieval|dense retrieval|neural retrieval)\b',
]]

RANKING_PATS = [_c(p) for p in [
    r'\b(ranking|ranker|re.rank|rerank|ranked results|rank.{0,20}algorithm)\b',
    r'\b(learning.to.rank|learn.{0,10}rank|ltr|pointwise|pairwise|listwise)\b',
    r'\b(NDCG|MRR|MAP|mean average precision|mean reciprocal rank|normalized discounted cumulative)\b',
    r'\b(candidate ranking|search ranking|result ranking|relevance ranking)\b',
]]

RECSYS_PATS = [_c(p) for p in [
    r'\b(recommendation|recommender system|recsys|recs)\b',
    r'\b(collaborative filtering|matrix factorization|content.based filtering)\b',
    r'\b(personalization|personalized|user.{0,10}item|item.{0,10}item)\b',
    r'\b(two.tower|dual.encoder|item embedding|user embedding)\b',
]]

EMBEDDING_PATS = [_c(p) for p in [
    r'\b(embedding|dense vector|vector representation)\b',
    r'\b(semantic search|neural search|semantic similarity)\b',
    r'\b(bi.encoder|cross.encoder|sentence.transformer|dual encoder)\b',
    r'\b(BERT|RoBERTa|sentence.bert|SimCSE|BGE|E5|MPNet)\b',
    r'\b(approximate nearest neighbor|ANN|HNSW|IVF)\b',
]]

VECTOR_DB_PATS = [_c(p) for p in [
    r'\b(Pinecone|Weaviate|Qdrant|Milvus|ChromaDB|Chroma|Vespa)\b',
    r'\b(FAISS|faiss|ScaNN|annoy)\b',
    r'\b(OpenSearch|Elasticsearch).{0,30}(vector|embedding|semantic|neural)\b',
    r'\b(vector database|vector store|vector index|pgvector)\b',
]]

EVAL_PATS = [_c(p) for p in [
    r'\b(NDCG|MRR|MAP|P@10|precision.at|recall.at)\b',
    r'\b(A.B test|A/B test|online.{0,20}experiment|randomized.{0,10}trial)\b',
    r'\b(offline.{0,20}online|offline.to.online|online.{0,20}offline|position bias)\b',
    r'\b(evaluation framework|eval framework|eval pipeline|quality evaluation)\b',
    r'\b(relevance.{0,15}judg|relevance.{0,15}label|click.through rate|CTR)\b',
    r'\b(benchmark|held.out|test set.{0,20}ranking)\b',
]]

PROD_DEPLOY_PATS = [_c(p) for p in [
    r'\b(deployed.{0,20}production|in production|production.{0,20}system|production.{0,20}deploy)\b',
    r'\b(shipped|launched.{0,20}(to|for)|serving|real.time serving)\b',
    r'\b([0-9]+[KkMmBb].{0,5}(users|queries|requests|impressions|candidates|profiles))\b',
    r'\b(end.to.end|e2e.{0,20}system|full.{0,10}stack.{0,20}ML|ML.{0,10}platform)\b',
    r'\b(at scale|production scale|large.scale|high.traffic)\b',
]]

ML_PATS = [_c(p) for p in [
    r'\b(machine learning|deep learning|neural network|model training)\b',
    r'\b(XGBoost|LightGBM|gradient boosting|random forest)\b',
    r'\b(PyTorch|TensorFlow|scikit.learn|sklearn)\b',
    r'\b(fine.tun|LoRA|QLoRA|PEFT|model.{0,10}fine)\b',
    r'\b(MLOps|ML pipeline|ML platform|feature store|model serving)\b',
    r'\b(training pipeline|inference pipeline|batch prediction)\b',
]]

NLP_IR_PATS = [_c(p) for p in [
    r'\b(NLP|natural language processing|text classification|named entity)\b',
    r'\b(question answering|summarization|text mining|language model)\b',
    r'\b(tokenization|word embedding|word2vec|GloVe|fastText)\b',
    r'\b(transformer|attention mechanism|pre.trained language)\b',
]]

CV_SPEECH_PATS = [_c(p) for p in [
    r'\b(computer vision|image classification|object detection|image segmentation)\b',
    r'\b(CNN|ResNet|YOLO|EfficientNet|VGG|Vision Transformer|ViT)\b',
    r'\b(speech recognition|text.to.speech|TTS|ASR|speech synthesis|audio processing)\b',
    r'\b(robotics|autonomous driving|SLAM|LiDAR|point cloud)\b',
]]

FRAMEWORK_ONLY_PATS = [_c(p) for p in [
    r'\b(LangChain|LlamaIndex|LangGraph|AutoGPT|CrewAI)\b',
    r'\b(GPT.4|ChatGPT|OpenAI API|Anthropic API).{0,50}(built|created|using|wrapper)\b',
]]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _any_match(text, patterns):
    return any(p.search(text) for p in patterns)


def _count_matches(text, patterns):
    return sum(1 for p in patterns if p.search(text))


def _find_quotes(text, patterns, max_q=2):
    """Pull verbatim sentences that triggered a pattern — used in reasoning.
    Only use sentences that look like prose (10+ words) to avoid headline fragments."""
    quotes = []
    for sent in re.split(r'(?<=[.!?])\s+', text):
        sent = sent.strip()
        word_count = len(sent.split())
        # Skip very short sentences or headline-like fragments (no verb signals)
        if word_count < 8 or len(sent) < 40:
            continue
        if _any_match(sent, patterns):
            quotes.append(sent[:180].rstrip('.'))
            if len(quotes) >= max_q:
                break
    return quotes


def _is_services_company(name):
    if not name:
        return False
    name_lower = name.lower().strip()
    if name_lower in SERVICES_COMPANIES:
        return True
    # Substring check for common variants
    for svc in SERVICES_COMPANIES:
        if len(svc) > 5 and (svc in name_lower or name_lower in svc):
            return True
    return False


def _company_is_product(role):
    """Heuristic: is this a product company (vs IT services)?"""
    company = role.get('company', '')
    industry = role.get('industry', '').lower()
    size = role.get('company_size', '1-10')

    if _is_services_company(company):
        return False

    SIZE_RANK = {
        '1-10': 0, '11-50': 1, '51-200': 2, '201-500': 3,
        '501-1000': 4, '1001-5000': 5, '5001-10000': 6, '10001+': 7,
    }
    size_rank = SIZE_RANK.get(size, 0)

    PRODUCT_INDUSTRIES = {
        'software', 'technology', 'internet', 'e-commerce', 'ecommerce',
        'fintech', 'saas', 'cloud', 'ai', 'data', 'gaming',
        'edtech', 'healthtech', 'media', 'marketplace',
    }
    if any(p in industry for p in PRODUCT_INDUSTRIES):
        return True

    # Mid-sized non-services → likely product
    if size_rank >= 2:
        return True

    return False


def _title_is_ml(title):
    t = title.lower()
    return any(kw in t for kw in ML_ROLES)


def _title_is_adjacent_tech(title):
    t = title.lower()
    return any(kw in t for kw in ADJACENT_TECH_ROLES)


def _title_is_nontech(title):
    t = title.lower()
    return any(kw in t for kw in NON_TECH_KEYWORDS)


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

def extract_features(candidate):
    """
    Extract all evidence features from a single candidate profile.
    Returns a dict used by scorer.py, honeypot.py, reasoning.py.
    """
    profile = candidate['profile']
    career = candidate.get('career_history', [])
    skills = candidate.get('skills', [])
    education = candidate.get('education', [])
    signals = candidate.get('redrob_signals', {})

    # ---- Build career prose ------------------------------------------------
    # Headline + summary + ALL career descriptions (this is the gold signal,
    # not the skills array which anyone can stuff with keywords)
    prose_parts = []
    if profile.get('headline'):
        prose_parts.append(profile['headline'])
    if profile.get('summary'):
        prose_parts.append(profile['summary'])
    for role in career:
        desc = role.get('description', '')
        if desc:
            prose_parts.append(desc)
    career_prose = ' '.join(prose_parts)
    desc_only = ' '.join(r.get('description', '') for r in career)

    # ---- Domain signals (from prose) ----------------------------------------
    has_retrieval    = _any_match(career_prose, RETRIEVAL_PATS)
    has_ranking      = _any_match(career_prose, RANKING_PATS)
    has_recsys       = _any_match(career_prose, RECSYS_PATS)
    has_embeddings   = _any_match(career_prose, EMBEDDING_PATS)
    has_vector_db    = _any_match(career_prose, VECTOR_DB_PATS)
    has_eval_fw      = _any_match(career_prose, EVAL_PATS)
    has_prod_deploy  = _any_match(career_prose, PROD_DEPLOY_PATS)
    has_nlp_ir       = _any_match(career_prose, NLP_IR_PATS)
    has_cv_speech    = _any_match(career_prose, CV_SPEECH_PATS)

    # Domain breadth (how many of the 5 core signals present)
    domain_count = sum([has_retrieval, has_ranking, has_recsys, has_embeddings, has_vector_db])

    # CV/speech primary: strong CV signal but no NLP/IR/ranking
    cv_speech_primary = (has_cv_speech and
                         not has_nlp_ir and
                         not has_retrieval and
                         not has_ranking and
                         not has_recsys)

    # ---- Pre-LLM ML experience ----------------------------------------------
    LLM_ERA = date(2022, 1, 1)
    pre_llm_ml_months = 0
    for role in career:
        desc = role.get('description', '')
        if not _any_match(desc, ML_PATS + NLP_IR_PATS + RANKING_PATS + RETRIEVAL_PATS):
            continue
        dur = role.get('duration_months', 0)
        end_str = role.get('end_date')
        start_str = role.get('start_date', '2020-01-01')
        try:
            if end_str:
                end = date.fromisoformat(end_str)
                if end < LLM_ERA:
                    pre_llm_ml_months += dur
                elif date.fromisoformat(start_str) < LLM_ERA:
                    # Partially pre-LLM
                    pre_llm_ml_months += min(dur, (LLM_ERA - date.fromisoformat(start_str)).days // 30)
            else:
                # Current role
                start = date.fromisoformat(start_str)
                if start < LLM_ERA:
                    months_pre = (LLM_ERA - start).days // 30
                    pre_llm_ml_months += min(dur, months_pre)
        except (ValueError, TypeError):
            pass

    # ---- Career company analysis -------------------------------------------
    product_company_months = 0
    services_months = 0
    all_companies = []

    for role in career:
        company = role.get('company', '')
        dur = role.get('duration_months', 0)
        all_companies.append(company)

        if _is_services_company(company):
            services_months += dur
        elif _company_is_product(role):
            product_company_months += dur

    total_career_months = sum(r.get('duration_months', 0) for r in career)
    services_only = (services_months >= 0.85 * total_career_months and
                     total_career_months > 0)

    # ---- Role title analysis ------------------------------------------------
    all_titles = [r.get('title', '') for r in career]
    current_title = profile.get('current_title', '')

    n_ml_titles = sum(_title_is_ml(t) for t in all_titles)
    n_adj_titles = sum(_title_is_adjacent_tech(t) for t in all_titles)
    n_nontech_titles = sum(_title_is_nontech(t) for t in all_titles)
    n_total = len(all_titles)

    # Fundamentally non-technical: all career titles are clearly non-tech.
    # We use TITLE-ONLY for this check (not descriptions) because the synthetic
    # dataset has shuffled descriptions — a Marketing Manager may have an ML
    # description but their title signal is reliable.
    all_nontech = (n_nontech_titles == n_total and n_total > 0)
    # Secondary check: even if some titles are ambiguous, zero domain signals
    # AND a non-tech current role is still non-tech
    no_ml_in_prose = (domain_count == 0 and not has_nlp_ir)
    is_fundamentally_nontech = all_nontech or (no_ml_in_prose and _title_is_nontech(current_title))

    # Has at least one tech/ML role in career
    has_any_tech_role = (n_ml_titles > 0 or n_adj_titles > 0 or
                         _title_is_ml(current_title) or
                         _title_is_adjacent_tech(current_title))

    # ---- Title-chaser detection ---------------------------------------------
    if len(career) >= 4:
        durations = [r.get('duration_months', 0) for r in career[:-1]]  # exclude current
        avg_tenure = sum(durations) / len(durations) if durations else 60
        # Also check title progression pattern
        title_changes = sum(
            1 for a, b in zip(all_titles, all_titles[1:]) if a.lower() != b.lower()
        )
        is_title_chaser = avg_tenure < 18 and title_changes >= 3
    else:
        is_title_chaser = False

    # ---- Location -----------------------------------------------------------
    location = profile.get('location', '').lower()
    country = profile.get('country', '').lower()
    in_india = 'india' in country
    in_target_city = any(city in location for city in TARGET_LOCATIONS)
    willing_to_relocate = signals.get('willing_to_relocate', False)

    # ---- Experience ---------------------------------------------------------
    yoe = float(profile.get('years_of_experience', 0))

    # ---- Evidence quotes (for reasoning column) ----------------------------
    # Search only career descriptions (not headline/summary) to avoid
    # headline fragments appearing as evidence quotes in reasoning.
    desc_text_only = ' '.join(r.get('description', '') for r in career)
    domain_quotes = []
    for pats, label in [
        (RANKING_PATS, 'ranking'),
        (EVAL_PATS, 'eval'),
        (RETRIEVAL_PATS, 'retrieval'),
        (VECTOR_DB_PATS, 'vectordb'),
        (RECSYS_PATS, 'recsys'),
    ]:
        qs = _find_quotes(desc_text_only, pats, 1)
        domain_quotes.extend(qs)
        if len(domain_quotes) >= 3:
            break

    return {
        # --- Domain signals ---
        'has_retrieval': has_retrieval,
        'has_ranking': has_ranking,
        'has_recsys': has_recsys,
        'has_embeddings': has_embeddings,
        'has_vector_db': has_vector_db,
        'has_eval_fw': has_eval_fw,
        'has_prod_deploy': has_prod_deploy,
        'has_nlp_ir': has_nlp_ir,
        'domain_count': domain_count,
        'cv_speech_primary': cv_speech_primary,

        # --- Career quality ---
        'pre_llm_ml_months': pre_llm_ml_months,
        'product_company_months': product_company_months,
        'services_months': services_months,
        'services_only': services_only,
        'total_career_months': total_career_months,

        # --- Role type ---
        'is_fundamentally_nontech': is_fundamentally_nontech,
        'has_any_tech_role': has_any_tech_role,
        'is_title_chaser': is_title_chaser,
        'n_ml_titles': n_ml_titles,
        'yoe': yoe,

        # --- Location ---
        'in_india': in_india,
        'in_target_city': in_target_city,
        'willing_to_relocate': willing_to_relocate,

        # --- Embedding input ---
        'career_prose': career_prose,

        # --- Reasoning material ---
        'domain_quotes': domain_quotes,
        'current_title': current_title,
        'current_company': profile.get('current_company', ''),
        'candidate_id': candidate['candidate_id'],
    }
