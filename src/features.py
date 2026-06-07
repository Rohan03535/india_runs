"""
Evidence feature extraction from candidate profiles.

Reads from CAREER PROSE (descriptions, headline, summary) — never from the raw
skills array, which is the keyword-stuffing trap. The skills array is only used
for the trust-weighted skill check in honeypot detection.

v2: Added depth features, education quality, research signals, LLM+IR, scale,
    JD keyword density, seniority signals, ML consistency.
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

# Top educational institutions
TOP_INSTITUTES = {
    'iit', 'iim', 'iisc', 'iiit',
    'nit ', 'nit,', 'nit-',  # National Institutes of Technology
    'bits pilani', 'bits, pilani',
    'stanford', 'mit', 'carnegie mellon', 'cmu',
    'berkeley', 'oxford', 'cambridge', 'harvard',
    'caltech', 'epfl', 'eth zurich',
    'jadavpur', 'jadavpur university',
    'anna university', 'pune university', 'delhi university',
    'iiser', 'tifr',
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
    r'\b(candidate retrieval|document retrieval|passage retrieval|entity retrieval)\b',
    r'\b(query.{0,15}document|document.{0,15}query|relevance.{0,15}model)\b',
    r'\b(first.stage retrieval|two.stage retrieval|recall.{0,10}precision)\b',
]]

RANKING_PATS = [_c(p) for p in [
    r'\b(ranking|ranker|re.rank|rerank|ranked results|rank.{0,20}algorithm)\b',
    r'\b(learning.to.rank|learn.{0,10}rank|ltr|pointwise|pairwise|listwise)\b',
    r'\b(NDCG|MRR|MAP|mean average precision|mean reciprocal rank|normalized discounted cumulative)\b',
    r'\b(candidate ranking|search ranking|result ranking|relevance ranking)\b',
    r'\b(relevance score|relevance signal|relevance model|relevance feedback)\b',
    r'\b(gradient.boosted.{0,15}rank|neural.{0,10}rank|tree.{0,10}rank)\b',
    r'\b(feed ranking|news feed|content ranking|product ranking|job ranking)\b',
]]

RECSYS_PATS = [_c(p) for p in [
    r'\b(recommendation|recommender system|recsys|recs)\b',
    r'\b(collaborative filtering|matrix factorization|content.based filtering)\b',
    r'\b(personalization|personalized|user.{0,10}item|item.{0,10}item)\b',
    r'\b(two.tower|dual.encoder|item embedding|user embedding)\b',
    r'\b(candidate generation|item discovery|content discovery|feed generation)\b',
    r'\b(click.through|implicit feedback|explicit feedback|user engagement)\b',
    r'\b(session.based recommendation|sequential recommendation)\b',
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
    r'\b(interleaving|shadow.testing|holdout experiment|control group)\b',
    r'\b(recall@|precision@|F1.score|AUC.{0,10}rank|DCG|gain.{0,10}ranking)\b',
    r'\b(online.metric|offline.metric|engagement.metric|business.metric)\b',
    r'\b(backtest|replay.{0,10}experiment|counterfactual)\b',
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

# New v2 patterns

# Scale/impact — quantitative mentions
SCALE_PATS = [_c(p) for p in [
    r'\b([0-9]+[KkMmBb])\s*(users|queries|requests|impressions|products|documents|items|candidates|profiles|daily|monthly)\b',
    r'\b(million|billion|hundred.thousand)\s*(users|queries|items|candidates|requests|impressions)\b',
    r'\b(at scale|large.scale|high.traffic|millions of|billions of|tens of millions)\b',
    r'\b([0-9]+[KkMmBb])\s*(QPS|TPS|RPS|rpm)\b',
    r'\b(reduced.{0,20}(latency|p99|p95)|improved.{0,20}(NDCG|MRR|recall|precision|CTR))\b',
    r'\b([0-9]+)%\s*(improvement|reduction|lift|gain|increase|decrease)\b',
]]

# LLM/generative AI experience
LLM_PATS = [_c(p) for p in [
    r'\b(LLM|large.language.model|generative.AI|GenAI)\b',
    r'\b(GPT.?[234]|ChatGPT|Claude|Gemini|Llama|Mistral|Falcon|Phi)\b',
    r'\b(RAG|retrieval.augmented.generation|retrieval.augmented)\b',
    r'\b(RLHF|instruction.tuning|DPO|PPO.{0,10}train|FLAN)\b',
    r'\b(prompt.engineer|prompt.optim|prompt.template|chain.of.thought)\b',
    r'\b(LangChain|LlamaIndex|Haystack|semantic.kernel)\b',
]]

# Research/publications
RESEARCH_PATS = [_c(p) for p in [
    r'\b(NeurIPS|ICML|ICLR|ACL|EMNLP|NAACL|SIGIR|WWW|RecSys|WSDM|ECIR|KDD|CIKM|AAAI)\b',
    r'\b(arxiv|arXiv|published.{0,20}paper|research paper|journal paper|conference paper)\b',
    r'\b(patent|provisional patent|filed.{0,10}patent)\b',
    r'\b(open.source.{0,20}(contributor|project|library)|github\.com|open.sourced)\b',
    r'\b(kaggle|top.{0,5}%|leaderboard|competition.{0,15}rank)\b',
    r'\b(invited.{0,10}(speaker|talk|lecture)|keynote|workshop.{0,10}organiz)\b',
]]

# JD-specific keyword density (exact terms from the job description)
JD_EXACT_KEYWORDS = [
    'ndcg', 'mrr', 'map', 'learning to rank', 'ltr', 'lambdamart',
    'elasticsearch', 'opensearch', 'bm25', 'inverted index',
    'faiss', 'pinecone', 'qdrant', 'milvus', 'vector database',
    'bi-encoder', 'cross-encoder', 'dense retrieval', 'hybrid search',
    'xgboost', 'lightgbm', 'gradient boosting',
    'collaborative filtering', 'matrix factorization', 'two-tower',
    'a/b test', 'a-b test', 'online experiment',
    'offline evaluation', 'position bias',
    'recall@', 'precision@', 'dcg',
]

# ---- v3 new patterns -------------------------------------------------------

# "Shipped/launched/deployed a ranking/search/recsys system to real users"
# This is THE key JD requirement: "shipped at least one end-to-end system"
SHIPPED_DOMAIN_PATS = [_c(p) for p in [
    r'\b(shipped|launched|deployed|delivered|released|rolled out).{0,40}(ranking|search|recommendation|retrieval|recsys|rec system|discovery)\b',
    r'\b(ranking|search|recommendation|retrieval|recsys|discovery).{0,40}(shipped|launched|deployed|delivered|in production|live|real users)\b',
    r'\b(took.{0,15}(ranking|search|recsys|retrieval).{0,15}(production|live|users))\b',
    r'\b(owned.{0,30}(ranking|search|retrieval|recsys).{0,30}(system|pipeline|platform))\b',
]]

# Pre-LLM experience SPECIFICALLY in ranking/retrieval/recsys (not just any ML)
DOMAIN_SPECIFIC_ML_PATS = [_c(p) for p in [
    r'\b(ranking|ranker|re.rank|learning.to.rank|LTR|NDCG|MRR)\b',
    r'\b(retrieval|search engine|search system|information retrieval|elasticsearch|bm25)\b',
    r'\b(recommendation|recommender|recsys|collaborative filtering|matrix factorization)\b',
    r'\b(embedding.{0,15}(search|retrieval|similarity)|dense retrieval|semantic search)\b',
    r'\b(candidate generation|item retrieval|document retrieval|query understanding)\b',
]]

# Specific tools — people who actually used them mention them by name
TOOL_SPECIFICITY_PATS = [_c(p) for p in [
    r'\b(FAISS|faiss|ScaNN|HNSW|annoy|nmslib)\b',
    r'\b(Elasticsearch|OpenSearch|Solr|Lucene)\b',
    r'\b(Pinecone|Qdrant|Weaviate|Milvus|ChromaDB|pgvector)\b',
    r'\b(XGBoost|LightGBM|CatBoost).{0,30}(rank|retrieval|recommendation|search)\b',
    r'\b(Spark|PySpark|Flink|Kafka).{0,30}(ML|feature|pipeline)\b',
    r'\b(Airflow|MLflow|Kubeflow|Ray|Dask|Databricks)\b',
    r'\b(sentence.transformer|HuggingFace|Transformers|BERT.{0,15}(fine|rank))\b',
    r'\b(two.tower|dual.encoder|bi.encoder|cross.encoder).{0,20}(train|deploy|produc)\b',
]]

# Owning/building the eval framework (stronger than just mentioning NDCG)
EVAL_OWNERSHIP_PATS = [_c(p) for p in [
    r'\b(built|designed|created|developed|implemented|owned|established|set.up).{0,40}(evaluation|eval|NDCG|MRR|ranking.metric|offline.metric)\b',
    r'\b(evaluation|eval).{0,30}(framework|pipeline|system|infrastructure|platform).{0,20}(built|created|designed|owned|from.scratch)\b',
    r'\b(from.scratch.{0,30}(eval|NDCG|MRR)|NDCG.{0,30}from.scratch|defined.{0,20}(metrics|evaluation))\b',
    r'\b(A.B.{0,5}test.{0,30}(framework|system|platform)|experimentation.{0,20}(platform|framework))\b',
    r'\b(offline.to.online|offline.online.{0,20}(correlation|gap|bridg))\b',
]]

# Candidate/talent matching — directly relevant to Redrob's product
CANDIDATE_MATCHING_PATS = [_c(p) for p in [
    r'\b(candidate.{0,20}(ranking|retrieval|matching|scoring|search|discovery))\b',
    r'\b(talent.{0,20}(matching|ranking|search|discovery|sourcing))\b',
    r'\b(resume.{0,20}(ranking|matching|scoring|retrieval))\b',
    r'\b(recruiter.{0,30}(search|matching|ranking|recommendation))\b',
    r'\b(job.{0,20}(recommendation|matching|ranking|retrieval))\b',
    r'\b(hiring.{0,20}(algorithm|ranking|matching|intelligence))\b',
]]

# Hands-on senior roles — JD wants Staff/Principal who STILL CODE
HANDS_ON_SENIOR_PATS = [_c(p) for p in [
    r'\b(staff|principal|senior staff|distinguished)\s*(machine learning|ML|AI|data|NLP|search|ranking|software)?\s*(engineer|scientist)\b',
    r'\b(senior|sr\.?)\s*(machine learning|ML|AI|NLP|search|ranking|software|applied)\s*(engineer|scientist)\b',
    r'\b(lead\s*(engineer|scientist)|tech\s*lead|technical\s*lead)\b',
]]

# Management/architecture titles — JD DISQUALIFIES "stopped coding 18+ months"
# "senior engineer who hasn't written production code... moved into architecture/tech-lead"
MANAGEMENT_TITLE_PATS = [_c(p) for p in [
    r'\b(director|vp|vice president|head of|chief|c-level|cto|ceo|coo)\b',
    r'\b(engineering manager|eng manager|em\b|people manager|delivery manager|program manager)\b',
    r'\b(senior manager|group manager|general manager|associate director)\b',
]]

# Pure-architecture titles (no hands-on coding implied)
ARCHITECT_TITLE_PATS = [_c(p) for p in [
    r'\b(solution architect|enterprise architect|software architect|principal architect|chief architect)\b',
    r'\b(technical architect|cloud architect|data architect|ML architect|AI architect)\b',
]]

# Academic / research-only role titles (JD: "pure research without production" = DQ)
ACADEMIC_TITLE_PATS = [_c(p) for p in [
    r'\b(postdoc|post.doctoral|post.doc|phd student|ph\.?d\.? candidate|doctoral)\b',
    r'\b(research assistant|research associate|research fellow|research scholar|research scientist)\b',
    r'\b(professor|asst\.? professor|associate professor|assistant professor|lecturer|faculty)\b',
    r'\b(visiting researcher|visiting scholar|academic|teaching assistant)\b',
]]

# Academic employers (universities, research institutes — not product companies)
ACADEMIC_EMPLOYER_PATS = [_c(p) for p in [
    r'\b(university|institute of technology|research institute|national lab|laboratory)\b',
    r'\b(iit |iisc|iiit|mit |stanford|berkeley|cmu|max planck|inria|cnrs)\b',
    r'\b(college|académie|polytechnic|research center|research centre)\b',
]]

# Hands-on technical work signal (proves they still code)
HANDS_ON_WORK_PATS = [_c(p) for p in [
    r'\b(built|coded|implemented|developed|wrote|programmed|engineered|designed and built)\b',
    r'\b(deployed|shipped|launched|trained|fine.tuned|optimized|debugged|refactored)\b',
    r'\b(python|pytorch|tensorflow|code|codebase|pull request|commit|repository)\b',
]]

# External validation signal (papers, talks, OSS) — JD wants this for long-tenure folks
EXTERNAL_VALIDATION_PATS = [_c(p) for p in [
    r'\b(published|paper|patent|open.source|github|talk|keynote|conference|blog)\b',
    r'\b(NeurIPS|ICML|ICLR|ACL|EMNLP|SIGIR|KDD|RecSys|arxiv|kaggle)\b',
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


def _compute_education_quality(education):
    """Score education quality [0, 1]. IIT/NIT/BITS/PhD = top."""
    if not education:
        return 0.3  # Unknown but not penalized

    best = 0.0
    for edu in education:
        school = edu.get('school', '').lower()
        degree = edu.get('degree', '').lower()
        field = edu.get('field', '').lower()

        # Institute quality
        inst_score = 0.3  # default
        for inst in TOP_INSTITUTES:
            if inst in school:
                inst_score = 1.0
                break
        # Some well-known universities
        if any(x in school for x in ['vit ', 'manipal', 'srm ', 'amity']):
            inst_score = max(inst_score, 0.45)
        if 'university' in school or 'college' in school:
            inst_score = max(inst_score, 0.35)

        # Degree level
        degree_score = 0.3
        if any(x in degree for x in ['phd', 'ph.d', 'doctor']):
            degree_score = 0.9
        elif any(x in degree for x in ['master', 'm.tech', 'mtech', 'm.e.', 'ms ', 'msc']):
            degree_score = 0.6
        elif any(x in degree for x in ['bachelor', 'b.tech', 'btech', 'b.e.', 'bsc', 'be ']):
            degree_score = 0.4

        # CS/ML field bonus
        field_bonus = 0.0
        if any(x in field for x in ['computer', 'machine learning', 'data science',
                                      'artificial intelligence', 'information technology',
                                      'statistics', 'mathematics']):
            field_bonus = 0.1

        combined = min(1.0, (inst_score * 0.5 + degree_score * 0.5) + field_bonus)
        best = max(best, combined)

    return best


# ---------------------------------------------------------------------------
# Main extractor
# ---------------------------------------------------------------------------

def extract_features(candidate):
    """
    Extract all evidence features from a single candidate profile.
    Returns a dict used by scorer.py, honeypot.py, reasoning.py, ltr.py.
    """
    profile = candidate['profile']
    career = candidate.get('career_history', [])
    skills = candidate.get('skills', [])
    education = candidate.get('education', [])
    signals = candidate.get('redrob_signals', {})

    # ---- Build career prose ------------------------------------------------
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

    # ---- Domain signals (boolean: present/absent in prose) ------------------
    has_retrieval    = _any_match(career_prose, RETRIEVAL_PATS)
    has_ranking      = _any_match(career_prose, RANKING_PATS)
    has_recsys       = _any_match(career_prose, RECSYS_PATS)
    has_embeddings   = _any_match(career_prose, EMBEDDING_PATS)
    has_vector_db    = _any_match(career_prose, VECTOR_DB_PATS)
    has_eval_fw      = _any_match(career_prose, EVAL_PATS)
    has_prod_deploy  = _any_match(career_prose, PROD_DEPLOY_PATS)
    has_nlp_ir       = _any_match(career_prose, NLP_IR_PATS)
    has_cv_speech    = _any_match(career_prose, CV_SPEECH_PATS)

    # ---- NEW: Depth features (continuous counts) ----------------------------
    ranking_depth    = _count_matches(career_prose, RANKING_PATS)
    eval_depth       = _count_matches(career_prose, EVAL_PATS)
    retrieval_depth  = _count_matches(career_prose, RETRIEVAL_PATS)
    embedding_depth  = _count_matches(career_prose, EMBEDDING_PATS)
    recsys_depth     = _count_matches(career_prose, RECSYS_PATS)

    # Domain breadth (how many of the 5 core signals present)
    domain_count = sum([has_retrieval, has_ranking, has_recsys, has_embeddings, has_vector_db])

    # CV/speech primary: strong CV signal but no NLP/IR/ranking
    cv_speech_primary = (has_cv_speech and
                         not has_nlp_ir and
                         not has_retrieval and
                         not has_ranking and
                         not has_recsys)

    # ---- NEW: Scale/impact features -----------------------------------------
    has_scale_mention = _any_match(career_prose, SCALE_PATS)
    scale_depth = _count_matches(career_prose, SCALE_PATS)

    # ---- NEW: LLM signals ---------------------------------------------------
    has_llm = _any_match(career_prose, LLM_PATS)
    # LLM + retrieval/ranking = RAG/search builder (positive)
    llm_plus_ir = has_llm and (has_retrieval or has_ranking or has_recsys or has_embeddings)

    # ---- NEW: Research/publication signals ----------------------------------
    full_text = career_prose
    if education:
        full_text += ' ' + ' '.join(
            edu.get('school', '') + ' ' + edu.get('field', '') for edu in education
        )
    has_research = _any_match(full_text, RESEARCH_PATS)
    research_depth = _count_matches(full_text, RESEARCH_PATS)

    # ---- NEW: JD keyword density --------------------------------------------
    prose_lower = career_prose.lower()
    jd_keyword_count = sum(1 for kw in JD_EXACT_KEYWORDS if kw in prose_lower)

    # ---- NEW: Education quality ---------------------------------------------
    edu_quality = _compute_education_quality(education)

    # ---- Seniority signals (v4: distinguish hands-on senior vs management) ---
    current_title_str = profile.get('current_title', '') or ''
    all_title_text = current_title_str + ' ' + ' '.join(
        r.get('title', '') for r in career
    )
    # Hands-on senior (Staff/Principal/Senior eng who still codes) = POSITIVE
    is_senior = _any_match(all_title_text, HANDS_ON_SENIOR_PATS)

    # ---- v4: JD disqualifier signals ----------------------------------------
    # Sort career most-recent-first to inspect recent roles
    try:
        career_recent = sorted(career, key=lambda r: r.get('start_date', '2000-01-01'),
                               reverse=True)
    except Exception:
        career_recent = career

    # (A) STOPPED CODING: recent role is management/architecture w/o hands-on work.
    # JD: "senior engineer who hasn't written production code in last 18 months
    # because moved into 'architecture' or 'tech lead' roles — will not move forward"
    stopped_coding = False
    if career_recent:
        recent_role = career_recent[0]
        recent_title = recent_role.get('title', '')
        recent_desc = recent_role.get('description', '')
        is_mgmt = (_any_match(recent_title, MANAGEMENT_TITLE_PATS) or
                   _any_match(recent_title, ARCHITECT_TITLE_PATS))
        recent_hands_on = _any_match(recent_desc, HANDS_ON_WORK_PATS)
        # Management title in recent role + no hands-on coding signal = stopped coding
        if is_mgmt and not recent_hands_on:
            stopped_coding = True

    # (B) RESEARCH-ONLY: academic/research career WITHOUT production deployment.
    # JD: "pure research environments without any production deployment — we will not move forward"
    n_academic_titles = sum(_any_match(r.get('title', ''), ACADEMIC_TITLE_PATS) for r in career)
    n_academic_employers = sum(_any_match(r.get('company', ''), ACADEMIC_EMPLOYER_PATS) for r in career)
    academic_heavy = (n_academic_titles >= max(1, len(career) // 2) or
                      n_academic_employers >= max(1, len(career) // 2))
    has_production = has_prod_deploy or _any_match(career_prose, SHIPPED_DOMAIN_PATS)
    research_only = academic_heavy and not has_production

    # (C) CLOSED-SOURCE NO VALIDATION: 5+ yrs single-company, no papers/talks/OSS.
    # JD: "entirely on closed-source proprietary systems for 5+ years without
    # external validation (papers, talks, open-source)"
    has_external_validation = _any_match(full_text, EXTERNAL_VALIDATION_PATS)
    longest_tenure = max((r.get('duration_months', 0) for r in career), default=0)
    closed_no_validation = (longest_tenure >= 60 and not has_external_validation
                            and len(career) <= 2)

    # ---- v3: New high-signal features ------------------------------------------

    # 1. Shipped a ranking/search/recsys system to production
    shipped_domain = _any_match(career_prose, SHIPPED_DOMAIN_PATS)
    shipped_domain_depth = _count_matches(career_prose, SHIPPED_DOMAIN_PATS)

    # 2. Tool specificity — actually used the tools
    tool_specificity_count = _count_matches(career_prose, TOOL_SPECIFICITY_PATS)

    # 3. Eval framework ownership (built it, not just mentioned it)
    eval_ownership = _any_match(career_prose, EVAL_OWNERSHIP_PATS)

    # 4. Candidate/talent matching (directly relevant to Redrob)
    has_candidate_matching = _any_match(career_prose, CANDIDATE_MATCHING_PATS)

    # 5. Recent domain ratio — how much domain work is in RECENT roles
    # Sort career by start_date (most recent first), look at last 2 roles
    try:
        sorted_career = sorted(career, key=lambda r: r.get('start_date', '2000-01-01'), reverse=True)
        recent_2 = sorted_career[:2]
        recent_prose = ' '.join(r.get('description', '') + ' ' + r.get('title', '') for r in recent_2)
        recent_domain_count = sum([
            _any_match(recent_prose, RANKING_PATS),
            _any_match(recent_prose, RETRIEVAL_PATS),
            _any_match(recent_prose, RECSYS_PATS),
            _any_match(recent_prose, EMBEDDING_PATS),
            _any_match(recent_prose, EVAL_PATS),
        ])
        # Normalize by domain_count so it's a ratio
        recent_domain_ratio = recent_domain_count / max(domain_count, 1) if domain_count > 0 else 0.0
    except Exception:
        recent_domain_ratio = 0.5

    # ---- Pre-LLM ML experience ----------------------------------------------
    LLM_ERA = date(2022, 1, 1)
    pre_llm_ml_months = 0
    pre_llm_domain_months = 0  # v3: domain-specific (ranking/retrieval/recsys)
    ml_total_months = 0
    for role in career:
        desc = role.get('description', '')
        is_ml_role = _any_match(desc, ML_PATS + NLP_IR_PATS + RANKING_PATS + RETRIEVAL_PATS)
        is_domain_role = _any_match(desc, DOMAIN_SPECIFIC_ML_PATS)  # v3: more specific
        if not is_ml_role:
            continue
        dur = role.get('duration_months', 0)
        ml_total_months += dur
        end_str = role.get('end_date')
        start_str = role.get('start_date', '2020-01-01')
        try:
            if end_str:
                end = date.fromisoformat(end_str)
                if end < LLM_ERA:
                    pre_llm_ml_months += dur
                    if is_domain_role:
                        pre_llm_domain_months += dur
                elif date.fromisoformat(start_str) < LLM_ERA:
                    months_pre = (LLM_ERA - date.fromisoformat(start_str)).days // 30
                    add = min(dur, months_pre)
                    pre_llm_ml_months += add
                    if is_domain_role:
                        pre_llm_domain_months += add
            else:
                start = date.fromisoformat(start_str)
                if start < LLM_ERA:
                    months_pre = (LLM_ERA - start).days // 30
                    add = min(dur, months_pre)
                    pre_llm_ml_months += add
                    if is_domain_role:
                        pre_llm_domain_months += add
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

    # Services career fraction (continuous, for LTR)
    services_ratio = services_months / max(total_career_months, 1)

    # ML consistency: fraction of career in ML/tech roles
    ml_consistency = ml_total_months / max(total_career_months, 1)

    # ---- Role title analysis ------------------------------------------------
    all_titles = [r.get('title', '') for r in career]
    current_title = profile.get('current_title', '')

    n_ml_titles = sum(_title_is_ml(t) for t in all_titles)
    n_adj_titles = sum(_title_is_adjacent_tech(t) for t in all_titles)
    n_nontech_titles = sum(_title_is_nontech(t) for t in all_titles)
    n_total = len(all_titles)

    all_nontech = (n_nontech_titles == n_total and n_total > 0)
    no_ml_in_prose = (domain_count == 0 and not has_nlp_ir)
    is_fundamentally_nontech = all_nontech or (no_ml_in_prose and _title_is_nontech(current_title))

    has_any_tech_role = (n_ml_titles > 0 or n_adj_titles > 0 or
                         _title_is_ml(current_title) or
                         _title_is_adjacent_tech(current_title))

    # ---- Title-chaser detection ---------------------------------------------
    if len(career) >= 4:
        durations = [r.get('duration_months', 0) for r in career[:-1]]
        avg_tenure = sum(durations) / len(durations) if durations else 60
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
        # --- Domain signals (binary) ---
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

        # --- NEW: Depth features (continuous) ---
        'ranking_depth': ranking_depth,
        'eval_depth': eval_depth,
        'retrieval_depth': retrieval_depth,
        'embedding_depth': embedding_depth,
        'recsys_depth': recsys_depth,

        # --- NEW: Scale/impact ---
        'has_scale_mention': has_scale_mention,
        'scale_depth': scale_depth,

        # --- NEW: LLM signals ---
        'has_llm': has_llm,
        'llm_plus_ir': llm_plus_ir,

        # --- NEW: Research ---
        'has_research': has_research,
        'research_depth': research_depth,

        # --- NEW: JD keyword density ---
        'jd_keyword_count': jd_keyword_count,

        # --- NEW: Education quality ---
        'edu_quality': edu_quality,

        # --- NEW: Seniority ---
        'is_senior': is_senior,

        # --- v4: JD disqualifier signals ---
        'stopped_coding': stopped_coding,
        'research_only': research_only,
        'closed_no_validation': closed_no_validation,

        # --- v3: High-signal features ---
        'shipped_domain': shipped_domain,
        'shipped_domain_depth': shipped_domain_depth,
        'tool_specificity_count': tool_specificity_count,
        'eval_ownership': eval_ownership,
        'has_candidate_matching': has_candidate_matching,
        'recent_domain_ratio': recent_domain_ratio,
        'pre_llm_domain_months': pre_llm_domain_months,

        # --- Career quality ---
        'pre_llm_ml_months': pre_llm_ml_months,
        'product_company_months': product_company_months,
        'services_months': services_months,
        'services_only': services_only,
        'services_ratio': services_ratio,
        'ml_consistency': ml_consistency,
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
