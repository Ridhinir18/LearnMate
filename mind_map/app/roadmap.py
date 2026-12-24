"""
Study roadmap maker - NO AI model, only basic NLP:
  1. tokenization      : split text into words
  2. stop-word removal : remove words like "the", "of", "and"
  3. stemming          : "sorting", "sorted" -> "sort"  (NLTK PorterStemmer)
  4. TF-IDF            : (scikit-learn) finds important words when the text is a paragraph
  5. simple rules      : decide which topic should be learned first
"""
import re
import heapq
from collections import Counter

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

stemmer = PorterStemmer()

# words that show a topic is an easy / starting topic, or a difficult / later topic
BASIC_WORDS = ["introduction", "intro", "basic", "basics", "fundamental", "fundamentals", "overview",
               "concept", "concepts", "definition", "terminology", "principles", "foundation", "history"]
ADVANCED_WORDS = ["advanced", "optimization", "optimisation", "application", "applications", "case",
                  "implementation", "design", "evaluation", "analysis", "integration", "future",
                  "trends", "research", "complex", "deep", "security", "performance"]

# words that tell HOW a topic should be studied
CALC_WORDS = ["formula", "calculate", "numerical", "equation", "solve", "problem", "probability",
              "algorithm", "complexity", "matrix", "integral", "derivative", "statistics"]
CODE_WORDS = ["program", "programming", "code", "python", "java", "sql", "function", "loop", "array",
              "pointer", "query", "script", "database", "html", "css", "javascript"]
DIAGRAM_WORDS = ["architecture", "model", "layer", "network", "diagram", "cycle", "protocol", "structure"]

# lines of a syllabus that are not topics
IGNORE_WORDS = {"credit", "credits", "marks", "hours", "hour", "reference", "references", "textbook",
                "textbooks", "books", "book", "total", "exam", "examination", "syllabus", "semester",
                "internal", "assessment", "outcome", "outcomes", "objective", "objectives", "page",
                "course", "code", "lecture", "lectures", "tutorial", "practical", "author", "edition"}

STAGE_NAMES = [
    "Step 1: Start here (basics)",
    "Step 2: Build the core",
    "Step 3: Go deeper",
    "Step 4: Apply and revise",
]


def stem_list(text):
    """tokenization + stop-word removal + stemming"""
    words = re.findall(r"[a-zA-Z][a-zA-Z+#]*", text.lower())
    return [stemmer.stem(w) for w in words if w not in ENGLISH_STOP_WORDS and len(w) > 2]


BASIC_STEMS = {stemmer.stem(w) for w in BASIC_WORDS}
ADVANCED_STEMS = {stemmer.stem(w) for w in ADVANCED_WORDS}
CALC_STEMS = {stemmer.stem(w) for w in CALC_WORDS}
CODE_STEMS = {stemmer.stem(w) for w in CODE_WORDS}
DIAGRAM_STEMS = {stemmer.stem(w) for w in DIAGRAM_WORDS}

LABEL_PATTERN = re.compile(
    r"^\s*((unit|module|chapter|week|lecture|part|section|topic)\s*[\divxIVX]+\s*[:.\-–)]?\s*"
    r"|\d+(\.\d+)*[.)]?\s+|[-•*▪●○■]\s*)", re.IGNORECASE)


# ------------------------------------------------------------------
#  1. Find the topics
# ------------------------------------------------------------------

def topics_from_lines(text):
    """Works for a normal syllabus: every line / comma part is a topic."""
    topics = []
    seen = set()
    for line in text.split("\n"):
        line = LABEL_PATTERN.sub("", line.strip())
        before_colon = re.sub(r"[^a-z ]", "", line.split(":")[0].lower()).split()
        if ":" in line and before_colon and before_colon[0] in IGNORE_WORDS:
            continue                          # lines like "Reference Books: ..." or "Course: ..."
        for piece in re.split(r"[,;:•|]|\s[-–—]\s", line):
            piece = LABEL_PATTERN.sub("", piece.strip()).strip(" .-")
            words = piece.split()
            if not (1 <= len(words) <= 8) or len(piece) < 3:
                continue
            stems = stem_list(piece)
            if not stems:
                continue
            first = re.sub(r"[^a-z]", "", words[0].lower())
            if first in IGNORE_WORDS or all(w.lower() in IGNORE_WORDS for w in words):
                continue
            key = " ".join(sorted(stems))
            if key in seen:
                continue
            seen.add(key)
            topics.append(piece[0].upper() + piece[1:])
    return topics


def topics_from_paragraph(text, how_many=15):
    """Works for a video transcript / web page: TF-IDF finds the important words and phrases."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.strip()) > 20]
    if len(sentences) < 3:
        return []
    try:
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=500,
                                     token_pattern=r"[a-zA-Z][a-zA-Z+#]{2,}")
        matrix = vectorizer.fit_transform(sentences)
    except ValueError:
        return []
    scores = matrix.sum(axis=0).A1
    names = vectorizer.get_feature_names_out()
    ranked = sorted(zip(names, scores), key=lambda x: x[1], reverse=True)

    topics, used = [], set()
    # phrases of two words first (they are clearer), then single words
    for want_phrase in (True, False):
        for phrase, _ in ranked:
            if (" " in phrase) != want_phrase:
                continue
            if not want_phrase and len(phrase) < 5:
                continue
            stems = set(stem_list(phrase))
            if not stems or stems & used:
                continue
            used |= stems
            topics.append(phrase.title())
            if len(topics) >= (how_many // 2 + 1 if want_phrase else how_many):
                break

    # a video / page explains things in a sensible order, so keep the order of first mention
    lower_text = text.lower()
    topics.sort(key=lambda t: lower_text.find(t.lower().split()[0]) if lower_text.find(t.lower().split()[0]) >= 0 else 10**9)
    return topics


# ------------------------------------------------------------------
#  2. Decide the learning order
# ------------------------------------------------------------------

def make_order(topics, text):
    n = len(topics)
    stems = [set(stem_list(t)) for t in topics]
    text_count = Counter(stem_list(text))

    # how many other topics share a word with this topic (a "central" topic is a foundation)
    share = Counter()
    for s in stems:
        for w in s:
            share[w] += 1

    # prerequisite: if the words of A are fully inside B (and B has more words), learn A first
    needs = {i: set() for i in range(n)}       # needs[b] = topics to learn before b
    for a in range(n):
        for b in range(n):
            if a != b and stems[a] and stems[a] < stems[b]:
                needs[b].add(a)

    score = []
    importance = []
    for i in range(n):
        s = stems[i]
        centrality = sum(share[w] - 1 for w in s) / max(len(s), 1)
        basic = len(s & BASIC_STEMS)
        advanced = len(s & ADVANCED_STEMS)
        freq = sum(text_count[w] for w in s) / max(len(s), 1)
        importance.append(freq)
        position = i / max(n - 1, 1)             # 0 = start of the syllabus, 1 = end
        score.append(advanced * 1.5 - basic * 2.0 - min(centrality, 2) * 0.2
                     + position * 2.0 + len(s) * 0.1)

    # arrange: always take the lowest score among the topics whose prerequisites are done
    done, order = set(), []
    waiting = [(score[i], i) for i in range(n) if not needs[i]]
    heapq.heapify(waiting)
    pending = {i for i in range(n) if needs[i]}
    while waiting:
        _, i = heapq.heappop(waiting)
        order.append(i)
        done.add(i)
        for j in list(pending):
            if needs[j] <= done:
                pending.discard(j)
                heapq.heappush(waiting, (score[j], j))
    order += sorted(pending)                      # safety, normally empty

    max_imp = max(importance) if importance else 1
    return order, needs, [x / max_imp if max_imp else 0 for x in importance]


def how_to_study(topic_stems):
    tips = []
    if topic_stems & CALC_STEMS:
        tips.append("solve solved examples and numericals")
    if topic_stems & CODE_STEMS:
        tips.append("write small programs yourself")
    if topic_stems & DIAGRAM_STEMS:
        tips.append("draw the diagram from memory")
    if not tips:
        tips.append("read the definitions, make short notes, then revise with examples")
    return tips[0].capitalize() + (" and " + tips[1] if len(tips) > 1 else "") + "."


# ------------------------------------------------------------------
#  3. Build the tree
# ------------------------------------------------------------------

def make_roadmap(text, title):
    note = ""
    topics = topics_from_lines(text)
    if len(topics) < 4:
        topics = topics_from_paragraph(text)
        note = "Topics were picked automatically from the text."
    if not topics:
        return {"topic": title, "note": "", "nodes": []}

    if len(topics) > 30:
        # keep the 30 topics the text talks about most, but keep their original order
        text_count = Counter(stem_list(text))
        rank = sorted(range(len(topics)),
                      key=lambda i: -sum(text_count[w] for w in stem_list(topics[i])) / max(len(stem_list(topics[i])), 1))
        keep = sorted(rank[:30])
        topics = [topics[i] for i in keep]
        note = "Many topics found, so the 30 most important ones are shown."

    order, needs, importance = make_order(topics, text)
    stems = [set(stem_list(t)) for t in topics]
    needed_by = {i: [] for i in range(len(topics))}
    for b, items in needs.items():
        for a in items:
            needed_by[a].append(b)

    stage_count = 3 if len(order) <= 9 else 4
    stage_names = STAGE_NAMES[:stage_count - 1] + [STAGE_NAMES[-1]] if stage_count == 4 else \
        [STAGE_NAMES[0], STAGE_NAMES[1], STAGE_NAMES[3]]
    size = -(-len(order) // stage_count)          # ceiling division

    nodes = [{"id": "root", "label": title or "Study Roadmap",
              "description": "Follow the steps from left to right. Topics are numbered in the order you should study them.",
              "parentId": None}]
    for s in range(stage_count):
        part = order[s * size:(s + 1) * size]
        if not part:
            continue
        stage_id = f"stage{s + 1}"
        nodes.append({"id": stage_id, "label": stage_names[s],
                      "description": f"{len(part)} topic(s) in this step.", "parentId": "root"})
        for i in part:
            number = order.index(i) + 1
            hours = 1 + round(importance[i] * 2)
            lines = [f"How to study: {how_to_study(stems[i])}",
                     f"Suggested time: about {hours} hour(s)."]
            if needs[i]:
                lines.append("Learn after: " + ", ".join(topics[a] for a in sorted(needs[i], key=order.index)) + ".")
            if needed_by[i]:
                lines.append("Needed before: " + ", ".join(topics[b] for b in needed_by[i]) + ".")
            nodes.append({"id": f"t{i}", "label": f"{number}. {topics[i]}",
                          "description": "\n".join(lines), "parentId": stage_id})

    return {"topic": title or "Study Roadmap", "note": note, "nodes": nodes}
