from s4_rule_grounder import words

def summaries(index, metadata, endpoints, text, limit=6):
    tokens = words(text)
    def relevance(name):
        return sum(index.idf.get(t, 1.0) for t in sorted(words(name) & tokens))
    ranked = []
    for position, ep in enumerate(dict.fromkeys(endpoints)):
        description, parts = metadata.get(ep, ('', []))
        if not parts:
            parts = [('term', term, None) for term in index.terms[ep]]
        parts = sorted(parts, key=lambda p: (-relevance(p[1]), p[1], p[0]))
        matched = [p for p in parts if relevance(p[1]) > 0][:8]
        evidence = dict(endpoint=f'E{ep}', fields=[
            dict(kind=kind, name=name, **({'triples':int(n)} if n is not None else {}))
            for kind, name, n in matched])
        if description:
            evidence['description'] = description[:250]
        score = 1/(position+1) + relevance(description)/4 + max(
            (relevance(name) for _, name, _ in matched), default=0)
        ranked.append((-score, position, evidence))
    return [row[2] for row in sorted(ranked)[:limit]]
