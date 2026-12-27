"""从当前词条已核实的事实和原文片段中，为缺少显式引用的段落查找出处。"""

import re
from collections import Counter, defaultdict

from app.models import SourceRef, WikiPage
from app.utils.lexical import lexical_terms


class PassageSources:
    def __init__(self, page: WikiPage, titles: dict[SourceRef, str], previews: dict[SourceRef, str]):
        self.index = defaultdict(list)
        self.entries = []
        allowed = {ref for ref in page.sources if ref.kb_id == page.kb_id and titles.get(ref)}
        for fact in page.facts:
            self._add(fact.statement, [ref for ref in fact.sources if ref in allowed], True)
        for ref, text in previews.items():
            if ref in allowed:
                self._add(text, [ref], False)

    def _add(self, text, refs, fact):
        if not refs:
            return
        terms = set(lexical_terms(text))
        for term in terms:
            self.index[term].append(len(self.entries))
        self.entries.append((terms, refs, fact))

    def match(self, text: str) -> list[SourceRef]:
        found = {}
        for sentence in re.split(r"[。！？；\n]", text):
            terms = set(lexical_terms(sentence))
            # 日期和数字相同不足以认定是同一事件。
            keywords = {term for term in terms if not term.isdigit() and term not in {"年", "月", "日"}}
            hits = Counter(i for term in terms for i in self.index.get(term, ()))
            best, selected = 0, []
            for i, count in hits.items():
                evidence, refs, fact = self.entries[i]
                if len(keywords.intersection(evidence)) < 2:
                    continue
                if count < 4 and not (count >= 2 and terms == evidence):
                    continue
                # 事实可能只对应长句的一部分。长原文片段则要求覆盖正文的大部分词项。
                coverage = count / len(terms)
                if fact and count >= 6:
                    coverage = max(coverage, count / len(evidence))
                if coverage < (0.45 if fact else 0.55):
                    continue
                score = coverage * count + (1 if fact else 0)
                if score > best:
                    best, selected = score, refs
                elif score == best and {r.doc_id for r in selected} != {r.doc_id for r in refs}:
                    selected = []
            for ref in selected:
                found.setdefault(ref.doc_id, ref)
        return list(found.values())
