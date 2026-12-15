"""Optional outside evidence under the local planner's cumulative ledger."""

from __future__ import annotations

import collections
import contextlib
import re

from .continuity import (UNAVAILABLE, candidate, coverage, lineage_for, linked_update, projection,
                         resolve_unit, verify)
from .history_search import RecallStopped, _words, _STOPWORDS


@contextlib.contextmanager
def headroom(budget):
    """A temporary ceiling on the same ledger. Costs remain charged on every exit."""
    saved = {}
    try:
        for field, cap in (("vm_steps", 150000), ("source_bytes", 786432), ("results", 48), ("result_tokens", 6000)):
            maximum = "max_" + field
            limit = saved[maximum] = getattr(budget, maximum)
            used = getattr(budget, field)
            if used >= limit * .8:
                raise RecallStopped("outside-local-reserve")
            setattr(budget, maximum, min(limit * 9 // 10, used + min(cap, limit // 10)))
        yield
    finally:
        for key, value in saved.items():
            setattr(budget, key, value)


def terms(query):
    return [word for word in _words(query, 64) if word not in _STOPWORDS and len(word) > 2][:12]


def tokens(text):
    return (len(text.encode()) + 2) // 3


class SharedRecall:
    """Independent outside admission. No local archive slots or active history ranks."""
    def __init__(self, search, conv, query):
        self.directory, self.target = search.directory, search.policy
        self.current, self.query = conv["id"], query
        self.candidates, self.searched = {}, set()
        self.report = {"status": "not-searched", "lookups": 0, "source_reads": 0, "stale": 0,
                       "bytes": 0, "sql": 0, "tokens": 0, "dropped": 0}
        self.personal = bool(re.search(r"\b(i|my|me|myself|advice|we|our|should|feel|life|remember)\b", query, re.I))
        self.comparison = bool(re.search(r"\b(compare|elsewhere|other projects?|across|contrast|compared|previously)\b",
                                         query, re.I))

    def _eligible(self, db, lookup, term=None):
        # Filter by projected ownership and current owner policy before
        # applying the routing cap. This only removes candidates. A hit
        # still needs a fresh canonical membership and receipt check.
        if lookup == "background":
            select = "SELECT c.* FROM shared_claims c INDEXED BY shared_priority"
            predicate = "c.importance>=2"
            order = "c.importance DESC,c.reported DESC,c.id LIMIT 24"
            args = []
        else:
            select = "SELECT c.unit FROM shared_terms c"
            predicate = "c.term=?"
            order = "c.unit DESC LIMIT 32"
            args = [term]
        sql = (select + " CROSS JOIN shared_units u ON c.unit=u.id "
               "CROSS JOIN shared_sources s ON s.epoch=u.epoch "
               "LEFT JOIN authority.projects p ON p.id=s.project WHERE " + predicate +
               " AND s.owner!=? AND (s.project IS NULL OR (s.project IS NOT ? AND p.memory_mode='shared')) "
               "ORDER BY " + order)
        return db.execute(sql, [*args, "h:" + self.current, self.target.project]).fetchall()

    def _accept(self, text, receipt, budget, *, reason, rank, category="", scope=""):
        if receipt["owner"] == "h:" + self.current:
            return
        key = lineage_for(text)
        if key in self.candidates and self.candidates[key][0] >= rank:
            return
        budget.consume_results(tokens(text))
        raw = receipt["source"]
        history = receipt["owner"].startswith("h:")
        ref = {"kind": "shared-background" if category else "outside-history" if history else "outside-memory",
               "origin": "outside", "project_id": receipt["donor"][2], "shared_receipt": receipt,
               "source_refs": [raw] if history else raw["source_refs"], "reason": reason, "reported": raw["timestamp"],
               "reviewed": not category and not history, "derived": bool(category)}
        self.candidates[key] = (rank, text, ref, category, scope)

    def _ambient(self, db, budget):
        rows = self._eligible(db, "background")
        found = 0
        for row in rows:
            budget.check()
            if found >= 6:
                break
            try:
                item = candidate(self.directory, db, row, self.target, budget, outside=True)
                self.report["source_reads"] += 1
            except UNAVAILABLE:
                self.report["stale"] += 1
                continue
            if item["scope"] in ("project", "uncertain") or item["kind"] == "exception":
                continue
            newer = linked_update(self.directory, db, row, item, self.target, budget, outside=True)
            if newer:
                self._accept(newer["text"], newer["receipt"], budget, reason="possible-update", rank=5,
                             category="correction", scope=newer["scope"])
            self._accept(item["text"], item["receipt"], budget, reason="background",
                         rank=item["priority"] + int(item["kind"] == "correction"),
                         category=item["kind"], scope=item["scope"])
            found += 1

    def _lookup(self, db, query, budget, explicit):
        words = terms(query)
        scores = collections.Counter()
        for word in words:
            rows = self._eligible(db, "lookup", word)
            if len(rows) == 32:
                self.report["truncated"] = True
            for row in rows:
                scores[row[0]] += 1 / max(1, len(rows))
        for unit, _ in scores.most_common(8):
            budget.check()
            try:
                originals = resolve_unit(self.directory, db, unit, self.target, budget, outside=True)
            except UNAVAILABLE:
                self.report["stale"] += 1
                continue
            self.report["source_reads"] += len(originals)
            for text, receipt in originals:
                hits = set(words).intersection(_words(text, 512))
                if not hits or not explicit and len(hits) < 2 and max(map(len, hits)) < 6:
                    continue
                self._accept(text, receipt, budget, reason="requested" if explicit else "match",
                             rank=10 + len(hits) + int(explicit))

    def discover(self, budget, query=None, *, explicit=False, local_complete=False):
        if query in self.searched or len(self.searched) >= 4:
            return
        self.searched.add(query)
        before = budget.source_bytes, budget.vm_steps
        try:
            with headroom(budget):
                reserve = 0 if local_complete else 3
                if budget.max_queries - budget.queries <= reserve:
                    raise RecallStopped("outside-local-reserve")
                with projection(self.directory, budget) as db:
                    authority = (self.directory / ".chat-projects.sqlite").absolute().as_uri() + "?mode=ro"
                    db.execute("ATTACH DATABASE ? AS authority", (authority,))
                    budget.reserve("queries")
                    self.report["lookups"] += 1
                    if query is None:
                        self._ambient(db, budget)
                        self.report["coverage"] = coverage(self.directory, budget)
                    else:
                        self._lookup(db, query, budget, explicit)
                self.report["status"] = ("matched" if self.candidates else
                                         "stale-or-withheld" if self.report["stale"] else "no-match")
        except UNAVAILABLE as exc:
            self.report["status"] = exc.reason if isinstance(exc, RecallStopped) else "outside-unavailable"
        finally:
            self.report["bytes"] += budget.source_bytes - before[0]
            self.report["sql"] += budget.vm_steps - before[1]
        budget.check()

    def pack(self, budget, envelope, remainder, local, *, final=False):
        blocks, sources = [], []
        ambient = min(1024, envelope // 25)
        remaining = max(0, remainder - 4)
        optional = envelope // 5
        dropped = 0
        for key, (_, text, ref, category, scope) in sorted(self.candidates.items(), key=lambda pair: -pair[1][0]):
            if text in local:
                continue
            if final and category and not (self.personal or self.comparison):
                continue
            receipt = ref["shared_receipt"]
            raw = receipt["source"]
            origin = raw.get("conversation_id") or raw["id"]
            label = (category + "/" + scope if category else "user" if "conversation_id" in raw else "saved")
            citation = f"[Outside {label}, {origin}, {raw['timestamp'] or 'date unknown'}]"
            ref["citation"] = citation
            block = f"{citation}\n{text}"
            cost = tokens(block + "\n\n")
            requested = ref["reason"] == "requested" or self.comparison or not local and not category
            if cost > remaining or category and cost > ambient or not requested and cost > optional:
                dropped += 1
                continue
            try:
                with headroom(budget):
                    if verify(self.directory, self.target, receipt, budget) != text:
                        raise RecallStopped("shared-source-changed")
            except UNAVAILABLE:
                budget.check()
                dropped += 1
                self.report["stale"] += 1
                continue
            blocks.append(block)
            sources.append(ref)
            remaining -= cost
            optional -= cost
            if category:
                ambient -= cost
        combined = "\n\n".join(blocks)
        self.report.update(tokens=tokens(combined), dropped=dropped, admitted=len(sources))
        return combined, sources
