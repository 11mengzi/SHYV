from .store import MemoryStore
from .encoder import extract_candidates
from .user_profile import build_profile
from .injection import MemoryInjectionController


class MemoryManager:
    def __init__(self, path="data/memory.db"):
        self.store = MemoryStore(path)
        # Prevent old V0.16 raw user-turn checkpoints from being injected after upgrade.
        self.store.disable_legacy_auto_summaries()
        self.injection = MemoryInjectionController()

    def learn_from_user(self, text, conversation_id=None):
        """LEGACY, NOT WIRED: kept for the retrieval tests only.

        The V0.18+ runtime never calls this; `chat.py` writes memory only through
        explicit `/remember` commands. If you re-enable automatic extraction,
        update `V0.17`-era docs and the safety review together.
        """
        saved = []
        for item in extract_candidates(text):
            item['conversation_id'] = conversation_id
            mid, created = self.store.add(**item)
            if created:
                saved.append((mid, item['kind'], item['content']))
        return saved

    def remember(self, content, kind="explicit", importance=1.0, sensitivity="normal"):
        return self.store.add(content, kind=kind, source="user_command", confidence=1.0,
                              importance=importance, user_confirmed=True, sensitivity=sensitivity)

    def retrieve(self, query, limit=6, min_score=0.16):
        """Conservative retrieval: weak matches are omitted rather than forced into context."""
        if limit <= 0 or not str(query).strip():
            return []

        selected, seen = [], set()
        # Only unambiguous exact entity/alias mentions enter the priority lane.
        # Ambiguous aliases are intentionally ignored instead of guessed.
        entity_budget = min(1, limit)
        for entity in self.store.match_entities_in_text(query, limit=5):
            for item in self.store.memories_for_entity(entity['id'], limit=2):
                if item['id'] not in seen and len(selected) < entity_budget:
                    item = dict(item)
                    item['entity_match'] = entity['canonical_name']
                    item['_retrieval_score'] = 0.92
                    selected.append(item)
                    seen.add(item['id'])
                if len(selected) >= entity_budget:
                    break
            if len(selected) >= entity_budget:
                break

        remaining = max(0, limit - len(selected))
        primary = self.store.search(query, limit=max(remaining, 1))
        primary = [item for item in primary
                   if float(item.get('_retrieval_score', 0.0)) >= min_score]
        for item in primary:
            if item['id'] not in seen and len(selected) < limit:
                selected.append(item)
                seen.add(item['id'])

        # Summaries require a stronger match and only fill a small reserved slot.
        if len(selected) < limit:
            summaries = self.store.search_summaries(query, limit=1)
            for summary in summaries:
                if summary['id'] not in seen and len(selected) < limit:
                    selected.append({
                        "id": summary['id'], "kind": "conversation_summary",
                        "content": summary['summary'], "importance": summary['importance'],
                        "_retrieval_score": summary.get('_retrieval_score', 0.0),
                    })
                    seen.add(summary['id'])

        # Related memories are only expanded from a strong direct match.
        if primary and len(selected) < limit and float(primary[0].get('_retrieval_score', 0)) >= 0.35:
            for item in self.store.related_to(primary[0]['id'], limit=2):
                if item['id'] not in seen and len(selected) < limit:
                    selected.append(item)
                    seen.add(item['id'])
        return selected[:limit]

    def retrieve_for_context(self, query, limit=None):
        """Retrieve only when the query signals a need for personal memory.

        Returns (memories, decision) so callers/tests can inspect abstention.
        """
        decision = self.injection.decide(query, self.store)
        if not decision["retrieve"]:
            return [], decision
        requested = min(int(limit or self.injection.max_items), self.injection.max_items)
        candidates = self.retrieve(query, limit=max(requested, 1),
                                   min_score=decision["min_score"])
        selected = self.injection.select(query, candidates)[:requested]
        return selected, decision

    def feedback(self, memory_id, action, note=""):
        if action not in {"useful", "irrelevant", "wrong"}:
            return False
        if not self.store.get_active(memory_id):
            return False
        self.store.record_feedback(memory_id, action, note)
        return True

    def update_memory(self, memory_id, content):
        return self.store.update_memory(memory_id, content)

    def format_memories(self, memories, max_chars=900):
        # Keep the context packet bounded even if a caller supplies many hits.
        from .injection import MemoryInjectionController
        renderer = MemoryInjectionController(max_items=5, max_chars=max_chars, min_score=0.0)
        safe = [item for item in memories if item.get("sensitivity", "normal") == "normal"]
        return renderer.render(self, safe[:5])

    def profile_text(self):
        return build_profile(self.store.list_active(100))

    def export_data(self):
        memories = self.store.db.execute("SELECT * FROM memories ORDER BY created_at").fetchall()
        summaries = self.store.db.execute("SELECT * FROM conversation_summaries ORDER BY created_at").fetchall()
        entities = self.store.db.execute("SELECT * FROM memory_entities ORDER BY created_at").fetchall()
        relations = self.store.db.execute("SELECT * FROM memory_relations ORDER BY created_at").fetchall()
        entity_links = self.store.db.execute("SELECT * FROM memory_entity_mentions ORDER BY created_at").fetchall()
        feedback = self.store.db.execute("SELECT * FROM memory_feedback ORDER BY created_at").fetchall()
        return {"format":"nano-anima-memory-export-v1", "memories":[dict(r) for r in memories],
                "conversation_summaries":[dict(r) for r in summaries], "entities":[dict(r) for r in entities],
                "memory_relations":[dict(r) for r in relations], "entity_links":[dict(r) for r in entity_links],
                "feedback_log":[dict(r) for r in feedback]}

    def close(self):
        self.store.close()


def replace_session_memory(session_saved, old_memory_id, new_memory=None):
    """LEGACY, NOT WIRED: kept only for `memory_test.py`.

    Session-end summary rewriting was removed in V0.18; the runtime no longer
    keeps a pending summary cache, so there is no caller for this helper.
    """
    updated = [item for item in session_saved if item[0] != old_memory_id]
    if new_memory:
        updated.append((new_memory['id'], new_memory['kind'], new_memory['content']))
    return updated
