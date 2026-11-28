from __future__ import annotations
import json
import sqlite3
import time
import uuid
from pathlib import Path


class MemoryStore:
    """V0.6 SQLite memory store with provenance, lifecycle and user controls."""
    def __init__(self, path="data/memory.db"):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30.0)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA foreign_keys=ON")
        self._init_db()

    def _init_db(self):
        self.db.execute("""CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY, kind TEXT NOT NULL, content TEXT NOT NULL,
            normalized TEXT NOT NULL, source TEXT NOT NULL DEFAULT 'conversation',
            confidence REAL NOT NULL DEFAULT 0.75, importance REAL NOT NULL DEFAULT 0.5,
            entities TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL,
            updated_at REAL NOT NULL, last_access REAL, access_count INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'active'
        )""")
        columns = {r['name'] for r in self.db.execute("PRAGMA table_info(memories)")}
        migrations = {
            "supersedes_id": "ALTER TABLE memories ADD COLUMN supersedes_id TEXT",
            "last_confirmed_at": "ALTER TABLE memories ADD COLUMN last_confirmed_at REAL",
            "expires_at": "ALTER TABLE memories ADD COLUMN expires_at REAL",
            "sensitivity": "ALTER TABLE memories ADD COLUMN sensitivity TEXT NOT NULL DEFAULT 'normal'",
            "user_confirmed": "ALTER TABLE memories ADD COLUMN user_confirmed INTEGER NOT NULL DEFAULT 0",
            "conversation_id": "ALTER TABLE memories ADD COLUMN conversation_id TEXT",
            "source_ref": "ALTER TABLE memories ADD COLUMN source_ref TEXT",
            "archived_at": "ALTER TABLE memories ADD COLUMN archived_at REAL",
        }
        for name, sql in migrations.items():
            if name not in columns:
                self.db.execute(sql)
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_mem_status_kind ON memories(status, kind)")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_mem_expiry ON memories(expires_at)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_relations (
            source_id TEXT NOT NULL, target_id TEXT NOT NULL,
            relation TEXT NOT NULL DEFAULT 'related_to', created_at REAL NOT NULL,
            PRIMARY KEY(source_id, target_id, relation), CHECK(source_id <> target_id)
        )""")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_rel_target ON memory_relations(target_id)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS conversation_summaries (
            id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, summary TEXT NOT NULL,
            topics TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL,
            updated_at REAL NOT NULL, importance REAL NOT NULL DEFAULT 0.6,
            status TEXT NOT NULL DEFAULT 'active'
        )""")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_summary_conversation ON conversation_summaries(conversation_id)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_entities (
            id TEXT PRIMARY KEY, entity_type TEXT NOT NULL, canonical_name TEXT NOT NULL,
            aliases TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL,
            updated_at REAL NOT NULL, status TEXT NOT NULL DEFAULT 'active',
            UNIQUE(entity_type, canonical_name)
        )""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_entity_mentions (
            memory_id TEXT NOT NULL, entity_id TEXT NOT NULL, relation TEXT NOT NULL DEFAULT 'mentions',
            created_at REAL NOT NULL, PRIMARY KEY(memory_id, entity_id, relation)
        )""")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_entity_mentions_entity ON memory_entity_mentions(entity_id)")
        self.db.execute("""CREATE TABLE IF NOT EXISTS memory_feedback (
            id TEXT PRIMARY KEY, memory_id TEXT, action TEXT NOT NULL,
            note TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL
        )""")
        try:
            self.db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(id UNINDEXED, content, tokenize='unicode61')")
            self.fts = True
            # Rebuild missing FTS entries after legacy migrations/interrupted writes.
            self.db.execute("INSERT INTO memory_fts(id,content) SELECT m.id,m.content FROM memories m WHERE m.status='active' AND NOT EXISTS (SELECT 1 FROM memory_fts f WHERE f.id=m.id)")
        except sqlite3.OperationalError:
            self.fts = False
        self.db.commit()

    def disable_legacy_auto_summaries(self):
        """Soft-delete V0.16 automatic raw-utterance checkpoints from retrieval."""
        cur = self.db.execute(
            "UPDATE conversation_summaries SET status='deleted', updated_at=? "
            "WHERE status='active' AND topics LIKE '%user_utterance_checkpoint%'",
            (time.time(),),
        )
        self.db.commit()
        return int(cur.rowcount or 0)

    @staticmethod
    def normalize(content):
        return " ".join(str(content).lower().strip().split())

    def add(self, content, kind="episodic", source="conversation", confidence=0.75,
            importance=0.5, entities=None, user_confirmed=False, expires_at=None,
            sensitivity="normal", conversation_id=None, source_ref=None):
        content = str(content).strip()
        if not content:
            return None, False
        if sensitivity not in {"normal", "sensitive"}:
            sensitivity = "normal"
        normalized = self.normalize(content)
        now = time.time()
        old = self.db.execute(
            "SELECT id, importance, confidence, kind, entities FROM memories "
            "WHERE normalized=? AND kind=? AND status='active' ORDER BY updated_at DESC LIMIT 1",
            (normalized, kind)).fetchone()
        if old:
            merged = list(dict.fromkeys(json.loads(old['entities'] or '[]') + list(entities or [])))
            # Sensitivity is monotonic: once a fact is marked sensitive, a later
            # ordinary duplicate must never silently downgrade it. Conversely,
            # an explicit sensitive save upgrades an existing ordinary row.
            self.db.execute("""UPDATE memories SET updated_at=?, importance=?, confidence=?,
                entities=?, user_confirmed=MAX(user_confirmed,?),
                last_confirmed_at=CASE WHEN ? THEN ? ELSE last_confirmed_at END,
                sensitivity=CASE WHEN sensitivity='sensitive' OR ?='sensitive' THEN 'sensitive' ELSE 'normal' END
                WHERE id=?""", (now, max(float(old['importance']), float(importance)),
                max(float(old['confidence']), float(confidence)), json.dumps(merged, ensure_ascii=False),
                int(bool(user_confirmed)), int(bool(user_confirmed)), now, sensitivity, old['id']))
            self.db.commit()
            return old['id'], False
        mid = "mem_" + uuid.uuid4().hex[:12]
        self.db.execute("""INSERT INTO memories
            (id,kind,content,normalized,source,confidence,importance,entities,created_at,updated_at,
             last_confirmed_at,expires_at,sensitivity,user_confirmed,conversation_id,source_ref)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (mid, kind, content, normalized, source, float(confidence), float(importance),
             json.dumps(entities or [], ensure_ascii=False), now, now,
             now if user_confirmed else None, expires_at, sensitivity, int(bool(user_confirmed)),
             conversation_id, source_ref))
        if self.fts:
            self.db.execute("INSERT INTO memory_fts(id,content) VALUES(?,?)", (mid, content))
        self.db.commit()
        return mid, True

    @staticmethod
    def _search_terms(value):
        import re
        text = ''.join(ch.lower() for ch in str(value) if not ch.isspace())
        terms = set(re.findall(r"[a-z0-9_]{2,}", text))
        cjk = ''.join(ch for ch in text if '\u3400' <= ch <= '\u9fff')
        terms.update(cjk[i:i+2] for i in range(max(0, len(cjk)-1)))
        if len(cjk) == 1:
            terms.add(cjk)
        return terms

    def search(self, query, limit=8, kinds=None, include_sensitive=False):
        """Hybrid recall: Chinese character n-grams, lexical matches, entities and feedback."""
        import math
        query = str(query).strip()
        if not query or limit <= 0:
            return []
        now = time.time()
        sql = "SELECT * FROM memories WHERE status='active' AND (expires_at IS NULL OR expires_at>?)"
        params = [now]
        if not include_sensitive:
            sql += " AND sensitivity='normal'"
        if kinds:
            sql += " AND kind IN (" + ",".join("?" for _ in kinds) + ")"
            params.extend(kinds)
        sql += " ORDER BY importance DESC, updated_at DESC LIMIT 3000"
        rows = self.db.execute(sql, params).fetchall()
        if not rows:
            return []

        qterms = self._search_terms(query)
        compact_q = ''.join(query.lower().split())
        entity_hits = self.find_entities(query, limit=30)
        matched_entity_ids = {e['id'] for e in entity_hits}
        entity_names = {e['id']: e['canonical_name'] for e in entity_hits}
        entity_memory_ids = set()
        if matched_entity_ids:
            placeholders = ','.join('?' for _ in matched_entity_ids)
            linked = self.db.execute(
                f"SELECT DISTINCT memory_id FROM memory_entity_mentions WHERE entity_id IN ({placeholders})",
                tuple(matched_entity_ids)).fetchall()
            entity_memory_ids = {r['memory_id'] for r in linked}

        # Most recent feedback per memory: useful memories get a small boost;
        # irrelevant/wrong memories are demoted but never silently deleted.
        feedback_rows = self.db.execute("""SELECT memory_id, action FROM memory_feedback
            WHERE memory_id IS NOT NULL ORDER BY created_at DESC LIMIT 5000""").fetchall()
        feedback = {}
        for row in feedback_rows:
            feedback.setdefault(row['memory_id'], row['action'])

        # Fetch every candidate's entity labels in one JOIN instead of issuing
        # one SQL query per memory (the previous N+1 pattern).
        linked_rows = []
        row_ids = [row['id'] for row in rows]
        # SQLite builds older than 3.32 cap bound variables at 999; the candidate
        # set is up to 3000, so bind in chunks instead of assuming a large limit.
        for chunk_start in range(0, len(row_ids), 500):
            chunk = row_ids[chunk_start:chunk_start + 500]
            linked_rows.extend(self.db.execute("""SELECT l.memory_id, e.canonical_name, e.aliases
                FROM memory_entity_mentions l
                JOIN memory_entities e ON e.id=l.entity_id
                JOIN memories m ON m.id=l.memory_id
                WHERE e.status='active' AND m.status='active'
                  AND m.id IN (""" + ",".join("?" for _ in chunk) + ")",
                tuple(chunk)).fetchall())
        entity_text_by_memory = {}
        for linked in linked_rows:
            entity_text_by_memory.setdefault(linked['memory_id'], []).append(
                linked['canonical_name'] + ' ' + (linked['aliases'] or ''))

        docs = []
        df = {}
        for row in rows:
            extra = ' '.join(entity_text_by_memory.get(row['id'], []))
            doc_text = row['content'] + ' ' + extra
            terms = self._search_terms(doc_text)
            docs.append((row, doc_text, terms))
            for term in terms:
                df[term] = df.get(term, 0) + 1

        ranked = []
        n_docs = max(1, len(docs))
        q_bigrams = {compact_q[i:i+2] for i in range(max(0, len(compact_q)-1))}
        if len(compact_q) == 1:
            q_bigrams = {compact_q}
        for row, doc_text, dterms in docs:
            common = qterms & dterms
            if not common and row['id'] not in entity_memory_ids and compact_q not in doc_text.lower():
                continue
            # IDF-weighted query coverage works better than plain set overlap for
            # long Chinese queries and prevents common characters dominating.
            weights = {t: math.log(1.0 + (n_docs + 1) / (df.get(t, 0) + 1)) for t in qterms}
            total_weight = sum(weights.values()) or 1.0
            lexical = sum(weights[t] for t in common) / total_weight
            compact_doc = ''.join(doc_text.lower().split())
            d_bigrams = {compact_doc[i:i+2] for i in range(max(0, len(compact_doc)-1))}
            char_score = len(q_bigrams & d_bigrams) / max(1, len(q_bigrams))
            exact = 1.0 if compact_q and compact_q in compact_doc else 0.0
            entity_score = 1.0 if row['id'] in entity_memory_ids else 0.0
            age_days = max(0.0, (now - float(row['updated_at'])) / 86400.0)
            # Stable facts decay slowly; recent episodic facts decay faster.
            half_life = 365.0 if row['kind'] in {'preference','goal','project','explicit'} else 90.0
            recency = 1.0 / (1.0 + age_days / half_life)
            fb = feedback.get(row['id'])
            feedback_adjust = 0.08 if fb == 'useful' else (-0.18 if fb in {'irrelevant','wrong'} else 0.0)
            relevance = max(lexical, char_score, exact, entity_score)
            if relevance < 0.045:
                continue
            score = (0.40 * lexical + 0.22 * char_score + 0.12 * exact +
                     0.12 * entity_score + 0.08 * float(row['importance']) +
                     0.04 * float(row['confidence']) + 0.02 * recency + feedback_adjust)
            ranked.append((score, row))

        ranked.sort(key=lambda item: item[0], reverse=True)
        selected = []
        for score, row in ranked[:limit]:
            item = dict(row)
            item['_retrieval_score'] = round(float(score), 4)
            selected.append(item)
        for row in selected:
            self.db.execute("UPDATE memories SET last_access=?, access_count=access_count+1 WHERE id=?", (now, row['id']))
        self.db.commit()
        return selected

    def match_entities_in_text(self, text, limit=10):
        """Return only unambiguous exact entity/alias mentions.

        If the same alias belongs to multiple active entities, that alias is
        deliberately ignored. Guessing a subject is more damaging than
        abstaining and letting lexical retrieval handle the query.
        """
        import re
        value = str(text).casefold()
        if not value or limit <= 0:
            return []
        rows = self.db.execute(
            "SELECT * FROM memory_entities WHERE status='active'"
        ).fetchall()
        by_alias = {}
        for row in rows:
            aliases = json.loads(row['aliases'] or '[]')
            names = [row['canonical_name']] + [str(x) for x in aliases]
            for name in set(n.strip() for n in names if n and n.strip()):
                needle = name.casefold()
                # Latin/digit aliases must be token-bounded (e.g. "AI" must
                # not match inside "chair"). CJK names use exact substring.
                if re.search(r'[a-z0-9]', needle):
                    pattern = r'(?<![a-z0-9_])' + re.escape(needle) + r'(?![a-z0-9_])'
                    matched = re.search(pattern, value) is not None
                else:
                    matched = needle in value
                if matched:
                    by_alias.setdefault(needle, []).append((row, name))

        hits = []
        for alias, candidates in by_alias.items():
            # Ambiguous aliases are not safe subject identifiers.
            unique = {candidate[0]['id'] for candidate in candidates}
            if len(unique) != 1:
                continue
            row, matched_name = candidates[0]
            item = dict(row)
            item['matched_alias'] = matched_name
            hits.append(item)
        hits.sort(key=lambda item: (-len(item['matched_alias']), item['canonical_name']))
        return hits[:limit]

    def memories_for_entity(self, entity_id, limit=8):
        now = time.time()
        rows = self.db.execute("""SELECT m.* FROM memory_entity_mentions l
            JOIN memories m ON m.id=l.memory_id
            WHERE l.entity_id=? AND m.status='active' AND m.sensitivity='normal'
            AND (m.expires_at IS NULL OR m.expires_at>?)
            ORDER BY m.importance DESC,m.updated_at DESC LIMIT ?""", (entity_id, now, limit)).fetchall()
        return [dict(r) for r in rows]

    def _invalidate_summaries_containing(self, content):
        if content:
            self.db.execute("UPDATE conversation_summaries SET status='deleted',updated_at=? WHERE status='active' AND instr(summary,?)>0", (time.time(),str(content)))

    def _invalidate_conversation_summaries(self, conversation_id):
        # Summaries may paraphrase a fact, so literal matching alone cannot
        # guarantee removal of a superseded or forgotten statement.
        if conversation_id:
            self.db.execute("UPDATE conversation_summaries SET status='deleted',updated_at=? WHERE status='active' AND conversation_id=?", (time.time(), conversation_id))

    def update_memory(self, memory_id, content, confidence=1.0, importance=1.0):
        content = str(content).strip()
        if not content:
            return None, False
        old = self.db.execute("SELECT * FROM memories WHERE id=? AND status='active'", (memory_id,)).fetchone()
        if not old:
            return None, False
        now, new_id = time.time(), "mem_" + uuid.uuid4().hex[:12]
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute("UPDATE memories SET status='superseded',updated_at=?,archived_at=? WHERE id=? AND status='active'", (now, now, memory_id))
            self._invalidate_summaries_containing(old['content'])
            self._invalidate_conversation_summaries(old['conversation_id'])
            self.db.execute("""INSERT INTO memories
                (id,kind,content,normalized,source,confidence,importance,entities,created_at,updated_at,
                 supersedes_id,last_confirmed_at,sensitivity,user_confirmed,conversation_id,source_ref)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (new_id, old['kind'], content, self.normalize(content), 'user_correction',
                 float(confidence), float(importance), old['entities'], now, now, memory_id,
                 now, old['sensitivity'], 1, old['conversation_id'], old['source_ref']))
            links = self.db.execute("SELECT source_id,target_id,relation FROM memory_relations WHERE source_id=? OR target_id=?", (memory_id, memory_id)).fetchall()
            for link in links:
                src = new_id if link['source_id'] == memory_id else link['source_id']
                dst = new_id if link['target_id'] == memory_id else link['target_id']
                if src != dst:
                    self.db.execute("INSERT OR IGNORE INTO memory_relations(source_id,target_id,relation,created_at) VALUES(?,?,?,?)", (src,dst,link['relation'],now))
            entity_links = self.db.execute("SELECT entity_id,relation FROM memory_entity_mentions WHERE memory_id=?", (memory_id,)).fetchall()
            for link in entity_links:
                self.db.execute("INSERT OR IGNORE INTO memory_entity_mentions(memory_id,entity_id,relation,created_at) VALUES(?,?,?,?)", (new_id,link['entity_id'],link['relation'],now))
            if self.fts:
                self.db.execute("INSERT INTO memory_fts(id,content) VALUES(?,?)", (new_id, content))
                self.db.execute("DELETE FROM memory_fts WHERE id=?", (memory_id,))
            self.db.execute("INSERT INTO memory_feedback(id,memory_id,action,note,created_at) VALUES(?,?,?,?,?)", ("fb_"+uuid.uuid4().hex[:10],new_id,"corrected",f"supersedes {memory_id}",now))
            self.db.commit()
        except Exception:
            self.db.rollback(); raise
        return new_id, True

    def add_relation(self, source_id, relation, target_id):
        allowed = {'related_to', 'supports', 'about', 'part_of', 'experienced_with', 'prefers'}
        if relation not in allowed or source_id == target_id:
            return False
        active = self.db.execute("SELECT COUNT(*) FROM memories WHERE id IN (?,?) AND status='active'", (source_id,target_id)).fetchone()[0]
        if active != 2:
            return False
        self.db.execute("INSERT OR IGNORE INTO memory_relations(source_id,target_id,relation,created_at) VALUES(?,?,?,?)", (source_id,target_id,relation,time.time()))
        self.db.commit(); return True

    def related_to(self, memory_id, limit=8):
        now = time.time()
        rows = self.db.execute("""SELECT m.*,r.relation FROM memory_relations r JOIN memories m ON m.id=r.target_id
            WHERE r.source_id=? AND m.status='active' AND m.sensitivity='normal' AND (m.expires_at IS NULL OR m.expires_at>?)
            UNION SELECT m.*,r.relation FROM memory_relations r JOIN memories m ON m.id=r.source_id
            WHERE r.target_id=? AND m.status='active' AND m.sensitivity='normal' AND (m.expires_at IS NULL OR m.expires_at>?) LIMIT ?""",
            (memory_id,now,memory_id,now,limit)).fetchall()
        return [dict(r) for r in rows]

    def add_entity(self, entity_type, canonical_name, aliases=None):
        allowed = {"person", "project", "organization", "place", "topic"}
        entity_type, canonical_name = str(entity_type).strip(), str(canonical_name).strip()
        if entity_type not in allowed or not canonical_name:
            return None, False
        now = time.time()
        row = self.db.execute("SELECT id,aliases FROM memory_entities WHERE entity_type=? AND canonical_name=? AND status='active'", (entity_type,canonical_name)).fetchone()
        if row:
            merged = list(dict.fromkeys(json.loads(row['aliases'] or '[]') + list(aliases or [])))
            self.db.execute("UPDATE memory_entities SET aliases=?,updated_at=? WHERE id=?", (json.dumps(merged,ensure_ascii=False),now,row['id']))
            self.db.commit(); return row['id'], False
        eid = "ent_" + uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO memory_entities(id,entity_type,canonical_name,aliases,created_at,updated_at) VALUES(?,?,?,?,?,?)", (eid,entity_type,canonical_name,json.dumps(aliases or [],ensure_ascii=False),now,now))
        self.db.commit(); return eid, True

    def find_entities(self, query, limit=20):
        q = str(query).strip()
        if not q: return []
        rows = self.db.execute("SELECT * FROM memory_entities WHERE status='active' AND (canonical_name LIKE ? OR aliases LIKE ?) ORDER BY updated_at DESC LIMIT ?", (f"%{q}%",f"%{q}%",limit)).fetchall()
        return [dict(r) for r in rows]

    def link_entity(self, memory_id, entity_id, relation="mentions"):
        active_memory = self.get_active(memory_id)
        entity = self.db.execute("SELECT id FROM memory_entities WHERE id=? AND status='active'", (entity_id,)).fetchone()
        if not active_memory or not entity or not relation.strip(): return False
        self.db.execute("INSERT OR IGNORE INTO memory_entity_mentions(memory_id,entity_id,relation,created_at) VALUES(?,?,?,?)", (memory_id,entity_id,relation.strip(),time.time()))
        self.db.commit(); return True

    def entities_for_memory(self, memory_id):
        rows = self.db.execute("""SELECT e.*,x.relation AS memory_relation FROM memory_entity_mentions x
            JOIN memory_entities e ON e.id=x.entity_id JOIN memories m ON m.id=x.memory_id
            WHERE x.memory_id=? AND m.status='active' AND e.status='active' ORDER BY e.canonical_name""", (memory_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_active(self, memory_id):
        r = self.db.execute("SELECT * FROM memories WHERE id=? AND status='active'", (memory_id,)).fetchone()
        return dict(r) if r else None

    def get_any(self, memory_id):
        r = self.db.execute("SELECT * FROM memories WHERE id=?", (memory_id,)).fetchone()
        return dict(r) if r else None

    def list_active(self, limit=50, include_sensitive=False):
        sql = "SELECT * FROM memories WHERE status='active' AND (expires_at IS NULL OR expires_at>?)"
        args = [time.time()]
        if not include_sensitive:
            sql += " AND sensitivity='normal'"
        sql += " ORDER BY importance DESC,updated_at DESC LIMIT ?"; args.append(limit)
        return [dict(r) for r in self.db.execute(sql,args).fetchall()]

    def forget(self, memory_id):
        now = time.time()
        row = self.db.execute("SELECT content,conversation_id FROM memories WHERE id=? AND status='active'", (memory_id,)).fetchone()
        cur = self.db.execute("UPDATE memories SET status='archived',updated_at=?,archived_at=? WHERE id=? AND status='active'", (now,now,memory_id))
        if cur.rowcount and row:
            self._invalidate_summaries_containing(row['content'])
            self._invalidate_conversation_summaries(row['conversation_id'])
        if cur.rowcount and self.fts:
            self.db.execute("DELETE FROM memory_fts WHERE id=?", (memory_id,))
        self.db.execute("INSERT INTO memory_feedback(id,memory_id,action,note,created_at) VALUES(?,?,?,?,?)", ("fb_"+uuid.uuid4().hex[:10],memory_id,"archived","user requested forget",now))
        self.db.commit(); return cur.rowcount > 0

    def permanently_delete(self, memory_id):
        now = time.time()
        row = self.db.execute("SELECT content,conversation_id FROM memories WHERE id=?", (memory_id,)).fetchone()
        if row:
            self._invalidate_summaries_containing(row['content'])
            self._invalidate_conversation_summaries(row['conversation_id'])
        self.db.execute("DELETE FROM memory_relations WHERE source_id=? OR target_id=?", (memory_id,memory_id))
        self.db.execute("DELETE FROM memory_entity_mentions WHERE memory_id=?", (memory_id,))
        if self.fts:
            self.db.execute("DELETE FROM memory_fts WHERE id=?", (memory_id,))
        cur = self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self.db.execute("INSERT INTO memory_feedback(id,memory_id,action,note,created_at) VALUES(?,?,?,?,?)", ("fb_"+uuid.uuid4().hex[:10],None,"permanently_deleted",memory_id,now))
        self.db.commit(); return cur.rowcount > 0

    def clear_all(self):
        """Permanently clear the complete personal memory store, including history and audit rows."""
        count = self.db.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self.fts:
                self.db.execute("DELETE FROM memory_fts")
            self.db.execute("DELETE FROM memory_relations")
            self.db.execute("DELETE FROM memory_entity_mentions")
            self.db.execute("DELETE FROM memory_entities")
            self.db.execute("DELETE FROM memories")
            self.db.execute("DELETE FROM conversation_summaries")
            self.db.execute("DELETE FROM memory_feedback")
            self.db.commit()
        except Exception:
            self.db.rollback(); raise
        return count

    def record_feedback(self, memory_id, action, note=""):
        self.db.execute("INSERT INTO memory_feedback(id,memory_id,action,note,created_at) VALUES(?,?,?,?,?)", ("fb_"+uuid.uuid4().hex[:10],memory_id,action,str(note),time.time()))
        self.db.commit()

    def save_summary(self, conversation_id, summary, topics=None, importance=0.6):
        summary = str(summary).strip()
        if not summary:
            return None
        sid, now = "sum_"+uuid.uuid4().hex[:12], time.time()
        self.db.execute("INSERT INTO conversation_summaries(id,conversation_id,summary,topics,created_at,updated_at,importance) VALUES(?,?,?,?,?,?,?)",
            (sid,conversation_id,summary,json.dumps(topics or [],ensure_ascii=False),now,now,float(importance)))
        self.db.commit(); return sid

    def search_summaries(self, query, limit=3):
        query = str(query).strip()
        if not query: return []
        rows = self.db.execute("SELECT * FROM conversation_summaries WHERE status='active' ORDER BY importance DESC,updated_at DESC LIMIT 500").fetchall()
        compact = ''.join(query.lower().split())
        qset = {compact[i:i+2] for i in range(max(1,len(compact)-1))} if len(compact)>1 else {compact}
        ranked=[]
        for r in rows:
            text = r['summary'] + ' ' + r['topics']
            c = ''.join(text.lower().split())
            cset = {c[i:i+2] for i in range(max(1,len(c)-1))} if len(c)>1 else {c}
            overlap=len(qset & cset)/max(1,len(qset|cset))
            score = overlap + (0.10 * float(r['importance']))
            # Summary retrieval is deliberately stricter than ordinary lexical recall:
            # a weak bigram coincidence should not inject an unrelated conversation.
            if query.casefold() in text.casefold() or (overlap >= 0.16 and score >= 0.20):
                item = dict(r)
                item['_retrieval_score'] = round(float(score), 4)
                ranked.append((score, item))
        ranked.sort(key=lambda x:x[0],reverse=True)
        return [x[1] for x in ranked[:limit]]

    def close(self):
        self.db.close()
