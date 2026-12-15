"""Local anonymous practice. The curriculum is immutable; each turn is a transaction."""

import hashlib
import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .bkt import DEFAULT, update
from .corpus import DATA, KG
from .feedback import explain
from .policy import HOLD, TASKS, WARNING, choose, support
from .tagging import BLOOM
from .topics import HINTS

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
 id TEXT PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS viewed (
 student TEXT REFERENCES students ON DELETE CASCADE, stem_hash TEXT,
 PRIMARY KEY(student,stem_hash));
CREATE TABLE IF NOT EXISTS sessions (
 id TEXT PRIMARY KEY,student TEXT REFERENCES students ON DELETE CASCADE,
 qid TEXT NOT NULL,kp TEXT NOT NULL,level INTEGER NOT NULL DEFAULT 0,reason TEXT,
 started TEXT DEFAULT CURRENT_TIMESTAMP,done INTEGER DEFAULT 0);
CREATE UNIQUE INDEX IF NOT EXISTS active ON sessions(student) WHERE done=0;
CREATE TABLE IF NOT EXISTS attempts (
 id INTEGER PRIMARY KEY, session TEXT UNIQUE REFERENCES sessions ON DELETE CASCADE,
 choice TEXT, correct INTEGER, independent INTEGER, before REAL, after REAL,
 created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS student_mastery (
 student TEXT REFERENCES students ON DELETE CASCADE, kp TEXT, n INTEGER, p REAL,
 PRIMARY KEY(student,kp));
CREATE TABLE IF NOT EXISTS teaching_actions (
 id INTEGER PRIMARY KEY, session TEXT REFERENCES sessions ON DELETE CASCADE,
 action TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE INDEX IF NOT EXISTS session_action ON teaching_actions(session,action);
"""

POOL = """
 SELECT q.id, q.question,q.solution,q.choice,q.year,q.qno,q.source,q.practice,
 n.id kp,n.block,n.name,m.bloom,m.difficulty
 FROM kg.questions q JOIN kg.question_kp k ON k.question_id=q.id AND k.role='primary'
 JOIN kg.nodes n ON n.id=k.kp_id JOIN kg.question_meta m ON m.question_id=q.id
"""
PRE = """
 WITH RECURSIVE parents(id) AS (
 SELECT src FROM kg.edges WHERE dst=? AND type='prerequisite'
 UNION SELECT e.src FROM kg.edges e JOIN parents p ON e.dst=p.id WHERE e.type='prerequisite')
 SELECT id,name,stage,block FROM kg.nodes WHERE id IN parents ORDER BY name
"""


class Problem(Exception):
    def __init__(self, msg, code=400):
        super().__init__(msg)
        self.code = code


def student_id(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Practice:
    def __init__(self, path=DATA / "learning/local.sqlite", curriculum=KG / "kg.sqlite", *, legacy=False):
        self.arm = "baseline" if legacy else "E"
        self.hold = "" if legacy else HOLD
        self.path = Path(path)
        self.curriculum = Path(curriculum)
        if not self.curriculum.is_file():
            raise Problem("请先构建本地题库", 503)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            self.years = [
                r[0] for r in db.execute("SELECT DISTINCT year FROM kg.questions ORDER BY year DESC")
            ]
            self.skills = [
                dict(r)
                for r in db.execute(
                    """SELECT n.id,n.name,n.block,count(*) size FROM kg.nodes n
                JOIN kg.question_kp k ON k.kp_id=n.id AND k.role='primary'
                JOIN kg.questions q ON q.id=k.question_id AND q.practice=1
                AND q.id<>? GROUP BY n.id ORDER BY n.block,n.name""",
                    (self.hold,),
                )
            ]
            self.count = sum(s["size"] for s in self.skills)
            self.skill_ids = {s["id"] for s in self.skills}
            self.bank_size = db.execute("SELECT count(*) FROM kg.questions").fetchone()[0]
            self.kp_count = db.execute("SELECT count(*) FROM kg.nodes WHERE type='kp'").fetchone()[0]

            self.intro = next((s["id"] for s in self.skills if s["name"] == "交集"), None)
            self.parents = {k: [r["id"] for r in db.execute(PRE, (k,))] for k in self.skill_ids}
            self.items = {
                r["id"]: dict(r)
                for r in db.execute(
                    """
                SELECT q.id,k.kp_id kp,m.difficulty,m.bloom,q.year FROM kg.questions q
                JOIN kg.question_kp k ON k.question_id=q.id AND k.role='primary'
                JOIN kg.question_meta m ON m.question_id=q.id WHERE q.practice=1 AND q.id<>?""",
                    (self.hold,),
                )
            }

    @contextmanager
    def connect(self, student=None, write=False):
        db = sqlite3.connect(self.path, timeout=10, uri=True)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("ATTACH DATABASE ? AS kg", (self.curriculum.resolve().as_uri() + "?mode=ro",))
            if write:
                db.execute("BEGIN IMMEDIATE")
            if student and not db.execute("SELECT 1 FROM students WHERE id=?", (student,)).fetchone():
                raise Problem("本机练习档案不存在，请重新开始", 401)
            yield db
            db.commit()
        finally:
            db.close()

    def create(self):
        token = secrets.token_urlsafe(32)
        with self.connect(write=True) as db:
            db.execute("INSERT INTO students(id) VALUES (?)", (student_id(token),))
        return token

    def erase(self, student):
        with self.connect(student, True) as db:
            db.execute("DELETE FROM students WHERE id=?", (student,))

    @staticmethod
    def progress(db, student):
        return {
            r["kp"]: (r["p"], r["n"])
            for r in db.execute("SELECT * FROM student_mastery WHERE student=?", (student,))
        }

    def profile(self, student):
        with self.connect(student) as db:
            state = self.progress(db, student)
            history = [
                dict(r)
                for r in db.execute(
                    """
                SELECT s.id,s.qid,s.kp,n.name,q.year,q.qno,q.source,s.level,s.reason,
                EXISTS(SELECT 1 FROM teaching_actions t WHERE t.session=s.id AND t.action='challenge') challenge,
                a.choice,a.correct,a.independent,
                a.before,a.after,a.created FROM attempts a JOIN sessions s ON a.session=s.id
                JOIN kg.nodes n ON n.id=s.kp JOIN kg.questions q ON q.id=s.qid
                WHERE s.student=? ORDER BY a.id DESC""",
                    (student,),
                )
            ]
            active = db.execute("SELECT * FROM sessions WHERE student=? AND done=0", (student,)).fetchone()
            for r in history:
                r["challenge"] = bool(r["challenge"])
            skills = [
                {**s, "p": state.get(s["id"], (None, 0))[0], "n": state.get(s["id"], (None, 0))[1]}
                for s in self.skills
            ]
            return dict(
                skills=skills,
                history=history,
                total=self.count,
                kp_count=self.kp_count,
                bank_size=self.bank_size,
                years=self.years,
                active=self.display(db, active) if active and active["qid"] != self.hold else None,
            )

    @staticmethod
    def is_challenge(db, sid):
        return bool(
            db.execute(
                "SELECT 1 FROM teaching_actions WHERE session=? AND action='challenge'", (sid,)
            ).fetchone()
        )

    def display(self, db, s):
        q = db.execute(POOL + " WHERE q.id=?", (s["qid"],)).fetchone()
        if not q or q["kp"] != s["kp"]:
            raise Problem("题库版本变化，请更换题目", 409)
        p, n = Practice.progress(db, s["student"]).get(s["kp"], (DEFAULT.prior, 0))
        challenge = self.is_challenge(db, s["id"])
        task = TASKS.get(s["qid"]) if self.arm == "E" else None
        hints = task or HINTS[q["name"]]
        result = {k: q[k] for k in ("question", "year", "qno", "block", "name", "difficulty", "kp", "source")}
        result.update(
            id=s["id"],
            qid=s["qid"],
            level=s["level"],
            reason=s["reason"],
            challenge=challenge,
            bloom=BLOOM[q["bloom"] - 1],
            hints=hints[: min(s["level"], 2)],
            recommended=support(self.arm, p, n, False),
            parents=[dict(r) for r in db.execute(PRE, (s["kp"],))],
        )
        if s["done"]:
            a = db.execute("SELECT * FROM attempts WHERE session=?", (s["id"],)).fetchone()
            result.update(
                result=dict(
                    choice=a["choice"],
                    answer=q["choice"],
                    solution=q["solution"],
                    feedback=explain(q, a["choice"]),
                    reflection=task[2] if task else None,
                    correct=a["correct"],
                    independent=a["independent"],
                    before=a["before"],
                    after=a["after"],
                )
            )
        return result

    def start(self, student, kp=None, skip_id=None):
        if kp and kp not in self.skill_ids:
            raise Problem("此知识点暂未开放可判分练习")
        with self.connect(student, True) as db:
            prev = db.execute("SELECT * FROM sessions WHERE student=? AND done=0", (student,)).fetchone()
            if skip_id and (kp or not prev or prev["id"] != skip_id or not self.is_challenge(db, skip_id)):
                raise Problem("当前挑战已结束，请刷新查看最新进度", 409)
            if prev and not skip_id and prev["qid"] != self.hold and (not kp or prev["kp"] == kp):
                return self.display(db, prev)
            state = self.progress(db, student)
            past = db.execute(
                """SELECT s.kp,s.qid,a.correct,a.independent,m.difficulty FROM sessions s JOIN kg.question_meta m ON m.question_id=s.qid
                JOIN attempts a ON s.id=a.session WHERE s.student=? ORDER BY a.id DESC""",
                (student,),
            ).fetchall()
            seen = {r[0] for r in db.execute("SELECT qid FROM sessions WHERE student=?", (student,))}
            seen.update(
                r[0]
                for r in db.execute(
                    """SELECT q.id FROM kg.questions q JOIN viewed v
                ON v.stem_hash=q.stem_hash WHERE v.student=? AND q.practice=1""",
                    (student,),
                )
            )
            options = {}
            for r in self.items.values():
                if r["id"] not in seen:
                    options.setdefault(r["kp"], []).append(r)
            if kp and kp not in options:
                raise Problem("这一项的独立练习已做完，可选其他知识点或复习错题。", 409)
            if not options:
                raise Problem("本轮独立练习已完成，可回看作答记录。", 409)
            d = choose(
                options, state, past, self.parents, self.intro, arm=self.arm, manual=kp, skip=bool(skip_id)
            )
            pick, reason = d.item, d.reason
            kp = pick["kp"]
            if skip_id:
                db.execute("INSERT INTO teaching_actions(session,action) VALUES (?,?)", (skip_id, "skip"))
            if prev:
                db.execute("UPDATE sessions SET done=2 WHERE id=?", (prev["id"],))
            sid = secrets.token_urlsafe(16)
            db.execute(
                "INSERT INTO sessions(id,student,qid,kp,reason) VALUES (?,?,?,?,?)",
                (sid, student, pick["id"], kp, reason),
            )
            db.execute("INSERT INTO teaching_actions(session,action) VALUES (?,?)", (sid, "start"))
            if d.kind == "challenge":
                db.execute("INSERT INTO teaching_actions(session,action) VALUES (?,?)", (sid, "challenge"))
            return self.display(db, db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone())

    def action(self, student, sid, action, choice=None):
        with self.connect(student, True) as db:
            s = db.execute("SELECT * FROM sessions WHERE student=? AND id=?", (student, sid)).fetchone()
            if not s or s["done"] == 2:
                raise Problem("没有找到这次练习", 404)
            if s["done"] == 1:
                return self.display(db, s)
            if s["qid"] == self.hold:
                raise Problem(WARNING, 409)
            if action == "review":
                raise Problem("提交后可回看", 409)
            if action in ("hint1", "hint2"):
                level = int(action[-1])
                if level > s["level"]:
                    db.execute("UPDATE sessions SET level=? WHERE id=?", (level, sid))
            elif action in ("submit", "reveal"):
                if action == "submit" and choice not in ["A", "B", "C", "D"]:
                    raise Problem("请选择 A、B、C 或 D")
                if action == "reveal":
                    choice = None
                row = db.execute(POOL + " WHERE q.id=?", (s["qid"],)).fetchone()
                if not row or not row["practice"] or row["kp"] != s["kp"]:
                    raise Problem("题库已更新，请更换题目", 409)
                correct = choice == row["choice"] if choice else None
                independent = bool(choice and s["level"] == 0)
                p, n = self.progress(db, student).get(s["kp"], (DEFAULT.prior, 0))
                new = update(p, correct) if independent else p
                if independent:
                    db.execute(
                        "INSERT OR REPLACE INTO student_mastery VALUES (?,?,?,?)",
                        (student, s["kp"], n + 1, new),
                    )
                db.execute(
                    "INSERT INTO attempts(session,choice,correct,independent,before,after) VALUES (?,?,?,?,?,?)",
                    (sid, choice, correct, independent, p, new),
                )
                db.execute(
                    "UPDATE sessions SET done=1,level=? WHERE id=?", (s["level"] if choice else 3, sid)
                )
            else:
                raise Problem("未知操作")
            db.execute("INSERT INTO teaching_actions(session,action) VALUES (?,?)", (sid, action))
            return self.display(db, db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone())

    def search(self, term, year=None, kp=None, page=0):
        """Keyword / year / skill lookup including ungraded and restored records."""
        fields = [
            "q.id",
            "q.qno",
            "q.year",
            "q.source",
            "q.question",
            "q.qtype",
            "q.flags",
            "m.bloom",
            "m.difficulty",
        ]
        sql = " FROM kg.questions q JOIN kg.question_meta m ON m.question_id=q.id WHERE 1=1"
        args = []
        if year:
            sql += " AND q.year=?"
            args.append(str(year))
        if kp:
            sql += " AND q.id IN (SELECT question_id FROM kg.question_kp WHERE kp_id=?)"
            args.append(kp)
        for word in term.strip().split()[:8]:
            sql += " AND (instr(q.question,?) OR instr(q.source,?) OR q.id=? OR q.qno=?)"
            args.extend([word, word, word, word.removeprefix("第").removesuffix("题")])
        with self.connect() as db:
            count = db.execute("SELECT count(*)" + sql, args).fetchone()[0]
            result = db.execute(
                "SELECT "
                + ",".join(fields)
                + sql
                + " ORDER BY q.year DESC,q.source,CAST(q.qno AS INTEGER) LIMIT 8 OFFSET ?",
                args + [page * 8],
            ).fetchall()
            rows = []
            for r in result:
                d = dict(r)
                d["flags"] = json.loads(r["flags"])
                if r["id"] == self.hold:
                    d["flags"].append(WARNING)
                d["bloom"] = BLOOM[r["bloom"] - 1]
                d["labels"] = [
                    dict(t)
                    for t in db.execute(
                        """SELECT n.name,n.id FROM kg.nodes n
                    JOIN kg.question_kp k ON k.kp_id=n.id WHERE k.question_id=? ORDER BY k.role,k.score DESC""",
                        (r["id"],),
                    )
                ]
                rows.append(d)
            return dict(total=count, rows=rows)

    def solution(self, student, qid):
        with self.connect(student, True) as db:
            q = db.execute("SELECT * FROM kg.questions WHERE id=?", (qid,)).fetchone()
            if not q:
                raise Problem("没有找到原题", 404)
            # A reference lookup must not become an independent observation, even across copies.
            db.execute("INSERT OR IGNORE INTO viewed VALUES (?,?)", (student, q["stem_hash"]))
            db.execute(
                """UPDATE sessions SET done=2 WHERE student=? AND done=0 AND qid IN
                (SELECT id FROM kg.questions WHERE stem_hash=?)""",
                (student, q["stem_hash"]),
            )
            return dict(solution=q["solution"], answer=q["answer"])

    def graph(self, term):
        with self.connect() as db:
            items = [
                dict(r)
                for r in db.execute(
                    """SELECT id,stage,block,name FROM kg.nodes WHERE type='kp'
                AND (instr(name,?)>0 OR id=?) ORDER BY id=? DESC,name=? DESC,stage DESC,length(name),name LIMIT 30""",
                    (term, term, term, term),
                )
            ]
            for item in items:
                item["parents"] = [dict(r) for r in db.execute(PRE, (item["id"],))]
                item["links"] = [
                    dict(r)
                    for r in db.execute(
                        """SELECT n.id,n.name,n.stage,
                    CASE WHEN e.src=? THEN 'next' ELSE 'prev' END direction FROM kg.edges e
                    JOIN kg.nodes n ON n.id=CASE WHEN e.src=? THEN e.dst ELSE e.src END
                    WHERE (e.src=? OR e.dst=?) AND e.type='prerequisite' ORDER BY n.name""",
                        (item["id"],) * 4,
                    )
                ]
                item["available"] = item["id"] in self.skill_ids
            return items
