"""Opt-in practice with a separate student DB and a restricted six-topic unit."""

import json
import secrets
from src.learning.store import Practice, Problem
from src.learning.tagging import BLOOM
from .unit import Unit
from .cards import CARDS, hints


class StudyPractice(Practice):
    def __init__(self, path, arm="E"):
        super().__init__(path)
        if arm not in tuple("ABCDE"):
            raise ValueError("Unknown teaching policy")
        self.arm = arm
        self.unit = Unit(self)
        self.items = {q["id"]: q for rows in self.unit.pool.values() for q in rows}
        self.count = self.bank_size = len(self.items)
        self.years = sorted(set(q["year"] for q in self.items.values()), reverse=True)
        self.skill_ids = set(self.unit.names)
        self.kp_count = len(self.skill_ids)
        self.skills = [
            dict(x, size=len(self.unit.pool[x["id"]])) for x in self.skills if x["id"] in self.skill_ids
        ]

    def display(self, db, s):
        if s["qid"] not in self.items:
            raise Problem("此题不在实验单元中", 409)
        d = super().display(db, s)
        card = CARDS.get(s["qid"]) if self.arm in ("D", "E") else None
        d["hints"] = hints(s["qid"], d["name"], self.arm)[: min(2, s["level"])]
        if self.arm == "D" and not s["done"]:
            last = db.execute(
                """SELECT a.correct FROM sessions x JOIN attempts a ON x.id=a.session
                  WHERE x.student=? AND x.kp=? AND a.independent=1 ORDER BY a.id DESC LIMIT 1""",
                (s["student"], s["kp"]),
            ).fetchone()
            d["recommended"] = 2 if last and not last[0] else 1
        if s["done"]:
            d["result"]["reflection"] = card.reflect if card else None
        elif s["level"] and card:
            d["micro"] = card.probe
        return d

    def check_step(self, student, sid, value):
        with self.connect(student, True) as db:
            s = db.execute(
                "SELECT * FROM sessions WHERE student=? AND id=? AND done=0 AND level IN (1,2)",
                (student, sid),
            ).fetchone()
            if not s or self.arm not in ("D", "E") or s["qid"] not in CARDS:
                raise Problem("请先打开本题的分步提示", 409)
            card = CARDS[s["qid"]]
            ok = value == card.value
            db.execute(
                "INSERT INTO teaching_actions(session,action) VALUES (?,?)",
                (sid, "step_ok" if ok else "step_retry"),
            )
            return dict(
                correct=ok, message="这一步正确。回到原题，试着独立完成余下步骤。" if ok else card.repair
            )

    def solution(self, student, qid):
        if qid not in self.items:
            raise Problem("此题不在实验单元中", 404)
        return super().solution(student, qid)

    def start(self, student, kp=None, skip_id=None):
        if kp and kp not in self.skill_ids:
            raise Problem("此知识点暂未开放可判分练习")
        with self.connect(student, True) as db:
            prev = db.execute("SELECT * FROM sessions WHERE student=? AND done=0", (student,)).fetchone()
            if skip_id and (
                kp or not prev or prev["id"] != skip_id or not self.is_challenge(db, skip_id)
            ):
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
            d = self.unit.select(options, state, past, self.arm, manual=kp, skip=bool(skip_id))
            pick, reason = d.item, d.reason
            kp = pick["kp"]
            if skip_id:
                db.execute(
                    "INSERT INTO teaching_actions(session,action) VALUES (?,?)", (skip_id, "skip")
                )
            if prev:
                db.execute("UPDATE sessions SET done=2 WHERE id=?", (prev["id"],))
            sid = secrets.token_urlsafe(16)
            db.execute(
                "INSERT INTO sessions(id,student,qid,kp,reason) VALUES (?,?,?,?,?)",
                (sid, student, pick["id"], kp, reason),
            )
            db.execute("INSERT INTO teaching_actions(session,action) VALUES (?,?)", (sid, "start"))
            if d.kind == "challenge":
                db.execute(
                    "INSERT INTO teaching_actions(session,action) VALUES (?,?)", (sid, "challenge")
                )
            return self.display(db, db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone())

    def search(self, term, year=None, kp=None, page=0):
        """Keyword / year / skill lookup restricted to practice items in this unit."""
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
        sql = (
            " FROM kg.questions q JOIN kg.question_meta m ON m.question_id=q.id WHERE q.id IN ("
            + ",".join("?" for _ in self.items)
            + ")"
        )
        args = list(self.items)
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
