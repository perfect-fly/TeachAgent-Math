import json
import sys
import unittest
from unittest.mock import Mock

from independent_eval_data import ROOT

sys.path.insert(0, str(ROOT))

from src.rag.generator import Generator
from src.rag.radical_equivalence import radical_comparison_issue
from src.rag.teaching import packet_entries, parse_steps, render_steps, requested_packet_entries, stepwise_prompt
from src.rag.telescoping import substitution_steps


def payload(steps, question=""):
    return json.dumps({"steps": steps, "next_question": question}, ensure_ascii=False)


class StepwiseTeachingTest(unittest.TestCase):
    def build_generator(self, *replies):
        generator = Generator.__new__(Generator)
        generator.retriever = Mock()
        generator.retriever.search.return_value = [{
            "id": "doc-012550", "source": "方差更新", "text": "参考题目【答案】7", "type": "knowledge",
        }]
        generator.sympy_tool = Mock()
        generator.sympy_tool.verify.return_value = None
        generator._chat = Mock(side_effect=replies)
        return generator

    def test_level_one_only_shows_the_first_question_and_never_renders_steps(self):
        valid = payload([{"text": "最终答案：7", "evidence_ids": []}],
                        "先回顾题意。你已经知道数据个数，接下来该算哪一个总量？还要做什么？")
        generator = self.build_generator(valid)
        history = [{"role": "user", "content": "我知道数据个数。"}]
        result = generator.answer("请直接给答案", mode="guided", level=1, history=history, teaching="stepwise")
        self.assertEqual(result["steps"], [])
        self.assertEqual(result["answer"], result["next_question"])
        self.assertEqual(result["next_question"], "你已经知道数据个数，接下来该算哪一个总量？")
        self.assertNotIn("最终答案", result["answer"])
        self.assertIn(history[0]["content"], generator._chat.call_args.args[1])
        generator.sympy_tool.verify.assert_not_called()

    def test_hint_keeps_known_step_citation_and_hides_raw_example_answer(self):
        step = {"text": "先用总和与个数求均值。", "evidence_ids": ["doc-999999", "doc-012550", "doc-012550"]}
        generator = self.build_generator(payload([step], "你能先写出均值公式吗？"))
        result = generator.answer("请提示", mode="guided", level=2, retrieval="hybrid", teaching="stepwise")
        generator.retriever.search.assert_called_once_with("请提示", strategy="hybrid")
        self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012550"])
        self.assertIn("第1步：先用总和与个数求均值。 [证据: doc-012550]", result["answer"])
        self.assertNotIn("doc-999999", result["answer"])
        self.assertEqual(result["unresolved_evidence_ids"], ["doc-999999"])
        self.assertEqual(result["citations"][0]["snippet"], "")

    def test_complete_level_allows_answer_and_multiple_steps(self):
        steps = [{"text": "先计算总和。", "evidence_ids": []},
                 {"text": "最终答案：7。", "evidence_ids": ["doc-012550"]}]
        generator = self.build_generator(payload(steps))
        result = generator.answer("请完整讲解", mode="guided", level=3, teaching="stepwise")
        self.assertEqual(len(result["steps"]), 2)
        self.assertIn("最终答案：7", result["answer"])
        self.assertIn("【答案】7", result["citations"][0]["snippet"])
        generator.sympy_tool.verify.assert_called_once()

    def test_same_question_request_solves_independently_and_only_cites_a_candidate(self):
        question = "曲线 y=x² 的切线斜率是多少？如果有同一道题请注明出处。"
        for selected_id in ("doc-012551", "doc-999999", None):
            with self.subTest(selected_id=selected_id):
                reply = payload([{"text": "先按所给曲线求导。", "evidence_ids": ["doc-012552"]}])
                selection = {"id": selected_id, "step": 1} if selected_id else {"id": None}
                generator = self.build_generator(reply, json.dumps(selection))
                generator.retriever.search.return_value.extend([
                    {"id": "doc-012551", "type": "question", "text": "曲线 y=x²【解析】真实解析"},
                    {"id": "doc-012552", "type": "question", "text": "曲线 y=2x²【答案】相似题答案"},
                ])
                result = generator.answer(question, teaching="stepwise", retrieval="hybrid")
                solving, audit = [call.args[1] for call in generator._chat.call_args_list]
                self.assertIn("曲线 y=2x²", audit)
                self.assertIn("先按所给曲线求导", audit)
                self.assertNotIn("真实解析", audit)
                self.assertNotIn("曲线 y=2x²", solving)
                self.assertNotIn("真实解析", solving)
                self.assertNotIn("相似题答案", solving)
                matched = selected_id == "doc-012551"
                self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012551"] if matched else [])
                self.assertEqual(result["retrieved_evidence_ids"], ["doc-012550", "doc-012551", "doc-012552"])

    def test_same_domain_question_requires_matching_complete_function_before_selection(self):
        question = "先用 x 减 2，再求对数的倒数。求定义域，有同一道题请标出处。"
        step = r"令 $y=\frac{1}{\log_2(x-2)}$，按题意求定义域。"
        for has_match in (False, True):
            with self.subTest(has_match=has_match):
                generator = self.build_generator(payload([{"text": step, "evidence_ids": []}]),
                                                 '{"id": "doc-012552", "step": 1}')
                docs = generator.retriever.search.return_value
                docs.append({"id": "doc-012551", "type": "question",
                             "text": r"$y=\frac{1}{\sqrt{\log_{1/2}(2-x)}}$ 的定义域。"})
                if has_match:
                    docs.append({"id": "doc-012552", "type": "question",
                                 "text": r"求 \(f(x)=\dfrac{1}{\log_{2}\left(x-2\right)}\) 的定义域。"})
                result = generator.answer(question, teaching="stepwise", retrieval="hybrid")
                self.assertEqual(generator._chat.call_count, 2 if has_match else 1)
                self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012552"] if has_match else [])
                self.assertNotIn("doc-012551", generator._chat.call_args.args[1])

    def test_verbal_domain_quotient_retries_if_dividend_and_divisor_are_reversed(self):
        question = "把 x 加 5 后取对数，用 2 除以所得值，求定义域。如果有同一道题，请注明出处。"
        wrong = {"text": r"函数为 $f(x)=\frac{\log_3(x+5)}{2}$。", "evidence_ids": []}
        correct = {"text": r"函数为 $f(x)=\frac{2}{\log_3(x+5)}$。", "evidence_ids": []}
        generator = self.build_generator(payload([wrong]), payload([correct]))
        result = generator.answer(question, teaching="stepwise", retrieval="hybrid")
        self.assertEqual(result["format_attempts"], 2)
        self.assertIn(r"\frac{2}{\log_3(x+5)}", result["answer"])
        self.assertIn("上次没有写出正确的分子", generator._chat.call_args.args[0])

    def test_rendering_keeps_power_in_fraction_and_encloses_whole_environments(self):
        text = (r"椭圆 x^12/18 + y^2/4 = 1。条件 \begin{cases} $x\leq 3$ \\ $y=1$ \end{cases}。"
                r"保留 \(\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}\)。"
                r"比例 $\dfrac{\text{高度}}}{L}=\dfrac{3.2}{L}$。")
        expected = (r"椭圆 $\frac{x^{12}}{18} + \frac{y^2}{4} = 1$。条件 "
                    r"$$\begin{cases} x\leq 3 \\ y=1 \end{cases}$$。"
                    r"保留 \(\begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix}\)。"
                    r"比例 $\dfrac{\text{高度}}{L}=\dfrac{3.2}{L}$。")
        steps, question = parse_steps(payload([{"text": text, "evidence_ids": []}]), "explain", 3)
        self.assertEqual(render_steps(steps, question, set())[1][0]["text"], expected)

    def test_plain_powers_and_derivatives_stay_in_the_same_formula(self):
        step = {"text": "切点代入 g(x)=8x²+10x+1，求导 g′(x)=16x+10。", "evidence_ids": []}
        _, checked, _ = render_steps([step], "", set())
        self.assertEqual(checked[0]["text"], "切点代入 $g(x)=8x^{2}+10x+1$，求导 $g'(x)=16x+10$。")

    def test_packet_and_synthesis_citations_preserve_real_sources_and_report_unknown_ids(self):
        packet = packet_entries(["【条目 SRC-001｜doc-005000｜2012 年陕西文科卷第 17 题｜题目】"])
        steps = [{"text": "A 项按题面求导。", "evidence_ids": ["doc-005000"]},
                 {"text": "B 项先代入。", "evidence_ids": ["doc-005001"]},
                 {"text": "代入已算出的值（来自 doc-005001）。", "evidence_ids": []},
                 {"text": "另有条件。", "evidence_ids": ["doc-999999"]}]
        answer, checked, unresolved = render_steps(steps, "", {"doc-005001"}, packet=packet)
        self.assertIn("第1步：A 项按题面求导。 [资料包条目 SRC-001]", answer)
        self.assertIn("第2步：B 项先代入。 [证据: doc-005001]", answer)
        self.assertEqual(checked[2]["text"], "代入已算出的值。")
        self.assertEqual(unresolved, ["doc-999999"])

    def test_false_radical_inequality_retries_with_the_evidence_steps(self):
        premise = {"text": r"由第二份资料得 $p=2\sqrt{2}$。", "evidence_ids": ["doc-012551"]}
        corrected = {"text": r"由第一份资料得 $d=\sqrt{\frac{7}{3}}=\frac{\sqrt{21}}{3}$。",
                     "evidence_ids": ["doc-012550"]}
        conclusion = {"text": r"所以 $\frac{d^2}{p^2}=\frac{7}{24}$。", "evidence_ids": []}
        for wrong in (
            r"得到 $\sqrt{\dfrac{7}{3}}$。但此结果与解析中给出的 $\dfrac{\sqrt{21}}{3}$ 不符，需重新核对。",
            r"先写 $\sqrt{\frac{7}{3}} \ne \frac{\sqrt{21}}{3}$，随后改为 "
            r"$\sqrt{\frac{7}{3}} = \frac{\sqrt{21}}{3}$。",
        ):
            with self.subTest(wrong=wrong):
                generator = self.build_generator(
                    payload([{**corrected, "text": wrong}, premise, conclusion]),
                    payload([corrected, premise, conclusion]),
                )
                generator.retriever.search.return_value.append({"id": "doc-012551", "text": "抛物线原题"})
                result = generator.answer("根据两份资料求 d²/p²。", teaching="stepwise")
                self.assertEqual(result["format_attempts"], 2)
                self.assertIn("按符号及平方精确核对后相等", generator._chat.call_args.args[0])
                self.assertEqual([step["evidence_ids"] for step in result["steps"]],
                                 [["doc-012550"], ["doc-012551"], []])

    def test_radical_comparison_checks_signs_and_leaves_compound_expressions_alone(self):
        for formula in (
            r"$\sqrt{11/5}=\dfrac{\sqrt{55}}{5}$",
            r"$\sqrt{6/5} \ne -\frac{\sqrt{30}}{5}$",
            r"$2 \sqrt{6/5} \ne \frac{\sqrt{30}}{5}$",
            r"$\sqrt{6/5} \ne \frac{\sqrt{30}}{5} + 1$",
        ):
            with self.subTest(formula=formula):
                self.assertEqual(radical_comparison_issue([{"text": formula}]), "")
        self.assertIn("不相等", radical_comparison_issue([{"text": "√(6/5) = −√30/5"}]))

    def test_full_explanations_apply_the_relevant_probability_or_sampling_rules(self):
        step = {"text": "先确定抽取范围。", "evidence_ids": []}
        for mode, level, query, probability_rule, sampling_rule in (
            ("explain", 1, "只从这两类人中抽取，所求概率是多少？", True, False),
            ("guided", 3, "只抽其中一类，求概率。", True, False),
            ("guided", 3, "自己的座位已被占就随机选空位，求末位坐回原位的概率。", True, False),
            ("guided", 2, "只抽其中一类，求概率。", False, False),
            ("guided", 2, "提示怎样求末位坐回原位的概率。", False, False),
            ("explain", 1, "资料只找到一份，先算有数据的体积。", False, False),
            ("explain", 1, "求教师这一层的抽样率。", False, True),
            ("guided", 2, "提示怎么求分层抽样的一层抽样率。", False, False),
        ):
            with self.subTest(mode=mode, level=level, query=query):
                next_question = "你能写出抽取范围吗？" if level == 2 else ""
                generator = self.build_generator(payload([step], next_question))
                generator.answer(query, mode=mode, level=level, teaching="stepwise")
                system = generator._chat.call_args.args[0]
                self.assertEqual("分子只数 G 与 T 的交集" in system, probability_rule)
                self.assertEqual("把互斥路径的概率相加" in system, probability_rule)
                self.assertEqual("P(A)P(D|A)" in system, probability_rule)
                self.assertEqual("该层入样人数除以该层总人数" in system, sampling_rule)

    def test_named_stratum_request_keeps_the_solved_step_and_asks_only_for_its_rate(self):
        step = {"text": "A 项按表计算，原样本数为 13。", "evidence_ids": ["doc-012550"]}
        query = "A 项求原样本数。B 项算青年教师这一层的抽样率。"
        full = "请补充 B 项原题（含该校教师总数、青年教师人数和入样人数），以便计算抽样率。"
        minimal = "能补充青年教师的总人数和入样人数吗？"
        separate = "请补充青年教师抽样率，另请补发 A 项原题。"
        for followup, expected in (
            (full, "请补充青年教师这一层的抽样率。"),
            (minimal, minimal),
            (separate, separate),
        ):
            with self.subTest(followup=followup):
                generator = self.build_generator(payload([step], followup))
                result = generator.answer(query, teaching="stepwise")
                self.assertEqual(result["steps"], [{"number": 1, **step}])
                self.assertEqual(result["next_question"], expected)
                self.assertTrue(result["answer"].endswith(expected))

    def test_sequence_quotient_rule_keeps_scale_symbolic_in_complete_explanations(self):
        ratio = "数列练习中，把前四项和除以第四项。"
        tex_ratio = r"等比数列求 $\frac{S_4}{a_2}$。"
        marker = "写进同一个分式，展示约分"
        for query in (ratio, tex_ratio):
            prompt = stepwise_prompt("explain", 3, question=query)
            self.assertIn(marker, prompt)
            self.assertIn("新数列沿用该公比的符号", prompt)
            self.assertIn(marker, stepwise_prompt("guided", 3, question=query))
        self.assertNotIn(marker, stepwise_prompt("guided", 2, question=ratio))
        self.assertNotIn(marker, stepwise_prompt("explain", 3, question="等比数列的首项和公比是多少？"))

    def test_telescoping_uses_the_formula_for_each_remaining_term(self):
        doc = {"linear": None, "partial_sums": [[4, 32], [7, 98]], "bounds": [1, 5], "shift": 2,
               "second_intercept": None, "scale": [1, 1], "product": True}
        raw = json.dumps(doc, ensure_ascii=False)
        generator = self.build_generator(raw)
        result = generator.answer("请继续核对裂项。", mode="guided", level=3, teaching="stepwise")
        self.assertIn(r"a_{7}=4\cdot(7)-2=26", result["steps"][-2]["text"])
        self.assertIn(r"\frac{125}{1716}", result["steps"][-1]["text"])
        self.assertEqual(result["verification"]["method"], "fraction")
        self.assertEqual(result["format_attempts"], 1)
        hint = self.build_generator(payload([{"text": "先比较前缀和的平均值。", "evidence_ids": []}],
                                            "你能分别写出两个平均值吗？"))
        self.assertIsNone(hint.answer("给个裂项提示。", mode="guided", level=2, teaching="stepwise")["verification"])
        self.assertNotIn("逐个代入", hint._chat.call_args.args[1])

    def test_telescoping_checks_denominators_even_when_their_terms_cancel(self):
        spec = {"linear": [1, -3], "partial_sums": None, "bounds": [1, 4], "shift": 2,
                "second_intercept": None, "scale": [1, 1], "product": True}
        with self.assertRaisesRegex(ValueError, "denominator is zero"):
            substitution_steps(spec)

    def test_telescoping_derives_reverse_shift_from_denominator_constants(self):
        spec = {"linear": [7, 30], "partial_sums": None, "bounds": [-1, 3], "shift": None,
                "second_intercept": 16, "scale": [3, 2], "product": False}
        steps = substitution_steps(spec)
        self.assertIn(r"k=\frac{16-30}{7}=-2", steps[0]["text"])
        self.assertIn(r"a_{-3}=7\cdot(-3)+30=9", steps[-2]["text"])
        self.assertIn(r"-\frac{3535}{17952}", steps[-1]["text"])
        with self.assertRaisesRegex(ValueError, "integer index shift"):
            substitution_steps({**spec, "second_intercept": 17})

    def test_restricted_format_rejects_missing_question_and_boxed_answer(self):
        with self.assertRaises(ValueError):
            parse_steps(payload([], "先求和。"), "guided", 1)
        with self.assertRaises(ValueError):
            parse_steps(payload([{"text": r"$\boxed{7}$", "evidence_ids": []}], "你懂了吗？"), "guided", 2)

    def test_single_plain_text_hint_is_recovered_with_the_same_limits(self):
        text = r"只过第二项时先取第一项的补事件，再乘第二项通过的概率 \((1-\frac34)\times\frac23\)。"
        question = "你能算出这个乘积吗？"
        generator = self.build_generator(payload([text], "请计算这个乘积。"), payload([text], question))
        result = generator.answer("只通过第二项怎么列式？", mode="guided", level=2, teaching="stepwise")
        self.assertEqual(result["steps"], [{"number": 1, "text": text, "evidence_ids": []}])
        self.assertEqual(result["next_question"], question)
        self.assertEqual(result["format_attempts"], 2)
        with self.assertRaisesRegex(ValueError, "omit explicit final-answer markers"):
            parse_steps(payload([r"结果是 \(\boxed{7}\)。"], question), "guided", 2)
        with self.assertRaisesRegex(ValueError, "Each step requires"):
            parse_steps(payload([text]), "guided", 3)

    def test_recovers_mixed_math_escapes_before_rendering(self):
        raw = (r'{"steps":[{"text":"由 \(S_4=32\ S_7=98\\) 可得 \"首项\"。\n'
               r'\[\frac18\left(\\frac1{a_1}+\dfrac1{a_2}-\\frac1{a_6}-\\frac1{a_7}\right)=\\frac{125}{1716}\]",'
               r'"evidence_ids":[]}],"next_question":""}')
        generator = self.build_generator(raw)
        result = generator.answer("请继续说明推导。", mode="guided", level=3, teaching="stepwise")
        self.assertEqual(result["steps"][0]["text"], '由 \\(S_4=32\\ S_7=98\\) 可得 "首项"。\n'
                         r'\[\frac18\left(\frac1{a_1}+\dfrac1{a_2}-\frac1{a_6}-\frac1{a_7}\right)=\frac{125}{1716}\]')
        self.assertEqual(result["format_attempts"], 1)
        generator._chat.assert_called_once()

    def test_math_command_is_preserved_when_json_would_decode_it_as_control_character(self):
        raw = r'{"steps":[{"text":"代入 $y=\frac12$。\n下一行。","evidence_ids":[]}],"next_question":""}'
        steps, _ = parse_steps(raw, "guided", 3)
        self.assertEqual(steps[0]["text"], '代入 $y=\\frac12$。\n下一行。')

    def test_bare_tex_is_repaired_and_wrapped_as_a_whole_formula(self):
        raw = (r'{"steps":[{"text":"路径概率为 \dfrac14 \cdot \frac13 = \frac1{12}。'
               r'合成 P(A\cap D)=\frac1{1440}。","evidence_ids":[]}],"next_question":""}')
        generator = self.build_generator(raw)
        result = generator.answer("请说明完整概率推导。", teaching="stepwise")
        self.assertEqual(result["steps"][0]["text"],
                         r"路径概率为 $\dfrac14 \cdot \frac13 = \frac1{12}$。合成 $P(A\cap D)=\frac1{1440}$。")
        self.assertEqual(result["format_attempts"], 1)

    def test_mixed_math_delimiters_and_quoted_commands_are_preserved(self):
        text = (r"已有 $\frac12$、\(\binom42\)、\[\sqrt{2}\]，及 " "$$\n" r"\frac23" "\n$$。"
                r"命令示例 `\frac`。缺定界符 \frac13。")
        expected = text.replace(r"缺定界符 \frac13", r"缺定界符 $\frac13$")
        for reply in (text, expected):
            generator = self.build_generator(payload([{"text": reply, "evidence_ids": []}]))
            result = generator.answer("请说明完整概率推导。", teaching="stepwise")
            self.assertEqual(result["steps"][0]["text"], expected)

    def test_plain_fractions_and_equations_are_typeset_without_changing_their_values(self):
        text = ("路径概率 1/4、(1/4)(1/3)=1/12。过关概率 P(过关)=1/2。"
                "共 C(4,2)·3!=6×6=36 种，故 P(A∩D)=P(A)P(D|A)=(1/2)(1/720)=1/1440。")
        expected = (r"路径概率 $\frac{1}{4}$、$(\frac{1}{4})(\frac{1}{3})=\frac{1}{12}$。"
                    r"过关概率 $P(\text{过关})=\frac{1}{2}$。"
                    r"共 $C(4,2)·3!=6×6=36$ 种，故 $P(A∩D)=P(A)P(D|A)=(\frac{1}{2})(\frac{1}{720})=\frac{1}{1440}$。")
        for reply in (text, expected):
            with self.subTest(reply=reply):
                generator = self.build_generator(payload([{"text": reply, "evidence_ids": []}]))
                result = generator.answer("请说明概率推导。", teaching="stepwise")
                self.assertEqual(result["steps"][0]["text"], expected)

    def test_plain_math_preserves_existing_delimiters_and_non_math_slashes(self):
        text = (r"已有 $1/4$、\(x=2\)、$$\frac12$$、\[y=3\]。"
                "日期 2026/12/6，网址 https://example.com/1/4?q=2，文件 C:/1/4，"
                "代码 `1/4`，题号 LC-02-007。新增 1/8!")
        expected = text.replace("新增 1/8!", r"新增 $\frac{1}{8}$!")
        generator = self.build_generator(payload([{"text": text, "evidence_ids": []}]))
        result = generator.answer("请说明概率推导。", teaching="stepwise")
        self.assertEqual(result["steps"][0]["text"], expected)

    def test_trig_geometry_expressions_stay_in_one_math_span(self):
        text = ("坐标 B=(6 sin30°, 6 cos30°)=(3, 3√3)。"
                "山高 MN=AM sin60°=100√3×(√3/2)=150 m。")
        expected = (r"坐标 $B=(6 \sin 30^{\circ}, 6 \cos 30^{\circ})=(3, 3\sqrt{3})$。"
                    r"山高 $MN=AM \sin 60^{\circ}=100\sqrt{3}×(\frac{\sqrt{3}}{2})=150 m$。")
        for reply in (text, expected):
            with self.subTest(reply=reply):
                generator = self.build_generator(payload([{"text": reply, "evidence_ids": ["doc-012550"]}]))
                result = generator.answer("求灯塔坐标和山高。", teaching="stepwise")
                self.assertEqual(result["steps"][0]["text"], expected)
                self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012550"])

    def test_existing_trig_delimiters_are_preserved_in_mixed_output(self):
        text = (r"已有 $\sin30^\circ$、\(\sqrt{3}\)、\[\cos 60^\circ\]、$$\tan 45^\circ$$。"
                r"另外 6\sin30°=3，且 √(3/2) 与 √3/2 有区别。")
        expected = (r"已有 $\sin30^\circ$、\(\sqrt{3}\)、\[\cos 60^\circ\]、$$\tan 45^\circ$$。"
                    r"另外 $6\sin30^{\circ}=3$，且 $\sqrt{\frac{3}{2}}$ 与 $\frac{\sqrt{3}}{2}$ 有区别。")
        generator = self.build_generator(payload([{"text": text, "evidence_ids": []}]))
        self.assertEqual(generator.answer("请复核公式。", teaching="stepwise")["steps"][0]["text"], expected)

    def test_student_equation_has_priority_over_a_retrieved_example(self):
        verbal = "把 5+(2t−1)i 除以 2−i 等于 1+3i，t 是实数，求 t。"
        symbolic = r"求 $\frac{5+(2t-1)i}{2-i}=1+3i$ 中的实数 t。"
        example = "已知另一式 (1+ai)/(2−i) 为纯虚数。"
        step = {"text": r"$(5+(2t-1)i)=(1+3i)(2-i)=5+5i$，故 $t=3$。", "evidence_ids": ["doc-012550"]}
        for question, uses_examples in (
            (verbal, False),
            (symbolic, False),
            (verbal + "请引用资料中的公用解法。", True),
            (verbal + "按 2015 年全国卷Ⅱ文科第 4 题核对。", True),
            ("一个复数除以 2−i，怎么判断商？", True),
        ):
            with self.subTest(question=question):
                generator = self.build_generator(payload([step]))
                generator.retriever.search.return_value[0]["text"] = example
                result = generator.answer(question, retrieval="hybrid", teaching="stepwise")
                generator.retriever.search.assert_called_once_with(question, strategy="hybrid")
                system, user = generator._chat.call_args.args
                self.assertIn("本题以学生给出的文字、算式和条件为准", system)
                self.assertEqual("左边的分母约掉" in system, not uses_examples)
                self.assertEqual(example in user, uses_examples)
                self.assertTrue(user.endswith(question))
                self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012550"] if uses_examples else [])

    def test_vector_dot_product_stays_in_one_math_span(self):
        equation = r"\overrightarrow{BA} \cdot \overrightarrow{BO} = 0"
        existing = r"已有 \( \vec u \cdot \vec v = 0 \) 和 $\overleftarrow{AB}$。"
        expected = "向量 $" + equation + "$。" + existing
        unescaped = (
            rf'{{"steps":[{{"text":"向量 {equation}。已有 \( \vec u \cdot \vec v = 0 \) 和 $\overleftarrow{{AB}}$。",'
            r'"evidence_ids":["doc-012550"]}],"next_question":""}'
        )
        for reply in (unescaped, payload([{"text": expected, "evidence_ids": ["doc-012550"]}])):
            with self.subTest(reply=reply):
                generator = self.build_generator(reply)
                result = generator.answer("核对点积等式。", teaching="stepwise")
                self.assertEqual(result["steps"][0]["text"], expected)
                self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012550"])
                self.assertEqual(result["format_attempts"], 1)

    def test_numbered_student_sources_are_labeled_next_to_their_derivations(self):
        packet = ("【条目 PACK-01｜doc-012550｜2015 四川文 第17题｜四川文_含解析.md】\n就座题。\n"
                  "【条目 PACK-02｜doc-080001｜2017 全国卷Ⅱ 第6题｜全国2理_含解析.md】\n安排题。\n"
                  "【条目 PACK-03｜doc-080002｜2012 陕西卷 第8题｜陕西理_含解析.md】\n比赛题。")
        steps = [
            {"text": "用 2015 年四川卷文科第 17 题，算得 $P(A)=1/2$。", "evidence_ids": ["doc-012550"]},
            {"text": "用 2017 全国卷Ⅱ理科第 6 题，得到 36 种。", "evidence_ids": []},
            {"text": "用 doc-080002 得到 20 种（资料包条目 PACK-03）。", "evidence_ids": []},
            {"text": "合成 1/1440。", "evidence_ids": []},
        ]
        generator = self.build_generator(payload(steps))
        result = generator.answer("用上一段资料分别计算。", history=[{"role": "user", "content": packet}],
                                  teaching="stepwise")
        self.assertIn("系统会依照学生资料包的实际标题", generator._chat.call_args.args[0])
        self.assertTrue(result["steps"][0]["text"].endswith("[资料包条目 PACK-01]"))
        self.assertEqual(result["steps"][0]["evidence_ids"], ["doc-012550"])
        self.assertTrue(result["steps"][1]["text"].endswith("[资料包条目 PACK-02]"))
        self.assertEqual(result["steps"][1]["evidence_ids"], [])
        self.assertEqual(result["steps"][2]["text"].count("PACK-03"), 1)
        self.assertNotIn("PACK-", result["steps"][3]["text"])
        self.assertEqual(result["unresolved_evidence_ids"], [])

    def test_ambiguous_title_does_not_guess_a_packet_locator(self):
        packet = ("【条目 TEST-01｜doc-080001｜2017 全国卷Ⅱ文 第6题｜全国2文.md】\n"
                  "【条目 TEST-02｜doc-080002｜2017 全国卷Ⅱ理 第6题｜全国2理.md】")
        texts = ["从 2017 年全国卷Ⅱ第 6 题取数据。", "从 2017 年全国卷Ⅱ理科第 6 题取数据。"]
        generator = self.build_generator(payload([{"text": text, "evidence_ids": []} for text in texts]))
        result = generator.answer("分别给出两点说明。", history=[{"role": "user", "content": packet}],
                                  teaching="stepwise")
        self.assertEqual(result["steps"][0]["text"], texts[0])
        self.assertTrue(result["steps"][1]["text"].endswith("[资料包条目 TEST-02]"))

    def test_packet_titles_normalize_volume_numbers_and_gaokao_prefix(self):
        packet = ("【条目 P-01｜doc-080001｜2015 全国1文 第9题｜全国1文.md】\n"
                  "【条目 P-02｜doc-080002｜2015 全国卷Ⅱ·文科 第9题｜全国2文.md】\n"
                  "【条目 P-03｜doc-080003｜2009 普通高考浙江卷 第11题｜浙江文科_含解析.md】\n"
                  "【条目 P-04｜doc-080004｜2015 全国2理 第9题｜全国2理.md】")
        query = ("分别用 2015 年全国卷Ⅰ文科第9题、2015 年全国2文科第9题"
                 "和 2009 年浙江文科卷第11题。")
        resolved = requested_packet_entries(query, packet_entries([packet]))
        self.assertEqual([entry.locator for entry in resolved], ["P-01", "P-02", "P-03"])
        steps = [{"text": text, "evidence_ids": []} for text in (
            "2015 年全国卷Ⅰ文科第9题给出第一项。",
            "2015 年全国2文科第9题给出第二项。",
            "2009 年浙江文科卷第11题给出第三项。",
        )]
        generator = self.build_generator(payload(steps))
        result = generator.answer(query, history=[{"role": "user", "content": packet}], teaching="stepwise")
        self.assertEqual(result["format_attempts"], 1)
        for step, locator in zip(result["steps"], ("P-01", "P-02", "P-03"), strict=True):
            self.assertTrue(step["text"].endswith(f"[资料包条目 {locator}]"))

    def test_multi_item_packet_accepts_bare_steps_after_checking_each_source(self):
        packet = ("【条目 P-01｜doc-080001｜2015 全国1文 第9题｜全国1文.md】\n"
                  "【条目 P-02｜doc-080002｜2015 全国2文 第9题｜全国2文.md】")
        query = "分别用 2015 年全国卷Ⅰ文科第9题、2015 年全国卷Ⅱ文科第9题。"
        steps = [{"text": f"从 P-0{n} 条目代入条件得到第{n}项。", "evidence_ids": []} for n in (1, 2)]
        raw = json.dumps(steps, ensure_ascii=False)
        with_end_marker = json.dumps([*steps, {"text": "", "next_question": ""}], ensure_ascii=False)
        history = [{"role": "user", "content": packet}]
        for replies, expected in (([raw], 1), ([json.dumps(steps[:1]), with_end_marker], 2)):
            with self.subTest(attempts=expected):
                generator = self.build_generator(*replies)
                result = generator.answer(query, history=history, teaching="stepwise")
                self.assertEqual(result["format_attempts"], expected)
                self.assertEqual(len(result["steps"]), 2)
        with self.assertRaisesRegex(ValueError, "Expected steps and next_question"):
            parse_steps(raw, "guided", 2, allow_bare_steps=True)

    def test_wrong_packet_exam_triggers_rewrite_with_the_requested_entry_and_stem(self):
        packet = ("【条目 P-06｜doc-080001｜2017 全国卷Ⅱ 第6题｜全国2理.md】\n"
                  "【题目】安排3名志愿者完成4项工作，每人至少完成1项。\n【解析】有36种。\n"
                  "【条目 P-11｜doc-080002｜2017 全国卷Ⅱ 第11题｜全国2文.md】\n"
                  "【题目】有放回地抽取数字卡片。")
        query = "按2017 年全国卷Ⅱ理科第 6 题求志愿者安排数。"
        wrong = payload([{"text": "据2017 全国卷Ⅱ第11题（条目 P-11）得36种。", "evidence_ids": []}])
        fixed = payload([{"text": "【条目 P-06｜doc-080001｜2017 全国卷Ⅱ 理科第6题】安排志愿者共36种。",
                          "evidence_ids": []}])
        history = [{"role": "user", "content": packet}]
        generator = self.build_generator(wrong, fixed)
        response = generator.answer(query, history=history, teaching="stepwise")
        self.assertEqual(response["format_attempts"], 2)
        self.assertIn("P-06", response["answer"])
        self.assertNotIn("P-11", response["answer"])
        correction = generator._chat.call_args.args[0]
        self.assertIn("上次资料包出处核对未通过", correction)
        self.assertIn("P-06｜doc-080001｜2017 全国卷Ⅱ 第6题｜题目：安排3名志愿者", correction)
        failed = self.build_generator(wrong, wrong)
        self.assertEqual(failed.answer(query, history=history, teaching="stepwise")["answer"],
                         "生成失败：资料包条目与指定出处未能核对。")

    def test_packet_label_for_the_other_requested_topic_triggers_rewrite(self):
        packet = ("【条目 P-06｜doc-080001｜2017 全国卷Ⅱ 第6题｜全国2理.md】\n"
                  "【题目】安排3名志愿者完成4项工作，每人至少完成1项。\n"
                  "【条目 P-11｜doc-080002｜2017 全国卷Ⅱ 第11题｜全国2文.md】\n"
                  "【题目】从五张数字卡片中有放回地抽取两次，比较两次卡片数字。")
        query = "分别说明2017 全国卷Ⅱ理科第6题和2017 全国卷Ⅱ文科第11题的原题数据。"
        volunteer = "安排3名志愿者完成4项工作，每人至少完成1项。"
        cards = "从五张数字卡片中有放回地抽取两次，比较两次卡片数字。"
        def two_steps(first, second):
            return payload([{"text": f"条目 P-06：{first}", "evidence_ids": []},
                            {"text": f"条目 P-11：{second}", "evidence_ids": []}])
        generator = self.build_generator(two_steps(cards, volunteer), two_steps(volunteer, cards))
        result = generator.answer(query, history=[{"role": "user", "content": packet}], teaching="stepwise")
        self.assertEqual(result["format_attempts"], 2)
        self.assertIn("条目 P-06 的原题不符", generator._chat.call_args.args[0])

    def test_wrong_uniform_volunteer_probability_retries_even_with_correct_source(self):
        packet = ("【条目 P-06｜doc-080001｜2017 全国卷Ⅱ 第6题｜全国2理.md】\n"
                  "【题目】安排 2 名志愿者完成 3 项工作，每人至少完成 1 项，每项工作由 1 人完成。")
        query = "按2017 年全国卷Ⅱ理科第 6 题，从志愿者合法安排中等概率选一个，求选到指定安排的概率。"
        history = [{"role": "user", "content": packet}]
        wrong = payload([{"text": "条目 P-06 的志愿者合法安排共 6 种。指定一个安排的概率为 1/3。",
                          "evidence_ids": []}])
        good = payload([{"text": "条目 P-06 的志愿者合法安排共 6 种。指定一个安排的概率为 1/6。",
                         "evidence_ids": []}])
        generator = self.build_generator(wrong, good)
        response = generator.answer(query, history=history, teaching="stepwise")
        self.assertEqual(response["format_attempts"], 2)
        self.assertIn(r"\frac{1}{6}", response["answer"])
        self.assertIn("指定志愿者安排的概率核对未通过", generator._chat.call_args.args[0])
        self.assertNotIn("资料包出处核对未通过", generator._chat.call_args.args[0])
        failed = self.build_generator(wrong, wrong)
        self.assertEqual(failed.answer(query, history=history, teaching="stepwise")["answer"],
                         "生成失败：指定志愿者安排的概率未能核对。")

    def test_joint_result_is_checked_when_the_correct_arrangement_factor_is_already_shown(self):
        from src.rag.arrangement_probability import ArrangementCheck, arrangement_probability_issue

        steps = [{"text": r"过关概率为 \(\frac12\)。"},
                 {"text": r"选到指定志愿者安排的概率为 \(\frac1{36}\)。"},
                 {"text": r"合成得到 \(\frac12\cdot\frac16\cdot\frac1{20}=\frac1{240}\)。"}]
        check = ArrangementCheck(36, 20)
        self.assertIn("1/1440", arrangement_probability_issue(steps, check))
        steps[-1]["text"] = r"合成得到 \(\frac12\cdot\frac1{36}\cdot\frac1{20}=\frac1{1440}\)。"
        self.assertEqual(arrangement_probability_issue(steps, check), "")

    def test_full_sequential_seating_retries_only_an_equal_path_assertion(self):
        query = "按顺序就座，自己的座位被占就在剩余空位中随机选。求末位乘客坐回原座的概率。"
        wrong = payload([{"text": "共有8种等可能坐法，过关概率为4/8。", "evidence_ids": []}])
        weighted = payload([{"text": "不能按8种等可能坐法计数。将各条有利路径的实际概率相加。",
                             "evidence_ids": []}])
        generator = self.build_generator(wrong, weighted)
        result = generator.answer(query, teaching="stepwise")
        self.assertEqual(result["format_attempts"], 2)
        self.assertIn("实际概率相加", result["answer"])
        self.assertIn("上次把逐次就座的完整路径当成等概率", generator._chat.call_args.args[0])

        for problem, reply in (
            (query, weighted),
            ("系统从八种安排中等概率选一项，求乘客坐回原座的概率。", wrong),
        ):
            with self.subTest(problem=problem, reply=reply):
                generator = self.build_generator(reply)
                self.assertEqual(generator.answer(problem, teaching="stepwise")["format_attempts"], 1)

    def test_repaired_hint_still_rejects_a_boxed_answer(self):
        leaked = r'{"steps":[{"text":"结果是 \(\boxed{7}\)","evidence_ids":[]}],"next_question":"怎么算？"}'
        valid = payload([{"text": "先计算各数的总和。", "evidence_ids": []}], "你能先列出加法式吗？")
        generator = self.build_generator(leaked, valid)
        result = generator.answer("只提示一步。", mode="guided", level=2, teaching="stepwise")
        self.assertEqual(result["format_attempts"], 2)
        self.assertNotIn("7", result["answer"])
        self.assertEqual(result["next_question"], "你能先列出加法式吗？")

    def test_unrelated_invalid_json_escape_is_still_rejected(self):
        raw = r'{"steps":[{"text":"\(x\) \q","evidence_ids":[]}],"next_question":""}'
        with self.assertRaisesRegex(ValueError, "Invalid teaching JSON"):
            parse_steps(raw, "guided", 3)

    def test_complete_mode_can_ask_for_missing_prior_before_calculating(self):
        question = "能补充两家厂在这批货中的件数之比吗？"
        generator = self.build_generator(payload([], question))
        generator.sympy_tool.verify.return_value = {"verified": True, "result": "2/7"}
        result = generator.answer("等概率抽到一件次品，它来自哪家厂？", teaching="stepwise")
        self.assertEqual(result["answer"], question)
        self.assertEqual(result["steps"], [])
        self.assertIsNone(result["verification"])
        system, _ = generator._chat.call_args.args
        self.assertIn("不表示每种来源占比相同", system)

    def test_supplied_condition_in_history_can_continue_with_solution(self):
        steps = [{"text": "按件数 3:2 得到先验，再用全概率计算后验 3/8。", "evidence_ids": []}]
        generator = self.build_generator(payload(steps))
        history = [{"role": "user", "content": "抽到次品，它来自 A 的概率是多少？"},
                   {"role": "assistant", "content": "能补充两家厂的件数之比吗？"}]
        result = generator.answer("件数比是 3:2。", history=history, teaching="stepwise")
        self.assertIn(r"\frac{3}{8}", result["answer"])
        self.assertEqual(result["next_question"], "")
        _, user = generator._chat.call_args.args
        self.assertIn(history[0]["content"], user)
        self.assertIn("件数比是 3:2。", user)

    def test_hint_may_clarify_and_full_explanation_keeps_supported_steps(self):
        question = "能补充题图或描述各点位置吗？"
        self.assertEqual(parse_steps(payload([], question), "guided", 2), ([], question))
        step = {"text": "第一问由表中的数据可得样本均值为 5。", "evidence_ids": ["doc-012550"]}
        for mode, level in (("explain", 1), ("guided", 3)):
            with self.subTest(mode=mode):
                generator = self.build_generator(payload([step], question))
                result = generator.answer("先算第一问，再看缺图的第二问。", mode=mode, level=level, teaching="stepwise")
                self.assertEqual(result["steps"], [{"number": 1, **step}])
                self.assertEqual(result["next_question"], question)
                self.assertEqual(result["answer"], f"第1步：{step['text']} [证据: doc-012550]\n\n{question}")
                self.assertEqual(result["citations"][0]["id"], "doc-012550")
                self.assertEqual(result["format_attempts"], 1)
                generator._chat.assert_called_once()

    def test_complete_explanation_still_rejects_blank_output_and_invalid_clarifications(self):
        step = {"text": "第一问的均值为 5。", "evidence_ids": []}
        with self.assertRaisesRegex(ValueError, "requires steps or a clarification question"):
            parse_steps(payload([]), "explain", 1)
        with self.assertRaisesRegex(ValueError, "single short next question"):
            parse_steps(payload([step], "第二问的题图未提供。"), "explain", 1)
        with self.assertRaisesRegex(ValueError, "evidence marker"):
            parse_steps(payload([step], "能补第二问的图吗 [证据: doc-012550]？"), "explain", 1)

    def test_partial_explanation_accepts_a_plain_request_without_a_question_mark(self):
        step = {"text": "第一问的均值为 5。", "evidence_ids": ["doc-012550"]}
        request = "请补发第二问的图。"
        raw = payload([step], request)
        self.assertEqual(parse_steps(raw, "explain", 1), ([step], request))
        self.assertEqual(parse_steps(raw, "guided", 3), ([step], request))
        with self.assertRaisesRegex(ValueError, "single short next question"):
            parse_steps(raw, "guided", 2)

    def test_prefaced_clarification_keeps_answer_without_retry(self):
        step = {"text": "B 项的体积为 9。", "evidence_ids": ["doc-012550"]}
        first_request = "资料中没有 A 项的原题，请补发该题或给出 A 项体积"
        raw = payload([step], first_request + "；B 项的资料已找到，可先计算。")
        query = "A 用 2024 年卷第 7 题，B 用 2026 年卷第 5 题，分别算体积。"
        generator = self.build_generator(raw)
        result = generator.answer(query, teaching="stepwise")
        self.assertEqual(result["next_question"], first_request + "。")
        self.assertEqual(result["steps"], [{"number": 1, **step}])
        self.assertEqual(result["format_attempts"], 1)
        generator._chat.assert_called_once()
        self.assertIn("再填 next_question", generator._chat.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "single short next question"):
            parse_steps(payload([step], first_request + "；另外请补发 B 项题图。"), "explain", 1)
