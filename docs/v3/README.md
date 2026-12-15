# V3 使用与复现

[提交范围与验收](更新汇总.md) · [版本首页](../../README.md) · [下一轮迭代](下一轮迭代.md)

## 1　准备数据

源码与本地数据分开。常规和分步练习共用题库，使用独立的本机档案。以下路径均相对 V3 根目录。若已有同版本的 data/kg/kg.sqlite，可以直接运行练习。重建图谱需要以下输入。

| 输入 | 用途 |
|---|---|
| data/raw/gaokao/年份/*_含解析.md | 带解析的原始试卷 |
| data/processed/documents.jsonl | 既有 V2 文档快照，用于保留原题证据编号 |
| data/processed/knowledge_raw.json | math-atlas 知识点与板块清单。已有原始网页时可用 node scripts/extract_knowledge.js 提取 |
| data/processed/knowledge_documents.jsonl | 多轮讲题索引所用的课程标题。讲题另需 data/kg/nodes.jsonl |
| data/raw/knowledge_tracing/as.csv | 仅公开作答验证使用。[来源与校验函数](../../scripts/eval_bkt_public.py) |

请在独立副本中使用对应 V2 数据，避免改写原环境。讲题、索引构建和 V2 回归的其他依赖见 [V2 复现说明](../v2.0/复现.md)。软件测试的 139 项基准使用准备好本地数据的环境。仅有源码压缩包时不能直接重现完整题库。

## 2　使用练习服务

按[首页](../../README.md)安装依赖。Windows 下在项目根目录双击启动文件，或在 PowerShell 执行下列命令。两个服务可以各开一个窗口。

~~~powershell
.\.venv\Scripts\python.exe -B -X utf8 scripts/start_v3.py
~~~

~~~powershell
$env:TEACH_EDU_ARM = 'E'
.\.venv\Scripts\python.exe -B -X utf8 scripts/start_v3.py --port 8034
~~~

常规练习访问 http://127.0.0.1:8033/ ，分步练习访问 http://127.0.0.1:8034/ 。首次访问建立本地档案。答错后看诊断和下一题建议，或在提交前打开提示。查看提示、解析或跳过后不增加独立作答证据。常规练习的五个试点考点在最近两次独立答对、估计掌握度达 80% 且有合适题目时进入[分析挑战](分析挑战实测.png)。学生记录位于 data/learning，不提交。

## 3　多轮讲题接口

讲题服务需另行配置检索与生成端。向 POST /api/chat/guided 发送以下请求，后续按原样带回响应中的 state。手动模式将 guidance 设置为 manual 并传入 level。流式请求通过 POST /api/chat/stream 发送，另传 mode 为 guided。

~~~json
{"query":"已知集合 A={1,2}，B={2,3}，求交集。","guidance":"adaptive"}
~~~

调用端可另传 observation，字段含 outcome、step、stuck_point、allow_solution 和 reset。只有明确作答观察才会推进已完成步骤。连续完成两个不同步骤后逐步撤回提示。多条件题未明确索要整解时通常等待同一卡点三次受阻，明确请求时至少两次，均须本轮许可。明确保留的计算仍受保护。当前规则不能验证任意自然语言证明。

## 4　复核与回归

使用 Python 3.12 和已准备好的本地数据。以下命令在根目录执行。公开验证脚本按学生分折并检查输入哈希。原始数据不随包分发。

~~~powershell
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -r requirements-review.txt
& $python -B -X utf8 scripts/kg_build_db.py
& $python -B -X utf8 scripts/verify_v3_release.py
& $python -B -X utf8 -m unittest discover -s scripts -p 'test_*.py' -v
& $python -B -X utf8 scripts/check_education.py
& $python -B -X utf8 scripts/check_v3_guard.py
& $python -B -X utf8 scripts/eval_v3_public_cv.py
& $python -B -X utf8 scripts/eval_v3_rubric4.py
& $python -B -X utf8 scripts/retest_v3_cases.py
~~~

四维评分工具将原始材料和空白评分表写到本机 outputs/review。重复运行只读取已有评分，不代填。旧错例脚本默认回放历史归档，新检索需要本地索引和模型。论文复现另见[专门说明](论文复算.md)。
