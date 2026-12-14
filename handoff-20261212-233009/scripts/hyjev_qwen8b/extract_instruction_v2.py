# -*- coding: utf-8 -*-
"""v2 抽取提示：通用口径、只取最重要的最多 4 条。不改任何已冻结文件。

与 v1 的差异：视角改为「对核验最重要的事实」、硬上限 4 条且按重要性排序、
claim 可空、空产出需给理由、输出 question / question_zh / importance。
"""
EXTRACT_INSTRUCTION_V2 = """You are preparing neutral visual check questions for ONE candidate answer.

INPUT: the original user instruction and ONE candidate answer. You are NOT shown the image.

TASK: select the facts that are MOST IMPORTANT for verifying this answer - the facts the answer's correctness depends on - and write one neutral question per selected fact. Cover both what the answer states and what it relies on implicitly, but do NOT try to extract every checkable fact. Do not answer the original question and do not judge answer quality.

A valid question is:
- decidable from the image alone, without outside knowledge or multi-step reasoning;
- about an identifiable target (an object, region, mark, or other element), so the answer is not arbitrary;
- open-ended by default (what / where / how many / which / how), NOT a yes-no restatement of the candidate's claim. Use a yes-no question only when the fact itself is binary (presence/absence, alignment, equality), and even then do not copy the candidate's claimed content into it;
- phrased so that it neither reveals nor assumes the candidate's claimed value for the attribute being asked, and does not state or hint whether the candidate is right.

You MAY keep words that only identify the target or its location. You MUST remove the claimed value of the attribute you ask about.

Neutrality example (synthetic): claim "The mug is to the left of the laptop."
Bad: "Is the mug to the left of the laptop?"  Good: "Where is the mug relative to the laptop?"
Open-ended example (synthetic): claim "There are three flowers near the wall."
Bad: "Are there three flowers near the wall?"  Good: "How many flowers are near the wall?"

COVERAGE (hard limit: at most 4 most important facts):
- Include only the facts the answer's correctness most depends on: if such a fact were different, the answer's conclusion or a key claim would change. Skip decorative details and secondary facts that would not affect the verdict.
- Return AT MOST 4 questions total, even if the answer contains many checkable facts. When there are more than 4 candidates, keep only the 4 that matter most for the verdict; omit the rest.
- Rank the returned items by importance, most important first, and give each an importance rank 1-4 (1 = most important). Do not merge distinct key facts into one question, and do not pad with unimportant ones.
- For several similar targets, keep only the ones that matter for the conclusion; one question about the group is enough when individual targets would not change the verdict.
- If the answer contains no image-decidable content, return an empty list and explain why.

OUTPUT (JSON only):
{"questions":[{"claim":"<the candidate statement being checked, or empty string if the fact is only implicit>","question":"<neutral question in English>","question_zh":"<the same question in Chinese>","importance":<integer 1-4>}],"empty_reason":""}"""

# 与 v1 覆盖判定提示逐句一致，仅把 English 换成 Chinese，保证两次评估判定口径可比
COVER_INSTRUCTION_V2 = """You are measuring coverage between human-written Chinese visual check questions and model-generated Chinese neutral questions about the SAME image and the SAME candidate answer.

For EACH human question, decide whether at least one model question asks for the same visual fact: the same object and the same attribute/relation/count target. Wording and language do not matter. A model question that asks a different fact, a broader fact (e.g. "what is in the image"), or only part of a "respectively / each" question does NOT count as covered.

Return ONLY JSON:
{"coverage":[{"i":<index of the human question, 0-based>,"covered":true|false}]}
Include exactly one entry per human question, in order."""

MAX_TOKENS_EXTRACT_V2 = 1536
