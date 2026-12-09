"""Write the 20 fixed test prompts to tests/prompts/NN_name.txt, chat template applied.

Run once from the repo root: python3 tools/make_prompts.py [path/to/llama.cpp]
The output files are committed; this script only documents how they were made.

Template (Qwen4 chat template, no tools, one user turn):
  <|im_start|>system\nReasoning effort is set to EFFORT.<|im_end|>\n
  <|im_start|>user\nMSG<|im_end|>\n<|im_start|>assistant\n<think>[</think> if effort == off]
"""
import os
import sys

LLAMA = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/llama.cpp")
OUT = "tests/prompts"


def chat(msg, effort="off"):
    s = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
    s += f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n<think>"
    if effort == "off":
        s += "</think>"
    return s


doc = open(os.path.join(LLAMA, "docs/build.md"), encoding="utf-8").read()[:10000]
words = ("apple banana cherry delta echo foxtrot golf hotel india juliet kilo lima mike "
         "november oscar papa quebec romeo sierra tango").split()
repetitive = "\n".join(f"{i}. {words[i % len(words)]} is item number {i} in the list." for i in range(1, 121))
code = '''def merge(a, b):
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    return out + a[i:] + b[j:]
'''

PROMPTS = [
    ("01_hello", chat("Hello! Who are you?")),
    ("02_capital", chat("What is the capital of Australia? Answer in one sentence.")),
    ("03_math", chat("What is 84 * 3 / 2? Show the steps briefly.")),
    ("04_explain", chat("Explain quantum computing in simple terms, in about five sentences.")),
    ("05_list", chat("List the planets of the solar system in order from the Sun.")),
    ("06_code_write", chat("Write a C function that reverses a singly linked list in place.")),
    ("07_code_review", chat("Find the bug in this Python function, if any, and explain it:\n\n```python\n"
                            + code.replace("out + a[i:] + b[j:]", "out + a[i:]") + "```")),
    ("08_code_explain", chat("Explain what this function does and its time complexity:\n\n```python\n" + code + "```")),
    ("09_chinese", chat("请用三句话介绍一下长城的历史。")),
    ("10_french", chat("Écris un court poème sur la mer en quatre vers.")),
    ("11_japanese", chat("日本の四季について簡単に説明してください。")),
    ("12_german", chat("Was ist der Unterschied zwischen einem Prozess und einem Thread? Antworte kurz.")),
    ("13_russian", chat("Назови три самых длинных реки в мире.")),
    ("14_arabic", chat("ما هي فوائد شرب الماء؟ أجب باختصار.")),
    ("15_document", chat("Here is a document:\n\n" + doc + "\n\nSummarize the main build options it describes, as a short bullet list.")),
    ("16_repetitive", chat("Here is a list:\n\n" + repetitive + "\n\nContinue the list from item 121 to item 140 in exactly the same format.")),
    ("17_json", chat('Return a JSON object with keys "name", "age" and "city" for a fictional person. Output only the JSON.')),
    ("18_story", chat("Write the opening paragraph of a short story about a lighthouse keeper.")),
    ("19_thinking", chat("A train leaves at 9:40 and arrives at 13:15. How long is the journey?", effort="low")),
    ("20_raw_text", "The quick brown fox jumps over the lazy dog. The quick brown fox"),
]

os.makedirs(OUT, exist_ok=True)
for name, text in PROMPTS:
    with open(os.path.join(OUT, name + ".txt"), "w", encoding="utf-8") as f:
        f.write(text)
print(f"wrote {len(PROMPTS)} prompts to {OUT}")
