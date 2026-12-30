# Yaqin (يقين, "certainty")

A small model that says **what a caller means in Moroccan Darija, and how sure it is**. Made for a bank's phone assistant that calls about a strange
payment and asks again when it isn't sure, instead of guessing.

**[Try it in your browser](https://huggingface.co/spaces/zbibaka/yaqin)** · [Training data](https://huggingface.co/datasets/zbibaka/yaqin) · [The model](https://huggingface.co/zbibaka/yaqin) · [Website](https://zbibaka--yaqin-web.modal.run/) · [Graphs](#the-graphs) · [Machines used](#machines-used)

It isn't a chatbot. It answers with **one letter** from a list (a reply to the call) or **one small JSON object** (a caller correcting a number).
Fixed rules in code decide what happens: the model never writes a reply, saves a number or releases a payment.

## Results
| | Untrained Qwen3.5-2B | Yaqin |
|---|---|---|
| Replies to the call | 37 of 192 | **167 of 192** |
| Number sentences | 7 of 97 | **88 of 97** |
| "It wasn't me" read as "it was me" (lower is better) | 57 of 66 | 2 of 66 |
| "Somebody told me to pay" read as "nobody" (lower is better) | 0 of 50 | 0 of 50 |

- **One real voice:** the author answered 40 situations freely, in phone-quality sound heard by [Sirocco](https://huggingface.co/AI71ai/Sirocco-ASR-v1): **33 of 40** right.
- **Its % means something:** on the call replies that were not used to set it, it says 89% on average and is right 88% of the time, once the letters' scores are divided by 1.45.
- **Simple comparison:** a program that only counts words, trained on the same rows, gets 134 of 192.

**Read this before you quote them.** The 289 written sentences were made by an AI (Claude). 118 of them chose the version, and mistakes on the others showed what to
add to the training data, so those scores are a little flattering. The real-voice test has one speaker. A plain "nobody told me" was understood only 1 time in 4 there.

## The graphs
All of them come from the real training logs and saved answers. The numbers behind the curves: [`graphs/`](graphs).

### 1. The learning phase
![Loss curves of the 6 trainings: each falls from about 0.5 to under 0.01, with a small step down when the second reading of the rows starts](graphs/1_learning.png)

Pale line: every measure. Dark line: the average around it. Most of the learning happens in the first 200 steps. The small fall at the dashed line is the model meeting rows it has already read once.
Settings: LoRA (rank 32, alpha 64, all linear layers), learning rate 0.0001 falling to 0 (half of that for B), 16 rows per step, loss on the answer only.

### 2. Every training compared
![Right answers of 10 versions, from 37 of 192 call replies untrained to 167 for the published model](graphs/2_versions.png)

- **Training 1** was no better than a program that counts words. The rows were too alike.
- **Training 2** made the biggest jump after that, thanks to more varied sentences. The model size never changed.
- **A, B, C and D** are nearly equal: a few sentences of difference is luck. Their average beats each of them.

### 3. Overfitting: does it learn, or learn by heart?
![Right answers and loss at 13 moments of one training: rows it trains on reach 100%, new rows by the same writer 98.5%, another writer's sentences 83%](graphs/3_overfitting.png)

- **It does learn its rows by heart:** 400 right of 400 at the end.
- **That does not hurt new sentences.** With real overfitting the blue line would fall and its loss would climb. Here it went from 78% to 83% during the second reading, then stayed flat.
- **The big gap is the writer, not the memory.** New rows by the same writer score 98.5%, sentences by another writer 83%. The gap shrinks from 26 points at step 50 to 15 at the end, but never closes.

This was measured afterwards, by doing version A once more with the same settings and testing it on the way. The copy ended at 241 right of 289, the original at 240.

### 4. The step that failed
![GRPO: the reward on practice sentences rises from 0.60 to 0.93, but right answers on new sentences go from 240 to 236 of 289](graphs/4_grpo.png)

GRPO lets the model try 8 answers and rewards the good ones. It got better at its practice sentences and not at new ones, so it isn't in the published model.

### 5. The tests
![Five tests: 99% on sentences by the same writer as the training rows, 90%, 89% and 86% on another writer's sentences, 33 of 40 on a real voice](graphs/5_tests.png)

The easy test says 98% for the first training, while a new writer's sentences say 64 to 79%. If a model is only tested on sentences made like its training data, the score is too good to be true.

### 6. Is its % honest?
![When the published model is above 90% sure it was right 81 times of 81; the first training was too sure of itself](graphs/6_confidence.png)

This is why Yaqin can ask again instead of guessing. The groups are small, so read the direction, not the exact points.

### 7. How Sirocco hears
[Sirocco](https://huggingface.co/AI71ai/Sirocco-ASR-v1) turns the voice into words. Yaqin never hears the sound, it only reads those words.

![A Darija sentence as loudness and as a spectrogram, with the words said and the words heard: one of five is wrong](graphs/7_sirocco_sound.png)
![With more people talking behind, Sirocco writes 25% to 53% of the words differently, and Yaqin's model still understands 82% to 71% of the sentences](graphs/8_sirocco_noise.png)

"Differently" also counts other spellings of the same word: Darija has no fixed spelling. That is part of why Yaqin still understands. The training rows copy some of Sirocco's mistakes on purpose.

## Machines used
| Step | Graphics card | Time |
|---|---|---|
| Writing and translating the training rows (Gemma 4 31B) | NVIDIA H100, up to 3 at once | about 3 hours in all |
| Sirocco listening to public clips, to learn its mistakes | NVIDIA L4 | about 1.5 hours |
| Training 1 | 1 × H100 | 33 min |
| Training 2 | 1 × H200 | 41 min |
| **Versions A, B, C, D** | **4 × H200**, one each, at the same time | 28 to 58 min each, 3.1 hours in all |
| **Blend, then calibration** | **1 × H200** | 3 min, then 8 min |
| GRPO (dropped) | 1 × H200 | 12 min |
| The `questions/` part | 1 × H100 | 25 min |
| Version A once more, for the overfitting graph | 1 × H200 | 52 min |

The published model itself took **3.3 hours of H200**, tests included. No training used more than one card.
**To run it** you need much less: an L4 is enough for the whole phone call with Sirocco, and the compressed file runs in a browser or on a processor. H100 and L4 on Modal, H200 on Hugging Face Jobs.

## Use
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("zbibaka/yaqin")
model = AutoModelForCausalLM.from_pretrained("zbibaka/yaqin", dtype=torch.bfloat16)

system = """You help a bank's phone assistant in Morocco. It calls customers about a strange payment. The customer speaks Darija, and speech recognition wrote down the words, sometimes with mistakes.
Say what the customer means. Answer with one letter only. If you are not sure, answer O."""
user = """Payment: 3500 dirhams, online shop, at night
Question: Is this payment yours?
Customer: لا، ماشي أنا اللي درتها

A: they made this payment themselves
B: they did not make this payment
C: they don't know or don't remember
F: they ask who is calling, or if it is a robot
G: they doubt it is really the bank, or ask for proof
H: they ask which payment, or to repeat
O: none of these, or it can't be understood"""

x = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                            add_generation_prompt=True, return_tensors="pt", return_dict=True)
with torch.inference_mode():
    scores = model(**x, logits_to_keep=1).logits[0, -1].float()
letters = "ABCFGHO"
p = torch.softmax(scores[[tok.encode(l)[0] for l in letters]] / 1.45, 0)  # 1.45: makes the % honest
print({l: round(v, 2) for l, v in zip(letters, p.tolist())})  # B wins
```
Keep the exact wording of the instructions: it was trained on them. All of them (the 3 questions of the call, the number sentences, the rules around the model) are in
[`yaqin_model.py`](yaqin_model.py) and [`yaqin_listen.py`](yaqin_listen.py).

## The code
| | |
|---|---|
| `yaqin_model.py`, `yaqin_listen.py` | what the model reads and may answer, and the checks that make it ask again |
| `yaqin_train.py`, `yaqin_questions_train.py` | the trainings, on Modal or Hugging Face. The steps are at the top of each file |
| `get_data_modal.py`, `translate_modal.py`, `machi_modal.py` | make the training data |
| `yaqin_call.py`, `yaqin_number.py`, `yaqin_web.py`, `index.html` | the scam call, the number challenge and [the website](https://zbibaka--yaqin-web.modal.run/) |
| `yaqin_voice_test.py`, `yaqin_listen_test.py`, `yaqin_questions_test.py` | the tests |
| `model_page/` | builds the published model and draws the graphs |
| `number_fixer.py`, `nesma.py`, `listen_again.py`, `sirocco_modal.py` | shared with [Nesma](https://github.com/zbibaka/nesma), which turns spoken numbers into digits |

```
python yaqin_model.py       # self-check, nothing to install
python yaqin_number.py      # self-check of the number challenge
pip install modal
python yaqin_train.py       # self-check, trains nothing
python yaqin_call.py check  # self-check of the call's rules
```
The test sentences, the recordings and the saved answers are not in this repo. Without them the graphs and the scores can't be made again, and the call needs your own Modal account and voice clips.

## Files on [Hugging Face](https://huggingface.co/zbibaka/yaqin)
| | |
|---|---|
| `model.safetensors` | the model, 16 bits |
| `gguf/yaqin-Q4_K_M.gguf`, 1.3 GB | compressed, for llama.cpp and the browser. 253 of the 289 sentences right, against 255 |
| `gguf/yaqin-Q8_0.gguf`, 2 GB | lighter compression |
| `questions/` | a small extra part (LoRA) that says which of 33 questions the caller asks ("which card?", "is my money gone?"). Right on 72 of 90 new questions, wrong on 9, unsure on 9, inside the full program |

```python
from peft import PeftModel
questions = PeftModel.from_pretrained(model, "zbibaka/yaqin", subfolder="questions")  # its instructions: question_prompts() in yaqin_model.py
```

## How it was made
1. [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) was trained (LoRA) on 31,348 rows of Darija written or translated by AI models. 29,028 of them are [public](https://huggingface.co/datasets/zbibaka/yaqin).
2. Four versions were trained on the same rows, then blended into one.
3. It was calibrated on public Darija phone-company messages, [jev-darija-telecom](https://huggingface.co/datasets/mballouch/jev-darija-telecom). On 500 messages it had not seen, "above 90% sure but wrong" went from 14.4% to 2.2%.


## Limits
- Almost all of its Darija was written by AI and not checked by a Darija speaker. Darija in Latin letters and heavy French mixing are little covered.
- Outside these questions and lists, it knows nothing useful: don't use it as a chat model.
- **Not for a real bank.** It was tried with one real speaker and can be confidently wrong. The rules and checks around it matter as much as the model.

## Licence and credits
**The code in this repo is MIT**, except the Darija number words in `darija_numbers.py`, adapted from DODa (CC BY-NC 4.0). **The model and its data:**

[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): free to use and change with credit, **not for commercial use**. The model it starts from is Apache 2.0. Please keep these credits:
- **[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)** by Qwen, and **[Gemma 4](https://huggingface.co/google/gemma-4-31B-it)** by Google, which wrote most of the data. Both Apache 2.0.
- **[Darija Open Dataset (DODa)](https://github.com/darija-open-dataset/dataset)** by Aissam and Hamza, CC BY-NC 4.0, and its [audio version](https://huggingface.co/datasets/atlasia/DODa-audio-dataset) by AtlasIA.
- **[jev-darija-telecom](https://huggingface.co/datasets/mballouch/jev-darija-telecom)** by mballouch, CC BY 4.0, and **[Banking77](https://huggingface.co/datasets/PolyAI/banking77)** by PolyAI, CC BY 4.0.
- Invented scam and normal phone calls: **BothBosu** ([one](https://huggingface.co/datasets/BothBosu/single-agent-scam-conversations), [two](https://huggingface.co/datasets/BothBosu/multi-agent-scam-conversation)), Apache 2.0, and [phone-scam-detection-synthetic](https://huggingface.co/datasets/shakeleoatmeal/phone-scam-detection-synthetic), MIT. Translated by Gemma.
- **[Sirocco-ASR-v1](https://huggingface.co/AI71ai/Sirocco-ASR-v1)** by ai71, CC BY-NC 4.0: the listening mistakes in the data come from it.

An independent student project, not made or endorsed by any of them.
