# Work log: everything that was done, newest first

Written for people, and their AI agents, who want to understand or repeat this work.

- **Goal:** a card issuer's customer-service line gets calls where the customer hands over to an AI bot, sometimes speaking in a clone of the customer's own voice. Can free detectors tell the bot from the person?
- **Short answer:** partly. The best setup is Pellav2 and VeriSpoof-Plus combined. It caught about 86 of 100 cloned clips while wrongly flagging about 1 of 100 real clips, in simulated calls. It caught only about half of the clones from one tool, VoxCPM2.
- **Step-by-step instructions:** [METHODOLOGY.md](METHODOLOGY.md). **Charts and discussion:** [README.md](README.md).

## How to read the numbers

- **AI caught:** share of AI clips the detector called AI. Higher is better.
- **Humans passed:** share of real clips the detector called human. Higher is better. 99% passed means 1 in 100 wrongly flagged.
- **Cut-off:** every detector gives each clip a score, and above the cut-off it says "AI". "Built-in" is the cut-off the model comes with.
- **Separation (AUC):** how often an AI clip scores as more AI-like than a human clip, whatever the cut-off. 1.0 is perfect, 0.5 is a coin flip, below 0.5 is backwards.
- **Counts are clips, not phone calls.** Clips are 6 seconds or shorter, and the same voice is heard in several call conditions.

---

## 5. Correction: people were counted wrongly (7 December 2026)

While writing this log I checked claims published in step 4, and some were wrong.

| What was published | What is true |
|---|---|
| The clone test has 146 different people | It has 146 recordings. The 56 caller recordings are **51 people**. The 90 sentence recordings have no published speaker IDs; voice matching suggests roughly **12–27 people**, which is an estimate. |
| No caller in the clone test was used before | **13 of the 51** were also in set 2 (different calls). |
| No person was both tuned on and graded on | Clips were grouped by recording, so one person could be on both sides. |
| Set 2 has 56 different callers | It has 56 recordings of **49 people**. |
| A test proves the converted older models match the originals | The test only proves the weights are renamed consistently. The evidence against the originals is the published-score check in step 1. |
| The NII models' mismatch with published scores comes from the benchmark's side | **The cause is unknown.** It could be our setup. |
| The rejected models are all no better than a coin flip | Not wav2vec2-XLSR. It separated set 2 fairly well (0.86) but failed on set 1 (0.44), so it is inconsistent. |

**Fix:** the clone test was regraded using published speaker IDs for callers and 12 deliberately coarse voice groups for readers (`scripts/speaker_groups.py`). No detector was re-run; only the grading changed. The conclusions did not change:

| Clones caught, with the cut-off aimed at flagging ≤1% of real clips | Before | After |
|---|---|---|
| Pellav2 alone | 66% | 67% |
| VeriSpoof-Plus alone | 78% | 77% |
| Average of both | 86% | 86% |
| Learned weighting of both | 87% | 85% |

All step 4 numbers below are the corrected ones.

---

## 4. Voice-clone test of the two best models, and combining them (17–18 November 2026)

**Why:** ordinary AI voices are easier than a copy of the caller's own voice.

### Audio created

Each of 146 real recordings was paired with one AI clone of that voice.

| Voice-copying tool | Clones | Who was copied | Where the clone came from |
|---|---|---|---|
| ElevenLabs v3 | 30 | Sentence readers | Downloaded, already made |
| Cartesia sonic | 30 | Sentence readers | Downloaded, already made |
| Qwen3-TTS Base | 30 | Sentence readers | Downloaded, already made |
| Chatterbox | 19 | Call-centre callers | Made here |
| F5-TTS | 19 | Call-centre callers | Made here |
| VoxCPM2 | 18 | Call-centre callers | Made here |

- **Sources:** readers' original recordings are from `google/fleurs`, downloaded clones from `jaeyong2/cartesia-sonic-preview-ztts1-zero-shot`, and callers from `apptek-com/apptek_callcenter_dialogues`, all on Hugging Face. The caller conversations are role-played, not real customer calls.
- **How clones were made here:** 10 seconds from one half of a caller's recording was given to the tool, which then spoke one of 12 customer-service lines. The real test clip came from the other half. Each tool spoke only 4 of the 12 lines.
- **Quality check:** speech recognition heard 93–96% of the expected words on average per tool. The lowest single clip was 64%; the lowest ones inspected were numbers written differently ("$240"). This was a one-off check and its script was not saved.
- **Call conditions:** every real and cloned clip was processed five ways: as recorded; landline (G.711); mobile (AMR-NB, 12.2 kbps); internet call (Opus, 12 kbps); and mobile with background chatter 12 dB below the speaker. That makes 1,460 clips. These are simulations, not real phone networks.

### Problem found and fixed
The 90 "real" recordings supplied with the downloaded clones had been regenerated by an AI clean-up model. They were replaced with the original recordings, matched by sentence and then by sound pattern. A few matches were close calls.

The cleaned-up versions were kept as a side test, using cut-offs tuned on sets 1 and 2:

| Passed as human | Original recordings | AI-cleaned versions |
|---|---|---|
| Pellav2 | 75% | 17% |
| VeriSpoof-Plus | 98% | 56% |
| Average of both | 86% | 26% |

Real callers using AI noise suppression *might* be wrongly flagged for the same reason. No noise-suppression app was tested.

### Results when tuned on similar audio
The cut-off was chosen on four-fifths of the speaker groups and graded on the remaining fifth, five times over. Brackets are 95% ranges.

| Method | Clones caught, aiming to flag ≤5% of real clips | Clones caught, aiming to flag ≤1% |
|---|---|---|
| Pellav2 alone | 84% (79–88) | 67% (61–72) |
| VeriSpoof-Plus alone | 89% (84–92) | 77% (72–81) |
| AI if either says AI | 87% (82–91) | 73% (67–79) |
| AI only if both say AI | 91% (87–95) | 84% (79–88) |
| **Average of their probabilities** | 91% (86–94) | **86% (81–90)** |
| **Learned weighting** (logistic regression on both scores) | **94% (90–96)** | 85% (80–90) |

Real clips actually passed: 95% in the first column, 98–99% in the second. The average and the learned weighting are too close to call at the strict setting.

### Results when switched on without tuning on clones

| Method, built-in cut-off | Clones caught | Humans passed |
|---|---|---|
| Pellav2 alone | 90% | 90% |
| VeriSpoof-Plus alone | 81% | 99% |
| Either says AI | 94% | 89% |
| Both say AI | 74% | 100% |
| **Average** | **90%** | **96%** |
| Learned weighting (weights learned on sets 1 and 2) | 96% | 83% |

A cut-off chosen on sets 1 and 2 to flag ≤5% of people flagged 23% of real clips here with Pellav2. Cut-offs must be set on audio like your own.

### Which AI voices got through
Clones caught, aiming to flag ≤1% of real clips, all five call conditions together:

| Voice-copying tool | Pellav2 | VeriSpoof-Plus | Average | Learned weighting |
|---|---|---|---|---|
| F5-TTS | 88% | 93% | 98% | 96% |
| Chatterbox | 85% | 87% | 95% | 95% |
| ElevenLabs v3 | 83% | 83% | 93% | 92% |
| Cartesia sonic | 59% | 69% | 88% | 85% |
| Qwen3-TTS Base | 65% | 75% | 85% | 83% |
| **VoxCPM2 (hardest)** | **11%** | **54%** | **48%** | **58%** |

### Which call conditions were hardest
Same setting, all tools together:

| Call condition | Pellav2 | VeriSpoof-Plus | Average | Learned weighting |
|---|---|---|---|---|
| As recorded | 91% | 99% | 95% | 99% |
| Internet call | 82% | 77% | 89% | 87% |
| Landline | 39% | 87% | 88% | 92% |
| Mobile | 53% | 67% | 76% | 77% |
| Mobile + chatter | 68% | 53% | 79% | 71% |

**Not used:** the XTTS-v2 cloning tool, because running it means accepting its licence terms on someone's behalf.

---

## 3. Published the work (17–18 November 2026)

- Code, scores, charts and README went to GitHub, first private, then public.
- Audio, cloned voices and model weights are not published. Scripts rebuild them.

---

## 2. Second test set and better cut-offs (17 November 2026)

**Why:** set 1 was small, and a cut-off must be graded on different clips from those used to choose it.

- **Real:** 56 recordings (49 people) from AppTek's role-played customer-service calls, 14 English accents.
- **AI:** 15 clips each from Cartesia sonic, OpenAI gpt-4o-mini-tts, ElevenLabs v3 and Qwen3-TTS. The Cartesia and ElevenLabs clips are voice clones.
- Every clip also got a simulated-landline copy: 232 clips in total, 120 AI and 112 real.

### All 10 models on set 2, built-in cut-offs

| Model | AI caught | Humans passed | Separation |
|---|---|---|---|
| VeriSpoof-Plus | 96% | 96% | 1.00 |
| Pellav2 | 90% | 100% | 0.99 |
| NII XLS-R 2B | 63% | 99% | 0.97 |
| NII MMS 1B | 38% | 99% | 0.96 |
| wav2vec2-XLSR | 38% | 94% | 0.86 |
| ProSDD (ASVspoof5 version) | 4% | 100% | 0.41 |
| W2V2-AASIST | 94% | 11% | 0.37 |
| SONAR | 12% | 67% | 0.35 |
| AASIST | 76% | 6% | 0.26 |
| ProSDD (2019 version) | 2% | 63% | 0.16 |

W2V2-AASIST and AASIST "catch" AI only because they call nearly everything AI.

### By AI voice on set 2: share caught, clean → over simulated landline
Built-in cut-offs, 15 clips per cell, so one clip is 7 points.

| AI voice | Pellav2 | VeriSpoof-Plus | NII XLS-R 2B | NII MMS 1B |
|---|---|---|---|---|
| Cartesia sonic | 100% → 80% | 100% → 100% | 87% → 20% | 27% → 0% |
| OpenAI gpt-4o-mini-tts | 100% → 100% | 100% → 100% | 100% → 87% | 100% → 40% |
| ElevenLabs v3 | 100% → 100% | 100% → 87% | 93% → 67% | 93% → 27% |
| Qwen3-TTS | 100% → 40% | 100% → 80% | 47% → 7% | 20% → 0% |

### Choosing the cut-off on one set and grading on the other
Score is the average of "AI caught" and "humans passed". A coin flip scores 50%.

| Model | Set 2: built-in → tuned on set 1 | Set 1: built-in → tuned on set 2 |
|---|---|---|
| Pellav2 | 95% → 96% | 88% → 92% |
| VeriSpoof-Plus | 96% → 96% | 88% → 88% |
| NII XLS-R 2B | 81% → 93% | 64% → 92% |
| NII MMS 1B | 69% → 88% | 60% → 84% |

Tuning did not rescue the other six: they stayed between 39% and 55%.

---

## 1. First test: find, install and compare the models (17 November 2026)

### Models
Nine were requested. ProSDD has two versions, so 10 were run, on an Apple M3 Pro with 18 GB of memory.

- **Found on:** Hugging Face, GitHub, and Google Drive (ProSDD weights).
- **Older models:** SONAR, W2V2-AASIST and both NII models expect a library called fairseq that was judged impractical to install here. Their weights were loaded into the modern equivalent instead (`vad_bench/w2v2_bridge.py`).
- **VeriSpoof-Plus:** written for NVIDIA cards, so it was adapted to run on a Mac in 32-bit precision.
- **Setup check:** 24 public clips were scored and compared with scores published by the Speech Anti-Spoofing Arena. 1.0 means identical ranking. Six models scored 0.99–1.00. NII XLS-R 2B scored 0.92 and NII MMS 1B 0.83, cause unknown. VeriSpoof-Plus and wav2vec2-XLSR had no published scores to compare with.

### Audio
- **Real:** 40 clips from CallHome, real family phone calls (`BrunoHays/callhome-telephony`).
- **AI:** 20 ElevenLabs v4 clips, 6 ElevenLabs multilingual v2 clips (both downloaded), and 8 Microsoft Edge voices generated here reading phone-agent lines.
- The 34 AI clips also got simulated-landline copies: 108 clips in total.

### All 10 models on set 1, built-in cut-offs

| Model | AI caught | Humans passed | Separation |
|---|---|---|---|
| NII XLS-R 2B | 28% | 100% | 0.98 |
| Pellav2 | 75% | 100% | 0.96 |
| VeriSpoof-Plus | 76% | 100% | 0.94 |
| NII MMS 1B | 21% | 100% | 0.90 |
| ProSDD (ASVspoof5 version) | 1% | 100% | 0.49 |
| wav2vec2-XLSR | 24% | 65% | 0.44 |
| SONAR | 22% | 50% | 0.33 |
| W2V2-AASIST | 81% | 5% | 0.33 |
| AASIST | 75% | 8% | 0.23 |
| ProSDD (2019 version) | 25% | 22% | 0.16 |

### By AI voice on set 1: share caught, clean → over simulated landline

| AI voice | Pellav2 | VeriSpoof-Plus | NII XLS-R 2B | NII MMS 1B |
|---|---|---|---|---|
| ElevenLabs v4 (20 clips) | 95% → 20% | 95% → 25% | 15% → 5% | 0% → 10% |
| ElevenLabs multilingual v2 (6 clips) | 100% → 100% | 100% → 100% | 17% → 0% | 0% → 0% |
| Microsoft Edge (8 clips) | 100% → 100% | 100% → 100% | 88% → 88% | 100% → 50% |

---

## Licences to check before business use

| Model | Licence stated by its publisher |
|---|---|
| Pellav2 | MIT (commercial use allowed) |
| VeriSpoof-Plus, SONAR | CC BY-NC 4.0 (non-commercial) |
| NII XLS-R 2B, NII MMS 1B | CC BY-NC-SA 4.0 (non-commercial) |
| wav2vec2-XLSR | Apache 2.0 |
| AASIST, W2V2-AASIST | MIT |
| ProSDD | None given |

The audio collections and cloning tools have their own licences. CallHome, for example, is non-commercial.

## What this work does not show

- **No real customer calls.** Callers were role-playing, readers were reading, and phone lines were simulated.
- **No live AI bots.** Clones spoke fixed lines, not a live conversation.
- **Few people.** The clone test has 51 callers plus perhaps 12–27 readers, so accent differences can't be judged.
- **Tools weren't compared on equal terms.** Downloaded clones copied readers and locally made clones copied callers, with different scripts.
- **Training data is partly unknown.** Pellav2 and VeriSpoof-Plus may have trained on some of these voices or tools, which would flatter them.
- **Only Pellav2 and VeriSpoof-Plus faced the clone test.** The NII models ranked well earlier but were not run on it.

## Where the evidence is

| File | Contents |
|---|---|
| `results/scores.csv`, `scores_b.csv` | Every model's score on every clip, sets 1 and 2 |
| `results/scores_c.csv`, `scores_c_orig.csv` | Clone-test scores (the second file is the swapped-in original recordings) |
| `results/RESULTS.txt`, `RESULTS_set2_and_cutoffs.txt`, `RESULTS_set3_clones.txt` | Printed result tables |
| `results/parity_check.csv` | Comparison with published scores |
| `data/clips_c/clone_jobs.csv` | Which caller was cloned, by which tool, saying what |
| `data/clips_c/speakers.csv` | Which recordings share a speaker |
