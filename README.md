# CS-2883R

Harvard 2026FA COMPSCI 2883R: Advanced Topics in Computer Vision.

**Wednesday 3:45pm - 5:45pm, SEC LL2.229** | Instructor: Qianqian Wang (<qwang@seas.harvard.edu>),
office hours Wed 5:45-6:45pm, SEC 1.412

| | |
| --- | --- |
| Canvas | <https://canvas.harvard.edu/courses/176874> |
| Syllabus | [`doc/syllabus.md`](doc/syllabus.md) |
| Quiz 3 drill | [`doc/quiz3_practice.html`](doc/quiz3_practice.html), shared by a classmate; open in a browser |
| Quiz 4 drill | [`doc/quiz4_practice.html`](doc/quiz4_practice.html), same format, for the Vision-Based Robotics unit (DreamZero, EyeRobot 2.0, PointWorld, RAX); quiz at the end of class on 18 Nov; open in a browser |
| Roles + upload rules | [`doc/guidelines.md`](doc/guidelines.md) |
| Sign-up / role sheet | _TODO: paste the Google Sheets link_ |
| Shared upload folder | <https://drive.google.com/drive/folders/1i9ubGc51_2Kosz_I2ZViswT9NLtF8H1O> |
| Drive, parent folder | <https://drive.google.com/drive/folders/15xFenBiIb0AkdeYh3VyEMV3GCh0v5vQ9> |
| RayZer interrogator deck | [`2026-09-16_rayzer/interrogator.html`](2026-09-16_rayzer/interrogator.html) |
| Readings | [`doc/readings.md`](doc/readings.md), arXiv links |

Grading: presentation 30% / participation 30% / quizzes 10% / final project 30%.

## Final project

Proposal (final, handed in): [`2026-10-30_PRO/main.pdf`](2026-10-30_PRO/main.pdf). The folder is a
read-only copy of the final Overleaf version, which Ciro maintains; it is not edited here.
Proposal due October 30 at 11:59 p.m.; presentation December 2;
final report due December 4 at 11:59 p.m. (2026, Eastern time).

The project's code and paper live in private repositories outside this public course repo.

## My assignments

| Date | Paper | My role | Status |
| --- | --- | --- | --- |
| **Wed 2026-09-16** | [RayZer](https://arxiv.org/abs/2505.00702) (arXiv 2505.00702) | 🤖 **AI Interrogator** | done, [`2026-09-16_rayzer/`](2026-09-16_rayzer/) |
| **Wed 2026-10-14** | [MeanFlow](https://arxiv.org/abs/2505.13447) (arXiv 2505.13447) | 👾 **Hacker** | prep in [`2026-10-14_meanflow/`](2026-10-14_meanflow/) |
| **Wed 2026-11-18** | [PointWorld](https://arxiv.org/abs/2601.03782) (arXiv 2601.03782) | 🧑‍🏫 **Presenter**, with Vivian Hui | deck in [`2026-11-18_PRE/`](2026-11-18_PRE/); switched from LAPA on 10 Nov |

### Wed 18 Nov, 3:45pm: PointWorld Presenter, with Vivian Hui

Qianqian asked us on 10 Nov to present
[PointWorld](https://point-world.github.io) (Huang et al., CVPR 2026) instead of LAPA, and Vivian
agreed. Same format: a shared 15-minute talk, then we lead the discussion and call on the roles.
The paper is [arXiv 2601.03782](https://arxiv.org/abs/2601.03782).

Slides `main.tex`: 33 main slides plus 9 backups, built on the authors' own figures and tables,
with every number checked against the paper. Vivian presents sections 1 to 3 (slides 1 to 23,
about 8 minutes) and Juntang sections 4 to 6 (slides 24 to 33, about 7:45). Each of
Juntang's slides links to its backups from the footer, and each backup links back. Spoken as the
first author, per the guidelines; our critique sits in the Discussion questions and the "Our
reading" backup, for the reviewer and red-team roles.
Build inside the folder with `latexmk -pdf main.tex`.

The folder is a submodule of the private Overleaf-synced repo
[qqgjyx/overleaf_CS-2883R-pre](https://github.com/qqgjyx/overleaf_CS-2883R-pre), which is the
source of truth: edit in Overleaf, or push there. Clone with `--recurse-submodules`; after edits
run `git submodule update --remote 2026-11-18_PRE` and commit the bump. The finished LAPA deck
is the tag `lapa-final` in that repo (paper:
[arXiv 2410.11758](https://arxiv.org/abs/2410.11758)).

- [x] Read PointWorld, numbers checked against the PDF
- [x] Slides: the authors' own figures and tables, a timing budget per frame
- [x] Split the talk: Vivian sections 1 to 3 (about 8 min), Juntang 4 to 6 (about 7:45)
- [x] Make the slides ours: Vivian rebuilt her half; Juntang's restyled to match and audited
- [ ] Roles and call order from the Ed post, out about a week and a half before class
- [x] Rehearse the 15 minutes together; time to spare, so "Why gripper points" went back in
- [ ] Upload `Presenter` to the shared Drive folder before 3:45pm

### Wed 14 Oct, 3:45pm: MeanFlow Hacker

Takeaway: learn the average, not the instant. Slides `main.tex` / `main.pdf`, Colab-ready
`meanflow.ipynb` (retrains live during the talk). Colab:
<https://colab.research.google.com/github/qqgjyx/CS-2883R/blob/main/2026-10-14_meanflow/meanflow.ipynb>

- [x] Paper read, numbers checked against the PDF
- [x] Slides and notebook; experiments on the RTX 5080
- [x] Colab T4 dry run: 125 s of training (toys 25 + 19 s, MNIST 81 s), about 3 min with setup
- [ ] Post the Slack message to Leslie Gu and Zihan Su
- [ ] Rehearse 5 min
- [ ] Upload `MeanFlow-Hacker/` to the shared Drive folder before 3:45pm

Joseph Firmansyah is the Hacker for the other paper (JiT); this role is solo.

### Wed 16 Sep, 3:45pm — upload before class

Done:

- [x] Read the paper. Fact sheet: [`NOTES.md`](2026-09-16_rayzer/NOTES.md)
- [x] Ran the interrogation: 15 probes, 2 models, 27 answers, plus the preamble A/B rerun on both
- [x] Verified every claim against the PDF; transcripts, prompts and event logs archived
- [x] **Uploaded** `AI Interrogator/` to the shared Drive folder
- [x] **Messaged Joseph Firmansyah** about the split. Text kept below for reference.
- [x] Deliverable built: [`AI Interrogator/`](2026-09-16_rayzer/AI%20Interrogator/), 13-page PDF with every prompt, drop in as-is

Left:

- [ ] Quiz risk: quizzes come before a paper's discussion or at the start of the next class, so
      RayZer is fair game **Wed 16 Sep and Wed 23 Sep**. `NOTES.md` is the cram sheet.

**Message to Joseph:**

> Hi Joseph, we're both AI Interrogator for RayZer tomorrow. The shared folder takes one item per
> role, so I'll upload a folder called "AI Interrogator" with my file named
> "AI Interrogator - Juntang Wang.pdf". If you drop yours in the same folder with your name on it,
> nothing collides. For the 5 minutes, I'm planning about 2.5 on one exchange (a false number I
> planted; both models explained it) plus my assessment. Happy to go first or second. I used
> GPT-5.6 and Claude Opus 5, closed-book then open-book, so if you took different models or angles
> that's the natural split. Juntang

**Run of show, 2.5 minutes** (5 if solo: add C1 and B1):

1. Strip, 15 s: fifteen questions, two models, five findings, two fabrications.
2. H1, 60 s: the planted number. Asked to produce, refused; derive, right; handed a false one, explained it.
3. B4 put-back, 45 s: it defended on the gauge argument and corrected my rebuttal. Holds against prestige, moves on evidence.
4. Assessment, 30 s: the four lines.

### Later, no dates known yet

- **Quizzes** — three to four across the semester, unannounced.
- **Final project** — coding project, in-class presentation, written report. The last class is
  reserved for presentations. See the final-project dates above.
- **Presenter**: 18 Nov, PointWorld (switched from LAPA), with Vivian Hui. See above.

## Repo layout

```
doc/                      course documents
  syllabus.md             ported from the .docx (archived next to it)
  guidelines.md           role definitions, timing, upload rules
2026-09-16_rayzer/        per-session prep, dated
  NOTES.md                fact sheet: method, every table, external facts
  interrogation/
    PROTOCOL.md           the probe battery + answer keys
    transcripts/          verbatim LLM responses, raw Codex event logs
  interrogator.html       the deliverable, published as an Artifact
  AI Interrogator/        the upload folder: PDF, HTML, README, prompts/, transcripts/, logs/
2026-10-14_meanflow/
  main.tex, refs.bib      the slides (Beamer, moloch); build with latexmk -pdf
  meanflow.ipynb          the whole demo; caches weights/ and figs/
  meanflow.py, models/    adapted from haidog-yaqub/MeanFlow (LICENSE-haidog)
  MeanFlow-Hacker/        the upload folder
2026-10-30_PRO/         copy of the final proposal from Ciro's Overleaf; not edited here
  main.tex, ref.bib      the proposal (ACM); build with latexmk -pdf
  main.pdf               the compiled two-page proposal
  01_sampling_hypothesis.tex, math_commands.tex   TikZ figure, notation
2026-11-18_PRE/         submodule: qqgjyx/overleaf_CS-2883R-pre (private), synced with Overleaf
  main.tex, refs.bib     the slides (Beamer, moloch); build with latexmk -pdf
  figs/                  the authors' figures from the arXiv source, named by figure number
2026-12-02_PRE/         JointQT talk draft (Beamer moloch); not presented, the team used the deck below
  main.tex, main.pdf     the slides; main_upload.pdf has no overlays and no backups
  figs/, refs.bib, math_commands.tex   copied from the project paper
2026-12-04_REPORT/      final report and the deck presented on 2 Dec, copied from Ciro's Overleaf and Google Slides
  main.tex, refs.bib, fig/   the report source (ACM); build with latexmk -pdf
  main.pdf               the submitted report
  slides.pdf             the presented deck, exported from Google Slides
```

The deck is **one HTML file** published as an Artifact and updated in place at the same URL.
Present from it. The PDF in the upload folder is printed from it with the appendix open, and
`Cmd-P` does the same. Upload the folder rather than the Artifact link: artifacts are private by
default, and the course guidelines warn about link-sharing permissions.
