# Segment-Specific Rewards and Assertion Grounding in Program Repair

**Author:** Rui Zou<br>
**Affiliation:** Harbin Institute of Technology<br>
**Email:** [`25S012045@stu.hit.edu.cn`](mailto:25S012045@stu.hit.edu.cn)<br>
**Repository:** [APR-SFT-GRPO](https://github.com/zouradiant-dev/APR-SFT-GRPO)

[Read the English manuscript (PDF)](APR-GRPO-English.pdf). The LaTeX source and references are included below.

## Build

Use TeX Live with the IEEEtran class and bibliography style, TikZ, booktabs, caption, and hyperref. In Overleaf, select pdfLaTeX and set the main document to paper.tex. For a local build, run the following in the source directory.

~~~sh
pdflatex paper.tex
bibtex paper
pdflatex paper.tex
pdflatex paper.tex
~~~

The finished manuscript is paper.pdf. Edit paper.tex for the abstract, task definition, experimental setup, limitations, and conclusion. The files method.tex and results.tex contain the method and the findings. The bibliography is in refs.bib.

## Evidence and attribution

Section IV-A reports the Qwen2.5-Coder-1.5B-Instruct pilot. The published table gives the paired SFT30 and GRPO8 counts for seeds 46, 47 and 48, the four-candidate comparison, and the interval for the mean joint gain. [Pilot design and results](https://github.com/zouradiant-dev/APR-SFT-GRPO/blob/fa1cdfd287a8cbec86e03a0fdd1c81c08e3094e5/docs/EXPERIMENTS.md)

The methods and evaluation tables use the Qwen3.5 project release. A paired row in the public metrics contains the original and grounded scores for one run and task. To validate the published labels, run the command below from the repository root. [Code and configs](https://github.com/zouradiant-dev/APR-SFT-GRPO/tree/fa1cdfd287a8cbec86e03a0fdd1c81c08e3094e5/experiments/qwen35-p0) · [Public results and field definitions](https://github.com/zouradiant-dev/APR-SFT-GRPO/tree/fa1cdfd287a8cbec86e03a0fdd1c81c08e3094e5/experiments/qwen35-p0/results)

~~~sh
python -B experiments/qwen35-p0/results/summarize.py --check
~~~

The examples MBPP/226 and HumanEval/62 and the counts of grounding operations come from the archived G192 seed-42 responses. Figure 1 describes the project's scoring protocol. Figure 2 and Tables I–III use the project's task-level results.

Hu, Xie, and Zhang supply the test-before-patch setup and the criterion for a discriminative test. The study uses part of their released APR-RL data. [Repair-R1, sections III-B and III-D](https://arxiv.org/html/2507.22853v1) · [APR-RL data source](https://github.com/Tomsawyerhu/APR-RL)

Self-consistent execution grounding (SCEG) is the project's name for revising assertions after a single model response. It uses the candidate patch to supply an expected value and the buggy function to check whether the revised assertion distinguishes the two programs. Section III-C describes the implementation. The reported scores can be recalculated from the published paired labels at the same commit. [Project provenance](https://github.com/zouradiant-dev/APR-SFT-GRPO/blob/fa1cdfd287a8cbec86e03a0fdd1c81c08e3094e5/NOTICE#L18-L20) · [SCEG source](https://github.com/zouradiant-dev/APR-SFT-GRPO/blob/fa1cdfd287a8cbec86e03a0fdd1c81c08e3094e5/experiments/qwen35-p0/ttsv.py#L60-L224) · [Paired labels and field definitions](https://github.com/zouradiant-dev/APR-SFT-GRPO/tree/fa1cdfd287a8cbec86e03a0fdd1c81c08e3094e5/experiments/qwen35-p0/results)

Section II-B cites two testing precedents. Randoop records observed behavior in regression assertions. Fraser and Zeller generate assertions that distinguish a program from a mutant. These publications provide context for the operations used in SCEG. [Pacheco and Ernst, 2007](https://doi.org/10.1145/1297846.1297902) · [Fraser and Zeller, 2010](https://doi.org/10.1145/1831708.1831728)
