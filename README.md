# Reasoning Across Languages

### Activation agreement and the limits of language heuristics in multilingual mathematical reasoning

[Project page](https://junjienian.github.io/research/multilingual-neuron-analysis.html) · [Paper](paper/main.pdf) · [中文](README.zh-CN.md) · [Methodology](docs/methodology.md) · [Detailed findings](docs/findings.md)

This repository asks a simple question: when the same mathematics problem is solved in many languages, can internal activation structure help identify the stronger reasoning trajectory without seeing the answer?

The study analyzes **2,250 PolyMath-Top trajectories**—125 problems expressed in 18 languages—and evaluates activation-based selection through the Neuron Agreement Decoding (NAD) framework. The result is not a claim that one language is intrinsically better. It is a study of what remains stable, what changes, and which selection rules survive when language varies.

## Study at a glance

| Item | Scope |
|---|---:|
| Problems | 125 |
| Languages per problem | 18 |
| Total trajectories | 2,250 |
| Built-in NAD selectors | 8 |
| Language-aware selectors | 5 |
| Primary selection unit | one trajectory per problem |
| Selection signal | sparse neuron activation agreement |

The 18 languages are Arabic, Bengali, Chinese, English, French, German, Indonesian, Italian, Japanese, Korean, Malay, Portuguese, Russian, Spanish, Swahili, Telugu, Thai, and Vietnamese.

## Finding 1 — language changes outcomes, but does not yield a reliable shortcut

Observed accuracy ranges from **11.2% in Swahili** to **22.4% in Korean and Russian**. English reaches **16.8%**, below several non-English languages in this run. These are model-and-run-specific measurements, not language rankings.

The wider lesson is that “always choose English” or “always choose the historically strongest language” is not a dependable trajectory-selection strategy. Performance varies enough to matter, but the best language also varies by problem.

## Finding 2 — activation consensus is the strongest observed selector

Each selector chooses one of the 18 trajectories for every problem without using its correctness label at selection time.

| Selector | Selected correctly | Accuracy |
|---|---:|---:|
| **ConsensusMin** | **32 / 125** | **25.6%** |
| Medoid | 31 / 125 | 24.8% |
| Language Diversity | 31 / 125 | 24.8% |
| Hybrid Multilingual | 30 / 125 | 24.0% |
| High-Accuracy Language | 29 / 125 | 23.2% |
| Fixed-first baseline | 26 / 125 | 20.8% |
| Cross-Language Consistency | 20 / 125 | 16.0% |
| Low-Entropy Preference | 17 / 125 | 13.6% |

ConsensusMin improves by **4.8 percentage points** over the fixed-first baseline and by **3.2 points** over the best single-language accuracy. On only 125 problems, these gaps should be treated as exploratory effect sizes rather than definitive evidence of superiority.

## Finding 3 — “more consistent” and “more monolingual” are not the same as “more correct”

Two intuitively attractive heuristics fail in this sample:

- Cross-language consistency reaches only 16.0%. Different trajectories can agree around the same mistake.
- A low-entropy preference reaches 13.6%. Restricting the model to the most monolingual-looking trace discards useful mixed-language reasoning.

Auxiliary analyses show an inverted-U pattern: completed trajectories with moderate script/language mixing outperform both low- and high-mixing groups in two evaluation runs. Because the detector is character- and script-based, especially for Latin-script languages, this result is presented as a diagnostic association—not a causal claim that code-switching improves reasoning.

## Finding 4 — most activation structure is shared, while small differences remain useful

The activation diagnostics show substantial cross-language overlap alongside language-specific variation in activation count, density, and clustering. This supports a restrained interpretation:

> Multilingual trajectories largely reuse a common reasoning substrate, but their deviations from that substrate can still change which trajectory is most representative.

The project originally described a top-500 “quality neuron” set as nearly universal. The revised paper treats that result as exploratory because the compact per-neuron output needed to audit the exact percentage is not included in the public repository.

![Multilingual activation diagnostics](paper/figures/activation_overview.png)

## Method

For problem \(p\), the 18 candidate trajectories produce sparse activated-neuron sets \(K_1,\ldots,K_{18}\). Pairwise distance is Jaccard distance:

\[
d(i,j)=1-\frac{|K_i\cap K_j|}{|K_i\cup K_j|}.
\]

The selectors then rank candidates using activation count, medoid centrality, local neighborhoods, density clusters, or consensus combinations. Language-aware variants test whether historical language accuracy, script diversity, entropy, or cross-language consistency adds useful signal.

The main comparison is deliberately label-free at selection time. Correctness labels are used only afterward to evaluate which chosen trajectory solved the problem.

## Interpretive boundaries

- This is one model family and one 125-problem slice of PolyMath-Top.
- The sample is too small for fine-grained claims about individual languages.
- Language-aware selectors were designed after inspecting the same research setting; they require external validation.
- Character-level language detection cannot reliably separate English from other Latin-script languages.
- Activation agreement can select a central mistake; it is not a semantic verifier.
- Some auxiliary findings are preserved as hypotheses because the underlying large caches cannot be distributed through Git.

## Reproducibility map

```text
scripts/01_language_accuracy.py   language-level accuracy
scripts/02_test_selectors.py      eight NAD selectors
scripts/03_test_novel_selectors.py
                                 five language-aware selectors
scripts/05_codeswitch_analysis.py code-switch diagnostics
scripts/07_codeswitch_entropy.py  language-mixing entropy
scripts/11_neuron_activation.py   activation overlap and clustering
scripts/13_quality_neurons.py     exploratory quality-neuron analysis
paper/main.tex                    standalone English preprint
paper/main.pdf                    compiled paper
```

### Setup

```bash
pip install -e .
cp config.yaml.example config.yaml
```

Set the activation-cache and evaluation-file paths in `config.yaml`, then run:

```bash
python scripts/01_language_accuracy.py
python scripts/02_test_selectors.py
python scripts/03_test_novel_selectors.py
```

Scripts that use NAD require the NAD package or a configured `nad_next_path`. The raw activation caches are not committed because of their size.

### Build the paper

```bash
cd paper
latexmk -pdf main.tex
```

## Responsible use and citation

The language-level numbers in this repository should not be used to rank languages, speakers, or communities. They describe one model configuration under one evaluation protocol.

If you build on this analysis, cite the accompanying preprint and the original NAD and PolyMath papers listed in [paper/references.bib](paper/references.bib).

## License

[MIT](LICENSE)
