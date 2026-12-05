# HyGraQA benchmark description

## Overview

HyGraQA (Hybrid and Granular Question Answering Benchmark for Knowledge Graphs) evaluates question answering that combines semantic retrieval with structured reasoning over a knowledge graph. The benchmark is designed to exercise semantic similarity against text-bearing attributes alongside explicit graph structure, scalar filters, and analytical operations. Its questions cover papers, authors, venues, and keywords, and relationships such as authorship, citation, publication venue, and keyword assignment.

The benchmark defines 94 question templates, organized into four question classes. The templates are instantiated into 2,182 questions using placeholder values such as semantic intents, publication years, and author names. The repository includes natural-language templates, gold decompositions, the placeholder data and generation script, and per-class reference-answer files.

## Question classes

### QC1 — Semantic retrieval with scalar constraints (T1–T16)

Questions retrieve papers or venues based on semantic intent. Paper questions add publication-year restrictions, and may target the paper representation, title, abstract, or titles and abstracts. Some templates express a disjunctive intent.

### QC2 — Structured graph analytics (T17–T48)

Questions ask for graph-based rankings, counts, and groupings. Topics include first authors, paper authorship counts, keywords, venues, collaborators, self-citations, citation counts, and statistics by year. The class emphasizes aggregation and includes a negation-based venue question.

### QC3 — Semantic retrieval combined with graph relations (T49–T74)

Questions first identify semantically relevant papers or venues and connect them to authors, first authors, keywords, or publication venues. Other templates constrain the results to single-author papers. Several variants distinguish paper-level, title-level, and abstract-level semantic matching and include disjunctive intents.

### QC4 — Multi-entity semantic retrieval (T75–T94)

Questions combine semantic constraints across connected entities. Examples include papers and their keywords, papers and papers they cite, papers and their venues, and venues and associated keywords. Variants use the paper as a whole, its title, or its abstract, and some use disjunctive intents.

## Template and instance counts

| Question class | Template range | Number of templates | Number of instantiated questions |
|---|---|---:|---:|
| QC1 | T1–T16 | 16 | 400 |
| QC2 | T17–T48 | 32 | 632 |
| QC3 | T49–T74 | 26 | 650 |
| QC4 | T75–T94 | 20 | 500 |
| **Total** | **T1–T94** | **94** | **2,182** |

## Advanced question-feature statistics

| Question class | Attribute-level granularity | Disjunctive semantics | Aggregation | Negation |
|---|---:|---:|---:|---:|
| QC1 | 62.5% | 43.75% | 0% | 0% |
| QC2 | 0% | 0% | 93.75% | 3.12% |
| QC3 | 61.54% | 40.62% | 30.77% | 0% |
| QC4 | 60% | 45% | 0% | 0% |
| **Total** | **46.01%** | **32.34%** | **31.13%** | **0.78%** |

These percentages describe the distribution of the advanced question features in the supplied benchmark statistics. The overall aggregation and negation values correspond to the combined “Aggregation – Negation” column in the project summary.

## Benchmark artifacts

- `Natural Questions.json` contains the question wording, organized by question class and template ID.
- `Gold Decompositions.json` provides corresponding structured representations, including entities, semantic text and vector fields, scalar filtering conditions, variable mappings, Cypher queries, and attribute-intent mappings.
- `Data_for_Placeholders.py` defines the semantic intents, year values, and author names used to instantiate templates.
- `Acad_Benchmarking.py` generates and executes questions against Neo4j, using Sentence Transformers to embed semantic intents, and stores the returned results.
- `ReferenceAnswers_QC1.json` through `ReferenceAnswers_QC4.json` contain the generated question instances and reference results for their respective classes.

## Interpretation and use

HyGraQA is intended to assess systems that must combine semantic matching with graph querying rather than relying on either capability alone. QC1 and QC3 emphasize semantic relevance at varying attribute granularity; QC2 emphasizes graph analytics; and QC4 emphasizes semantic constraints across linked graph entities. The template IDs provide a common reference across the natural-language questions and gold decompositions.

The generator expects a Neo4j graph compatible with the labels, relationships, properties, and vector fields used in its Cypher queries, along with its configured Python dependencies and template/placeholder data. Configure database access securely before execution; do not publish secrets embedded in local configuration or source files.

For formal citation and data provenance, use the relevant accompanying publication or dataset documentation.
