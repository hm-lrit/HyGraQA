# HyGraQA: Hybrid and Granular Question Answering Benchmark for Knowledge Graphs

HyGraQA is a benchmark for evaluating question answering over knowledge graphs when questions combine **semantic similarity** with **structured graph constraints**. It covers both natural-language questions and structured query decompositions, including semantic search over paper, venue, and keyword attributes; scalar filters such as publication year; graph relations such as authorship, citations, venues, and keywords; and aggregate or negation-based questions.

The benchmark is constructed from a knowledge graph derived from the Microsoft Academic Graph (MAG), publicly available at [Zenodo](https://zenodo.org/records/7611544). It uses MAG academic entities and relationships—such as papers, authors, venues, keywords, authorship, citations, and publication venues—to support hybrid semantic and structural question answering.

The benchmark contains **94 question templates** organized into four classes and **2,182 instantiated questions**. Its templates vary in semantic target, attribute granularity, disjunctive intent, graph structure, and analytical operation.

## Evaluation focus and advanced question aspects

HyGraQA is designed to assess whether large language models—and especially GraphRAG systems—can correctly interpret and answer questions that require both **semantic understanding** and **structural reasoning** over a knowledge graph. It includes semantic-only and structure-only questions as well as hybrid questions that combine semantic and structural constraints.

The benchmark varies the questions along several complementary dimensions:

- **One or multiple semantic targets:** A question may require semantic matching against one entity type or combine multiple targets. For example, a system may need to find papers relevant to an intent and also consider whether their venues are relevant to that same intent.
- **Semantic granularity:** The intent may apply to an entity as a whole (for example, “papers that discuss deep learning”) or to a particular attribute of that entity (for example, “papers whose titles discuss deep learning”). The latter requires distinguishing an attribute-level match from an entity-level match.
- **Joint or disjunctive intent:** A joint intent requires satisfying multiple semantic aspects together (for example, “papers discussing deep learning and machine learning”). A disjunctive intent allows alternatives (for example, “venues focusing on IoT or cloud computing”). Correctly interpreting the conjunction or alternative is part of the task.
- **Structural constraints:** Questions may additionally constrain publication years, authorship, citations, keywords, venues, or graph-based aggregates and negation.

The reference answers are expert-produced and distinguish among **semantic-only, structure-only, and hybrid** questions; **joint and disjunctive** semantic intents; and **entity-level and attribute-level** semantic granularity. These distinctions make it possible to evaluate whether a GraphRAG system recognizes the kind of reasoning a question requires, applies the semantic intent to the correct entity or attribute, and combines semantic and structural constraints appropriately.

## Benchmark contents

| File | Description |
|---|---|
| `Natural Questions.json` | Natural-language question templates, grouped by question class and template ID. |
| `Gold Decompositions.json` | Gold structured decompositions for templates, including entity and vector-field specifications, semantic text, scalar filters, variable mappings, Cypher queries, and attribute-intent mappings. |
| `Acad_Benchmarking.py` | Benchmark-generation and answer-execution script. It embeds semantic intents, builds Cypher queries for the selected template, queries Neo4j, and stores ranked results in a reference-answer file. |
| `Data_for_Placeholders.py` | Placeholder values used during instantiation, including semantic intents, publication years, and author names. |
| `ReferenceAnswers_QC1.json` | Instantiated questions and reference answers for QC1. |
| `ReferenceAnswers_QC2.json` | Instantiated questions and reference answers for QC2. |
| `ReferenceAnswers_QC3.json` | Instantiated questions and reference answers for QC3. |
| `ReferenceAnswers_QC4.json` | Instantiated questions and reference answers for QC4. |

## Question classes and template ranges

| Class | Template IDs | Templates | Instantiated questions | Main question patterns |
|---|---:|---:|---:|---|
| QC1 | T1–T16 | 16 | 400 | Semantic retrieval over papers or venues, often combined with publication-year constraints and title/abstract granularity. |
| QC2 | T17–T48 | 32 | 632 | Graph analytics, including rankings and counts for authors, papers, keywords, venues, collaborations, and citations. |
| QC3 | T49–T74 | 26 | 650 | Semantic paper or venue retrieval combined with graph relations such as authorship, keywords, and single-author constraints. |
| QC4 | T75–T94 | 20 | 500 | Multi-entity semantic questions connecting papers, keywords, citations, and venues. |
| **Total** | **T1–T94** | **94** | **2,182** | |

## Advanced-feature distribution

Percentages are reported as provided in the benchmark statistics. “Aggregation – Negation” gives the aggregation and negation percentages, respectively.

| Question class | No. templates | No. instantiated questions | Attribute-level granularity | Disjunctive semantics | Aggregation – Negation |
|---|---:|---:|---:|---:|---:|
| QC1 | 16 | 400 | 62.5% | 43.75% | 0% – 0% |
| QC2 | 32 | 632 | 0% | 0% | 93.75% – 3.12% |
| QC3 | 26 | 650 | 61.54% | 40.62% | 30.77% – 0% |
| QC4 | 20 | 500 | 60% | 45% | 0% – 0% |
| **Total** | **94** | **2,182** | **46.01%** | **32.34%** | **31.13% – 0.78%** |

## How the benchmark is organized

- **QC1 — Semantic retrieval with scalar constraints:** finds papers or venues relevant to an intent, optionally restricting by year or by title, abstract, or both.
- **QC2 — Structured graph analytics:** asks for rankings, counts, collaborations, authorship positions, citations, and venue or keyword statistics, using graph relationships and aggregation.
- **QC3 — Semantic retrieval with graph relations:** uses semantic relevance to identify papers or venues, then asks about connected authors, keywords, first authors, or single-author papers.
- **QC4 — Multi-entity semantic retrieval:** combines relevance across related entities, such as a paper and its keywords, a citing and cited paper, or a paper and its venue.

Template IDs are stable references shared across the natural-question templates and gold decompositions. Instantiated questions fill placeholders such as `{intent}`, `{intent_or}`, `{paperYear}`, and `{authorName}` with values from `Data_for_Placeholders.py`. The reference-answer files associate instantiated questions with their returned results.

## Running the generator

`Acad_Benchmarking.py` is designed to run against a Neo4j database and uses Sentence Transformers to encode semantic queries. Before running it, install the project’s Python dependencies, configure access to the intended Neo4j instance, and ensure the graph contains the labels, relationships, properties, and vector fields used by the queries. The script expects `Acad_Templates.json` and `Data_for_Placeholders.py` to be available in its working environment; review the template filename and paths against the files in your checkout before execution.

**Credential safety:** do not commit database credentials or other secrets. Configure credentials through environment variables or a local, untracked configuration file before running the script.

## Citation and scope

HyGraQA targets hybrid question answering that requires both semantic matching and structured reasoning over a knowledge graph. This repository’s benchmark artifacts describe the question templates, their gold decompositions, placeholder values, and generated reference answers. Consult the accompanying research publication or dataset documentation for formal citation and data-provenance details.
