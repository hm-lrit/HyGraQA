import json
import math
import copy
import os
import random
import secrets
import time
from copy import deepcopy

#from markdown_it.common.html_re import attribute
from neo4j import GraphDatabase, basic_auth
from scipy.sparse import safely_cast_index_arrays
#from scipy.stats import kendalltau
from sentence_transformers import SentenceTransformer
from sympy.codegen.ast import integer

#from torch.ao.nn.quantized.functional import threshold
#from torch.fx.experimental.unification import variable


#from sklearn.metrics.pairwise import cosine_similarity
LIMIT_K = 20

NEO4J_URI = "neo4j://127.0.0.1:7687"
NEO4J_USER = "neo4j"
NEO4J_PASS = "Mahou_3138"

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=basic_auth(NEO4J_USER, NEO4J_PASS)
)

path_for_local_embedding_model = "../models/all-MiniLM-L6-v2"

if not os.path.exists(path_for_local_embedding_model):
    print("Model not found locally. Downloading...")
    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    embedding_model.save(path_for_local_embedding_model)
    print(f"Model saved to {path_for_local_embedding_model}")
else:
    print("Model already exists locally. Loading...")
    embedding_model = SentenceTransformer(path_for_local_embedding_model)

def getDatafromGraph(tx, query):
    return list(tx.run(query))

def partial_format(s, **kwargs):
    return s.format_map(SafeDict(kwargs))

class SafeDict(dict):
    def __missing__(self, key):
        return "{" + key + "}"






def getAnswers(semantic_intent:str, scalar_intent:str, paper_filtering:str, keyword_filtering:str, venue_filtering:str, author_filtering:str, limit_k:int, question_index:int, paper_title_weight = 0, paper_abstract_weight = 0):
    ################################## QC1 #############################################
    if question_index == 1:
        question = "Which papers published after {paperYear} discuss *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                WITH p,
                    2 * vector.similarity.cosine(p.paper_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 2:
        question = "Which papers published after {paperYear} discuss *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent2) - 1 AS sim_p2
                        WITH p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 3:
        question = "Which papers published between {paperYear1} and {paperYear2} discuss *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent) - 1 AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 4:
        question = "Which papers published between {paperYear1} and {paperYear2}  discuss *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent1, paperIntent2) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent2) - 1 AS sim_p2
                        WITH p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 5:
        question = "Which papers published after {paperYear} discuss *{intent}* on their titles ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 6:
        question = "Which papers published after {paperYear} discuss *{intent_or}* on their titles ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent1) - 1 AS paper_score1,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent2) - 1 AS paper_score2
                        WITH p, paper_score1, paper_score2,
                        CASE
                            WHEN paper_score1 >= paper_score2 THEN paper_score1
                            ELSE paper_score2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 7:
        question = "Which papers published between {paperYear1} and {paperYear2} discuss *{intent}* on their titles ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 8:
        question = "Which papers published between {paperYear1} and {paperYear2}  discuss *{intent_or}* on their titles ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent1, paperIntent2) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent1) - 1 AS paper_score1,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent2) - 1 AS paper_score2
                        WITH p, paper_score1, paper_score2,
                        CASE
                            WHEN paper_score1 >= paper_score2 THEN paper_score1
                            ELSE paper_score2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 9:
        question = "Which papers published after {paperYear} discuss *{intent}* on their abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 10:
        question = "Which papers published after {paperYear} discuss *{intent_or}* on their abstracts ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent1) - 1 AS paper_score1,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent2) - 1 AS paper_score2
                        WITH p, paper_score1, paper_score2,
                        CASE
                            WHEN paper_score1 >= paper_score2 THEN paper_score1
                            ELSE paper_score2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 11:
        question = "Which papers published between {paperYear1} and {paperYear2} discuss *{intent}* on their abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 12:
        question = "Which papers published between {paperYear1} and {paperYear2}  discuss *{intent_or}* on their abstracts ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent1, paperIntent2) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent1) - 1 AS paper_score1,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent2) - 1 AS paper_score2
                        WITH p, paper_score1, paper_score2,
                        CASE
                            WHEN paper_score1 >= paper_score2 THEN paper_score1
                            ELSE paper_score2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 13:
        question = "Which papers published after {paperYear} discuss *{intent}* on their titles or abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS title_score,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS abstract_score
                        WITH p, title_score, abstract_score,
                        CASE
                            WHEN title_score >= abstract_score THEN title_score
                            ELSE abstract_score
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 14:
        question = "Which papers published between {paperYear1} and {paperYear2} discuss *{intent}* on their titles or abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {paperYear1} as paperYear1, {paperYear2} as paperYear2, {embedded_intent} AS paperIntent
                    MATCH (p:Paper) WHERE p.paper_year >= paperYear1 and p.paper_year <= paperYear2
                    CALL (p, paperIntent) {{
                        WITH p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS title_score,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS abstract_score
                        WITH p, title_score, abstract_score,
                        CASE
                            WHEN title_score >= abstract_score THEN title_score
                            ELSE abstract_score
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
                """
        print(cypher_query)
    elif question_index == 15:
        question = "Which venues focus on *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {embedded_intent} AS venueIntent
            MATCH (v:Venue)
            CALL (v, venueIntent) {{
                WITH v,
                    2 * vector.similarity.cosine(v.venue_text_vector, venueIntent) - 1 AS sim_v
                RETURN DISTINCT v.venue_id AS venue_id, sim_v AS venue_score
                ORDER BY venue_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT venue_id, venue_score ORDER BY venue_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 16:
        question = "Which venues focus on *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {embedded_intent1} AS venueIntent1, {embedded_intent2} AS venueIntent2
            MATCH (v:Venue)
            CALL (v, venueIntent1, venueIntent2) {{
                WITH v,
                    2 * vector.similarity.cosine(v.venue_text_vector, venueIntent1) - 1 AS sim_v1,
                    2 * vector.similarity.cosine(v.venue_text_vector, venueIntent2) - 1 AS sim_v2
                WITH v, sim_v1, sim_v2,
                CASE
                    WHEN sim_v1 >= sim_v2 THEN sim_v1
                    ELSE sim_v2
                END AS sim_v
                RETURN DISTINCT v.venue_id AS venue_id, sim_v AS venue_score
                ORDER BY venue_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT venue_id, venue_score ORDER BY venue_score DESC LIMIT {limit_k}
        """
        print(cypher_query)

    ################################## QC2 #############################################

    elif question_index == 17:
        question = "Which authors published the most papers as first author in *{paperYear}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p:Paper)-[r:WRITTEN_BY]->(a:Author)
                WHERE p.paper_year = paperYear AND r.position = 1
                WITH a, COUNT(DISTINCT p) AS paper_count
                RETURN a.author_id AS author_id, paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 18:
        question = "Which papers published in *{paperYear}* has the most authors ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p:Paper)-[:WRITTEN_BY]->(a:Author)
                WHERE p.paper_year = paperYear
                WITH p, COUNT(DISTINCT a) AS authorCount
                RETURN p.paper_id AS paper_id, authorCount
                ORDER BY authorCount DESC LIMIT {limit_k}
            """
    elif question_index == 19:
        question = "Which paper published in *{paperYear}* has the most authors ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p:Paper)-[:WRITTEN_BY]->(a:Author)
                WHERE p.paper_year = paperYear
                WITH p, COUNT(DISTINCT a) AS authorCount
                RETURN p.paper_id AS paper_id, authorCount
                ORDER BY authorCount DESC LIMIT 1
            """
    elif question_index == 20:
        question = "Which keywords were most frequently used in *{paperYear}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p:Paper)-[:HAS_KEYWORD]->(k:Keyword) WHERE p.paper_year = paperYear
                WITH k, COUNT(DISTINCT p) AS paperCount
                RETURN k.keyword_id AS keyword_id, paperCount
                ORDER BY paperCount DESC LIMIT {limit_k}
            """
    elif question_index == 21:
        question = "Which venues published the most papers in *{paperYear}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p:Paper)-[:PUBLISHED_AT]->(v:Venue) WHERE p.paper_year = paperYear
                WITH v, COUNT(DISTINCT p) AS paperCount
                RETURN v.venue_id AS venue_id, paperCount
                ORDER BY paperCount DESC LIMIT {limit_k}
            """
    elif question_index == 22:
        question = "Which venues have no papers published in *{paperYear}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (v:Venue) WHERE NOT EXISTS {{MATCH (p:Paper)-[:PUBLISHED_AT]->(v) WHERE p.paper_year = paperYear}}
                RETURN v.venue_id AS venue_id LIMIT {limit_k}
            """
    elif question_index == 23:
        question = "Which authors published the most cited papers in *{paperYear}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p1:Paper)-[r:WRITTEN_BY]->(a:Author), (p2:Paper)-[:CITES]->(p1)
                WHERE p1.paper_year = paperYear
                WITH a, COUNT(DISTINCT p2) AS paper_count
                RETURN a.author_id AS author_id, paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 24:
        question = "Which are the collaborators of *{authorName}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (a1:Author)<-[:WRITTEN_BY]-(p:Paper)-[:WRITTEN_BY]->(a2:Author)
                WHERE a1.author_id <> a2.author_id AND a1.author_name=authorName
                RETURN Collect(a2.author_id) as Collaborator_IDs
            """
    elif question_index == 25:
        question = "Which are the most recent collaborators of *{authorName}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (a1:Author)<-[:WRITTEN_BY]-(p:Paper)-[:WRITTEN_BY]->(a2:Author)
                WHERE a1.author_id <> a2.author_id AND a1.author_name=authorName
                RETURN a2.author_id as collaborator_id
                ORDER BY p.paper_year DESC LIMIT {limit_k}
            """
    elif question_index == 26:
        question = "Which authors have published the most papers with *{authorName}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (a1:Author)<-[:WRITTEN_BY]-(p:Paper)-[:WRITTEN_BY]->(a2:Author)
                WHERE a1.author_id <> a2.author_id AND a1.author_name=authorName
                RETURN a2.author_id as collaborator_id, count(p) as paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 27:
        question = "What are the most cited papers published by *{authorName}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (p1:Paper)-[r:WRITTEN_BY]->(a:Author), (p2:Paper)-[:CITES]->(p1)
                WHERE a.author_name = authorName
                RETURN p1.paper_id as paper_id, COUNT(DISTINCT p2) AS citation_count
                ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 28:
        question = "How many self-citations have been done by *{authorName}* ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (p1:Paper)-[:WRITTEN_BY]->(a:Author)<-[:WRITTEN_BY]-(p2:Paper), (p1)-[r:CITES]->(p2)
                WHERE a.author_name = authorName and p1.paper_id <> p2.paper_id
                RETURN count(r) as self_citation_count
            """
    elif question_index == 29:
        question = "Which authors have the less self-citations ?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (p1:Paper)-[:WRITTEN_BY]->(a:Author)<-[:WRITTEN_BY]-(p2:Paper), (p1)-[r:CITES]->(p2) WHERE p1.paper_id <> p2.paper_id RETURN a.author_id, count(r) as self_citation_count ORDER BY self_citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 30:
        question = "Which authors have the most self-citations ?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (p1:Paper)-[:WRITTEN_BY]->(a:Author)<-[:WRITTEN_BY]-(p2:Paper), (p1)-[r:CITES]->(p2) WHERE p1.paper_id <> p2.paper_id RETURN a.author_id, count(r) as self_citation_count ORDER BY self_citation_count ASC LIMIT {limit_k}
            """
    elif question_index == 31:
        question = "Which authors have the most self-citations in *{paperYear}*?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p1:Paper)-[:WRITTEN_BY]->(a:Author)<-[:WRITTEN_BY]-(p2:Paper), (p1)-[r:CITES]->(p2) WHERE p1.paper_year = paperYear and p1.paper_id <> p2.paper_id RETURN a.author_id, count(r) as self_citation_count ORDER BY self_citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 32:
        question = "In which years the author *{authorName}* got the maximum of citations ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (p1:Paper)-[:WRITTEN_BY]->(a:Author), (p2:Paper)-[r:CITES]->(p1) WHERE a.author_name=authorName and p1.paper_id <> p2.paper_id
                RETURN p2.paper_year, count(r) as citation_count ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 33:
        question = "In which year the author *{authorName}* got the maximum of citations ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (p1:Paper)-[:WRITTEN_BY]->(a:Author), (p2:Paper)-[r:CITES]->(p1) WHERE a.author_name=authorName and p1.paper_id <> p2.paper_id
                RETURN p2.paper_year, count(r) as citation_count ORDER BY citation_count DESC LIMIT 1
            """
    elif question_index == 34:
        question = "Which papers are the most cited in {paperYear} ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p1:Paper)-[r:CITES]->(p2) WHERE p1.paper_year=paperYear and p1.paper_id <> p2.paper_id RETURN p2.paper_id as paper_id, count(r) as citation_count ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 35:
        question = "Which venues have received the most citations in {paperYear} ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {scalarValue} AS paperYear
                MATCH (p1:Paper)-[r:CITES]->(p2)-[:PUBLISHED_AT]->(v:Venue) WHERE p1.paper_year=paperYear and p1.paper_id <> p2.paper_id
                RETURN v.venue_id as venue_id, count(r) as citation_count
                ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 36:
        question = "Which venues have received the most citations ?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (p1:Paper)-[r:CITES]->(p2)-[:PUBLISHED_AT]->(v:Venue) WHERE p1.paper_id <> p2.paper_id
                RETURN v.venue_id as venue_id, count(r) as citation_count
                ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 37:
        question = "Which venues have received the most citations per year ?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (p1:Paper)-[r:CITES]->(p2)-[:PUBLISHED_AT]->(v:Venue) WHERE p1.paper_id <> p2.paper_id
                RETURN v.venue_id as venue_id, p1.paper_year as paper_year, count(r) as citation_count
                ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 38:
        question = "In which years author *{authorName}* has published the most papers as first-author ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (p:Paper)-[r:WRITTEN_BY]->(a:Author) WHERE a.author_name=authorName and r.position = 1
                RETURN p.paper_year as paper_year, count(r) as paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 39:
        question = "Which authors have published the most papers as first-authors ?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (p:Paper)-[r:WRITTEN_BY]->(a:Author) WHERE r.position = 1
                RETURN a.author_id as author_id, count(r) as paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 40:
        question = "Count the papers authored by {authorName} grouped by authorship position."
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (p:Paper)-[r:WRITTEN_BY]->(a:Author) WHERE a.author_name = authorName
                RETURN r.position as authorship_position, count(p) as paper_count ORDER BY authorship_position ASC
            """
    elif question_index == 41:
        question = "Which keywords are most frequently used by {authorName} ?"
        scalarValue = scalar_intent
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{scalarValue}' AS authorName
                MATCH (k:Keyword)<-[rk:HAS_KEYWORD]-(p:Paper)-[r:WRITTEN_BY]->(a:Author) WHERE a.author_name = authorName
                RETURN k.keyword_id as keyword_id, count(rk) as paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 42:
        question = "Which authors have published the highest number of papers in the same venue, regardless of publication year?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (v:Venue)
                CALL (v){{
                    MATCH (v)<-[pv:PUBLISHED_AT]-(p:Paper)-[:WRITTEN_BY]->(a:Author)
                    RETURN a.author_id as author_id, v.venue_id as venue_id, count(pv) as paper_count
                    ORDER BY paper_count DESC LIMIT {limit_k}
                }}
                RETURN author_id, venue_id, paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 43:
        question = "Which authors have published the highest number of papers in the same venue per year?"
        cypher_query = f"""
                CYPHER runtime=parallel
                MATCH (v:Venue)
                CALL (v){{
                    MATCH (v)<-[pv:PUBLISHED_AT]-(p:Paper)-[:WRITTEN_BY]->(a:Author)
                    RETURN a.author_id as author_id, v.venue_id as venue_id, p.paper_year as paper_year, count(pv) as paper_count
                    ORDER BY paper_count DESC LIMIT {limit_k}
                }}
                RETURN author_id, venue_id, paper_year, paper_count
                ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 44:
        question = "Which keywords are most frequently used by {authorName} after {paperYear} ?"
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear = intent1
        authorName = intent2
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH '{authorName}' AS authorName, {paperYear} AS paperYear
                MATCH (k:Keyword)<-[rk:HAS_KEYWORD]-(p:Paper)-[r:WRITTEN_BY]->(a:Author)
                WHERE a.author_name = authorName and p.paper_year > paperYear
                RETURN k.keyword_id as keyword_id, count(rk) as paper_count ORDER BY paper_count DESC LIMIT {limit_k}
            """
    elif question_index == 45:
        question = "What are the most highly cited papers published between {paperYear1} and {paperYear2} ?"
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {paperYear1} AS paperYear1, {paperYear2} AS paperYear2
                MATCH (p2:Paper)-[r:CITES]->(p1:Paper) WHERE p1.paper_year >= paperYear1 and p1.paper_year <= paperYear2
                RETURN p1.paper_id as paper_id, count(r) as citation_count ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 46:
        question = "Which papers received the most citations between {paperYear1} and {paperYear2} ?"
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {paperYear1} AS paperYear1, {paperYear2} AS paperYear2
                MATCH (p2:Paper)-[r:CITES]->(p1:Paper) WHERE p2.paper_year >= paperYear1 and p2.paper_year <= paperYear2
                RETURN p1.paper_id as paper_id, count(r) as citation_count ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 47:
        question = "Which venues received the most citations between {paperYear1} and {paperYear2} ?"
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {paperYear1} AS paperYear1, {paperYear2} AS paperYear2
                MATCH (p2:Paper)-[r:CITES]->(p1:Paper)-[:PUBLISHED_AT]->(v:Venue) WHERE p2.paper_year >= {paperYear1} and p2.paper_year <= {paperYear2}
                RETURN v.venue_id as venue_id, count(r) as citation_count
                ORDER BY citation_count DESC LIMIT {limit_k}
            """
    elif question_index == 48:
        question = "Which venues published highly cited papers between {paperYear1} and {paperYear2} ?"
        intent1, intent2 = scalar_intent.split(",")[0], scalar_intent.split(",")[1]
        paperYear1 = intent1
        paperYear2 = intent2
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {paperYear1} AS paperYear1, {paperYear2} AS paperYear2
                MATCH (p2:Paper)-[r:CITES]->(p1:Paper)-[:PUBLISHED_AT]->(v:Venue) WHERE p1.paper_year >= {paperYear1} and p1.paper_year <= {paperYear2}
                RETURN v.venue_id as venue_id, count(r) as citation_count
                ORDER BY citation_count DESC LIMIT {limit_k}
            """

    ################################## QC3 #############################################
    elif question_index == 49:
        question = "Which authors published papers after {paperYear} that discuss *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[:WRITTEN_BY]-(p)
                WITH a, p,
                    2 * vector.similarity.cosine(p.paper_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 50:
        question = "Which authors published papers after {paperYear} that discuss *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[:WRITTEN_BY]-(p)
                        WITH a, p,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent2) - 1 AS sim_p2
                        WITH a, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 51:
        question = "Which keywords are associated to papers that were published after {paperYear} and discuss *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                WITH k, p,
                    2 * vector.similarity.cosine(p.paper_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT k.keyword_id as keyword_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT keyword_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 52:
        question = "Which keywords are associated to papers that were published after {paperYear} and discuss *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                        WITH k, p,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent2) - 1 AS sim_p2
                        WITH k, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT k.keyword_id as keyword_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT keyword_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 53:
        question = "Which are first-authors of papers that were published after {paperYear} and discuss *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p) WHERE r.position = 1
                WITH a, p,
                    2 * vector.similarity.cosine(p.paper_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 54:
        question = "Which are first-authors of papers that were published after {paperYear} and discuss *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[r:WRITTEN_BY]-(p) WHERE r.position = 1
                        WITH a, p,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent2) - 1 AS sim_p2
                        WITH a, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 55:
        question = "Which papers published after {paperYear} discuss *{intent}* and have only one author ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p)
                WITH p, count(r) as authorCount,
                    2 * vector.similarity.cosine(p.paper_vector, paperIntent) - 1 AS sim_p
                WHERE authorCount = 1
                RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 56:
        question = "Which papers published after {paperYear} discuss *{intent_or}* and have only one author ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[r:WRITTEN_BY]-(p)
                        WITH p, count(r) as authorCount,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_vector, paperIntent2) - 1 AS sim_p2
                        WHERE authorCount = 1
                        WITH p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 57:
        question = "Which authors published papers after {paperYear} that discuss *{intent}* on their titles ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[:WRITTEN_BY]-(p)
                WITH a, p,
                    2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 58:
        question = "Which authors published papers after {paperYear} that discuss *{intent_or}* on their titles ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[:WRITTEN_BY]-(p)
                        WITH a, p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent2) - 1 AS sim_p2
                        WITH a, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 59:
        question = "Which keywords are associated to papers that were published after {paperYear} and discuss *{intent}* on their titles ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                WITH k, p,
                    2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT k.keyword_id as keyword_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT keyword_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 60:
        question = "Which keywords are associated to papers that were published after {paperYear} and discuss *{intent_or}* on their titles ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                        WITH k, p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent2) - 1 AS sim_p2
                        WITH k, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT k.keyword_id as keyword_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT keyword_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 61:
        question = "Which are first-authors of papers that were published after {paperYear} and discuss *{intent}* on their titles ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p) WHERE r.position = 1
                WITH a, p,
                    2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 62:
        question = "Which are first-authors of papers that were published after {paperYear} and discuss *{intent_or}* on their titles ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[r:WRITTEN_BY]-(p) WHERE r.position = 1
                        WITH a, p,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent2) - 1 AS sim_p2
                        WITH a, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 63:
        question = "Which papers published after {paperYear} discuss *{intent}* on their titles and have only one author ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p)
                WITH p, count(r) as authorCount,
                    2 * vector.similarity.cosine(p.paper_title_vector, paperIntent) - 1 AS sim_p
                WHERE authorCount = 1
                RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 64:
        question = "Which papers published after {paperYear} discuss *{intent_or}* on their titles and have only one author ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[r:WRITTEN_BY]-(p)
                        WITH p, count(r) as authorCount,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_title_vector, paperIntent2) - 1 AS sim_p2
                        WHERE authorCount = 1
                        WITH p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 65:
        question = "Which authors published papers after {paperYear} that discuss *{intent}* on their abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[:WRITTEN_BY]-(p)
                WITH a, p,
                    2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 66:
        question = "Which authors published papers after {paperYear} that discuss *{intent_or}* on their abstracts ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[:WRITTEN_BY]-(p)
                        WITH a, p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent2) - 1 AS sim_p2
                        WITH a, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 67:
        question = "Which keywords are associated to papers that were published after {paperYear} and discuss *{intent}* on their abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                WITH k, p,
                    2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT k.keyword_id as keyword_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT keyword_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 68:
        question = "Which keywords are associated to papers that were published after {paperYear} and discuss *{intent_or}* on their abstracts ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                        WITH k, p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent2) - 1 AS sim_p2
                        WITH k, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT k.keyword_id as keyword_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT keyword_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 69:
        question = "Which are first-authors of papers that were published after {paperYear} and discuss *{intent}* on their abstracts ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p) WHERE r.position = 1
                WITH a, p,
                    2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS sim_p
                RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 70:
        question = "Which are first-authors of papers that were published after {paperYear} and discuss *{intent_or}* on their abstracts ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[r:WRITTEN_BY]-(p) WHERE r.position = 1
                        WITH a, p,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent2) - 1 AS sim_p2
                        WITH a, p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT a.author_id as author_id, p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT author_id, paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 71:
        question = "Which papers published after {paperYear} discuss *{intent}* on their abstracts and have only one author ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {scalar_intent} as paperYear, {embedded_intent} AS paperIntent
            MATCH (p:Paper) WHERE p.paper_year > paperYear
            CALL (p, paperIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p)
                WITH p, count(r) as authorCount,
                    2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent) - 1 AS sim_p
                WHERE authorCount = 1
                RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                ORDER BY paper_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 72:
        question = "Which papers published after {paperYear} discuss *{intent_or}* on their abstracts and have only one author ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                    CYPHER runtime=parallel
                    WITH {scalar_intent} as paperYear, {embedded_intent1} AS paperIntent1,  {embedded_intent2} AS paperIntent2
                    MATCH (p:Paper) WHERE p.paper_year > paperYear
                    CALL (p, paperIntent1, paperIntent2) {{
                        MATCH (a:Author)<-[r:WRITTEN_BY]-(p)
                        WITH p, count(r) as authorCount,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent1) - 1 AS sim_p1,
                            2 * vector.similarity.cosine(p.paper_abstract_vector, paperIntent2) - 1 AS sim_p2
                        WHERE authorCount = 1
                        WITH p, sim_p1, sim_p2,
                        CASE
                            WHEN sim_p1 >= sim_p2 THEN sim_p1
                            ELSE sim_p2
                        END AS sim_p
                        RETURN DISTINCT p.paper_id AS paper_id, sim_p AS paper_score
                        ORDER BY paper_score DESC LIMIT {limit_k}
                    }}
                    RETURN DISTINCT paper_id, paper_score ORDER BY paper_score DESC LIMIT {limit_k}                   
                """
        print(cypher_query)
    elif question_index == 73:
        question = "Which papers with only one author were published on venues focusing on *{intent}* ?"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {embedded_intent} AS venueIntent
            MATCH (v:Venue)
            CALL (v, venueIntent) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p:Paper)-[:PUBLISHED_AT]->(v) WITH p, v, count(r) as authorCount WHERE authorCount = 1 
                WITH p, v,
                    2 * vector.similarity.cosine(v.venue_text_vector, venueIntent) - 1 AS sim_v
                RETURN DISTINCT p.paper_id AS paper_id, v.venue_id as venue_id, sim_v AS venue_score
                ORDER BY venue_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT paper_id, venue_id, venue_score
            ORDER BY venue_score DESC LIMIT {limit_k}
        """
        print(cypher_query)
    elif question_index == 74:
        question = "Which papers with only one author were published on venues focusing on *{intent_or}* ?"
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
            CYPHER runtime=parallel
            WITH {embedded_intent1} AS venueIntent1, {embedded_intent2} AS venueIntent2
            MATCH (v:Venue)
            CALL (v, venueIntent1, venueIntent2) {{
                MATCH (a:Author)<-[r:WRITTEN_BY]-(p:Paper)-[:PUBLISHED_AT]->(v) WITH p, v, count(r) as authorCount WHERE authorCount = 1 
                WITH p, v,
                    2 * vector.similarity.cosine(v.venue_text_vector, venueIntent1) - 1 AS sim_v1,
                    2 * vector.similarity.cosine(v.venue_text_vector, venueIntent2) - 1 AS sim_v2
                WITH p, sim_v1, sim_v2,
                    CASE
                        WHEN sim_v1 >= sim_v2 THEN sim_v1
                        ELSE sim_v2
                    END AS sim_v
                RETURN DISTINCT p.paper_id AS paper_id, v.venue_id as venue_id, sim_v AS venue_score
                ORDER BY venue_score DESC LIMIT {limit_k}
            }}
            RETURN DISTINCT paper_id, venue_id, venue_score
            ORDER BY venue_score DESC LIMIT {limit_k}                  
        """
        print(cypher_query)

    ################################## QC4 #############################################
    paper_where = "" if paper_filtering == "" else f"WHERE {paper_filtering} "
    if question_index == 75:
        question = "Retrieve computer science papers that talk about *{intent}* by their titles and have keywords talking about *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH p, k,
                        2 * vector.similarity.cosine(p.paper_title_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent) - 1 AS sim_k
                    WITH p, k, (sim_p * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_k THEN sim_p ELSE sim_k END AS min_score
                    RETURN p.paper_id AS paper_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
        # print(cypher_query)
    elif question_index == 76:
        question = "Retrieve computer science papers that talk about *{intent}* by their titles and cite papers talking about *{intent}* by their titles too."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        paper_where1, paper_where2 = paper_where.replace("p.", "p1."), paper_where.replace("p.", "p2.")
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p1:Paper) {paper_where1}
                CALL (p1, intent) {{
                    MATCH (p1)-[:CITES]->(p2:Paper) {paper_where2}
                    WITH p1, p2,
                        2 * vector.similarity.cosine(p1.paper_title_vector, intent) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p2.paper_title_vector, intent) - 1 AS sim_p2
                    WITH p1, p2, (sim_p1 * sim_p2)^0.5 AS geo_score,
                    CASE WHEN sim_p1 <= sim_p2 THEN sim_p1 ELSE sim_p2 END AS min_score
                    RETURN p1.paper_id AS paper_id1, p2.paper_id AS paper_id2, min_score, geo_score 
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id1, paper_id2, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 77:
        question = "Retrieve computer science papers that talk about *{intent}* by their abstracts and have keywords talking about *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH p, k,
                        2 * vector.similarity.cosine(p.paper_abstract_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent) - 1 AS sim_k
                    WITH p, k, (sim_p * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_k THEN sim_p ELSE sim_k END AS min_score
                    RETURN p.paper_id AS paper_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 78:
        question = "Retrieve computer science papers that talk about *{intent}* by their abstracts and cite papers talking about *{intent}* by their abstracts too."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        paper_where1, paper_where2 = paper_where.replace("p.", "p1."), paper_where.replace("p.", "p2.")
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p1:Paper) {paper_where1}
                CALL (p1, intent) {{
                    MATCH (p1)-[:CITES]->(p2:Paper) {paper_where2}
                    WITH p1, p2,
                        2 * vector.similarity.cosine(p1.paper_abstract_vector, intent) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p2.paper_abstract_vector, intent) - 1 AS sim_p2
                    WITH p1, p2, (sim_p1 * sim_p2)^0.5 AS geo_score,
                    CASE WHEN sim_p1 <= sim_p2 THEN sim_p1 ELSE sim_p2 END AS min_score
                    RETURN p1.paper_id AS paper_id1, p2.paper_id AS paper_id2, min_score, geo_score 
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id1, paper_id2, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 79:
        question = "Retrieve computer science papers that talk about *{intent}* by their titles and published after 2011 on venues studying *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue)
                    WITH p, v,
                        2 * vector.similarity.cosine(p.paper_title_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent) - 1 AS sim_v
                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 80:
        question = "Retrieve computer science papers that talk about *{intent}* by their abstracts and published after 2011 on venues studying *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue)
                    WITH p, v,
                        2 * vector.similarity.cosine(p.paper_abstract_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent) - 1 AS sim_v
                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 81:
        question = "Retrieve computer science papers that talk about *{intent_or}* by their titles and have keywords talking about *{intent_or}*."
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p:Paper) {paper_where}
                CALL (p, intent1, intent2) {{
                    MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH p, k,
                        2 * vector.similarity.cosine(p.paper_title_vector, intent1) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p.paper_title_vector, intent2) - 1 AS sim_p2,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent1) - 1 AS sim_k1,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent2) - 1 AS sim_k2
                    WITH p, k,
                        CASE WHEN sim_p1 > sim_p2 THEN sim_p1 ELSE sim_p2 END AS sim_p,
                        CASE WHEN sim_k1 > sim_k2 THEN sim_k1 ELSE sim_k2 END AS sim_k
                    WITH p, k, (sim_p * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_k THEN sim_p ELSE sim_k END AS min_score
                    RETURN p.paper_id AS paper_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 82:
        question = "Retrieve computer science papers that talk about *{intent_or}* by their titles and cite papers talking about *{intent_or}* by their titles too."
        paper_where1, paper_where2 = paper_where.replace("p.", "p1."), paper_where.replace("p.", "p2.")
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p1:Paper) {paper_where1}
                CALL (p1, intent1, intent2) {{
                    MATCH (p1)-[:CITES]->(p2:Paper) {paper_where2}
                    WITH p1, p2,
                        2 * vector.similarity.cosine(p1.paper_title_vector, intent1) - 1 AS sim_p11,
                        2 * vector.similarity.cosine(p1.paper_title_vector, intent2) - 1 AS sim_p12,
                        2 * vector.similarity.cosine(p2.paper_title_vector, intent1) - 1 AS sim_p21,
                        2 * vector.similarity.cosine(p2.paper_title_vector, intent2) - 1 AS sim_p22
                    WITH p1, p2,
                        CASE WHEN sim_p11 > sim_p12 THEN sim_p11 ELSE sim_p12 END AS sim_p1,
                        CASE WHEN sim_p21 > sim_p22 THEN sim_p21 ELSE sim_p22 END AS sim_p2
                    WITH p1, p2, (sim_p1 * sim_p2)^0.5 AS geo_score,
                    CASE WHEN sim_p1 <= sim_p2 THEN sim_p1 ELSE sim_p2 END AS min_score
                    RETURN p1.paper_id AS paper_id1, p2.paper_id AS paper_id2, min_score, geo_score 
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id1, paper_id2, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 83:
        question = "Retrieve computer science papers that talk about *{intent_or}* by their abstracts and have keywords talking about *{intent_or}*."
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p:Paper) {paper_where}
                CALL (p, intent1, intent2) {{
                    MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH p, k,
                        2 * vector.similarity.cosine(p.paper_abstract_vector, intent1) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p.paper_abstract_vector, intent2) - 1 AS sim_p2,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent1) - 1 AS sim_k1,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent2) - 1 AS sim_k2
                    WITH p, k,
                        CASE WHEN sim_p1 > sim_p2 THEN sim_p1 ELSE sim_p2 END AS sim_p,
                        CASE WHEN sim_k1 > sim_k2 THEN sim_k1 ELSE sim_k2 END AS sim_k
                    WITH p, k, (sim_p * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_k THEN sim_p ELSE sim_k END AS min_score
                    RETURN p.paper_id AS paper_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 84:
        question = "Retrieve computer science papers that talk about *{intent_or}* by their abstracts and cite papers talking about *{intent_or}* by their abstracts too."
        paper_where1, paper_where2 = paper_where.replace("p.", "p1."), paper_where.replace("p.", "p2.")
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                WITH {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p1:Paper) {paper_where1}
                CALL (p1, intent1, intent2) {{
                    MATCH (p1)-[:CITES]->(p2:Paper) {paper_where2}
                    WITH p1, p2,
                        2 * vector.similarity.cosine(p1.paper_abstract_vector, intent1) - 1 AS sim_p11,
                        2 * vector.similarity.cosine(p1.paper_abstract_vector, intent2) - 1 AS sim_p12,
                        2 * vector.similarity.cosine(p2.paper_abstract_vector, intent1) - 1 AS sim_p21,
                        2 * vector.similarity.cosine(p2.paper_abstract_vector, intent2) - 1 AS sim_p22
                    WITH p1, p2,
                        CASE WHEN sim_p11 > sim_p12 THEN sim_p11 ELSE sim_p12 END AS sim_p1,
                        CASE WHEN sim_p21 > sim_p22 THEN sim_p21 ELSE sim_p22 END AS sim_p2
                    WITH p1, p2, (sim_p1 * sim_p2)^0.5 AS geo_score,
                    CASE WHEN sim_p1 <= sim_p2 THEN sim_p1 ELSE sim_p2 END AS min_score
                    RETURN p1.paper_id AS paper_id1, p2.paper_id AS paper_id2, min_score, geo_score 
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id1, paper_id2, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 85:
        question = "Retrieve computer science papers that talk about *{intent_or}* by their titles and published after 2011 on venues studying *{intent_or}*."
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p:Paper) {paper_where}
                CALL (p, intent1, intent2) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue)
                    WITH p, v,
                        2 * vector.similarity.cosine(p.paper_title_vector, intent1) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p.paper_title_vector, intent2) - 1 AS sim_p2,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent1) - 1 AS sim_v1,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent2) - 1 AS sim_v2
                    WITH p, v,
                        CASE WHEN sim_p1 > sim_p2 THEN sim_p1 ELSE sim_p2 END AS sim_p,
                        CASE WHEN sim_v1 > sim_v2 THEN sim_v1 ELSE sim_v2 END AS sim_v
                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 86:
        question = "Retrieve computer science papers that talk about *{intent_or}* by their abstracts and published after 2011 on venues studying *{intent_or}*."
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p:Paper) {paper_where}
                CALL (p, intent1, intent2) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue)
                    WITH p, v,
                        2 * vector.similarity.cosine(p.paper_abstract_vector, intent1) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p.paper_abstract_vector, intent2) - 1 AS sim_p2,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent1) - 1 AS sim_v1,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent2) - 1 AS sim_v2
                    WITH p, v,
                        CASE WHEN sim_p1 > sim_p2 THEN sim_p1 ELSE sim_p2 END AS sim_p,
                        CASE WHEN sim_v1 > sim_v2 THEN sim_v1 ELSE sim_v2 END AS sim_v
                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 87:
        question = "Retrieve computer science papers that talk about *{intent}* and have keywords talking about *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH p, k,
                        2 * vector.similarity.cosine(p.paper_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent) - 1 AS sim_k
                    WITH p, k, (sim_p * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_k THEN sim_p ELSE sim_k END AS min_score
                    RETURN p.paper_id AS paper_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 88:
        question = "Retrieve computer science papers that talk about *{intent}* and cite papers talking about *{intent}* too."
        paper_where1, paper_where2 = paper_where.replace("p.", "p1."), paper_where.replace("p.", "p2.")
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p1:Paper) {paper_where1}
                CALL (p1, intent) {{
                    MATCH (p1)-[:CITES]->(p2:Paper) {paper_where2}
                    WITH p1, p2,
                        2 * vector.similarity.cosine(p1.paper_vector, intent) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p2.paper_vector, intent) - 1 AS sim_p2
                    WITH p1, p2, (sim_p1 * sim_p2)^0.5 AS geo_score,
                    CASE WHEN sim_p1 <= sim_p2 THEN sim_p1 ELSE sim_p2 END AS min_score
                    RETURN p1.paper_id AS paper_id1, p2.paper_id AS paper_id2, min_score, geo_score 
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id1, paper_id2, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 89:
        question = "Retrieve computer science papers that talk about *{intent}* and published after 2011 on venues studying *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue)
                    WITH p, v,
                        2 * vector.similarity.cosine(p.paper_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent) - 1 AS sim_v
                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 90:
        question = "Retrieve computer science papers that talk about *{intent_or}* and have keywords talking about *{intent_or}*."
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p:Paper) {paper_where}
                CALL (p, intent1, intent2) {{
                    MATCH (p)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH p, k,
                        2 * vector.similarity.cosine(p.paper_vector, intent1) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p.paper_vector, intent2) - 1 AS sim_p2,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent1) - 1 AS sim_k1,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent2) - 1 AS sim_k2
                    WITH p, k,
                        CASE WHEN sim_p1 > sim_p2 THEN sim_p1 ELSE sim_p2 END AS sim_p,
                        CASE WHEN sim_k1 > sim_k2 THEN sim_k1 ELSE sim_k2 END AS sim_k

                    WITH p, k, (sim_p * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_k THEN sim_p ELSE sim_k END AS min_score
                    RETURN p.paper_id AS paper_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 91:
        question = "Retrieve computer science papers that talk about *{intent_or}* and cite papers talking about *{intent_or}* too."
        paper_where1, paper_where2 = paper_where.replace("p.", "p1."), paper_where.replace("p.", "p2.")
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p1:Paper) {paper_where1}
                CALL (p1, intent1, intent2) {{
                    MATCH (p1)-[:CITES]->(p2:Paper) {paper_where2}
                    WITH p1, p2,
                        2 * vector.similarity.cosine(p1.paper_vector, intent1) - 1 AS sim_p11,
                        2 * vector.similarity.cosine(p1.paper_vector, intent2) - 1 AS sim_p12,
                        2 * vector.similarity.cosine(p2.paper_vector, intent1) - 1 AS sim_p21,
                        2 * vector.similarity.cosine(p2.paper_vector, intent2) - 1 AS sim_p22

                    WITH p1, p2,
                    CASE WHEN sim_p11 > sim_p12 THEN sim_p11 ELSE sim_p12 END AS sim_p1,
                    CASE WHEN sim_p21 > sim_p22 THEN sim_p21 ELSE sim_p22 END AS sim_p2

                    WITH p1, p2, (sim_p1 * sim_p2)^0.5 AS geo_score,
                    CASE WHEN sim_p1 <= sim_p2 THEN sim_p1 ELSE sim_p2 END AS min_score
                    RETURN p1.paper_id AS paper_id1, p2.paper_id AS paper_id2, min_score, geo_score 
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id1, paper_id2, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 92:
        question = "Retrieve computer science papers that talk about *{intent_or}* and published after 2011 on venues studying *{intent_or}*."
        intent1, intent2 = semantic_intent.split(" | ")[0], semantic_intent.split(" | ")[1]
        embedded_intent1 = embedding_model.encode_query(intent1, normalize_embeddings=True)
        embedded_intent1 = embedded_intent1.tolist()
        embedded_intent2 = embedding_model.encode_query(intent2, normalize_embeddings=True)
        embedded_intent2 = embedded_intent2.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent1} as intent1, {embedded_intent2} as intent2

                MATCH (p:Paper) {paper_where}
                CALL (p, intent1, intent2) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue)
                    WITH p, v,
                        2 * vector.similarity.cosine(p.paper_vector, intent1) - 1 AS sim_p1,
                        2 * vector.similarity.cosine(p.paper_vector, intent2) - 1 AS sim_p2,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent1) - 1 AS sim_v1,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent2) - 1 AS sim_v2

                    WITH p, v,
                        CASE WHEN sim_p1 > sim_p2 THEN sim_p1 ELSE sim_p2 END AS sim_p,
                        CASE WHEN sim_v1 > sim_v2 THEN sim_v1 ELSE sim_v2 END AS sim_v

                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 93:
        question = "Retrieve computer science venues studying *{intent}* and using keywords about *{intent}*."
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent
                MATCH (v:Venue)
                CALL (v, intent) {{
                    MATCH (v)<-[:PUBLISHED_AT]-(p:Paper)-[:HAS_KEYWORD]->(k:Keyword)
                    WITH v, k, 
                        2 * vector.similarity.cosine(v.venue_text_vector, intent) - 1 AS sim_v,
                        2 * vector.similarity.cosine(k.keyword_text_vector, intent) - 1 AS sim_k
                    WITH v, k, (sim_v * sim_k)^0.5 AS geo_score,
                    CASE WHEN sim_v <= sim_k THEN sim_v ELSE sim_k END AS min_score
                    RETURN DISTINCT v.venue_id AS venue_id, k.keyword_id AS keyword_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN DISTINCT venue_id, keyword_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """
    elif question_index == 94:
        question = "Retrieve computer science papers studying *{intent}* and published at venues talking about *{intent}*"
        embedded_intent = embedding_model.encode_query(semantic_intent, normalize_embeddings=True)
        embedded_intent = embedded_intent.tolist()
        cypher_query = f"""
                CYPHER runtime=parallel
                With {embedded_intent} as intent

                MATCH (p:Paper) {paper_where}
                CALL (p, intent) {{
                    MATCH (p)-[:PUBLISHED_AT]->(v:Venue) 
                    WITH p, v, 
                        2 * vector.similarity.cosine(p.paper_vector, intent) - 1 AS sim_p,
                        2 * vector.similarity.cosine(v.venue_text_vector, intent) - 1 AS sim_v 
                    WITH p, v, (sim_p * sim_v)^0.5 AS geo_score,
                    CASE WHEN sim_p <= sim_v THEN sim_p ELSE sim_v END AS min_score
                    RETURN p.paper_id AS paper_id, v.venue_id AS venue_id, min_score, geo_score
                    ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
                }}

                RETURN paper_id, venue_id, min_score, geo_score ORDER BY min_score DESC, geo_score DESC LIMIT {limit_k}
            """

    with driver.session() as session:
        results = session.execute_read(getDatafromGraph, cypher_query)
        return results


def ExecuteAndStore(question_index:int, limit_k:int, semantic_intent, scalar_intent, new_question:dict, benchmark_file:str, question_class_to_experiment:str, paper_title_weight = 0, paper_abstract_weight = 0):
    if question_index in [79, 80, 85, 86, 89, 92]:
        paper_filtering = "p.paper_field='computer science' and p.paper_abstract <> '' and p.paper_year > 2011 "
    else:
        paper_filtering = "p.paper_field='computer science' and p.paper_abstract <> '' "
    results = getAnswers(semantic_intent, scalar_intent, paper_filtering, "", "", "", limit_k, question_index, paper_title_weight, paper_abstract_weight)
    final_results = results[:limit_k]

    answers = {}
    i = 1
    for result in final_results:
        r = {}
        for k in result.keys():
            r[k] = result[k]
        answers[i] = r
        i += 1

    new_question["answers"] = answers

    with open(benchmark_file, "r") as file:
        try:
            existing_questions = json.load(file)
        except json.JSONDecodeError:
            existing_questions = {}
    question_id = f"{question_class_to_experiment}_T{question_index}_{secrets.token_hex(8)}"
    existing_questions[question_id] = new_question
    with open(benchmark_file, "w") as file:
        json.dump(existing_questions, file, indent=4)









# -------------------------------
# MAIN PART
# -------------------------------
VECTOR_FIELDS_WEIGHTS = {}
VECTOR_FIELDS_WEIGHTS["Paper"] = {"paper_title_vector":0.5, "paper_abstract_vector":0.5}


with open("Acad_Templates.json", "r") as file:
    question_templates = json.load(file)

from Data_for_Placeholders import *



#intents = intents5
#t = 20
#intents = [*intents1[:t], *intents2[:t], *intents3[:t], *intents4[:t], *intents5[:t]]


LIMIT_K = 20
question_index = 4
intent_index = -1

question_types = [
    #"QC1",
    "QC2",
    #"QC3",
    #"QC4"
    ]

#t = 1
#intents = [*intents2, *intents3]
intents = [*intents1, *intents2, *intents3, *intents4]
intents_or = [*intents1]
max_semantic_intents = 25
max_scalar_intents = 25

for question_class_to_experiment in question_types:
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>\n")
    print(f"Question Class to Experiment: {question_class_to_experiment}\n")
    print(">>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
    intent_index = -1
    if question_class_to_experiment == "QC1":
        question_index = 1
        question_last_index = 16
        benchmark_file = "HyGraQA_Acad_QC1.json"
        max_intents = max_semantic_intents
    elif question_class_to_experiment == "QC2":
        question_index = 17
        question_last_index = 48
        benchmark_file = "HyGraQA_Acad_QC2.json"
        max_intents = max_scalar_intents
    elif question_class_to_experiment == "QC3":
        question_index = 49
        question_last_index = 74
        benchmark_file = "HyGraQA_Acad_QC3.json"
        max_intents = max_semantic_intents
    elif question_class_to_experiment == "QC4":
        question_index = 75
        question_last_index = 94
        benchmark_file = "HyGraQA_Acad_QC4.json"
        max_intents = max_semantic_intents

    while question_index <= question_last_index:
        threshold = 0.9
        new_question = {}
        if intent_index < max_intents - 1:
            intent_index += 1
        else:
            question_index += 1
            intent_index = -1
            continue

        question_entities = copy.deepcopy(
            question_templates.get(question_class_to_experiment).get(f"T{question_index}"))

        print(f"Template n°{question_index}: {question_entities["question"]}")
        intent = semantic_intent = scalar_intent = None
        if "{intent}" in question_entities["question"]:
            #print("case of simple intent:")
            #intent = random.choice(intents)
            semantic_intent = random.choice(intents)
            #question_entities["question"] = (question_entities.get("question")).format(intent=semantic_intent)
            question_entities["question"] = partial_format(question_entities.get("question"), intent=semantic_intent)
            qc = question_entities.get("question_components")
            if qc["entities"][0]["semantic text"] != "":
                qc["entities"][0]["semantic text"] = qc["entities"][0]["semantic text"].format(intent=semantic_intent)
            if len(qc["entities"]) >= 2 and qc["entities"][1]["semantic text"] != "":
                qc["entities"][1]["semantic text"] = qc["entities"][1]["semantic text"].format(intent=semantic_intent)
            if len(qc["entities"]) >= 3 and qc["entities"][2]["semantic text"] != "":
                qc["entities"][2]["semantic text"] = qc["entities"][2]["semantic text"].format(intent=semantic_intent)

            for key in question_entities["attribute_intent"].keys():
                if "{intent}" in question_entities["attribute_intent"][key]:
                    question_entities["attribute_intent"][key] = question_entities["attribute_intent"][key].format(intent=semantic_intent)
            #print(f"QC:\n{question_entities}")

        elif "{intent_or}" in question_entities["question"]:
            #print("case of intent disjunction:")
            # intent1, intent2 = "3D vision and virtual reality", "neural network"
            intent1, intent2 = random.sample(intents_or, 2)
            semantic_intent = f"{intent1} | {intent2}"
            print(f"Semantic intent: {semantic_intent}")

            #question_entities["question"] = (question_entities.get("question")).format(intent_or=semantic_intent)
            question_entities["question"] = partial_format(question_entities.get("question"), intent_or=semantic_intent)
            qc = question_entities.get("question_components")
            if qc["entities"][0]["semantic text"] != "":
                qc["entities"][0]["semantic text"] = qc["entities"][0]["semantic text"].format(intent_or=semantic_intent)
            if len(qc["entities"]) >= 2 and qc["entities"][1]["semantic text"] != "":
                qc["entities"][1]["semantic text"] = qc["entities"][1]["semantic text"].format(intent_or=semantic_intent)
            if len(qc["entities"]) >= 3 and qc["entities"][2]["semantic text"] != "":
                qc["entities"][2]["semantic text"] = qc["entities"][2]["semantic text"].format(intent_or=semantic_intent)

            for key in question_entities["attribute_intent"].keys():
                if "{intent_or}" in question_entities["attribute_intent"][key]:
                    question_entities["attribute_intent"][key] = question_entities["attribute_intent"][key].format(intent_or=semantic_intent)

        if "{paperYear1}" in question_entities["question"] and "{paperYear2}" in question_entities["question"]:
            pYear1 = paperYears[intent_index]
            pYear2 = paperYears[intent_index + random.randint(5, 10)]
            question_entities["question"] = (question_entities.get("question")).format(paperYear1=pYear1,paperYear2=pYear2)
            qc = question_entities.get("question_components")
            if len(qc["entities"]) > 0 and "{paperYear1}" in qc["entities"][0]["filtering text"] and "{paperYear2}" in qc["entities"][0]["filtering text"]:
                qc["entities"][0]["filtering text"] = qc["entities"][0]["filtering text"].format(paperYear1=pYear1,paperYear2=pYear2)
            if len(qc["entities"]) > 1 and "{paperYear1}" in qc["entities"][1]["filtering text"] and "{paperYear2}" in qc["entities"][1]["filtering text"]:
                qc["entities"][1]["filtering text"] = qc["entities"][1]["filtering text"].format(paperYear1=pYear1,paperYear2=pYear2)
            qc["Query"] = qc["Query"].format(paperYear1=pYear1,paperYear2=pYear2, limit_k=LIMIT_K)
            scalar_intent = f"{pYear1},{pYear2}"
        elif "{paperYear}" in question_entities["question"] and "{authorName}" in question_entities["question"]:
            pYear = paperYears[intent_index]
            aName = random.choice(authorNames)
            question_entities["question"] = (question_entities.get("question")).format(paperYear=pYear,authorName=aName)
            qc = question_entities.get("question_components")
            qc["Query"] = qc["Query"].format(paperYear=pYear, authorName=aName, limit_k=LIMIT_K)
            scalar_intent = f"{pYear},{aName}"
        elif "{paperYear}" in question_entities["question"]:
            pYear = random.choice(paperYears)
            question_entities["question"] = (question_entities.get("question")).format(paperYear=pYear)
            qc = question_entities.get("question_components")
            if len(qc["entities"]) > 0 and "{paperYear}" in qc["entities"][0]["filtering text"]:
                qc["entities"][0]["filtering text"] = qc["entities"][0]["filtering text"].format(paperYear=pYear)
            qc["Query"] = qc["Query"].format(paperYear=pYear, limit_k=LIMIT_K)
            scalar_intent = pYear
        elif "{authorName}" in question_entities["question"]:
            aName = authorNames[intent_index]
            question_entities["question"] = (question_entities.get("question")).format(authorName=aName)
            qc = question_entities.get("question_components")
            qc["Query"] = qc["Query"].format(authorName=aName, limit_k=LIMIT_K)
            scalar_intent = aName




        new_question["question"] = question_entities["question"]
        new_question["question_components"] = deepcopy(question_entities["question_components"])
        new_question["attribute_intent"] = question_entities["attribute_intent"]


        #if question_index in [1, 2, 3, 4]:
        #    paper_title_weight, paper_abstract_weight = 0.1, 0.9
        #    step = 0.1
        #    while paper_title_weight <= 0.9:
        #        ExecuteAndStore(question_index, LIMIT_K, semantic_intent, scalar_intent, new_question, benchmark_file, question_class_to_experiment, paper_title_weight, paper_abstract_weight)
        #        print(f"Question n°{question_index}. Semantic intent = {semantic_intent}. Scalar intent = {scalar_intent}. Successfully executed and stored.")
        #        paper_title_weight += step
        #        paper_abstract_weight -= step
        #        paper_title_weight = round(paper_title_weight, 2)
        #        paper_abstract_weight = round(paper_abstract_weight, 2)
        #        time.sleep(10)
        #else:
        ExecuteAndStore(question_index, LIMIT_K, semantic_intent, scalar_intent, new_question, benchmark_file, question_class_to_experiment)
        print(f"Question n°{question_index}. Intent n°{intent_index + 1}. Semantic intent = {semantic_intent}. Scalar intent = {scalar_intent}. Successfully executed and stored.")
        #time.sleep(10)

        if question_index in [29,30,36,37,39,42,43]:#Questions without intents, so they are executed only once
            intent_index = max_intents

