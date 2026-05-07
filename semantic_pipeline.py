"""
Module 6 Week B — Integration: NER + Embeddings Semantic Pipeline

Build an end-to-end NLP pipeline that combines named entity recognition
(Week A) with embedding-based semantic search (Week B) on a climate
article corpus.
"""

import encodings

import numpy as np
import pandas as pd
import spacy


def load_and_preprocess(filepath):
    """Load the climate articles dataset and prepare texts for processing.

    Args:
        filepath: Path to the CSV file (e.g., 'data/climate_articles.csv').

    Returns:
        pandas DataFrame with at least columns: 'text', plus any
        preprocessing columns you add (e.g., cleaned text).
    """
    df= pd.read_csv(filepath)

    if 'text' not in df.columns:
        raise ValueError("Expected 'text' column in the dataset")
    
    df=df.dropna(subset=['text'])

    df['cleaned_text']=df['text'].str.replace(r'\s+', ' ', regex=True).str.strip()

    df=df[df["cleaned_text"]!=""]

    if "language" in df.columns:
        df=df[df["language"]=="en"]

    df=df.reset_index(drop=True)

    return df[["text", "cleaned_text"]]

def run_ner(texts):
    """Run named entity recognition on a list of texts using spaCy.

    Args:
        texts: List of strings to process.

    Returns:
        pandas DataFrame with columns: 'text_index', 'entity_text',
        'entity_label'. Each row is one extracted entity.
    """
    nlp = spacy.load("en_core_web_sm")
    records = []
    for i, text in enumerate(texts):
        doc = nlp(text)
        for ent in doc.ents:
            records.append({
                "text_index": i,
                "entity_text": ent.text,
                "entity_label": ent.label_
            })
    return pd.DataFrame(records)


def compute_embeddings(texts, tokenizer, model):
    """Compute DistilBERT embeddings for a list of texts.

    Tokenize each text, pass through the model, and mean-pool the
    last hidden state to produce a single vector per text.

    Args:
        texts: List of strings.
        tokenizer: Hugging Face tokenizer.
        model: Hugging Face model.

    Returns:
        numpy array of shape (n_texts, 768).
    """
    import torch
    batch_size = 16
    all_embeddings = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            inputs= tokenizer(batch_texts, padding=True, truncation=True,max_length=512, return_tensors="pt")

            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state

            mask = inputs['attention_mask'].unsqueeze(-1)
            masked_embeddings = last_hidden_state * mask

            summed= masked_embeddings.sum(dim=1)
            counts = mask.sum(dim=1)
            mean_pooled = summed / counts


            
            all_embeddings.append(mean_pooled.cpu().numpy())

    return np.vstack(all_embeddings)

def semantic_search(query, corpus_embeddings, corpus_texts, top_k=5):
    """Find the top-k most similar texts to the query using cosine similarity.

    Args:
        query: numpy array of shape (768,) — the query embedding.
        corpus_embeddings: numpy array of shape (n, 768) — corpus embeddings.
        corpus_texts: List of strings — the original texts.
        top_k: Number of results to return.

    Returns:
        List of (text, similarity_score) tuples, sorted by similarity descending.
    """
    query_norm = query / np.linalg.norm(query)

    corpus_norms = corpus_embeddings / np.linalg.norm(corpus_embeddings, axis=1, keepdims=True)

    similarities = np.dot(corpus_norms, query_norm)

    top_indices = np.argsort(similarities)[-top_k:][:: -1]

    return [(corpus_texts[int (i)], float(similarities[int(i)])) for i in top_indices]


def enrich_with_entities(search_results, entity_df, corpus_texts):
    """Enrich semantic search results with NER entities.

    For each search result, look up its position in corpus_texts to get the
    text_index, then attach the matching entities from entity_df.

    Args:
        search_results: List of (text, score) tuples from semantic_search.
        entity_df: DataFrame from run_ner with columns:
                   'text_index', 'entity_text', 'entity_label'.
        corpus_texts: List of strings — the original corpus passed to
                      run_ner. Used to map a result text to its text_index.

    Returns:
        List of dictionaries, each with keys:
        'text', 'similarity', 'entities' (list of {'text': ..., 'label': ...}).
    """
    enriched_results = []
    for text, score in search_results:
    
         text_index = corpus_texts.index(text)
         matching= entity_df[entity_df['text_index'] == text_index]

         entities = [
             {'text': row['entity_text'], 'label': row['entity_label']} for _, row in matching.iterrows()
         ]
         enriched_results.append ({
                'text': text,
                'similarity': float(score),
                'entities': entities
            })


       
    return enriched_results

def demonstrate_pipeline(corpus_df, entity_df, embeddings, queries,
                         tokenizer, model):
    """Run the full pipeline demonstration on example queries.

    For each query string:
    1. Compute the query embedding (using the injected tokenizer and model)
    2. Perform semantic search against the corpus embeddings
    3. Enrich results with entities

    Args:
        corpus_df: DataFrame from load_and_preprocess.
        entity_df: DataFrame from run_ner.
        embeddings: numpy array of shape (n, 768) from compute_embeddings.
        queries: List of query strings.
        tokenizer: Hugging Face tokenizer (already loaded by the caller).
        model: Hugging Face model in eval mode (already loaded by the caller).

    Returns:
        Dictionary mapping each query string to its enriched results list.
    """
    results = {}

    corpus_texts = corpus_df['text'].tolist()
    for query in queries:

        query_emb = compute_embeddings([query], tokenizer, model)[0]

        search_results = semantic_search(query_emb, embeddings, corpus_texts, top_k=5)

        enriched = enrich_with_entities(search_results, entity_df, corpus_texts)
        results[query] = enriched

    return results

if __name__ == "__main__":
    from transformers import AutoTokenizer, AutoModel

    # Load and preprocess
    df = load_and_preprocess("data/climate_articles.csv")
    if df is not None:
        texts = df["text"].tolist()
        print(f"Loaded {len(texts)} texts")

        # NER
        entities = run_ner(texts)
        if entities is not None:
            print(f"Extracted {len(entities)} entities")

        # Embeddings
        tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
        model = AutoModel.from_pretrained("distilbert-base-uncased")
        model.eval()
        embs = compute_embeddings(texts, tokenizer, model)
        if embs is not None:
            print(f"Embedding matrix shape: {embs.shape}")

        # Demo queries
        with open("data/example_queries.txt") as f:
            queries = [line.strip() for line in f if line.strip()]

        if embs is not None and entities is not None:
            results = demonstrate_pipeline(
                df, entities, embs, queries, tokenizer, model
            )
            if results:
                for q, enriched in results.items():
                    print(f"\nQuery: {q}")
                    for r in enriched[:3]:
                        print(f"  Score: {r['similarity']:.4f}")
                        print(f"  Text: {r['text'][:100]}...")
                        print(f"  Entities: {r['entities'][:5]}")
