# ==========================================
# PHASE 5: DEPLOYMENT (app.py) - FIXED
# ==========================================
import streamlit as st
from sentence_transformers import SentenceTransformer, util
import pandas as pd
import torch

# 1. Load Resources (Cached)
@st.cache_resource
def load_resources():
    # Load the model (Ensure the folder 'sbert_esci_model' is in the same directory)
    model = SentenceTransformer('./sbert_esci_model')
    
    # Load Data
    df = pd.read_parquet('processed_esci_data_20k.parquet')
    
    # FIX: We only select columns that actually exist in our saved file
    # We use 'clean_product' as the source for text since raw description wasn't saved
    unique_products = df[['product_id', 'product_title', 'clean_product']].drop_duplicates()
    
    # Pre-encode all products
    product_embeddings = model.encode(unique_products['clean_product'].tolist(), convert_to_tensor=True)
    
    return model, unique_products, product_embeddings

# 2. Application Logic
def main():
    st.set_page_config(page_title="AI Product Search", layout="wide")
    
    st.title("🛍️ Semantic Product Search Engine")
    st.markdown("Returns relevant products even if you don't use the exact keywords.")
    st.markdown("---")

    # Load resources with a spinner
    with st.spinner("Loading Model & Product Catalog..."):
        try:
            model, df_products, product_embeddings = load_resources()
        except FileNotFoundError:
            st.error("Error: Could not find model or data files. Make sure 'sbert_esci_model' folder and 'processed_esci_data_20k.parquet' are in the same directory as app.py.")
            return
        except Exception as e:
            st.error(f"An error occurred: {e}")
            return

    # User Input
    query = st.text_input("Search for a product:", placeholder="e.g., 'wireless headphones for gym'")
    
    if query:
        # Encode Query
        query_embedding = model.encode(query, convert_to_tensor=True)
        
        # Semantic Search (Cosine Similarity)
        cos_scores = util.cos_sim(query_embedding, product_embeddings)[0]
        
        # Get Top 5 results
        top_k = 5
        top_results = torch.topk(cos_scores, k=top_k)
        
        st.subheader(f"Top {top_k} Results for '{query}':")
        
        for score, idx in zip(top_results[0], top_results[1]):
            # Get the product row
            product = df_products.iloc[int(idx)]
            
            with st.container():
                # Display Title
                st.markdown(f"### {product['product_title']}")
                
                # Display Relevance Score
                st.write(f"**Relevance Score:** {score:.4f}")
                
                # Display Text (Using clean_product since raw description isn't available)
                st.caption(f"Matched Text: {product['clean_product'][:300]}...")
                
                st.divider()

if __name__ == "__main__":
    main()