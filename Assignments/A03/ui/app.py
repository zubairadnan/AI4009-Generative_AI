import sys
from pathlib import Path

# make sure `src` is importable when running the app from project root
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))

import streamlit as st
from retrieval_rag import search, image_search_text_to_image, multimodal_answer

st.set_page_config(page_title='Multimodal RAG Demo', layout='wide')

st.title('Multimodal RAG — Demo')

mode = st.radio('Mode', ['Text → Text', 'Text → Image', 'Multimodal (Text + Images)'])
query = st.text_input('Enter your query')

col1, col2 = st.columns([1, 1])
with col1:
    k_text = st.slider('Top-K text', 1, 10, 3)
with col2:
    k_image = st.slider('Top-K images', 1, 10, 3)

rerank = st.checkbox('Use LLM reranker (may increase cost)', value=False)

if st.button('Search / Answer'):
    if not query:
        st.warning('Please enter a query')
    else:
        if mode == 'Text → Text':
            hits = search(query, k=k_text)
            st.subheader('Text Results')
            for h in hits:
                meta = h['meta']
                st.write(f"**{meta.get('pdf')}** — page {meta.get('page')} (score={h['score']:.3f})")
                st.write(h['text'][:500])
                st.markdown('---')
        elif mode == 'Text → Image':
            imgs = image_search_text_to_image(query, k=k_image)
            st.subheader('Image Results')
            for it in imgs:
                m = it['meta']
                st.write(f"**{m.get('pdf')}** — page {m.get('page')} (score={it['score']:.3f})")
                try:
                    st.image(m.get('path'), width=400)
                except Exception:
                    st.write(f"Image path: {m.get('path')}")
                st.markdown('---')
        else:
            with st.spinner('Running multimodal retrieval and synthesis...'):
                out = multimodal_answer(query, k_text=k_text, k_image=k_image, rerank_with_llm=rerank)
            st.subheader('Answer')
            st.write(out['answer'])
            st.subheader('Text Evidence')
            for t in out['text_hits']:
                st.write(t['src'])
                st.write(t['text'][:500])
                st.markdown('---')
            st.subheader('Image Evidence')
            for im in out['image_hits']:
                st.write(im['src'])
                try:
                    st.image(im.get('path'), width=400)
                except Exception:
                    st.write(im.get('path'))
                st.write(im.get('caption') or '(no caption)')
                st.markdown('---')
