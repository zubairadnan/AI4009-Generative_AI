import sys
from pathlib import Path

# make sure `src` is importable when running the app from project root
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
sys.path.insert(0, str(SRC))

import streamlit as st
from retrieval_rag import (
    search,
    image_search_text_to_image,
    image_search_image_to_image,
    multimodal_answer,
    answer,
)
import os
import tempfile
import shutil
import json
import pandas as pd


st.set_page_config(page_title='Multimodal RAG Demo', layout='wide')

st.title('Multimodal RAG — Demo')

# Helper to save uploaded files to a temporary path
def _save_uploaded_file(uploaded_file):
    suffix = os.path.splitext(getattr(uploaded_file, 'name', ''))[1] or '.jpg'
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tf.write(uploaded_file.getbuffer())
    tf.flush()
    tf.close()
    return tf.name

# Single query box + optional image upload (simplified UX)
query = st.text_input('Enter your question or instruction')

# Sidebar: LLM & Retrieval controls
st.sidebar.header('LLM / Retrieval Controls')
# Fixed model as requested
chat_model = 'gpt-4o-mini'
st.sidebar.text_input('Chat model (fixed)', value=chat_model, disabled=True)
temperature = st.sidebar.slider('Temperature', 0.0, 1.0, 0.0, 0.05)
st.sidebar.caption('Max tokens fixed to 512')

# Top-K controls moved to sidebar
k_text = st.sidebar.slider('Top-K text', 1, 10, 3)
k_image = st.sidebar.slider('Top-K images', 1, 10, 3)

# Option to show raw chunks and sources
show_raw = st.sidebar.checkbox('Show extracted raw chunks and sources', value=False)

openai_key = os.environ.get('OPENAI_API_KEY')
if not openai_key:
    st.sidebar.warning('OPENAI_API_KEY not set; LLM calls will fail')

# Reranker control (kept in main area)
rerank = st.checkbox('Use LLM reranker (may increase cost)', value=False)

# Image upload for visual queries
uploaded = st.file_uploader('Upload an image (optional)', type=['png', 'jpg', 'jpeg'])

# Chat history stored in session
if 'history' not in st.session_state:
    st.session_state['history'] = []

# Display chat history in a sidebar expander (read-only)
with st.sidebar.expander('Chat History'):
    for msg in st.session_state['history']:
        role = msg.get('role')
        content = msg.get('content')
        if role == 'user':
            st.markdown(f"**User:** {content}")
        else:
            st.markdown(f"**Assistant:** {content}")


# Main action button in the main area
if st.button('Search / Answer'):
    if not query and not uploaded:
        st.warning('Please enter a query or upload an image')
    else:
        # record user message
        st.session_state['history'].append({'role': 'user', 'content': query or f'Image upload: {getattr(uploaded, "name", "")}'})

        # save uploaded image if present
        uploaded_path = None
        if uploaded:
            uploaded_path = _save_uploaded_file(uploaded)

        # CASE 1: image uploaded and query present -> Multimodal answer
        if uploaded_path and query:
            with st.spinner('Running multimodal retrieval and synthesis...'):
                try:
                    out = multimodal_answer(query, k_text=k_text, k_image=k_image, rerank_with_llm=rerank, model=chat_model, temperature=temperature, max_tokens=512)
                except Exception as e:
                    st.error(f'Error during multimodal answer: {e}')
                    out = {'answer': '(error)', 'text_hits': [], 'image_hits': []}
            st.subheader('Answer')
            st.write(out['answer'])
            st.session_state['history'].append({'role': 'assistant', 'content': out['answer']})
            st.subheader('Text Evidence')
            for t in out.get('text_hits', []):
                st.write(t.get('src'))
                st.write((t.get('text') or '')[:500])
                if show_raw:
                    st.caption(f"Source: {t.get('src')}")
                st.markdown('---')
            st.subheader('Image Evidence')
            for im in out.get('image_hits', []):
                st.write(im.get('src'))
                try:
                    st.image(im.get('path'), width=400)
                except Exception:
                    st.write(im.get('path'))
                st.write(im.get('caption') or '(no caption)')
                if show_raw:
                    st.caption(f"Image path: {im.get('path')}")
                st.markdown('---')

        # CASE 2: image uploaded but no query -> visual similarity search
        elif uploaded_path and not query:
            imgs = image_search_image_to_image(uploaded_path, k=k_image)
            st.subheader('Visually Similar Images')
            for it in imgs:
                m = it.get('meta', {})
                st.write(f"**{m.get('pdf')}** — page {m.get('page')} (score={it.get('score',0):.3f})")
                try:
                    st.image(m.get('path'), width=400)
                except Exception:
                    st.write(f"Image path: {m.get('path')}")
                if show_raw:
                    st.caption(f"Image path: {m.get('path')}")
                st.markdown('---')

        # CASE 3: no image -> simple text->text retrieval + LLM answer
        else:
            hits = search(query, k=k_text)
            st.subheader('Text Results')
            for h in hits:
                meta = h.get('meta', {})
                st.write(f"**{meta.get('pdf')}** — page {meta.get('page')} (score={h.get('score',0):.3f})")
                snippet = h.get('text','') or ''
                rendered = False
                if not show_raw and snippet.strip().startswith('{'):
                    try:
                        obj = json.loads(snippet)
                        headers = obj.get('headers') if isinstance(obj, dict) else None
                        rows = obj.get('rows') if isinstance(obj, dict) else None
                        if headers and rows:
                            max_rows = min(len(rows), 5)
                            df_rows = [ [ ''.join(cell)[:200] if isinstance(cell, list) else str(cell)[:200] for cell in r ] for r in rows[:max_rows] ]
                            df = pd.DataFrame(df_rows)
                            df.columns = [f'H{i+1}' for i in range(df.shape[1])]
                            st.dataframe(df)
                            rendered = True
                    except Exception:
                        rendered = False
                if not rendered:
                    st.write(snippet.replace('\n',' ')[:800])
                if show_raw:
                    st.caption(f"Source path: {meta.get('source_path')}")
                st.markdown('---')
            with st.spinner('Generating LLM answer...'):
                try:
                    out = answer(query, k=k_text, model=chat_model, temperature=temperature, max_tokens=512)
                    st.subheader('LLM Answer')
                    st.write(out.get('answer'))
                    st.session_state['history'].append({'role': 'assistant', 'content': out.get('answer')})
                except Exception as e:
                    st.error(f'LLM call failed: {e}')
