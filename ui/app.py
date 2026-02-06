import streamlit as st
import os
import logging
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from PIL import Image
from google import genai

# --- CONFIGURATION ---
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DATA_PATH = "/app/data"
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# --- PAGE SETUP ---
st.set_page_config(page_title="Semantic Vision Search", layout="wide")
st.title("Gemini 2.5 Flash-Lite Video Search")
st.markdown("---")

@st.cache_resource
def load_models():
    logger.info("Embedding model loading...")
    embedding_model = SentenceTransformer('clip-ViT-B-32')
    logger.info("Embedding model loaded, VLM model loading...")

    vlm_model = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    logger.info("VLM loaded.")
    
    pc = Pinecone(api_key=PINECONE_API_KEY)
    pinecone_index = pc.Index(PINECONE_INDEX_NAME)
    
    return embedding_model, vlm_model, pinecone_index

try:
    model, vlm, index = load_models()
    st.info("Models Loaded")
except Exception as e:
    st.error(f"Error initializing services: {e}")
    st.stop()

with st.sidebar:
    st.header("Project Summary")
    st.info("This system searches through video frames using semantic understanding and"\
                                            "verifies results with Gemini VLM.")
    top_k = st.slider("Number of results to fetch", min_value=1, max_value=5, value=1)

user_query = st.text_input("Describe what you are looking for (e.g., 'a person wearing a helmet')",
                                    placeholder="Type your query here...")

# Search Button
search_button = st.button("Search & Analyze", type="primary")

if search_button and user_query:
    # Vector Search Phase
    with st.spinner("Searching in Vector Database..."):
        try:
            query_vector = model.encode(user_query).tolist()
            results = index.query(vector=query_vector, top_k=top_k, include_metadata=True)
            
            if not results['matches']:
                st.warning("No relevant frames found for this query.")
            else:
                # Process the top result
                match = results['matches'][0]
                frame_id = match['id']
                image_path = os.path.join(DATA_PATH, f"{frame_id}.jpg")
                
                # Create two columns for a side-by-side view
                col1, col2 = st.columns([1, 1])
                
                if os.path.exists(image_path):
                    with col1:
                        st.subheader("Corresponding Image")
                        display_image = Image.open(image_path)
                        st.image(display_image, use_container_width=True, caption=f"Matched Frame: {frame_id}")
                    
                    # VLM Reasoning Phase
                    with col2:
                        st.subheader("Reasoning")
                        with st.spinner("Analyzing image context..."):
                            try:
                                response = vlm.models.generate_content(
                                    model="gemini-2.5-flash-lite", 
                                    contents=[
                                        f"Analyze this image based on the query: {user_query}", 
                                        display_image
                                    ]
                                )
                                
                                if response and response.text:
                                    st.info(f"**Similarity Score:** {match['score']:.4f}")
                                    with st.container(border=True):
                                        st.markdown(response.text)
                                        st.caption("by Gemini 2.5 Flash Lite")
                                else:st.warning("Gemini returned an empty response.")
                            except Exception as e:
                                st.error(f"VLM Error: {str(e)}")
                else:
                    st.error(f"Image file {frame_id}.jpg not found in Named Volume. Check paths.")
        
        except Exception as e:
            st.error(f"An error occurred during search: {e}")

elif search_button and not user_query:
    st.warning("Please enter a query before searching.")