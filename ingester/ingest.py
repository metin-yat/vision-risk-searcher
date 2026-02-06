import os
import cv2
import logging
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from PIL import Image

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME")
DATA_PATH = "/app/data"
VIDEO_PATH = os.getenv("VIDEO_PATH", "/app/source/default.mp4")

def main():
    # Initialize Pinecone
    pc = Pinecone(api_key=PINECONE_API_KEY)
    index = pc.Index(PINECONE_INDEX_NAME)

    # Load Model
    logger.info("Loading Embedding Model...")
    model = SentenceTransformer('clip-ViT-B-32')

    # Open Video
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        logger.error(f"Could not open video at {VIDEO_PATH}!")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    logger.info(f"Video opened. FPS: {fps}")
    
    upsert_batch = []
    batch_size = 50 
    current_second = -1

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        second = int(msec / 1000)

        # Every second, we capture one frame
        if second > current_second:
            current_second = second
            frame_id = f"frame_{second:04d}"
            file_name = f"{frame_id}.jpg"
            file_path = os.path.join(DATA_PATH, file_name)

            # Save Frame to Named Volume
            cv2.imwrite(file_path, frame)
            
            # Generate Embedding
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)
            vector = model.encode(pil_img).tolist()

            # Prepare data for Pinecone
            upsert_batch.append({
                "id": frame_id,
                "values": vector,
                "metadata": {"filename": file_name, "timestamp": second}
            })

            # Batch Upsert to Pinecone
            if len(upsert_batch) >= batch_size:
                index.upsert(vectors=upsert_batch)
                logger.info(f"Upserted {batch_size} vectors...")
                upsert_batch = []

    # Final Upsert to Pinecone
    if upsert_batch:
        index.upsert(vectors=upsert_batch)
    
    cap.release()
    logger.info("Ingestion complete.")

if __name__ == "__main__":
    main()