# VLM Searcher: See, Search, Reason

VLM-Searcher is an end-to-end computer vision pipeline designed to perform semantic searches within video files. The project leverages CLIP-based embeddings to index video frames into a vector database (Pinecone) and utilizes Vision Language Models (Gemini 2.5 Flash Lite) to provide logical reasoning and validation for search results. Unlike traditional keyword-based searches, this system understands the visual context of the video, allowing users to find specific events or objects using natural language queries.

I developed this project to demonstrate the practical integration of Vector Databases, Vision Language Models, and Containerization in a modern AI workflow. By combining high-speed retrieval with deep visual understanding, I aimed to solve the "needle in a haystack" problem in unstructured video data. The architecture focuses on a "Reasoning Loop" where the AI not only finds a relevant frame but also explains why that specific frame matches the user's safety or security compliance intent.

This project also presents an alternative approach to the problem addressed in [vision-risk-detection](https://github.com/metin-yat/vision-risk-detection). Together, these repositories explore complementary, early-stage solutions to different aspects of a broader challenge. The primary focus of both projects is the efficient and practical use of Vision Language Models, applying them in distinct ways to solve real-world perception and reasoning tasks.

## Setup and Usage

To run the project, you must configure your environment variables and place your video file in the correct directory.

### Environment Variables
Create a `.env` file in the root directory with the following variables:
* `PINECONE_API_KEY`: Your Pinecone API key.
* `PINECONE_INDEX_NAME`: The name of your vector index (Dimension: 768).
* `VIDEO_PATH`: Internal path for the container (Default: `/app/source/source.mp4`).
* `GOOGLE_API_KEY`: Your Google AI Studio (Gemini) API key.

### File Structure
Ensure your video file is located in the `source` directory and named `source.mp4`. The project structure should look like this:

```text
│   .env
│   .gitignore
│   docker-compose.yml
│   
├───ingester
│       Dockerfile
│       ingest.py
│       requirements.txt
│
├───source
│       source.mp4
│
├───terraform
└───ui
        app.py
        Dockerfile
        requirements.txt
```

### Build and Run

Run the following commands to build the images and start the services:

```bash
docker-compose build
docker-compose up
```
---

## Sample Output

![visual.PNG](https://github.com/metin-yat/vision-risk-searcher/blob/main/visual.PNG)

The system detects a safety violation by identifying a worker without a helmet, retrieves the relevant frame via vector search, and confirms the issue using Gemini VLM through a natural language query.
