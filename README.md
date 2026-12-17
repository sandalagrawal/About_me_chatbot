# Talk to Sandal: a voice "About me" chatbot
 
A voice-based chatbot that lets you talk to an AI version of me, Sandal Agrawal. Ask about my work, projects or background by speaking or typing, and it answers in text and voice.
 
**Live demo:** [add Streamlit link here]
 
## How it works
 
```
Your voice → Speech-to-text → Retrieval over my profile (RAG) → LLM answers in first person → Text-to-speech → You hear the reply
```
 
1. **Speech-to-text:** your recorded question is transcribed with the SpeechRecognition library.
2. **Retrieval (RAG):** my profile (`data/About_me.pdf`) is split into chunks, embedded with OpenAI embeddings, and stored in a Chroma vector store. The most relevant chunks are retrieved for each question.
3. **LLM:** an OpenAI chat model answers in first person as me, grounded in the retrieved context, with conversation memory so follow-up questions work.
4. **Text-to-speech:** the reply is converted to audio with gTTS and played back in the app.
 
## Tech stack
 
Streamlit · LangChain · OpenAI (chat + embeddings) · Chroma · SpeechRecognition · gTTS
 
## Run it locally
 
```bash
git clone https://github.com/sandalagrawal/About_me_chatbot.git
cd About_me_chatbot
pip install -r requirements.txt
```
 
Add your OpenAI key, either in a `.env` file:
 
```
OPENAI_API_KEY=your_key_here
```
 
or in `.streamlit/secrets.toml` when deploying on Streamlit Cloud. Then run:
 
```bash
streamlit run app.py
```
 
## What I'd improve next
 
- Stream the LLM response and audio to cut the delay between question and spoken answer
- A speech-to-text model that handles Indian accents and Hinglish better
- Evals on answer accuracy against my profile
 
