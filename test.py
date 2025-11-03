from langchain_ollama import Ollama, OllamaEmbeddings

# Probar LLM
llm = Ollama(model="llama3")
resp = llm.invoke("¿Qué es RAG en inteligencia artificial?")
print("Respuesta del modelo:", resp)

# Probar embeddings
emb = OllamaEmbeddings(model="nomic-embed-text")
vector = emb.embed_query("Prueba de embeddings con Ollama")
print("Longitud del vector:", len(vector))
