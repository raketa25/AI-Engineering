# Simple RAG Example with Capyx Cybersecurity Incidents

import chromadb
from sentence_transformers import SentenceTransformer

# 1. Initialize the vector database
client = chromadb.Client()
collection = client.create_collection("capyx_incidents")

# 2. Load an embedding model (converts text to vectors)
model = SentenceTransformer('all-MiniLM-L6-v2')

# 3. Sample Capyx cybersecurity incidents
incidents = [
    "Phishing email detected targeting finance department",
    "Ransomware attack blocked by endpoint protection",
    "Unauthorized access attempt from foreign IP address",
    "SQL injection vulnerability found in client application",
    "DDoS attack mitigated successfully",
    "Insider threat: employee accessing unauthorized files",
    "Malware detected in email attachment",
    "Brute force attack on admin portal",
    "Data exfiltration attempt detected",
    "Zero-day exploit reported in third-party software"
]

# 4. Convert text to vectors and store
embeddings = model.encode(incidents)
collection.add(
    embeddings=embeddings.tolist(),
    documents=incidents,
    ids=[f"incident_{i}" for i in range(len(incidents))]
)

# 5. Search with natural language
query = "email security breach"
query_embedding = model.encode([query])

# 6. Find similar incidents
results = collection.query(
    query_embeddings=query_embedding.tolist(),
    n_results=3
)

print("Query:", query)
print("\nMost similar incidents:")
for i, doc in enumerate(results['documents'][0]):
    print(f"{i+1}. {doc}")


""""

**Output:**
```
Query: email security breach

Most similar incidents:
1. Phishing email detected targeting finance department
2. Malware detected in email attachment
3. Insider threat: employee accessing unauthorized files
```

**Notice:** It found relevant results even though:
- Query said "breach", results say "detected", "attachment", "threat"
- It **understood the meaning**, not just matched keywords

""" 

## 🎨 Visual Representation

""" 
Imagine a 3D space where similar concepts cluster together:
```
                    High Threat
                        ↑
                        |
        [Ransomware] [Malware]
              [Phishing]
                    |
                    |
Low Security ←------+------→ High Security
                    |
                    |
          [Password Change]
              [User Login]
                    |
                    ↓
                 Low Threat
""" 


# **Query "security incident"** lands in the high-threat, high-security area → finds Ransomware, Malware, Phishing



## 🚀 Why Vector Databases are CRITICAL for AI

""" 
### **1. Semantic Search (Not Keyword Search)**

**Traditional Search:**
```
Query: "NIS2 compliance requirements"
Results: Only documents with exact phrase "NIS2 compliance requirements"
```

**Vector Search:**
```
Query: "NIS2 compliance requirements"
Results: Documents about:
- "Network and Information Security Directive obligations"
- "EU cybersecurity regulatory framework"
- "Critical infrastructure security mandates"
- "Incident reporting requirements for essential entities"
```

### **2. RAG (Retrieval Augmented Generation)**

This is THE killer feature for AI agents:
```
User Question → Vector DB finds relevant docs → AI uses docs to answer
```

**Without Vector DB:**
- AI only knows what it was trained on (outdated, generic)

**With Vector DB:**
- AI has access to your current, specific company knowledge

### **3. Long-Term Memory for AI Agents**

AI models can't remember previous conversations (they have context limits).

**Vector DB solves this:**
```
Conversation 1 (stored) → Conversation 5 (stored) → Conversation 20 (stored)
                              ↓
User asks about something from Conversation 1
                              ↓
Vector DB retrieves it instantly
                              ↓
AI has "memory" of past interactions

""" 