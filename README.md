

# DocMind

### A Local Multimodal Retrieval-Augmented Generation System for PDF Question Answering



DocMind is a locally running, multimodal Retrieval-Augmented Generation (RAG) system designed to answer questions from PDF documents. It processes text, tables, embedded images, and vector diagrams to retrieve relevant information and generate context-aware answers.



The system combines hybrid information retrieval, neural reranking, and a trained Machine Learning relevance model to improve document question answering while keeping inference local.



## Authors



\- Ahmed Farooq (Roll No. 013)

\- Danyal Khalid (Roll No. 038)



\*\*Department:\*\* Department of Computer Science  

\*\*University:\*\* Bahria University Islamabad, Pakistan  

\*\*Course:\*\* AI 5C  

\*\*Instructor:\*\* Ms. Afrah Naeem Najmi



## Features



\- PDF text extraction using PyMuPDF.

\- Table extraction using pdfplumber.

\- Embedded image and vector diagram processing.

\- Image and diagram captioning using Moondream.

\- Semantic retrieval using ChromaDB.

\- Keyword retrieval using BM25.

\- Hybrid retrieval combining semantic and keyword search.

\- CrossEncoder-based relevance reranking.

\- Machine Learning-based relevance reranking using Logistic Regression.

\- Context-aware answer generation using Llama 3.2.

\- Page-referenced answers.

\- Local processing without external AI APIs.



## System Architecture



1\. PDF document upload.

2\. Text, table, image, and diagram extraction.

3\. Document chunking and preprocessing.

4\. Embedding generation and ChromaDB indexing.

5\. BM25 keyword indexing.

6\. Hybrid candidate retrieval.

7\. CrossEncoder or Logistic Regression reranking.

8\. Context-aware answer generation using Llama 3.2.

9\. Evidence and faithfulness checking.

10\. Final answer with page references.



## Technologies Used



\- Python

\- Flask

\- ChromaDB

\- Sentence Transformers

\- CrossEncoder

\- Logistic Regression

\- Scikit-learn

\- BM25

\- Ollama

\- Llama 3.2

\- Moondream

\- PyMuPDF

\- pdfplumber



## Machine Learning Component



DocMind includes a trained Logistic Regression relevance model.



The model was trained and evaluated using the CISI information retrieval dataset.



The training process uses:

\- TF-IDF text features.

\- Query-document similarity features.

\- Query coverage and Jaccard similarity.

\- Document and query length features.

\- GroupKFold cross-validation.

\- Query-level train/test splitting.



The trained model is stored at:



`trained\_models/relevance\_model.joblib`



The application retains CrossEncoder reranking as its default baseline configuration. Logistic Regression reranking is available through the existing configuration flag.



## Project Structure



```text

DocMind/

â”œâ”€â”€ server.py

â”œâ”€â”€ ml\_relevance.py

â”œâ”€â”€ train\_relevance.py

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ .gitignore

â”œâ”€â”€ README.md

â”œâ”€â”€ templates/

â”‚   â””â”€â”€ index.html

â”œâ”€â”€ static/

â”‚   â””â”€â”€ script.js

â”œâ”€â”€ trained\_models/

â”‚   â””â”€â”€ relevance\_model.joblib

â””â”€â”€ data/

&#x20;   â””â”€â”€ cisi/

&#x20;       â”œâ”€â”€ CISI.ALL

&#x20;       â”œâ”€â”€ CISI.QRY

&#x20;       â””â”€â”€ CISI.REL

```



## Installation



### 1. Clone the repository



```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd DocMind

```



### 2. Create a virtual environment



```bash

python -m venv venv

```



Activate it on Windows:



```powershell

.\\venv\\Scripts\\Activate.ps1

```



### 3. Install dependencies



```bash

pip install -r requirements.txt

```



### 4. Install Ollama



Install Ollama from:



https://ollama.com/



Download the required local models:



```bash

ollama pull llama3.2

ollama pull moondream

```



### 5. Download the required embedding and reranking models



The application uses:



\- all-MiniLM-L6-v2

\- cross-encoder/ms-marco-MiniLM-L-6-v2



These are downloaded automatically by Sentence Transformers on first use.



### 6. Run the application



Make sure Ollama is running, then execute:



```bash

python server.py

```



Open the application in your browser:



http://127.0.0.1:5000



## Offline Usage



DocMind is designed for local execution.



After installing the Python dependencies and downloading the required Ollama and Sentence Transformer models, the application can run without external AI APIs or an active internet connection.



## Training the Relevance Model



The training script uses the CISI dataset included in the repository.



Run:



```bash

python train\_relevance.py

```



The trained model is saved to:



`trained\_models/relevance\_model.joblib`



The existing trained model is already included, so retraining is not required for normal application usage.



## Testing



Run the router self-test:



```bash

python server.py --test-router

```



## Limitations



\- Performance depends on available system memory and hardware.

\- Initial model downloads require an internet connection.

\- Complex diagrams may not always be interpreted accurately by the vision model.

\- Answer quality depends on the relevance and completeness of retrieved evidence.

\- Scanned PDFs without extractable text are not guaranteed to be supported.



## Repository



GitHub repository link: To be added.



## License



Academic project developed for the AI 5C course at Bahria University Islamabad, Pakistan.




