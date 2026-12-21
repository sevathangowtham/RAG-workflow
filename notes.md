## what is RAG

start with question :
user query :the use asking what is our company leave carry-forward limit ?

an LLM nevvr trained on our HR Policy it may say it does not know or it may predict confident wrong number it has tree stage gap.

    1. *privet knowledge :* it never seen the privete document.
    2. *fresh kowledge :* the model does not know the latest or updated knowledge 
    3. *hallusinates :* the model might genarate an anwer it sound corret but actualy it's worng.

RAF = (RETRAIVEL AGMENTED GENARATION) 
RETRIVEL => geting a relevnted information
AGMENTED => provide the information additnal information
GENARATION =>   llm genarate the answer using context.

### take a example and better understanding

think of close-book information and open-book information, a plain LLM write form the memory the rag system open the book and find the right page and then right the student is same but the information on desk is ifferent.

## workflow
flowchart TD
  subgraph Indexing
    A[Documents] --> B[Parse and clean]
    B --> C[Chunk]
    C --> D[Embed]
    D --> E[(Vector store)]
  end
  subgraph Querying
    Q[Question] --> QE[Embed question]
    QE --> R[Retrieve top k]
    E --> R
    R --> RR[Rerank]
    RR --> P[Build prompt]
    Q --> P
    P --> L[LLM]
    L --> ANS[Answer with sources]
  end

  indexing : preper the documnet before anyone ask question 
  quering : find the relevented information and denerate an answer when someone is ask question.

  