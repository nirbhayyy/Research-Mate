from tenacity import retry_if_exception
from langsmith import evaluation
from traceback import print_tb
import json
from researchmate.ingestion import load_all_papers
from researchmate.retrieval import (create_bm25_ret,sentiment_search,keyword_search, create_vectoreStore
                                        ,RRF,rerank_documets, collection)
chunks=load_all_papers()


vectorstore=create_vectoreStore(chunks)

bm25=create_bm25_ret(chunks)

query='how to used GenAI in the work?'

dense_result=sentiment_search(vectorstore,query,k=4)

spare_result=keyword_search(bm25,query)

hybrid_results=RRF(dense_result,spare_result)

final_results=rerank_documets(query,hybrid_results,top_k=5)

# for i, doc in enumerate(final_results, start=1):
    
#     print(f"\nRank: {i}")
#     print(f"RRF{doc['score']}")
#     print(f"chunk_id: {doc['id']}")
#     print(f"Score: {doc['rerank_score']:.4f}")
#     print(f"Source: {doc['metadatas'].get('source')}")
#     print(f"Content: {doc['page_content'][:300]}")






# print('============================== hybrid result score =================================')

# for doc in hybrid_results:
#     print(doc['id'],doc['score'],doc['ranks'])



with open("evaluation/ground_truth.json", "r") as file:
    evaluation_data = json.load(file)

print(evaluation_data)


def precision_at_k(reteive_id,relevnt_id,k=5):
    relevent_count=0
    top_k=reteive_id[:k]

    for chunk_id in top_k:
        if chunk_id in relevnt_id:
            relevent_count+=1

    precision=relevent_count/len(top_k) if top_k else 0.0
    return precision
    

retrieved_ids = ["A", "B", "C", "D", "E"]
relevant_ids = ["A", "C", "F", "G"]


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    relevet_count=0
    if not relevant_ids:
        return 0.0
    topk=retrieved_ids[:k]

    for chunk_id in topk:
        if chunk_id in relevant_ids:
            relevet_count+=1

    
    recall=relevet_count/len(relevant_ids)

    return recall




def reciprocal_rank(retrive_ids,relevant_ids):
    for rank,chunk_id in enumerate(retrive_ids,start=1):
        if chunk_id in relevant_ids:
            return 1/rank
        
    return 0



def Mean_reciprocal_rank(all_retrive_ids,all_relevent_ids):
    relevent_rank=[]
    for recive,relevent in zip(all_retrive_ids,all_relevent_ids):
        
        rr=reciprocal_rank(recive,relevent)
        relevent_rank.append(rr)

        
    mmr=sum(relevent_rank)/len(relevent_rank)

    return mmr

all_retrieved_ids = [
    ["A", "B", "C"],
    ["D", "E", "F"],
    ["G", "H", "I"]
]

all_relevant_ids = [
    ["A", "C"],
    ["E"],
    ["I"]
]


# print(Mean_reciprocal_rank(all_retrieved_ids,all_relevant_ids))


def evlution_dense(query,k=5):
    result=sentiment_search(vectorstore,query,k=k)
    result_id=result['ids'][0]
    return result_id



all_precision = []
all_recall = []
all_rr = []

for item in evaluation_data:
    query=item['query']
    relevant_ids=item['relevant_ids']
    retrieved_ids=evlution_dense(query)
    
    precision=precision_at_k(retrieved_ids,relevant_ids,k=5)
    recall=recall_at_k(retrieved_ids,relevant_ids,k=5)
    rr=reciprocal_rank(retrieved_ids,relevant_ids)

    all_precision.append(precision)
    all_recall.append(recall)
    all_rr.append(rr)

print("\n========== DENSE RETRIEVAL PERFORMANCE ==========")
print("Average Precision@5:", sum(all_precision) / len(all_precision))
print("Average Recall@5:", sum(all_recall) / len(all_recall))
print("MRR:", sum(all_rr) / len(all_rr))
    

