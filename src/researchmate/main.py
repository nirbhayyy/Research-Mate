from researchmate.llm import genrate_ansers
from sqlalchemy.engine import result
import hashlib
from tenacity import retry_if_exception
from langsmith import evaluation
from traceback import print_tb
import json
from researchmate.ingestion import load_all_papers
from researchmate.retrieval import (create_bm25_ret,sentiment_search,keyword_search, create_vectoreStore
                                        ,RRF,rerank_documets, collection)
from researchmate.llm import genrate_ansers                                      

chunks=load_all_papers()


vectorstore=create_vectoreStore(chunks)

bm25=create_bm25_ret(chunks)

query='What is LangServe and how does it work?'

dense_result=sentiment_search(vectorstore,query,k=4)
spare_result=keyword_search(bm25,query)


# print("\nDENSE IDS")
# print(dense_result["ids"][0])
# print("\nBM25 IDS")

# for doc in spare_result:
#     unique_text = (
#         doc.metadata["source"]
#         + str(doc.metadata["page_number"])
#         + doc.page_content
#     )

#     chunk_id = hashlib.sha256(
#         unique_text.encode("utf-8")
#     ).hexdigest()

#     print(chunk_id)
    
hybrid_results=RRF(dense_result,spare_result)

# print("\nRRF RESULT STRUCTURE")

# for doc in hybrid_results[:2]:
#     print(doc.keys())
#     print(doc["id"])

final_results=rerank_documets(query,hybrid_results,top_k=5)
# print("\nFINAL RESULT STRUCTURE")

# for doc in final_results[:2]:
#     print(doc.keys())
#     print(doc["id"])

# print('============================== getting a relevet Info =================================')
# for i, doc in enumerate(final_results, start=1):
    
#     # print(f"\nRank: {i}")
#     # print(f"RRF{doc['score']}")
#     # print(f"chunk_id: {doc['id']}")
#     # print(f"Score: {doc['rerank_score']:.4f}")
#     # print(f"Source: {doc['metadatas'].get('source')}")
#     # print(f"Content: {doc['page_content'][:300]}")
#     print(f"paper: {doc['metadatas'].get('paper_name')}")
#     print(f"paper: {doc['metadatas'].get('page_number')}")
#     print(f"content: {doc['page_content'][:300]}")
    






# print('============================== hybrid result score =================================')

# for doc in hybrid_results:
#     print(doc['id'],doc['score'],doc['ranks'])



with open("evaluation/ground_truth.json", "r") as file:
    evaluation_data = json.load(file)

# print(evaluation_data)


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

# all_retrieved_ids = [
#     ["A", "B", "C"],
#     ["D", "E", "F"],
#     ["G", "H", "I"]
# ]

# all_relevant_ids = [
#     ["A", "C"],
#     ["E"],
#     ["I"]
# ]


# print(Mean_reciprocal_rank(all_retrieved_ids,all_relevant_ids))


# def evlution_dense(query,k=5):
#     result=sentiment_search(vectorstore,query,k=k)
#     result_id=result['ids'][0]
#     return result_id



# all_precision = []
# all_recall = []
# all_rr = []

# for item in evaluation_data:
#     query=item['query']
#     relevant_ids=item['relevant_ids']
#     retrieved_ids=evlution_dense(query)
    
#     precision=precision_at_k(retrieved_ids,relevant_ids,k=5)
#     recall=recall_at_k(retrieved_ids,relevant_ids,k=5)
#     rr=reciprocal_rank(retrieved_ids,relevant_ids)

#     all_precision.append(precision)
#     all_recall.append(recall)
#     all_rr.append(rr)

# print("\n========== DENSE RETRIEVAL PERFORMANCE ==========")
# print("Average Precision@5:", sum(all_precision) / len(all_precision))
# print("Average Recall@5:", sum(all_recall) / len(all_recall))
# print("MRR:", sum(all_rr) / len(all_rr))
    

# def Evalution_bm25(query,k=5):
#     result=keyword_search(bm25,query)
#     result=result[:k]
#     chunks_id=[]
#     for chunk in result:
#         unique_text=(
#             chunk.metadata['source']+str(chunk.metadata['page_number'])+chunk.page_content
#         )
#         chunk_id=hashlib.sha256(unique_text.encode('utf-8')).hexdigest()
#         chunks_id.append(chunk_id)
#     return chunks_id

# def evaluation_hybrid(query,k=5):
#     dense_result=sentiment_search(vectorstore,query,k=5)
#     spare_result=keyword_search(bm25,query)

#     hybrid_results=RRF(dense_result,spare_result)
#     retrieved_ids=[doc['id'] for doc in hybrid_results[:k]]

#     return retrieved_ids


# def evaluation_reranker(query,k=5):
#     dense_result = sentiment_search(vectorstore, query, k=k)

#     sparse_result = keyword_search(bm25, query)

#     hybrid_results = RRF(dense_result, sparse_result)

#     final_results=rerank_documets(query,hybrid_results,top_k=k)

#     retrieved_ids=[
#         doc['id'] for doc in  final_results
#     ]

#     return retrieved_ids
    


# all_precision_bm25=[]
# all_recall_bm25=[]
# all_rr_bm25=[]

# for item in evaluation_data:
#     query=item['query']
#     relevant_ids=item['relevant_ids']
#     retrieved_ids=Evalution_bm25(query,k=5)

#     precision=precision_at_k(retrieved_ids,relevant_ids,k=5)
#     recall=recall_at_k(retrieved_ids,relevant_ids,k=5)
#     rr=reciprocal_rank(retrieved_ids,relevant_ids)
#     all_precision_bm25.append(precision)
#     all_recall_bm25.append(recall)
#     all_rr_bm25.append(rr)

# print("\n========== BM25 RETRIEVAL PERFORMANCE ==========")
# print("Average Precision@5:", sum(all_precision_bm25) / len(all_precision_bm25))
# print("Average Recall@5:", sum(all_recall_bm25) / len(all_recall_bm25))
# print("MRR:", sum(all_rr_bm25) / len(all_rr_bm25))



# all_precision_hybrid = []
# all_recall_hybrid = []
# all_rr_hybrid = []

# for item in evaluation_data:

#     query = item['query']
#     relevant_ids = item['relevant_ids']

#     retrieved_ids = evaluation_hybrid(query, k=5)

#     precision = precision_at_k(retrieved_ids, relevant_ids, k=5)
#     recall = recall_at_k(retrieved_ids, relevant_ids, k=5)
#     rr = reciprocal_rank(retrieved_ids, relevant_ids)

#     all_precision_hybrid.append(precision)
#     all_recall_hybrid.append(recall)
#     all_rr_hybrid.append(rr)


# print("\n========== HYBRID RRF RETRIEVAL PERFORMANCE ==========")

# print("Average Precision@5:",
#       sum(all_precision_hybrid) / len(all_precision_hybrid))

# print("Average Recall@5:",
#       sum(all_recall_hybrid) / len(all_recall_hybrid))

# print("MRR:",
#       sum(all_rr_hybrid) / len(all_rr_hybrid))

# all_precision_reranker = []
# all_recall_reranker = []
# all_rr_reranker = []


# for item in evaluation_data:

#     query = item['query']
#     relevant_ids = item['relevant_ids']

#     retrieved_ids = evaluation_reranker(query, k=5)

#     precision = precision_at_k(retrieved_ids, relevant_ids, k=5)
#     recall = recall_at_k(retrieved_ids, relevant_ids, k=5)
#     rr = reciprocal_rank(retrieved_ids, relevant_ids)

#     all_precision_reranker.append(precision)
#     all_recall_reranker.append(recall)
#     all_rr_reranker.append(rr)


# print("\n========== HYBRID + CROSSENCODER PERFORMANCE ==========")

# print("Average Precision@5:",
#       sum(all_precision_reranker) / len(all_precision_reranker))

# print("Average Recall@5:",
#       sum(all_recall_reranker) / len(all_recall_reranker))

# print("MRR:",
#       sum(all_rr_reranker) / len(all_rr_reranker))

print("\n========== LLM + RAG Pipeline ==========")

ans=genrate_ansers(query,final_results)
print(ans)

# print('============================== getting a relevet Info =================================')
# for rank, doc in enumerate(final_results, start=1):

#     print(f"\nRank: {rank}")
#     print("ID:", doc["id"])
#     print("Paper:", doc["metadatas"].get("paper_name"))
#     print("Page:", doc["metadatas"].get("page_number"))
#     print("Content:", doc["page_content"][:200])