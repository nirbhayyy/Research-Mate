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
from researchmate.query_transform import  rewrite_query                             

chunks=load_all_papers()

vectorstore=create_vectoreStore(chunks)

bm25=create_bm25_ret(chunks)




def retrival_wihh_reWriting(question):
    rewiten_query=rewrite_query(question)
    dense_result=sentiment_search(vectorstore,rewiten_query,k=4)
    spare_result=keyword_search(bm25,rewiten_query)
    hyybrid_result=RRF(dense_result,spare_result)
    print(f'originl query{query}')
    print(f'rewriten query{rewiten_query}')
    return rerank_documets(
        rewiten_query,hyybrid_result,top_k=5
    )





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



print("\n========== LLM + RAG Pipeline + Rewriting Query ==========")
query='what is large language model'
final_ans= retrival_wihh_reWriting(query)
ans=genrate_ansers(query,final_ans)
print(ans)



print('============================== getting a relevet Info =================================')
for rank, doc in enumerate(final_ans, start=1):

    print(f"\nRank: {rank}")
    print("ID:", doc["id"])
    print("Paper:", doc["metadatas"].get("paper_name"))
    print("Page:", doc["metadatas"].get("page_number"))
    print("Content:", doc["page_content"][:200])