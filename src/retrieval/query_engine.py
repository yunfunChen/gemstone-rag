import logging
from rank_bm25 import BM25Okapi
from langchain_community.chat_models import ChatOpenAI

logger = logging.getLogger("query_engine")

class QueryEngine:
    def __init__(self, vector_store, model_name="gpt-4", temperature=0.0):
        self.vector_store = vector_store
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.bm25 = None
        self.corpus = []

    def build_bm25_index(self, documents):
        """建立 BM25 索引"""
        try:
            tokenized_corpus = [doc.split() for doc in documents]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.corpus = documents
            logger.info("BM25 索引建立完成")
        except Exception as e:
            logger.error(f"BM25 索引建立失敗: {e}")

    def rewrite_query(self, query):
        """使用 LLM 進行 query rewriting"""
        try:
            prompt = f"請將以下查詢重寫為更有效的檢索關鍵字：{query}"
            return self.llm.predict(prompt)
        except Exception as e:
            logger.error(f"Query rewriting 失敗: {e}")
            return query

    def search(self, query, top_k=5):
        """混合檢索"""
        rewritten_query = self.rewrite_query(query)

        # BM25 搜尋
        bm25_results = []
        if self.bm25:
            scores = self.bm25.get_scores(rewritten_query.split())
            bm25_results = sorted(
                [{"text": doc, "score": score} for doc, score in zip(self.corpus, scores)],
                key=lambda x: x["score"],
                reverse=True
            )[:top_k]

        # 向量搜尋
        vector_results = self.vector_store.search(rewritten_query, top_k=top_k)
        for r in vector_results:
            r["score"] = 0.8  # 簡單預設權重

        # 混合排序
        combined = bm25_results + vector_results
        combined.sort(key=lambda x: x["score"], reverse=True)
        return combined[:top_k]
