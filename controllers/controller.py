import os
import json
import logging
import configparser
import sys

# Add parent directory to path for business_logic imports BEFORE other imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from business_logic.genai_wrapper_service_integration_embedding_gte_large import GenAIWrapperServiceIntegrationEmbeddingGTELarge
from business_logic.genai_wrapper_service_integration_chat_llama32 import GenAIWrapperServiceIntegrationChatLlama32
from business_logic.document_intelligence_service_integration import DocumentIntelligenceServiceIntegration
from business_logic.chroma_operations import ChromaOperations
from business_logic.conversation_memory import ConversationMemory


class GenAIController:
    """
    Main controller class for GenAI operations
    Handles business logic and orchestration of various AI services
    """
    
    def __init__(self, config_file=None):
        # Setup loggers
        self.ragLogger = logging.getLogger("com.genai.ragQuestion")
        self.qnaLogger = logging.getLogger("com.genai.askQuestion")
        self.embedLogger = logging.getLogger("com.genai.EmbeddingService")
        self.gtelargeLogger = logging.getLogger("com.genai.gteLargeEmbed")
        self.llama32Logger = logging.getLogger("com.genai.llama32Chat")
        self.chromaLogger = logging.getLogger("com.genai.chromaOperations")
        self.indexLogger = logging.getLogger("com.genai.createIndex")
        
        # Load configuration
        if config_file is None:
            # Default to config file in parent directory
            config_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.properties')
        
        self.config = configparser.ConfigParser()
        if os.path.exists(config_file):
            self.config.read(config_file)
            
        # Initialize configuration parameters
        self._load_config()
        
        # Initialize services
        self._initialize_services()
        
    def _load_config(self):
        """Load configuration parameters from config file"""
        self.DATA_FOLDER = self.config.get("DEFAULT", "DATA_FOLDER", fallback="data")
        self.JSON_FILE = self.config.get("DEFAULT", "JSON_FILE", fallback="index.json")
        self.CHUNK_SIZE = int(self.config.get("DEFAULT", "CHUNK_SIZE", fallback="1000"))
        self.SEARCH_FIELD = self.config.get("DEFAULT", "SEARCH_FIELD", fallback="chunk_content")
        self.VECTOR_FIELD = self.config.get("DEFAULT", "VECTOR_FIELD", fallback="vector")
        self.DOCNAME_FIELD = self.config.get("DEFAULT", "DOCNAME_FIELD", fallback="metadata_storage_name")
        
        # ChromaDB Configuration
        self.CHROMA_COLLECTION_NAME = self.config.get("DEFAULT", "CHROMA_COLLECTION_NAME", fallback="document_chunks")
        self.USE_CHROMADB = self.config.get("DEFAULT", "USE_CHROMADB", fallback="true") == "true"
        
        self.KEYWORD_SEARCH_TOP_K = int(self.config.get("DEFAULT", "KEYWORD_SEARCH_TOP_K", fallback="10"))
        self.SEMANTIC_SEARCH_TOP_K = int(self.config.get("DEFAULT", "SEMANTIC_SEARCH_TOP_K", fallback="10"))
        self.HYBRID_SEARCH_TOP_K = int(self.config.get("DEFAULT", "HYBRID_SEARCH_TOP_K", fallback="10"))
        self.USERNAME = self.config.get("DEFAULT", "USERNAME", fallback="")
        self.PASSWORD = self.config.get("DEFAULT", "PASSWORD", fallback="")
        self.AZURE_DOCSERVICE_ENDPOINT = self.config.get("DEFAULT", "AZURE_DOCSERVICE_ENDPOINT", fallback="")
        self.AZURE_DOCSERVICE_KEY = self.config.get("DEFAULT", "AZURE_DOCSERVICE_KEY", fallback="")
        self.DI_STATUS = self.config.get("DEFAULT", "DI_STATUS", fallback="false") == "true"
        self.DI_MODEL = self.config.get("DEFAULT", "DI_MODEL", fallback="prebuilt-layout")
        self.BATCH_SIZE = int(self.config.get("DEFAULT", "BATCH_SIZE", fallback="500"))
        self.CHUNK_METHOD = self.config.get("DEFAULT", "CHUNK_METHOD", fallback="simple")
        
        # Memory Configuration
        self.MEMORY_ENABLED = self.config.get("DEFAULT", "MEMORY_ENABLED", fallback="true") == "true"
        self.MEMORY_FOLDER = self.config.get("DEFAULT", "MEMORY_FOLDER", fallback="memory")
        self.MEMORY_FILE = self.config.get("DEFAULT", "MEMORY_FILE", fallback="conversation_history.json")
        self.MAX_CONVERSATIONS = int(self.config.get("DEFAULT", "MAX_CONVERSATIONS", fallback="2"))
        
        self.METAPROMPT = self.config.get("DEFAULT", "METAPROMPT", fallback="""
        Strictly Provide answers solely based on the given context or document, without introducing any outside knowledge.
        Respond professionally and with expertise, ensuring accuracy while avoiding bias, offensive language, or any content related to harassment or toxicity.
        Follow the users instructions carefully and refrain from adding assumptions or unverified information.
        If you don't know the answer or if the context length is zero, respond with No relevant data.
        If the information is in a different language, translate it into English.
        """)
        
    def _initialize_services(self):
        """Initialize AI services - using local models only"""
        # Initialize GTE-Large and Llama 3.2 3B services (local)
        self.gtelargeEmbedService = UltimatixGenAIWrapperServiceIntegrationEmbeddingGTELarge(self.config)
        self.llama32Service = UltimatixGenAIWrapperServiceIntegrationChatLlama32(self.config)
        
        # Keep document intelligence service (optional)
        self.documentIntelligenceService = UltimatixDocumentIntelligenceServiceIntegration(self.config)
        
        # Initialize ChromaDB operations (replaces Solr)
        self.chromaOperations = ChromaOperations(self.gtelargeEmbedService, self.documentIntelligenceService)
        
        # Initialize conversation memory if enabled
        if self.MEMORY_ENABLED:
            self.conversationMemory = ConversationMemory(
                memory_folder=self.MEMORY_FOLDER,
                memory_file=self.MEMORY_FILE,
                max_conversations=self.MAX_CONVERSATIONS
            )
            self.qnaLogger.info("Conversation memory initialized and enabled")
        else:
            self.conversationMemory = None
            self.qnaLogger.info("Conversation memory is disabled")
        
    def qna_test_operations(self, user_prompt):
        """
        Test QnA operations using Llama 3.2 3B locally
        """
        try:
            self.llama32Logger.info(f"Starting local QnA test for prompt: {user_prompt[:100]}...")
            
            # Use Llama 3.2 3B for simple QnA (no RAG context)
            llama_response = self.llama32Service.simpleChat(user_prompt)
            
            if llama_response.get("status_code") == 200:
                answer = llama_response.get("response", "")
                self.llama32Logger.info("Local QnA test completed successfully")
                return {
                    "response": answer,
                    "status": "success",
                    "model": "llama3.2:3b"
                }
            else:
                error_msg = llama_response.get("error", "Unknown error in Llama 3.2 3B")
                self.llama32Logger.error(f"Local QnA error: {error_msg}")
                return {
                    "response": f"Error in local QnA: {error_msg}",
                    "status": "error"
                }
                
        except Exception as e:
            self.llama32Logger.error(f"Error in qna_test_operations: {str(e)}")
            return {
                "response": f"Error in QnA test: {str(e)}",
                "status": "error"
            }
            
    def embedding_test_operations(self, text):
        """
        Test embedding generation using GTE-Large locally
        """
        try:
            self.gtelargeLogger.info(f"Starting local embedding test for text: {text[:100]}...")
            
            # Generate embedding using GTE-Large
            embedding_response = self.gtelargeEmbedService.get_embedding(text)
            
            if embedding_response.get("status_code") == 200:
                embedding = embedding_response.get("response", [])
                self.gtelargeLogger.info(f"Local embedding test completed successfully. Dimension: {len(embedding)}")
                return {
                    "embedding": embedding,
                    "dimension": len(embedding),
                    "status": "success",
                    "model": "gte-large"
                }
            else:
                error_msg = embedding_response.get("error", "Unknown error in GTE-Large")
                self.gtelargeLogger.error(f"Local embedding error: {error_msg}")
                return {
                    "response": f"Error in local embedding: {error_msg}",
                    "status": "error"
                }
                
        except Exception as e:
            self.gtelargeLogger.error(f"Error in embedding_test_operations: {str(e)}")
            return {
                "response": f"Error in embedding test: {str(e)}",
                "status": "error"
            }
            
    def create_index(self):
        """
        Create index from files in DATA_FOLDER directory using ChromaDB
        """
        import time
        start_time = time.time()
        try:
            self.indexLogger.info("ChromaDB indexing process started.")
            
            # Check if JSON file already exists
            json_file_path = os.path.join(self.DATA_FOLDER, self.JSON_FILE)
            if os.path.exists(json_file_path):
                self.indexLogger.info(f"Index file already exists: {json_file_path}")
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    indexData = json.load(f)
                self.indexLogger.info("Performing indexing using existing JSON file.")
                
                # Add documents to ChromaDB
                indexStatus = self.chromaOperations.add_documents(
                    indexData,
                    self.CHROMA_COLLECTION_NAME
                )
                self.indexLogger.info(f"ChromaDB indexing completed. Status: {indexStatus}")
                self.indexLogger.info(f"Total time taken for indexing: {time.time() - start_time:.2f} seconds")
                return indexStatus
            else:
                self.indexLogger.info("Index file does not exist. Proceeding with document chunking and embedding.")
                
                # Generate documents with chunking and embedding
                indexData = self.chromaOperations.document_chunking_and_embedding(
                    self.DATA_FOLDER,
                    self.CHUNK_SIZE,
                    self.JSON_FILE,
                    self.CHROMA_COLLECTION_NAME
                )
                
                self.indexLogger.info(f"Document chunking and embedding completed. Generated {len(indexData) if indexData else 0} documents")
                
                if indexData and len(indexData) > 0:
                    self.indexLogger.info("Documents successfully processed and added to ChromaDB.")
                    self.indexLogger.info(f"Total time taken for indexing: {time.time() - start_time:.2f} seconds")
                    return f"Successfully indexed {len(indexData)} documents in ChromaDB"
                else:
                    self.indexLogger.error("Error in document chunking and embedding. No data generated.")
                    self.indexLogger.info(f"Total time taken for indexing: {time.time() - start_time:.2f} seconds")
                    return "Error in document chunking and embedding"
                    
        except Exception as e:
            self.indexLogger.error(f"Error in create_index: {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def clear_conversation_memory(self):
        """
        Clear all conversation history
        """
        try:
            if self.conversationMemory:
                self.conversationMemory.clear_conversation_history()
                self.qnaLogger.info("Conversation memory cleared successfully")
                return {"status": "success", "message": "Conversation memory cleared"}
            else:
                return {"status": "info", "message": "Conversation memory is disabled"}
        except Exception as e:
            self.qnaLogger.error(f"Error clearing conversation memory: {str(e)}")
            return {"status": "error", "message": str(e)}
    
    def get_conversation_memory_stats(self):
        """
        Get conversation memory statistics
        """
        try:
            if self.conversationMemory:
                stats = self.conversationMemory.get_conversation_stats()
                return {"status": "success", "data": stats}
            else:
                return {"status": "info", "message": "Conversation memory is disabled"}
        except Exception as e:
            self.qnaLogger.error(f"Error getting conversation memory stats: {str(e)}")
            return {"status": "error", "message": str(e)}

    def llama32_rag_qna_operations(self, meta_prompt, user_prompt):
        """
        Perform RAG-based QnA using Llama 3.2 3B model with GTE-Large embeddings and ChromaDB
        """
        try:
            self.llama32Logger.info(f"Starting Llama 3.2 3B RAG QnA for: {user_prompt}")
            
            # Search for relevant documents using ChromaDB
            search_results = self.chromaOperations.search_documents(
                query_text=user_prompt,
                n_results=self.SEMANTIC_SEARCH_TOP_K,
                collection_name=self.CHROMA_COLLECTION_NAME
            )
            
            if search_results.get("status"):
                # Get context from search results
                context_result = self.chromaOperations.get_context_from_results(search_results)
                
                if context_result.get("status"):
                    context = context_result.get("context", "")
                    source_list = context_result.get("source_list", {})
                    
                    if context:
                        # Use Llama 3.2 3B for QnA
                        llama_response = self.llama32Service.askQuestion(context, user_prompt)
                        
                        if llama_response.get("status_code") == 200:
                            answer = llama_response.get("response", "")
                            
                            # Store conversation in memory if enabled
                            if self.MEMORY_ENABLED and hasattr(self, 'conversationMemory'):
                                self.conversationMemory.add_conversation(
                                    user_prompt, 
                                    answer, 
                                    context, 
                                    source_list
                                )
                            
                            self.llama32Logger.info("Llama 3.2 3B RAG QnA completed successfully")
                            return {
                                "status": True,
                                "answer": answer,
                                "context": context,
                                "source_list": source_list,
                                "model": "llama3.2:3b",
                                "embedding_model": "gte-large",
                                "vector_db": "chromadb"
                            }
                        else:
                            error_msg = llama_response.get("error", "Unknown error in Llama 3.2 3B")
                            self.llama32Logger.error(f"Llama 3.2 3B error: {error_msg}")
                            return {
                                "status": False,
                                "error": error_msg,
                                "context": context,
                                "source_list": source_list
                            }
                    else:
                        self.llama32Logger.warning("No relevant context found for the query")
                        return {
                            "status": False,
                            "error": "No relevant context found for your query",
                            "context": "",
                            "source_list": {}
                        }
                else:
                    error_msg = "Failed to extract context from search results"
                    self.llama32Logger.error(error_msg)
                    return {
                        "status": False,
                        "error": error_msg,
                        "context": "",
                        "source_list": {}
                    }
            else:
                error_msg = f"ChromaDB search failed: {search_results.get('error', 'Unknown error')}"
                self.llama32Logger.error(error_msg)
                return {
                    "status": False,
                    "error": error_msg,
                    "context": "",
                    "source_list": {}
                }
                
        except Exception as e:
            error_msg = f"Exception in Llama 3.2 3B RAG QnA: {str(e)}"
            self.llama32Logger.error(error_msg)
            return {
                "status": False,
                "error": error_msg,
                "context": "",
                "source_list": {}
            }

    def llama32_simple_qna(self, user_prompt):
        """
        Simple QnA using Llama 3.2 3B without RAG context
        """
        try:
            self.llama32Logger.info(f"Starting Llama 3.2 3B simple QnA for: {user_prompt}")
            
            llama_response = self.llama32Service.simpleChat(user_prompt)
            
            if llama_response.get("status_code") == 200:
                answer = llama_response.get("response", "")
                self.llama32Logger.info("Llama 3.2 3B simple QnA completed successfully")
                return {
                    "status": True,
                    "answer": answer,
                    "model": "llama3.2:3b"
                }
            else:
                error_msg = llama_response.get("error", "Unknown error in Llama 3.2 3B")
                self.llama32Logger.error(f"Llama 3.2 3B simple QnA error: {error_msg}")
                return {
                    "status": False,
                    "error": error_msg
                }
                
        except Exception as e:
            error_msg = f"Exception in Llama 3.2 3B simple QnA: {str(e)}"
            self.llama32Logger.error(error_msg)
            return {
                "status": False,
                "error": error_msg
            }

    def get_chromadb_info(self):
        """
        Get ChromaDB collection information
        """
        try:
            collection_info = self.chromaOperations.get_collection_info(self.CHROMA_COLLECTION_NAME)
            self.chromaLogger.info("ChromaDB collection info retrieved successfully")
            return collection_info
        except Exception as e:
            self.chromaLogger.error(f"Error getting ChromaDB info: {str(e)}")
            return {"status": "error", "message": str(e)}

    def delete_chromadb_collection(self):
        """
        Delete ChromaDB collection (use with caution)
        """
        try:
            result = self.chromaOperations.delete_collection(self.CHROMA_COLLECTION_NAME)
            self.chromaLogger.info("ChromaDB collection deleted successfully")
            return {"status": "success", "message": result}
        except Exception as e:
            self.chromaLogger.error(f"Error deleting ChromaDB collection: {str(e)}")
            return {"status": "error", "message": str(e)}

    def search_chromadb(self, query, n_results=10):
        """
        Search ChromaDB collection
        """
        try:
            search_results = self.chromaOperations.search_documents(
                query_text=query,
                n_results=n_results,
                collection_name=self.CHROMA_COLLECTION_NAME
            )
            self.chromaLogger.info(f"ChromaDB search completed for query: {query[:50]}...")
            return search_results
        except Exception as e:
            self.chromaLogger.error(f"Error searching ChromaDB: {str(e)}")
            return {"status": False, "error": str(e)}

    def get_chroma_collections(self):
        """
        Get all ChromaDB collections
        """
        try:
            collections = self.chromaOperations.chroma_client.list_collections()
            collection_info = []
            for collection in collections:
                collection_info.append({
                    "name": collection.name,
                    "count": collection.count()
                })
            return {"status": "success", "collections": collection_info}
        except Exception as e:
            self.chromaLogger.error(f"Error getting ChromaDB collections: {str(e)}")
            return {"status": "error", "error": str(e)}

    def get_chroma_collection_info(self, collection_name):
        """
        Get ChromaDB collection information
        """
        try:
            info = self.chromaOperations.get_collection_info(collection_name)
            return {"status": "success", "collection_info": info}
        except Exception as e:
            self.chromaLogger.error(f"Error getting collection info: {str(e)}")
            return {"status": "error", "error": str(e)}

    def get_chroma_collection_chunks(self, collection_name, page=1, page_size=20):
        """
        Get chunks from ChromaDB collection with pagination
        """
        try:
            collection = self.chromaOperations.get_or_create_collection(collection_name)
            total_count = collection.count()
            
            if total_count == 0:
                return {
                    "status": "success",
                    "chunks": [],
                    "total_count": 0,
                    "current_page": page,
                    "total_pages": 0,
                    "page_size": page_size
                }
            
            # Calculate pagination
            total_pages = (total_count + page_size - 1) // page_size
            offset = (page - 1) * page_size
            
            # Get chunks with pagination
            results = collection.get(
                limit=page_size,
                offset=offset,
                include=["documents", "metadatas", "embeddings"]
            )
            
            chunks = []
            for i, (doc_id, document, metadata) in enumerate(zip(
                results.get("ids", []),
                results.get("documents", []),
                results.get("metadatas", [])
            )):
                chunks.append({
                    "id": doc_id,
                    "document": document,
                    "metadata": metadata or {}
                })
            
            return {
                "status": "success",
                "chunks": chunks,
                "total_count": total_count,
                "current_page": page,
                "total_pages": total_pages,
                "page_size": page_size
            }
        except Exception as e:
            self.chromaLogger.error(f"Error getting collection chunks: {str(e)}")
            return {"status": "error", "error": str(e)}

    def search_chroma_collection(self, collection_name, query, n_results=10):
        """
        Search chunks in ChromaDB collection
        """
        try:
            search_results = self.chromaOperations.search_documents(
                query_text=query,
                n_results=n_results,
                collection_name=collection_name
            )
            return {"status": "success", "results": search_results.get("results", {})}
        except Exception as e:
            self.chromaLogger.error(f"Error searching collection: {str(e)}")
            return {"status": "error", "error": str(e)}

    def delete_chroma_collection(self, collection_name):
        """
        Delete ChromaDB collection
        """
        try:
            result = self.chromaOperations.delete_collection(collection_name)
            return {"status": "success", "message": result}
        except Exception as e:
            self.chromaLogger.error(f"Error deleting collection: {str(e)}")
            return {"status": "error", "error": str(e)}

# Example usage:
if __name__ == "__main__":
    controller = GenAIController()
    
    # Test basic operations
    user_prompt = "What is artificial intelligence?"
    
    # Test QnA
    qna_result = controller.qna_test_operations(user_prompt)
    print("QnA Test Result:", qna_result)
    
    # Test embedding
    embed_result = controller.embedding_test_operations(user_prompt)
    print("Embedding Test Result:", embed_result)
