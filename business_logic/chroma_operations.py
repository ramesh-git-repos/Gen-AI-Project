import os
import json
import logging
import chromadb
from chromadb.config import Settings
import uuid
import fitz  # PyMuPDF
import openpyxl
from typing import List, Dict, Any, Optional

class ChromaOperations:
    def __init__(self, gtelargeEmbedService=None, documentIntelligenceService=None):
        self.gtelargeEmbedService = gtelargeEmbedService
        self.documentIntelligenceService = documentIntelligenceService
        self.chromaLogger = logging.getLogger("com.genai.chromaOperations")
        
        # Initialize ChromaDB client
        self.chroma_client = None
        self.collection = None
        self._initialize_chroma()

    def _initialize_chroma(self):
        """Initialize ChromaDB client and collection"""
        try:
            # Create ChromaDB client with persistent storage
            chroma_db_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'chroma_db')
            
            self.chroma_client = chromadb.PersistentClient(path=chroma_db_path)
            self.chromaLogger.info(f"ChromaDB initialized with persistent storage at: {chroma_db_path}")
            
        except Exception as e:
            self.chromaLogger.error(f"Failed to initialize ChromaDB: {str(e)}")
            raise e

    def get_or_create_collection(self, collection_name: str = "document_chunks"):
        """Get or create a ChromaDB collection"""
        try:
            # Try to get existing collection
            try:
                self.collection = self.chroma_client.get_collection(name=collection_name)
                self.chromaLogger.info(f"Retrieved existing collection: {collection_name}")
            except:
                # Create new collection if it doesn't exist
                self.collection = self.chroma_client.create_collection(
                    name=collection_name,
                    metadata={"hnsw:space": "cosine"}
                )
                self.chromaLogger.info(f"Created new collection: {collection_name}")
            
            return self.collection
        except Exception as e:
            self.chromaLogger.error(f"Error with collection {collection_name}: {str(e)}")
            raise e

    def add_documents(self, documents: List[Dict[str, Any]], collection_name: str = "document_chunks"):
        """Add documents to ChromaDB collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            
            if not documents:
                self.chromaLogger.warning("No documents to add")
                return "No documents provided"

            ids = []
            embeddings = []
            metadatas = []
            documents_text = []

            for doc in documents:
                # Generate unique ID
                doc_id = doc.get('id', str(uuid.uuid4()))
                ids.append(doc_id)
                
                # Extract embedding
                embedding = doc.get('chunk_embedding', [])
                if not embedding:
                    self.chromaLogger.warning(f"No embedding found for document {doc_id}")
                    continue
                embeddings.append(embedding)
                
                # Extract text content
                content = doc.get('chunk_content', '')
                documents_text.append(content)
                
                # Extract metadata
                metadata = {
                    'source_file': doc.get('metadata_storage_name', ''),
                    'chunk_id': doc.get('chunk_id', ''),
                    'file_type': doc.get('file_type', ''),
                    'chunk_size': len(content)
                }
                metadatas.append(metadata)

            # Add to collection
            collection.add(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=documents_text
            )
            
            self.chromaLogger.info(f"Successfully added {len(ids)} documents to collection {collection_name}")
            return f"Successfully indexed {len(ids)} documents"
            
        except Exception as e:
            self.chromaLogger.error(f"Error adding documents to ChromaDB: {str(e)}")
            return f"Error: {str(e)}"

    def search_documents(self, query_text: str, n_results: int = 10, collection_name: str = "document_chunks", where_filter: Dict = None):
        """Search documents in ChromaDB using vector similarity"""
        try:
            collection = self.get_or_create_collection(collection_name)
            
            # Generate query embedding
            if not self.gtelargeEmbedService:
                raise Exception("GTE-Large embedding service not available")
            
            query_embedding_response = self.gtelargeEmbedService.get_embedding(query_text)
            if query_embedding_response.get("status_code") != 200:
                raise Exception(f"Failed to generate query embedding: {query_embedding_response.get('error')}")
            
            query_embedding = query_embedding_response.get("response")
            if not query_embedding:
                raise Exception("No embedding received from GTE-Large service")

            # Perform similarity search
            search_kwargs = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
                "include": ["documents", "metadatas", "distances"]
            }
            
            if where_filter:
                search_kwargs["where"] = where_filter

            results = collection.query(**search_kwargs)
            
            self.chromaLogger.info(f"Search completed. Found {len(results['ids'][0]) if results['ids'] else 0} results")
            
            return {
                "status": True,
                "results": results,
                "query": query_text,
                "total_results": len(results['ids'][0]) if results['ids'] else 0
            }
            
        except Exception as e:
            self.chromaLogger.error(f"Error searching documents: {str(e)}")
            return {
                "status": False,
                "error": str(e),
                "results": None
            }

    def get_context_from_results(self, search_results: Dict, max_context_length: int = 4000):
        """Extract context from search results for RAG"""
        try:
            if not search_results.get("status") or not search_results.get("results"):
                return {"status": False, "context": "", "source_list": {}}

            results = search_results["results"]
            documents = results.get("documents", [[]])[0]
            metadatas = results.get("metadatas", [[]])[0]
            distances = results.get("distances", [[]])[0]

            context_parts = []
            source_list = {}
            total_length = 0

            for i, (doc, metadata, distance) in enumerate(zip(documents, metadatas, distances)):
                if total_length >= max_context_length:
                    break
                
                # Add document content to context
                if doc and len(doc.strip()) > 0:
                    context_parts.append(doc.strip())
                    total_length += len(doc)
                    
                    # Track source files
                    source_file = metadata.get('source_file', f'document_{i}')
                    if source_file not in source_list:
                        source_list[source_file] = {
                            'chunks': 0,
                            'relevance_score': distance
                        }
                    source_list[source_file]['chunks'] += 1

            context = "\n\n".join(context_parts)
            
            self.chromaLogger.info(f"Generated context with {len(context_parts)} chunks, total length: {len(context)}")
            
            return {
                "status": True,
                "context": context,
                "source_list": source_list
            }
            
        except Exception as e:
            self.chromaLogger.error(f"Error generating context: {str(e)}")
            return {"status": False, "context": "", "source_list": {}}

    def document_chunking_and_embedding(self, dataFolder, chunkSize, jsonFile, collection_name="document_chunks"):
        """Process documents, create chunks, generate embeddings, and store in ChromaDB"""
        try:
            self.chromaLogger.info("Starting document chunking and embedding process")
            
            if not os.path.exists(dataFolder):
                raise Exception(f"Data folder not found: {dataFolder}")

            documents = []
            supported_extensions = ['.pdf', '.txt', '.docx', '.xlsx']
            
            for filename in os.listdir(dataFolder):
                file_path = os.path.join(dataFolder, filename)
                file_ext = os.path.splitext(filename)[1].lower()
                
                if file_ext not in supported_extensions:
                    self.chromaLogger.info(f"Skipping unsupported file: {filename}")
                    continue
                
                self.chromaLogger.info(f"Processing file: {filename}")
                
                try:
                    # Extract text from file
                    text_content = self._extract_text_from_file(file_path, file_ext)
                    
                    if not text_content:
                        self.chromaLogger.warning(f"No text extracted from {filename}")
                        continue
                    
                    # Create chunks
                    chunks = self._create_text_chunks(text_content, chunkSize)
                    
                    # Process each chunk
                    for i, chunk in enumerate(chunks):
                        if not chunk.strip():
                            continue
                        
                        # Generate embedding using GTE-Large
                        embedding_response = self.gtelargeEmbedService.get_embedding(chunk)
                        
                        if embedding_response.get("status_code") == 200:
                            embedding = embedding_response.get("response")
                            
                            # Create document for ChromaDB
                            doc = {
                                'id': f"{filename}_chunk_{i}",
                                'chunk_content': chunk,
                                'chunk_embedding': embedding,
                                'metadata_storage_name': filename,
                                'chunk_id': i,
                                'file_type': file_ext[1:],  # Remove the dot
                            }
                            documents.append(doc)
                            
                        else:
                            self.chromaLogger.error(f"Failed to generate embedding for chunk {i} of {filename}")
                
                except Exception as e:
                    self.chromaLogger.error(f"Error processing file {filename}: {str(e)}")
                    continue

            # Save documents to JSON file for backup
            json_path = os.path.join(dataFolder, jsonFile)
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(documents, f, ensure_ascii=False, indent=2)
            
            # Add documents to ChromaDB
            if documents:
                add_result = self.add_documents(documents, collection_name)
                self.chromaLogger.info(f"Document processing completed. {len(documents)} documents processed")
                return documents
            else:
                self.chromaLogger.warning("No documents were processed successfully")
                return []
                
        except Exception as e:
            self.chromaLogger.error(f"Error in document_chunking_and_embedding: {str(e)}")
            return []

    def _extract_text_from_file(self, file_path: str, file_ext: str) -> str:
        """Extract text from various file types"""
        try:
            if file_ext == '.pdf':
                doc = fitz.open(file_path)
                text = ""
                for page in doc:
                    text += page.get_text()
                doc.close()
                return text
            
            elif file_ext == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    return f.read()
            
            elif file_ext == '.xlsx':
                workbook = openpyxl.load_workbook(file_path)
                text = ""
                for sheet in workbook.worksheets:
                    for row in sheet.iter_rows(values_only=True):
                        text += " ".join([str(cell) for cell in row if cell is not None])
                        text += "\n"
                return text
            
            else:
                self.chromaLogger.warning(f"Unsupported file type: {file_ext}")
                return ""
                
        except Exception as e:
            self.chromaLogger.error(f"Error extracting text from {file_path}: {str(e)}")
            return ""

    def _create_text_chunks(self, text: str, chunk_size: int) -> List[str]:
        """Create text chunks of specified size"""
        words = text.split()
        chunks = []
        current_chunk = []
        current_length = 0
        
        for word in words:
            current_chunk.append(word)
            current_length += len(word) + 1  # +1 for space
            
            if current_length >= chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_length = 0
        
        # Add remaining words as final chunk
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks

    def delete_collection(self, collection_name: str = "document_chunks"):
        """Delete a ChromaDB collection"""
        try:
            self.chroma_client.delete_collection(name=collection_name)
            self.chromaLogger.info(f"Deleted collection: {collection_name}")
            return f"Successfully deleted collection: {collection_name}"
        except Exception as e:
            self.chromaLogger.error(f"Error deleting collection {collection_name}: {str(e)}")
            return f"Error: {str(e)}"

    def get_collection_info(self, collection_name: str = "document_chunks"):
        """Get information about a ChromaDB collection"""
        try:
            collection = self.get_or_create_collection(collection_name)
            count = collection.count()
            
            return {
                "collection_name": collection_name,
                "document_count": count,
                "status": "active"
            }
        except Exception as e:
            self.chromaLogger.error(f"Error getting collection info: {str(e)}")
            return {
                "collection_name": collection_name,
                "document_count": 0,
                "status": "error",
                "error": str(e)
            }
