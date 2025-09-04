from flask import Flask, request, jsonify
import logging
from logging.handlers import RotatingFileHandler
import sys
import os

# Add parent directory to Python path to find business_logic modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controller import GenAIController

def setup_logging(app):
    """
    Setup comprehensive logging for the GenAI Flask application
    """
    # Create logs directory if it doesn't exist
    logs_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs')
    if not os.path.exists(logs_dir):
        os.makedirs(logs_dir)
    
    # Set up root logger to catch any unhandled logging
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()  # Clear any existing handlers
    
    # Create common formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Set up root logger with its own file
    root_file_handler = RotatingFileHandler(os.path.join(logs_dir, 'root.log'), maxBytes=10240000, backupCount=10)
    root_file_handler.setLevel(logging.INFO)
    root_file_handler.setFormatter(formatter)
    root_logger.addHandler(root_file_handler)
    
    # Configure Flask app logger with its own file
    app.logger.handlers.clear()  # Clear existing handlers
    flask_log_path = os.path.join(logs_dir, 'flask_app.log')
    app_file_handler = RotatingFileHandler(flask_log_path, maxBytes=10240000, backupCount=10)
    app_file_handler.setFormatter(logging.Formatter(
        '%(asctime)s %(levelname)s: %(message)s [in %(pathname)s:%(lineno)d]'
    ))
    app_file_handler.setLevel(logging.INFO)
    app.logger.addHandler(app_file_handler)
    app.logger.setLevel(logging.INFO)
    app.logger.propagate = False
    app.logger.info('GenAI Flask service startup')
    
    # Configure all application-specific loggers with separate log files
    logger_configs = {
        "com.genai.ragQuestion": "rag_qna.log",
        "com.genai.askQuestion": "qna.log", 
        "com.genai.EmbeddingService": "embedding.log",
        "com.genai.gteLargeEmbed": "gte_large_embed.log",
        "com.genai.llama32Chat": "llama32_chat.log",
        "com.genai.chromaOperations": "chroma_operations.log",
        "com.genai.createIndex": "indexing.log",
        "com.genai.chat": "chat.log",
        "com.genai.embed": "embed.log",
        "com.genai.solrSearch": "solr_search.log",
        "com.genai.DI": "document_intelligence.log",
        "com.genai.api": "api.log"
    }
    
    for logger_name, log_filename in logger_configs.items():
        logger = logging.getLogger(logger_name)
        logger.handlers.clear()  # Clear any existing handlers
        logger.setLevel(logging.INFO)
        
        # Create separate log file for each logger
        specific_log_path = os.path.join(logs_dir, log_filename)
        file_handler = RotatingFileHandler(specific_log_path, maxBytes=10240000, backupCount=10)
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        logger.propagate = False  # Prevent duplicate logging

# Create Flask app instance
app = Flask(__name__)

# Setup logging
setup_logging(app)

# Setup logger for API
apiLogger = logging.getLogger("com.genai.api")

# Initialize controller
controller = GenAIController()

@app.route('/')
def index():
    """Root endpoint with service information"""
    return {
        "message": "GenAI Integration Flask Service",
        "status": "running",
        "endpoints": [
            "POST /qna_test",
            "POST /embedding_test", 
            "POST /rag_qna",
            "POST /phi3_qna_test",
            "POST /phi3_embedding_test",
            "POST /phi3_rag_qna",
            "GET /index",
            "GET /health",
            "GET /chroma/collections",
            "GET /chroma/collections/<collection_name>",
            "GET /chroma/collections/<collection_name>/chunks",
            "GET /chroma/collections/<collection_name>/search",
            "DELETE /chroma/collections/<collection_name>",
            "GET /chroma/browser"
        ]
    }

@app.route('/health')
def health():
    """Health check endpoint"""
    return {"status": "healthy"}

@app.route('/qna_test', methods=['POST'])
def qna_test():
    """Test endpoint for QnA without RAG"""
    try:
        data = request.get_json()
        user_prompt = data.get('userPrompt')
        
        if not user_prompt:
            return jsonify({"error": "userPrompt is required"}), 400
            
        result = controller.qna_test_operations(user_prompt)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in qna_test: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/embedding_test', methods=['POST'])
def embedding_test():
    """Test endpoint for embedding generation"""
    try:
        data = request.get_json()
        text = data.get('text')
        
        if not text:
            return jsonify({"error": "text is required"}), 400
            
        result = controller.embedding_test_operations(text)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in embedding_test: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/rag_qna', methods=['POST'])
def rag_qna():
    """RAG-based QnA endpoint"""
    try:
        data = request.get_json()
        user_prompt = data.get('userPrompt')
        meta_prompt = data.get('metaPrompt', """
        Strictly Provide answers solely based on the given context or document, without introducing any outside knowledge.
        Respond professionally and with expertise, ensuring accuracy while avoiding bias, offensive language, or any content related to harassment or toxicity.
        Follow the users instructions carefully and refrain from adding assumptions or unverified information.
        If you don't know the answer or if the context length is zero, respond with No relevant data.
        If the information is in a different language, translate it into English.
        """)
        
        if not user_prompt:
            return jsonify({"error": "userPrompt is required"}), 400
            
        result = controller.rag_qna_operations(meta_prompt, user_prompt)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in rag_qna: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/phi3_qna_test', methods=['POST'])
def phi3_qna_test():
    """Test endpoint for PHI3 QnA without RAG"""
    try:
        data = request.get_json()
        user_prompt = data.get('userPrompt')
        
        if not user_prompt:
            return jsonify({"error": "userPrompt is required"}), 400
            
        result = controller.phi3_qna_test_operations(user_prompt)
       

        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in phi3_qna_test: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/phi3_embedding_test', methods=['POST'])
def phi3_embedding_test():
    """Test endpoint for PHI3 embedding generation"""
    try:
        data = request.get_json()
        text = data.get('text')
        
        if not text:
            return jsonify({"error": "text is required"}), 400
            
        result = controller.phi3_embedding_test_operations(text)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in phi3_embedding_test: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/phi3_rag_qna', methods=['POST'])
def phi3_rag_qna():
    """PHI3 RAG-based QnA endpoint"""
    try:
        data = request.get_json()
        user_prompt = data.get('userPrompt')
        meta_prompt = data.get('metaPrompt', """
        Strictly Provide answers solely based on the given context or document, without introducing any outside knowledge.
        Respond professionally and with expertise, ensuring accuracy while avoiding bias, offensive language, or any content related to harassment or toxicity.
        Follow the users instructions carefully and refrain from adding assumptions or unverified information.
        If you don't know the answer or if the context length is zero, respond with No relevant data.
        If the information is in a different language, translate it into English.
        """)
        
        if not user_prompt:
            return jsonify({"error": "userPrompt is required"}), 400
            
        # result = controller.phi3_rag_qna_operations(meta_prompt, user_prompt)
        result = controller.llama32_rag_qna_operations(meta_prompt, user_prompt)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in phi3_rag_qna: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/index', methods=['GET'])
def index_documents():
    """Document indexing endpoint"""
    try:
        apiLogger.info("Indexing process started.")
        
        result = controller.create_index()
        
        if isinstance(result, str) and ("successfully" in result.lower() or "success" in result.lower()):
            return jsonify({"message": result, "status": "success"}), 200
        else:
            return jsonify({"error": result, "status": "error"}), 500
        
    except Exception as e:
        apiLogger.error(f"Error in index_documents: {str(e)}")
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route('/memory/clear', methods=['POST'])
def clear_conversation_memory():
    """Clear conversation memory endpoint"""
    try:
        result = controller.clear_conversation_memory()
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in clear_conversation_memory: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/memory/stats', methods=['GET'])
def get_memory_stats():
    """Get conversation memory statistics endpoint"""
    try:
        result = controller.get_conversation_memory_stats()
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in get_memory_stats: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chroma/collections', methods=['GET'])
def get_collections():
    """Get all ChromaDB collections"""
    try:
        result = controller.get_chroma_collections()
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in get_collections: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chroma/collections/<collection_name>', methods=['GET'])
def get_collection_info(collection_name):
    """Get ChromaDB collection information"""
    try:
        result = controller.get_chroma_collection_info(collection_name)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in get_collection_info: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chroma/collections/<collection_name>/chunks', methods=['GET'])
def get_collection_chunks(collection_name):
    """Get all chunks from a ChromaDB collection with pagination"""
    try:
        page = request.args.get('page', 1, type=int)
        page_size = request.args.get('page_size', 20, type=int)
        
        result = controller.get_chroma_collection_chunks(collection_name, page, page_size)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in get_collection_chunks: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chroma/collections/<collection_name>/search', methods=['GET'])
def search_collection(collection_name):
    """Search chunks in a ChromaDB collection"""
    try:
        query = request.args.get('query', '')
        n_results = request.args.get('n_results', 10, type=int)
        
        if not query:
            return jsonify({"error": "query parameter is required"}), 400
        
        result = controller.search_chroma_collection(collection_name, query, n_results)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in search_collection: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chroma/collections/<collection_name>', methods=['DELETE'])
def delete_collection(collection_name):
    """Delete a ChromaDB collection"""
    try:
        result = controller.delete_chroma_collection(collection_name)
        return jsonify(result), 200
        
    except Exception as e:
        apiLogger.error(f"Error in delete_collection: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/chroma/browser')
def chroma_browser():
    """Simple HTML interface to browse ChromaDB collections and chunks"""
    html_content = """
<!DOCTYPE html>
<html>
<head>
    <title>ChromaDB Browser</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5; }
        .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .header { text-align: center; color: #333; margin-bottom: 30px; }
        .section { margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }
        .section h3 { color: #555; margin-top: 0; }
        .chunk { background: #f9f9f9; padding: 10px; margin: 10px 0; border-left: 4px solid #007cba; border-radius: 3px; }
        .chunk-meta { font-size: 12px; color: #666; margin-bottom: 5px; }
        .chunk-content { font-size: 14px; line-height: 1.4; }
        .search-box { width: 300px; padding: 8px; margin-right: 10px; border: 1px solid #ccc; border-radius: 4px; }
        .btn { padding: 8px 15px; background: #007cba; color: white; border: none; border-radius: 4px; cursor: pointer; }
        .btn:hover { background: #005a8b; }
        .collection-info { background: #e7f3ff; padding: 10px; border-radius: 4px; margin: 10px 0; }
        .pagination { text-align: center; margin: 20px 0; }
        .pagination button { margin: 0 5px; }
        .error { background: #ffebee; color: #c62828; padding: 10px; border-radius: 4px; margin: 10px 0; }
        .loading { text-align: center; color: #666; padding: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🗄️ ChromaDB Browser</h1>
            <p>Browse and search your document chunks stored in ChromaDB</p>
        </div>
        
        <div class="section">
            <h3>Collections</h3>
            <div id="collections-list">
                <div class="loading">Loading collections...</div>
            </div>
        </div>
        
        <div class="section">
            <h3>Search Chunks</h3>
            <input type="text" id="search-query" class="search-box" placeholder="Enter search query...">
            <button onclick="searchChunks()" class="btn">Search</button>
            <select id="collection-select" style="margin-left: 10px; padding: 8px;">
                <option value="document_chunks">document_chunks</option>
            </select>
            <div id="search-results"></div>
        </div>
        
        <div class="section">
            <h3>Browse Chunks</h3>
            <button onclick="loadChunks()" class="btn">Load Chunks</button>
            <div id="chunks-list"></div>
        </div>
    </div>

    <script>
        let currentPage = 1;
        let currentCollection = 'document_chunks';
        
        // Load collections on page load
        window.onload = function() {
            loadCollections();
        };
        
        function loadCollections() {
            fetch('/chroma/collections')
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('collections-list');
                    if (data.collections && data.collections.length > 0) {
                        container.innerHTML = data.collections.map(col => 
                            `<div class="collection-info">
                                <strong>${col.name}</strong> - ${col.count} documents
                                <button onclick="selectCollection('${col.name}')" class="btn" style="float: right; font-size: 12px; padding: 4px 8px;">Select</button>
                            </div>`
                        ).join('');
                    } else {
                        container.innerHTML = '<div class="error">No collections found</div>';
                    }
                })
                .catch(error => {
                    document.getElementById('collections-list').innerHTML = 
                        '<div class="error">Error loading collections: ' + error + '</div>';
                });
        }
        
        function selectCollection(collectionName) {
            currentCollection = collectionName;
            document.getElementById('collection-select').value = collectionName;
            alert('Selected collection: ' + collectionName);
        }
        
        function searchChunks() {
            const query = document.getElementById('search-query').value;
            const collection = document.getElementById('collection-select').value;
            
            if (!query.trim()) {
                alert('Please enter a search query');
                return;
            }
            
            document.getElementById('search-results').innerHTML = '<div class="loading">Searching...</div>';
            
            fetch(`/chroma/collections/${collection}/search?query=${encodeURIComponent(query)}&n_results=10`)
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('search-results');
                    if (data.results && data.results.documents && data.results.documents.length > 0) {
                        const docs = data.results.documents[0];
                        const metadatas = data.results.metadatas[0];
                        const distances = data.results.distances[0];
                        
                        container.innerHTML = '<h4>Search Results:</h4>' + docs.map((doc, i) => 
                            `<div class="chunk">
                                <div class="chunk-meta">
                                    Source: ${metadatas[i].source_file || 'Unknown'} | 
                                    Chunk: ${metadatas[i].chunk_id || i} | 
                                    Similarity: ${(1 - distances[i]).toFixed(3)}
                                </div>
                                <div class="chunk-content">${doc.substring(0, 500)}${doc.length > 500 ? '...' : ''}</div>
                            </div>`
                        ).join('');
                    } else {
                        container.innerHTML = '<div class="error">No results found</div>';
                    }
                })
                .catch(error => {
                    document.getElementById('search-results').innerHTML = 
                        '<div class="error">Error searching: ' + error + '</div>';
                });
        }
        
        function loadChunks(page = 1) {
            currentPage = page;
            const collection = document.getElementById('collection-select').value;
            
            document.getElementById('chunks-list').innerHTML = '<div class="loading">Loading chunks...</div>';
            
            fetch(`/chroma/collections/${collection}/chunks?page=${page}&page_size=20`)
                .then(response => response.json())
                .then(data => {
                    const container = document.getElementById('chunks-list');
                    if (data.chunks && data.chunks.length > 0) {
                        let html = `<h4>Chunks (Page ${data.current_page} of ${data.total_pages})</h4>`;
                        
                        html += data.chunks.map(chunk => 
                            `<div class="chunk">
                                <div class="chunk-meta">
                                    ID: ${chunk.id} | 
                                    Source: ${chunk.metadata.source_file || 'Unknown'} | 
                                    Chunk: ${chunk.metadata.chunk_id || 'N/A'}
                                </div>
                                <div class="chunk-content">${chunk.document.substring(0, 500)}${chunk.document.length > 500 ? '...' : ''}</div>
                            </div>`
                        ).join('');
                        
                        // Pagination
                        html += '<div class="pagination">';
                        if (data.current_page > 1) {
                            html += `<button onclick="loadChunks(${data.current_page - 1})" class="btn">Previous</button>`;
                        }
                        html += `<span> Page ${data.current_page} of ${data.total_pages} </span>`;
                        if (data.current_page < data.total_pages) {
                            html += `<button onclick="loadChunks(${data.current_page + 1})" class="btn">Next</button>`;
                        }
                        html += '</div>';
                        
                        container.innerHTML = html;
                    } else {
                        container.innerHTML = '<div class="error">No chunks found</div>';
                    }
                })
                .catch(error => {
                    document.getElementById('chunks-list').innerHTML = 
                        '<div class="error">Error loading chunks: ' + error + '</div>';
                });
        }
        
        // Allow Enter key for search
        document.addEventListener('DOMContentLoaded', function() {
            document.getElementById('search-query').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') {
                    searchChunks();
                }
            });
        });
    </script>
</body>
</html>
    """
    return html_content

if __name__ == '__main__':
    apiLogger.info("Starting GenAI Flask API Service from controllers/api.py")
    app.run(debug=True, host='0.0.0.0', port=6000)
