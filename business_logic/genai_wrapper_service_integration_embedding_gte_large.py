import logging
import requests
import json
from typing import List, Union

class GenAIWrapperServiceIntegrationEmbeddingGTELarge:
    def __init__(self, config):
        self.gtelargeLogger = logging.getLogger("com.genai.gteLargeEmbed")
        self.ollama_base_url = config.get("DEFAULT", "OLLAMA_BASE_URL", fallback="http://localhost:11434")
        self.model_name = config.get("DEFAULT", "GTE_LARGE_MODEL", fallback="gte-large")
        self.timeout = int(config.get("DEFAULT", "OLLAMA_TIMEOUT", fallback="300"))
        self._verify_model_availability()

    def _verify_model_availability(self):
        """Verify that the gte-large model is available in Ollama"""
        try:
            self.gtelargeLogger.info(f"Checking if {self.model_name} model is available in Ollama...")
            
            # Check if model is available
            response = requests.get(f"{self.ollama_base_url}/api/tags", timeout=10)
            
            if response.status_code == 200:
                models = response.json().get("models", [])
                available_models = [model.get("name", "").split(":")[0] for model in models]
                
                if self.model_name not in available_models:
                    self.gtelargeLogger.warning(f"Model {self.model_name} not found in Ollama. Available models: {available_models}")
                    self.gtelargeLogger.info(f"Please run: ollama pull {self.model_name}")
                else:
                    self.gtelargeLogger.info(f"Model {self.model_name} is available in Ollama")
            else:
                self.gtelargeLogger.warning(f"Could not connect to Ollama API at {self.ollama_base_url}")
                
        except Exception as e:
            self.gtelargeLogger.warning(f"Could not verify model availability: {str(e)}")
            self.gtelargeLogger.info("Please ensure Ollama is running and the model is available")

    def get_embedding(self, context: Union[str, List[str]]):
        """
        Generates embeddings for the given text using Ollama's gte-large model.
        Args:
            context (str or list): The input text(s) for which embeddings are to be generated.
        Returns:
            dict: A dict containing the embeddings or an error message.
        """
        result = {}
        
        try:
            self.gtelargeLogger.info(f"Generating gte-large embedding via Ollama for context (length: {len(str(context))})")
            
            # Handle both single string and list of strings
            if isinstance(context, str):
                texts = [context]
                single_input = True
            else:
                texts = context
                single_input = False
            
            embeddings = []
            
            for text in texts:
                # Prepare the request payload for Ollama embeddings API
                payload = {
                    "model": self.model_name,
                    "prompt": text
                }
                
                # Make request to Ollama embeddings API
                response = requests.post(
                    f"{self.ollama_base_url}/api/embeddings",
                    json=payload,
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"}
                )
                
                if response.status_code == 200:
                    response_data = response.json()
                    embedding = response_data.get("embedding", [])
                    
                    if embedding:
                        embeddings.append(embedding)
                    else:
                        raise Exception("No embedding returned from Ollama")
                else:
                    error_msg = f"Ollama API error: {response.status_code} - {response.text}"
                    raise Exception(error_msg)
            
            # Return appropriate format
            if single_input:
                embedding_list = embeddings[0]
            else:
                embedding_list = embeddings
            
            embedding_dim = len(embedding_list) if single_input else len(embedding_list[0])
            self.gtelargeLogger.info(f"gte-large embedding generated successfully via Ollama. Dimension: {embedding_dim}")
            
            result["response"] = embedding_list
            result["status_code"] = 200
            
        except Exception as e:
            error_msg = f"Exception in gte-large embedding via Ollama: {str(e)}"
            self.gtelargeLogger.error(error_msg)
            result["error"] = error_msg
            result["status_code"] = 500
            
        return result

    def get_batch_embeddings(self, texts: List[str], batch_size: int = 5):
        """
        Generate embeddings for a batch of texts efficiently via Ollama.
        Args:
            texts (List[str]): List of texts to embed
            batch_size (int): Batch size for processing (smaller for API calls)
        Returns:
            dict: A dict containing the embeddings or an error message.
        """
        result = {}
        
        try:
            self.gtelargeLogger.info(f"Generating gte-large batch embeddings via Ollama for {len(texts)} texts...")
            
            all_embeddings = []
            
            # Process in smaller batches to avoid overwhelming the API
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                
                batch_embeddings = []
                for text in batch:
                    # Generate embedding for each text
                    embedding_result = self.get_embedding(text)
                    
                    if embedding_result.get("status_code") == 200:
                        batch_embeddings.append(embedding_result.get("response"))
                    else:
                        raise Exception(f"Failed to generate embedding: {embedding_result.get('error')}")
                
                all_embeddings.extend(batch_embeddings)
                self.gtelargeLogger.info(f"Processed batch {i//batch_size + 1}/{(len(texts) + batch_size - 1)//batch_size}")
            
            self.gtelargeLogger.info(f"gte-large batch embeddings generated successfully via Ollama. Total embeddings: {len(all_embeddings)}")
            
            result["response"] = all_embeddings
            result["status_code"] = 200
            
        except Exception as e:
            error_msg = f"Exception in gte-large batch embedding via Ollama: {str(e)}"
            self.gtelargeLogger.error(error_msg)
            result["error"] = error_msg
            result["status_code"] = 500
            
        return result

    @staticmethod
    def main():
        """Test the gte-large embedding service via Ollama"""
        import configparser
        config = configparser.ConfigParser()
        config['DEFAULT'] = {
            'GTE_LARGE_MODEL': 'gte-large',
            'OLLAMA_BASE_URL': 'http://localhost:11434',
            'OLLAMA_TIMEOUT': '300'
        }
        
        try:
            service = UltimatixGenAIWrapperServiceIntegrationEmbeddingGTELarge(config)
            
            # Test single text embedding
            test_text = "This is a test sentence for gte-large embedding via Ollama."
            result = service.get_embedding(test_text)
            print("Single embedding result:", result.get("status_code"))
            if result.get("status_code") == 200:
                print("Embedding dimension:", len(result.get("response")))
            else:
                print("Error:", result.get("error"))
            
            # Test batch embedding
            test_texts = [
                "First test sentence.",
                "Second test sentence.",
                "Third test sentence."
            ]
            batch_result = service.get_batch_embeddings(test_texts)
            print("Batch embedding result:", batch_result.get("status_code"))
            if batch_result.get("status_code") == 200:
                print("Batch embeddings count:", len(batch_result.get("response")))
            else:
                print("Batch error:", batch_result.get("error"))
            
        except Exception as e:
            print(f"Test failed: {str(e)}")

# Uncomment below to run main for testing
# if __name__ == "__main__":
#     UltimatixGenAIWrapperServiceIntegrationEmbeddingGTELarge.main()
